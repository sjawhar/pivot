"""Unix sockets at any path, including paths longer than the kernel accepts as an address.

A socket address (``sockaddr_un.sun_path``) holds 108 bytes on Linux and 104 on macOS,
terminating NUL included. A deeper socket is bound and reached through a short name for its
directory; the socket itself stays at its path.

On Linux that name is ``/proc/self/fd/<fd>``, a descriptor of the directory that the kernel
closes with the process, so nothing is written outside the socket's directory. Elsewhere it is
a symlink in a private temporary directory, removed when the call returns; a process killed
during the call leaves that directory behind. The non-Linux branch has not been run on macOS.

``end_waits`` ends a stream's waits by shutting down its socket, not by cancelling or closing
under them. ``wait_for_connection`` waits for listener readiness or an explicit wake on asyncio,
without cancelling any socket wait.

pivot and pivot-tui each carry this module, byte for byte, so that a pivot-tui release runs
beside a pivot release that has none. ``test_unix_socket.py`` checks that the copies match.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import pathlib
import select
import socket
import sys
import tempfile
import time
from typing import TYPE_CHECKING

import anyio
import anyio.abc

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import BinaryIO


_LINUX = sys.platform.startswith("linux")
_SUN_PATH_MAX = 108 if _LINUX else 104
# anyio's default listen backlog. The drain's work limit derives from it.
_BACKLOG = 65536
# A listener queues at most its backlog plus one connection, so the work limit alone never cuts
# off a queue that nothing refills. A hard link, or a symlink to the renamed socket, still reaches
# the listener after its path is withdrawn and can refill the queue after each accept. The
# deadline ends that drain and keeps the synchronous drain inside the end's 2 s bound.
_DRAIN_LIMIT = _BACKLOG + 1
_DRAIN_S = 0.25
_logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _address(path: pathlib.Path) -> Iterator[str]:
    """Yield an address the kernel accepts for the socket at ``path``."""
    if len(os.fsencode(path)) < _SUN_PATH_MAX:
        yield str(path)
        return
    if _LINUX:
        directory = os.open(path.parent, os.O_PATH | os.O_DIRECTORY)
        try:
            yield f"/proc/self/fd/{directory}/{path.name}"
        finally:
            os.close(directory)
        return
    # The directory is private (mode 0700), so no other user can swap the symlink.
    with tempfile.TemporaryDirectory(prefix="pivot-") as alias_dir:
        alias = pathlib.Path(alias_dir, "d")
        alias.symlink_to(path.parent.absolute(), target_is_directory=True)
        yield str(alias / path.name)


async def create_unix_listener(path: pathlib.Path) -> anyio.abc.SocketListener:
    """Listen on a Unix socket created at ``path``."""
    with _address(path) as address:
        return await anyio.create_unix_listener(address, backlog=_BACKLOG)


async def connect_unix(path: pathlib.Path) -> anyio.abc.SocketStream:
    """Connect to the Unix socket at ``path``."""
    with _address(path) as address:
        return await anyio.connect_unix(address)


def end_waits(stream: anyio.abc.SocketStream) -> None:
    """End this loop's stream waits by readiness: queued data then EOF, or a broken pipe."""
    # test_unix_socket.py::test_end_waits_ends_a_waiting_receive_and_send exercises the
    # queued-bytes-before-EOF and blocked-send/EPIPE assumptions on real UNIX sockets.
    raw = stream.extra(anyio.abc.SocketAttribute.raw_socket)
    if raw.fileno() == -1:
        return
    try:
        raw.shutdown(socket.SHUT_RDWR)
    except OSError as error:
        if error.errno != errno.ENOTCONN:
            raise


async def _wake_listener(wake: anyio.Event, ready: anyio.Event) -> None:
    await wake.wait()
    ready.set()


async def wait_for_connection(listener: anyio.abc.SocketListener, wake: anyio.Event) -> bool:
    """Wait for a queued connection, or return False on wake; leave no reader registered."""
    raw = listener.extra(anyio.abc.SocketAttribute.raw_socket)
    if raw.fileno() == -1:
        raise anyio.ClosedResourceError
    if wake.is_set():
        return False
    loop = asyncio.get_running_loop()
    ready = anyio.Event()
    # Event.set tolerates both duplicate callbacks and a cancelled event waiter.
    # test_unix_socket.py::test_wait_for_connection_ends_on_a_connection_or_on_its_wake
    # exercises these connection/wake races and reader removal on real UNIX sockets.
    loop.add_reader(raw, ready.set)
    try:
        async with anyio.create_task_group() as group:
            group.start_soon(_wake_listener, wake, ready)
            await ready.wait()
            group.cancel_scope.cancel()
    finally:
        loop.remove_reader(raw)
    return not wake.is_set()


def cleanup_listener(
    listener: anyio.abc.SocketListener,
    path: pathlib.Path,
    bound: os.stat_result,
    reserve: BinaryIO,
) -> None:
    """Withdraw the owned path and drain queued clients without replacing the exit outcome."""
    failure: OSError | None = None
    try:
        # The still-open listener keeps its inode alive; lstat preserves a replacement link.
        current = path.lstat()
        if (current.st_dev, current.st_ino) == (bound.st_dev, bound.st_ino):
            path.unlink()
    except FileNotFoundError:
        pass
    except OSError as error:
        failure = error
    try:
        # A separate file frees both a descriptor and a file-table entry, but another
        # allocation can take them. Accept errors therefore still need a terminal outcome.
        reserve.close()
    except OSError as error:
        failure = failure or error
    raw = listener.extra(anyio.abc.SocketAttribute.raw_socket)
    # Both limits apply after a withdrawal too: another path can still reach the listener.
    deadline = time.monotonic() + _DRAIN_S
    accepted = 0
    unaccepted = False
    try:
        while accepted < _DRAIN_LIMIT and time.monotonic() < deadline:
            try:
                queued, _ = raw.accept()
            except BlockingIOError:
                break
            accepted += 1
            with queued:
                queued.setblocking(False)
                queued.shutdown(socket.SHUT_RDWR)
                # Closing unread requests resets the peer. Shutdown stops further writes,
                # so only the bytes already queued remain, followed by EOF.
                while queued.recv(65536):
                    pass
        else:
            # A limit ended the drain. Closing the listener resets each client still queued.
            poller = select.poll()
            poller.register(raw, select.POLLIN)
            unaccepted = bool(poller.poll(0))
    except OSError as error:
        failure = failure or error
    if failure is not None:
        _logger.warning(
            "Unix socket cleanup failed for %s: %s. Unaccepted clients may receive a reset.",
            path,
            failure,
        )
    elif unaccepted:
        _logger.warning(
            "Unix socket drain limit reached for %s. Unaccepted clients may receive a reset.",
            path,
        )
