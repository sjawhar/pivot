from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import functools
import json
import logging
import math
import os
import pathlib
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, TypedDict, cast

import anyio
import anyio.abc
import anyio.lowlevel
import pytest

import pivot_tui.run
from pivot import cli, compose, exceptions, project, types, unix_socket
from pivot.engine import agent_rpc, engine
from pivot.engine import types as engine_types
from pivot.storage import cache, lock, naming, state, workspace
from pivot_tui.testing import socket_waits
from tests import helpers
from tests.conftest import send_rpc
from tests.integration import native_watcher_probe, serve_test_support

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from unittest import mock

    import click.testing
    from anyio.streams.memory import MemoryObjectSendStream
    from pytest_mock import MockerFixture


def _helper_listening_refusal(shown: str) -> str:
    """Why a new server does not start while a server answers on the socket that ``shown``
    names."""
    return f"A server already listens on {shown}. Stop it, or remove {shown} if no server runs."


@contextlib.contextmanager
def _helper_listener(socket_path: pathlib.Path, backlog: int = 1) -> Iterator[socket.socket]:
    """A socket that listens at ``socket_path`` and accepts nothing. A connect finishes in its
    backlog, so to a client it is a server that answers."""
    with socket.socket(socket.AF_UNIX) as listener:
        # Bound by its name from its directory: an address holds at most 108 bytes
        with contextlib.chdir(socket_path.parent):
            listener.bind(socket_path.name)
        listener.listen(backlog)
        yield listener


async def _helper_run_until_refused(
    source: agent_rpc.AgentRpcSource,
    send: MemoryObjectSendStream[engine_types.InputEvent],
    refusals: list[Exception],
) -> None:
    try:
        await source.run(send)
    except (exceptions.PivotError, RuntimeError) as refusal:
        refusals.append(refusal)


async def _helper_start_outcome(
    source: agent_rpc.AgentRpcSource, ready: threading.Event
) -> Exception | None:
    """Start ``source``, which sets ``ready`` once it listens: the ``PivotError`` or
    ``RuntimeError`` with which it refuses to start, or None once it listens (it is then
    stopped)."""
    send, engine_queue = anyio.create_memory_object_stream[engine_types.InputEvent](1)
    refusals = list[Exception]()
    failures = list[str]()
    watchdog = asyncio.get_running_loop().call_later(8, _helper_rescue_startup, source, failures)
    try:
        async with send, engine_queue, anyio.create_task_group() as tg:
            tg.start_soon(_helper_run_until_refused, source, send, refusals)
            with anyio.fail_after(serve_test_support.TIMEOUT):
                while not refusals and not ready.is_set():
                    await anyio.sleep(0.01)
            tg.cancel_scope.cancel()
    finally:
        watchdog.cancel()
    assert not failures, failures
    return refusals[0] if refusals else None


async def _helper_refusal(socket_path: pathlib.Path) -> str:
    """Start a new server at ``socket_path`` and return why it refuses to start. Fails the test
    when the server starts instead, listening at the path."""
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=socket_path, ready=ready)
    refusal = await _helper_start_outcome(source, ready)
    assert not ready.is_set(), f"the new server took {socket_path} and listens on it"
    return str(refusal)


def _helper_record_connect_writer(
    original: Callable[..., None],
    waits: socket_waits.SocketWaits,
    fd: int | socket.socket,
    callback: Callable[..., object],
    *args: object,
) -> None:
    # anyio's startup connect registers Future.set_result outside its raw socket mixin.
    future = getattr(callback, "__self__", None)
    if isinstance(future, asyncio.Future):
        waits.record_wait(cast("asyncio.Future[object]", future), fd, "connect")
    original(fd, callback, *args)


@contextlib.contextmanager
def _helper_record_startup_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[socket_waits.SocketWaits]:
    loop = asyncio.get_running_loop()
    with monkeypatch.context() as patch, socket_waits.record_socket_waits() as waits:
        patch.setattr(
            loop,
            "add_writer",
            functools.partial(_helper_record_connect_writer, loop.add_writer, waits),
        )
        yield waits


def _helper_stop_on_connect(
    raw: socket.socket,
    address: str,
    *,
    original: Callable[[socket.socket, str], None],
    scope: anyio.CancelScope,
    attempts: list[socket.socket],
) -> None:
    attempts.append(raw)
    scope.cancel()
    original(raw, address)


async def _helper_legacy_startup(
    socket_path: pathlib.Path, _send: MemoryObjectSendStream[engine_types.InputEvent]
) -> None:
    # Fault injection: put the removed pending-connect path back before startup's end task.
    async with await unix_socket.connect_unix(socket_path):
        pytest.fail("the planted connect unexpectedly passed the full backlog")


def _helper_rescue_startup(
    source: agent_rpc.AgentRpcSource,
    failures: list[str],
    listener: socket.socket | None = None,
) -> None:
    failures.append("the watchdog had to make startup's owned sockets ready")
    source._wake.set()
    for conn in source._open:
        unix_socket.end_waits(conn)
    if listener is not None:
        listener.setblocking(False)
        with contextlib.suppress(BlockingIOError):
            queued, _ = listener.accept()
            with queued:
                queued.shutdown(socket.SHUT_RDWR)


async def _helper_stop_during_startup(
    socket_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    startup: Callable[
        [pathlib.Path, MemoryObjectSendStream[engine_types.InputEvent]], Awaitable[None]
    ]
    | None = None,
) -> socket_waits.SocketWaits:
    with anyio.fail_after(10):
        ready = threading.Event()
        source = agent_rpc.AgentRpcSource(socket_path=socket_path, ready=ready)
        send, receive = anyio.create_memory_object_stream[engine_types.InputEvent](1)
        refusals = list[Exception]()
        attempts = list[socket.socket]()
        failures = list[str]()
        loop = asyncio.get_running_loop()
        with (
            _helper_listener(socket_path, backlog=0) as listener,
            socket.socket(socket.AF_UNIX) as filler,
        ):
            with contextlib.chdir(socket_path.parent):
                filler.connect(socket_path.name)
            inode = socket_path.lstat().st_ino
            watchdog = loop.call_later(8, _helper_rescue_startup, source, failures, listener)
            try:
                async with send, receive:
                    with (
                        monkeypatch.context() as patch,
                        _helper_record_startup_waits(monkeypatch) as waits,
                    ):
                        if startup is not None:
                            patch.setattr(source, "run", functools.partial(startup, socket_path))
                        with anyio.CancelScope() as scope:
                            patch.setattr(
                                socket.socket,
                                "connect",
                                functools.partialmethod(
                                    _helper_stop_on_connect,
                                    original=socket.socket.connect,
                                    scope=scope,
                                    attempts=attempts,
                                ),
                            )
                            await _helper_run_until_refused(source, send, refusals)
                        await anyio.lowlevel.checkpoint()
                        await anyio.lowlevel.checkpoint()
            finally:
                for probe in attempts:
                    probe.close()
                watchdog.cancel()
            assert socket_path.lstat().st_ino == inode, "startup replaced the occupied socket"
        assert len(attempts) == 1, "the stop must be requested by the actual ownership connect"
        if startup is None:
            assert [str(refusal) for refusal in refusals] == [
                _helper_listening_refusal(str(socket_path.relative_to(project.get_project_root())))
            ], "the stopped probe must still refuse the occupied path"
        assert not ready.is_set(), "a source stopped during its ownership probe published readiness"
        assert not failures, failures
        return waits


@pytest.mark.anyio
async def test_server_binds_where_no_file_stands(set_project_root: pathlib.Path) -> None:
    """Nothing at the socket path: the new server binds there and answers."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "nothing")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_server_replaces_a_stale_socket_file(set_project_root: pathlib.Path) -> None:
    """A socket file on which nothing listens: the new server removes it, binds its own socket
    and answers. Nothing listens on the stale file, so a connection the probe answers reached
    the new socket (a new socket can take the stale one's inode number, so the test does not
    compare them)."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "socket")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()

    assert replies == [], f"the new server answered the probe with {replies} first"


@pytest.mark.skipif(os.geteuid() == 0, reason="root passes the socket's access check")
@pytest.mark.anyio
async def test_socket_that_refuses_access_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A socket that refuses the connect for lack of access (mode 000) may belong to a server:
    the new server refuses to start, names the path and the error, and leaves the socket."""
    socket_path = set_project_root / serve_test_support.SOCKET

    with _helper_listener(socket_path):
        socket_path.chmod(0)
        inode = socket_path.lstat().st_ino
        message = await _helper_refusal(socket_path)
        kept = socket_path.lstat().st_ino

    assert ".pivot/agent.sock" in message, f"the refusal does not name the path: {message}"
    assert os.strerror(errno.EACCES) in message, f"the refusal does not name the error: {message}"
    assert kept == inode, "the new server replaced the socket it could not reach"


@pytest.mark.parametrize(
    "directory",
    [
        pytest.param(".pivot", id="project-path"),
        pytest.param("/".join(["nested-directory"] * 8), id="long-path"),
    ],
)
@pytest.mark.anyio
async def test_full_backlog_stops_the_new_server_without_a_socket_wait(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, directory: str
) -> None:
    """A full listener is refused without a pending connect, and keeps its socket."""
    socket_path = set_project_root / directory / "agent.sock"
    socket_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        anyio.fail_after(10),
        _helper_record_startup_waits(monkeypatch) as waits,
        _helper_listener(socket_path, backlog=0),
        socket.socket(socket.AF_UNIX) as filler,
    ):
        with contextlib.chdir(socket_path.parent):
            filler.connect(socket_path.name)  # the one connection a backlog of 0 holds
            with socket.socket(socket.AF_UNIX) as probe:
                probe.setblocking(False)
                with pytest.raises(BlockingIOError) as blocked:
                    probe.connect(socket_path.name)
                assert blocked.value.errno == errno.EAGAIN, (
                    "a full UNIX backlog must refuse a nonblocking connect with EAGAIN"
                )
        inode = socket_path.lstat().st_ino
        message = await _helper_refusal(socket_path)
        kept = socket_path.lstat().st_ino

    waits.assert_clean()
    assert message == _helper_listening_refusal(str(socket_path.relative_to(set_project_root)))
    assert kept == inode, "the new server replaced the socket of the listener"


@pytest.mark.anyio
async def test_stop_during_startup_cancels_no_connect_wait(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = await _helper_stop_during_startup(
        set_project_root / serve_test_support.SOCKET, monkeypatch
    )

    waits.assert_clean()


@pytest.mark.anyio
async def test_startup_detector_finds_a_planted_pending_connect(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = await _helper_stop_during_startup(
        set_project_root / serve_test_support.SOCKET, monkeypatch, _helper_legacy_startup
    )

    assert len(waits.cancelled_waits) == 1, "the planted pending connect escaped the detector"
    assert waits.cancelled_waits[0]["op"] == "connect", "the control must cancel the connect"
    # The planted cancellation can meet readiness and report one InvalidStateError.
    reports = waits.reports
    assert not reports or (
        len(reports) == 1 and isinstance(reports[0]["exception"], asyncio.InvalidStateError)
    ), reports
    with pytest.raises(AssertionError, match="cancelled socket waits:"):
        waits.assert_clean()


@pytest.mark.anyio
async def test_read_only_file_at_the_socket_path_is_replaced(
    set_project_root: pathlib.Path,
) -> None:
    """A read-only regular file refuses the connect for lack of access, yet is no socket: the
    new server removes it, binds and answers."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "regular_file")
    socket_path.chmod(0o400)

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_fifo_at_the_socket_path_is_replaced(set_project_root: pathlib.Path) -> None:
    """A FIFO at the socket path is no socket: the new server removes it, binds and answers."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "fifo")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"


@pytest.mark.anyio
async def test_dangling_link_at_the_socket_path_is_replaced(
    set_project_root: pathlib.Path,
) -> None:
    """A symbolic link to nothing at the socket path: the new server removes the link, binds at
    the path and answers, and creates nothing where the link led."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "dangling_symlink")

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        mode = socket_path.lstat().st_mode

    assert replies == [], f"the new server answered the probe with {replies} first"
    assert stat.S_ISSOCK(mode), "the new server bound no socket at the path"
    assert not os.path.lexists(socket_path.parent / "nowhere"), (
        "the new server bound where the link led"
    )


@pytest.mark.anyio
async def test_directory_at_the_socket_path_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A directory at the socket path: the new server refuses to start, says that a directory
    stands at the path, and leaves the directory."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "directory")

    message = await _helper_refusal(socket_path)

    assert ".pivot/agent.sock" in message, f"the refusal does not name the path: {message}"
    assert "directory" in message.lower(), f"the refusal does not name a directory: {message}"
    assert socket_path.is_dir(), "the new server removed the directory"


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes a file from a read-only directory")
@pytest.mark.anyio
async def test_socket_path_that_cannot_be_removed_stops_the_new_server(
    set_project_root: pathlib.Path,
) -> None:
    """A stale socket in a directory the new server may not write, beside a ``locks/`` it may
    write, so that it takes the socket's lock: the removal fails, so the new server refuses to
    start and names the path and the error. (Where ``locks/`` cannot be made, the lock refuses
    first: ``test_ownership_io_failure_refuses_without_unlink[unwritable-directory]``.)"""
    socket_path = set_project_root / serve_test_support.SOCKET
    _helper_stale_socket_and_locks(socket_path)
    socket_path.parent.chmod(0o500)

    message = await _helper_refusal(socket_path)

    assert message.startswith("Cannot remove .pivot/agent.sock, where no server listens: "), (
        f"the refusal is not the removal's: {message}"
    )
    assert os.strerror(errno.EACCES) in message, f"the refusal does not name the error: {message}"
    assert stat.S_ISSOCK(socket_path.lstat().st_mode), "the stale socket is gone"


@pytest.mark.anyio
async def test_other_connect_errors_stop_the_new_server(set_project_root: pathlib.Path) -> None:
    """A connect that fails for another reason, here at a link that loops at the socket path
    (``ELOOP``): the new server refuses to start and names the path and the error. (A file where
    the socket's directory should be fails at the lock first:
    ``test_ownership_io_failure_refuses_without_unlink[socket-directory-is-a-file]``.)"""
    socket_path = set_project_root / "state" / "agent.sock"
    socket_path.parent.mkdir()
    helpers.occupy(socket_path, "symlink_loop")

    message = await _helper_refusal(socket_path)

    assert message.startswith("Cannot connect to state/agent.sock: "), (
        f"the refusal is not the connect's: {message}"
    )
    assert os.strerror(errno.ELOOP) in message, f"the refusal does not name the error: {message}"


@pytest.mark.anyio
async def test_refusal_names_an_outside_state_dir_by_its_absolute_path(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """A socket outside the project (a state directory set elsewhere) is named by its absolute
    path when a server answers on it."""
    project_root = tmp_path / "project"
    (project_root / ".pivot").mkdir(parents=True)
    (project_root / ".git").mkdir()
    mocker.patch.object(project, "_project_root_cache", project_root)
    socket_path = tmp_path / "state" / "agent.sock"
    socket_path.parent.mkdir()

    with _helper_listener(socket_path):
        message = await _helper_refusal(socket_path)

    assert message == _helper_listening_refusal(str(socket_path))


# =============================================================================
# The socket's lock: `<socket dir>/locks/<socket name>.lock`, held by the server that serves the
# socket, from its claim until its listener closes, its start fails or its process dies
# =============================================================================

# Root passes every access check, so no refusal for lack of access can be made as root
_NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root passes every access check")


def _helper_lock_path(socket_path: pathlib.Path) -> pathlib.Path:
    """The lock file of the socket at ``socket_path``, as the claim's contract names it."""
    return socket_path.parent / "locks" / f"{socket_path.name}.lock"


def _helper_stale_socket_and_locks(socket_path: pathlib.Path) -> pathlib.Path:
    """Put a stale socket at ``socket_path`` and an empty ``locks/`` beside it; return the lock
    path, where nothing stands yet."""
    helpers.occupy(socket_path, "socket")
    lock = _helper_lock_path(socket_path)
    lock.parent.mkdir()
    return lock


def _helper_flock_outcome(lock: pathlib.Path) -> str:
    """Try the lock at ``lock`` from a new open file description, as another server's claim
    does (``locks/`` and the lock file made where missing, as a claim makes them), and give it
    back at once: "acquired" (no other description holds it), "refused", or the name of the
    error that making, opening or locking it raised."""
    try:
        lock.parent.mkdir(exist_ok=True)
        descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as error:
        return errno.errorcode.get(error.errno or 0, str(error))
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return "refused"
    except OSError as error:
        return errno.errorcode.get(error.errno or 0, str(error))
    finally:
        os.close(descriptor)
    return "acquired"


@contextlib.contextmanager
def _helper_hold_lock(
    socket_path: pathlib.Path, flags: int = os.O_RDWR | os.O_CREAT
) -> Iterator[None]:
    """Hold the lock of ``socket_path`` from an open file description of this test, opened with
    ``flags``, as another server's claim holds it, while the block runs."""
    lock = _helper_lock_path(socket_path)
    lock.parent.mkdir(exist_ok=True)
    descriptor = os.open(lock, flags, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(descriptor)


def _helper_identity(path: pathlib.Path) -> tuple[int, int] | None:
    """The ``(st_dev, st_ino)`` of the entry at ``path``, or None where there is none."""
    try:
        status = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return status.st_dev, status.st_ino


def _helper_entries(root: pathlib.Path) -> list[tuple[str, int]]:
    """Each entry under ``root``, with its type, so a test sees any entry made or removed."""
    return sorted(
        (str(entry.relative_to(root)), stat.S_IFMT(os.lstat(entry).st_mode))
        for entry in root.rglob("*")
    )


def _helper_open_descriptors() -> set[str]:
    """The descriptors this process has open (Linux)."""
    return set(os.listdir("/dev/fd"))


def _helper_claim_outcome(socket_path: pathlib.Path) -> str:
    """Claim ``socket_path`` and release it at once: "claimed", or the refusal's message."""
    try:
        with agent_rpc.claim_socket(socket_path):
            return "claimed"
    except exceptions.PivotError as refusal:
        return str(refusal)


def _helper_claim_into(socket_path: pathlib.Path, outcomes: list[str]) -> None:
    outcomes.append(_helper_claim_outcome(socket_path))


def _helper_claim_in_a_thread(socket_path: pathlib.Path) -> list[str]:
    """The outcome of a claim of ``socket_path`` made in a daemon thread, joined for at most
    2 s. A claim still running then waits in the open of a FIFO at the lock path for a writer:
    the test opens the FIFO for writing, which frees that open, and fails."""
    outcomes = list[str]()
    claimant = threading.Thread(
        target=_helper_claim_into, args=(socket_path, outcomes), daemon=True
    )
    claimant.start()
    claimant.join(2)
    if claimant.is_alive():
        lock = _helper_lock_path(socket_path)
        lock.chmod(0o600)
        os.close(os.open(lock, os.O_WRONLY | os.O_NONBLOCK))
        claimant.join(2)
        pytest.fail("the claim's open of its lock waited for a writer")
    return outcomes


def _helper_fail_connect(
    raw: socket.socket,
    address: str,
    *,
    original: Callable[[socket.socket, str], None],
    error: int,
) -> None:
    """``socket.socket.connect``, failing each nonblocking UNIX connect with ``error``."""
    if raw.family == socket.AF_UNIX and not raw.getblocking():
        raise OSError(error, os.strerror(error))
    original(raw, address)


def _helper_record_connect(
    raw: socket.socket,
    address: str,
    *,
    original: Callable[[socket.socket, str], None],
    attempts: list[str],
) -> None:
    """``socket.socket.connect``, recording the address of each UNIX connect in ``attempts``."""
    if raw.family == socket.AF_UNIX:
        attempts.append(address)
    original(raw, address)


def _helper_fail_lstat(
    path: pathlib.Path,
    *,
    original: Callable[[pathlib.Path], os.stat_result],
    failing: pathlib.Path,
) -> os.stat_result:
    """``pathlib.Path.lstat``, failing with ``EIO`` for ``failing`` alone."""
    if path == failing:
        raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
    return original(path)


def _helper_unlink_gone_before(
    path: pathlib.Path,
    missing_ok: bool = False,
    *,
    original: Callable[..., None],
    target: pathlib.Path,
    gone: list[pathlib.Path],
) -> None:
    """``pathlib.Path.unlink``: the first removal of ``target`` finds it gone, as when it goes
    between the claim's ``lstat`` and its removal (it is removed, then ``FileNotFoundError``
    raised)."""
    if path == target and not gone:
        original(path)
        gone.append(path)
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    original(path, missing_ok=missing_ok)


def _helper_fail_open(
    path: str | os.PathLike[str],
    flags: int,
    mode: int = 0o777,
    *,
    dir_fd: int | None = None,
    original: Callable[..., int],
    failing: pathlib.Path,
) -> int:
    """``os.open``, failing with ``EMFILE`` for ``failing`` alone."""
    if os.fspath(path) == os.fspath(failing):
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
    return original(path, flags, mode, dir_fd=dir_fd)


def _helper_record_open(
    path: str | os.PathLike[str],
    flags: int,
    mode: int = 0o777,
    *,
    dir_fd: int | None = None,
    original: Callable[..., int],
    recorded: pathlib.Path,
    opens: list[int],
) -> int:
    """``os.open``, recording the flags of each open of ``recorded`` in ``opens``."""
    if os.fspath(path) == os.fspath(recorded):
        opens.append(flags)
    return original(path, flags, mode, dir_fd=dir_fd)


def _helper_fail_flock(
    descriptor: int, operation: int, *, original: Callable[[int, int], None], failures: list[int]
) -> None:
    """``fcntl.flock``, failing its next calls with the errors left in ``failures``."""
    if failures:
        error = failures.pop(0)
        raise OSError(error, os.strerror(error))
    original(descriptor, operation)


def _helper_fail_unlock(
    descriptor: int, operation: int, *, original: Callable[[int, int], None]
) -> None:
    """``fcntl.flock``, failing each unlock (``LOCK_UN``) with ``EIO``."""
    if operation == fcntl.LOCK_UN:
        raise OSError(errno.EIO, os.strerror(errno.EIO))
    original(descriptor, operation)


@pytest.mark.anyio
async def test_live_owner_survives_econnrefused_probe(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live server whose socket refuses the second claimant's probe with ``ECONNREFUSED``, as
    macOS and BSD refuse a listener whose backlog is full (injected here: Linux answers
    ``EAGAIN``), keeps its path: the newcomer refuses with the live-server message, the socket
    keeps its identity, and the client already connected and a new one both get replies."""
    socket_path = set_project_root / serve_test_support.SOCKET

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as kept,
    ):
        first_replies = await kept.replies_before_probe()
        identity = _helper_identity(socket_path)
        with monkeypatch.context() as patch:
            # Only the second claimant connects while the patch stands: its probe alone fails
            patch.setattr(
                socket.socket,
                "connect",
                functools.partialmethod(
                    _helper_fail_connect,
                    original=socket.socket.connect,
                    error=errno.ECONNREFUSED,
                ),
            )
            message = await _helper_refusal(socket_path)
        # Checked before a new client connects, which a removed path would fail first
        assert message == _helper_listening_refusal(".pivot/agent.sock"), message
        assert _helper_identity(socket_path) == identity, (
            "the newcomer removed or replaced the live server's socket"
        )
        kept_replies = await kept.replies_before_probe()
        async with await serve_test_support.Connection.open(socket_path) as fresh:
            fresh_replies = await fresh.replies_before_probe()

    assert first_replies == [], f"the server answered the probe with {first_replies} first"
    assert kept_replies == [], "the client already connected lost its server"
    assert fresh_replies == [], "a new client did not reach the live server"


@pytest.mark.anyio
async def test_live_socket_alias_is_preserved(set_project_root: pathlib.Path) -> None:
    """A link at the socket path to a listener elsewhere answers the probe: the new server
    refuses with the live-server message and keeps both the link and its target."""
    socket_path = set_project_root / serve_test_support.SOCKET
    target = set_project_root / "elsewhere.sock"

    with _helper_listener(target):
        socket_path.symlink_to(target)
        identities = (_helper_identity(socket_path), _helper_identity(target))
        message = await _helper_refusal(socket_path)
        kept = (_helper_identity(socket_path), _helper_identity(target))

    assert message == _helper_listening_refusal(".pivot/agent.sock"), message
    assert kept == identities, "the new server removed or replaced the link or its target"


@pytest.mark.anyio
async def test_socket_lstat_failure_refuses_without_removal(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale socket whose ``lstat`` fails (``EIO``, injected): the new server refuses with the
    read diagnostic, removes nothing, and releases the lock, so a later claim succeeds."""
    socket_path = set_project_root / serve_test_support.SOCKET

    with monkeypatch.context() as patch:
        _helper_occupy_unreadable(socket_path, patch)
        identity = _helper_identity(socket_path)
        message = await _helper_refusal(socket_path)
    kept = _helper_identity(socket_path)
    reclaimed = _helper_claim_outcome(socket_path)

    assert message == f"Cannot read .pivot/agent.sock: {os.strerror(errno.EIO)}.", message
    assert kept == identity, "the new server removed the socket it could not read"
    assert reclaimed == "claimed", f"the refusal kept the lock: {reclaimed}"


@pytest.mark.anyio
async def test_socket_bound_after_a_missing_probe_is_refused(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe finds nothing (``FileNotFoundError``, injected), yet a socket stands at the
    path when the claim looks: a server bound it in between, so the new server refuses with the
    live-server message and keeps it."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "socket")
    identity = _helper_identity(socket_path)

    with monkeypatch.context() as patch:
        patch.setattr(
            socket.socket,
            "connect",
            functools.partialmethod(
                _helper_fail_connect, original=socket.socket.connect, error=errno.ENOENT
            ),
        )
        message = await _helper_refusal(socket_path)

    assert message == _helper_listening_refusal(".pivot/agent.sock"), message
    assert _helper_identity(socket_path) == identity, "the new server removed the socket"


@pytest.mark.anyio
async def test_an_entry_gone_before_its_removal_is_permitted(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale socket that goes between the claim's ``lstat`` and its removal (the removal finds
    no entry): the claim permits and holds the lock, and the new server binds and answers."""
    socket_path = set_project_root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "socket")
    gone = list[pathlib.Path]()
    monkeypatch.setattr(
        pathlib.Path,
        "unlink",
        functools.partialmethod(
            _helper_unlink_gone_before, original=pathlib.Path.unlink, target=socket_path, gone=gone
        ),
    )

    async with (
        serve_test_support.serving(socket_path),
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        replies = await connection.replies_before_probe()
        held = _helper_flock_outcome(_helper_lock_path(socket_path))

    assert gone == [socket_path], "the claim did not remove the stale socket"
    assert replies == [], f"the new server answered the probe with {replies} first"
    assert held == "refused", f"the serving server does not hold its lock: {held}"


def _helper_occupy(socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    helpers.occupy(socket_path, kind)


def _helper_occupy_unreachable(socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    """A socket whose connect is refused for lack of access (mode 000)."""
    helpers.occupy(socket_path, "socket")
    socket_path.chmod(0)


def _helper_occupy_unreadable(socket_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale socket whose ``lstat`` fails (``EIO``, injected)."""
    helpers.occupy(socket_path, "socket")
    monkeypatch.setattr(
        pathlib.Path,
        "lstat",
        functools.partialmethod(
            _helper_fail_lstat, original=pathlib.Path.lstat, failing=socket_path
        ),
    )


def _helper_occupy_unremovable(socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale socket in a directory this user may not write."""
    helpers.occupy(socket_path, "socket")
    socket_path.parent.chmod(0o500)


@pytest.mark.parametrize(
    "plant",
    [
        pytest.param(functools.partial(_helper_occupy, kind="nothing"), id="absent"),
        pytest.param(functools.partial(_helper_occupy, kind="socket"), id="stale-socket"),
        pytest.param(functools.partial(_helper_occupy, kind="regular_file"), id="regular-file"),
        pytest.param(functools.partial(_helper_occupy, kind="fifo"), id="fifo"),
        pytest.param(
            functools.partial(_helper_occupy, kind="dangling_symlink"), id="dangling-link"
        ),
        pytest.param(functools.partial(_helper_occupy, kind="directory"), id="directory"),
        pytest.param(_helper_occupy_unreachable, id="refused-access-socket", marks=_NOT_ROOT),
        pytest.param(_helper_occupy_unreadable, id="lstat-fails"),
        pytest.param(
            functools.partial(_helper_occupy, kind="symlink_loop"), id="other-connect-error"
        ),
        pytest.param(_helper_occupy_unremovable, id="unremovable-stale-socket", marks=_NOT_ROOT),
    ],
)
def test_held_claim_refuses_every_takeover(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[pathlib.Path, pytest.MonkeyPatch], None],
) -> None:
    """While another claim holds the lock (a server between its claim and its listen, or one
    whose socket a person removed), a new claim refuses with the live-server message whatever
    the path holds: it leaves the path as it stands, the holder keeps the lock, and the refused
    claim leaves no descriptor open. Each state is planted once the holder has claimed, since
    the holder's own claim would remove or refuse it."""
    socket_path = set_project_root / serve_test_support.SOCKET

    with agent_rpc.claim_socket(socket_path):
        plant(socket_path, monkeypatch)
        identity = _helper_identity(socket_path)
        descriptors = _helper_open_descriptors()
        outcome = _helper_claim_outcome(socket_path)
        descriptors_after = _helper_open_descriptors()
        identity_after = _helper_identity(socket_path)
        holder = _helper_flock_outcome(_helper_lock_path(socket_path))

    assert outcome == _helper_listening_refusal(".pivot/agent.sock"), outcome
    assert identity_after == identity, "the refused claim changed the path"
    assert holder == "refused", f"the holder lost its lock: {holder}"
    assert descriptors_after == descriptors, "the refused claim left a descriptor open"


def _helper_no_socket_directory(
    _socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing: the socket's directory does not exist."""


def _helper_socket_directory_is_a_file(
    socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers.occupy(socket_path.parent, "regular_file")


def _helper_locks_is_a_file(socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    helpers.occupy(socket_path, "socket")
    helpers.occupy(_helper_lock_path(socket_path).parent, "regular_file")


def _helper_unwritable_locks_directory(
    socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch
) -> None:
    """``locks/`` that this user may not write, with no lock file in it."""
    _helper_stale_socket_and_locks(socket_path).parent.chmod(0o500)


def _helper_lock_is_a_link(socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    """A link at the lock path to nothing."""
    helpers.occupy(_helper_stale_socket_and_locks(socket_path), "dangling_symlink")


def _helper_lock_is_a_fifo(
    socket_path: pathlib.Path, _monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    lock = _helper_stale_socket_and_locks(socket_path)
    helpers.occupy(lock, "fifo")
    lock.chmod(mode)


def _helper_lock_open_fails(socket_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``os.open``, as ``agent_rpc`` calls it, fails with ``EMFILE`` for the lock path alone."""
    lock = _helper_stale_socket_and_locks(socket_path)
    monkeypatch.setattr(
        os, "open", functools.partial(_helper_fail_open, original=os.open, failing=lock)
    )


def _helper_lock_flock_fails(socket_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``fcntl.flock``, as ``agent_rpc`` calls it, fails once with ``ENOLCK`` (no lock manager)."""
    helpers.occupy(_helper_stale_socket_and_locks(socket_path), "regular_file")
    monkeypatch.setattr(
        fcntl,
        "flock",
        functools.partial(_helper_fail_flock, original=fcntl.flock, failures=[errno.ENOLCK]),
    )


@pytest.mark.parametrize(
    ("directory", "plant", "reason"),
    [
        pytest.param(
            ".pivot",
            _helper_occupy_unremovable,
            os.strerror(errno.EACCES),
            id="unwritable-directory",
            marks=_NOT_ROOT,
        ),
        pytest.param(
            "missing",
            _helper_no_socket_directory,
            os.strerror(errno.ENOENT),
            id="socket-directory-missing",
        ),
        pytest.param(
            "state",
            _helper_socket_directory_is_a_file,
            os.strerror(errno.ENOTDIR),
            id="socket-directory-is-a-file",
        ),
        pytest.param(
            ".pivot", _helper_locks_is_a_file, os.strerror(errno.EEXIST), id="locks-is-a-file"
        ),
        pytest.param(
            ".pivot",
            _helper_unwritable_locks_directory,
            # The first error's, not the read-only fallback's "No such file or directory"
            os.strerror(errno.EACCES),
            id="unwritable-locks-directory",
            marks=_NOT_ROOT,
        ),
        pytest.param(
            ".pivot", _helper_lock_is_a_link, os.strerror(errno.ELOOP), id="lock-is-a-link"
        ),
        pytest.param(
            ".pivot",
            functools.partial(_helper_lock_is_a_fifo, mode=0o600),
            "Not a regular file",
            id="lock-is-a-fifo",
        ),
        pytest.param(
            ".pivot",
            functools.partial(_helper_lock_is_a_fifo, mode=0o400),
            "Not a regular file",
            id="lock-is-an-unwritable-fifo",
            marks=_NOT_ROOT,
        ),
        pytest.param(
            ".pivot", _helper_lock_open_fails, os.strerror(errno.EMFILE), id="open-emfile"
        ),
        pytest.param(
            ".pivot", _helper_lock_flock_fails, os.strerror(errno.ENOLCK), id="flock-refused"
        ),
    ],
)
def test_ownership_io_failure_refuses_without_unlink(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
    plant: Callable[[pathlib.Path, pytest.MonkeyPatch], None],
    reason: str,
) -> None:
    """Where the lock cannot be made or taken, the claim refuses with the ``Cannot lock``
    message naming the lock, the socket and the reason, before it probes the path: it attempts
    no connect, keeps the stale socket, makes or removes no entry, and leaves no descriptor
    open."""
    socket_path = set_project_root / directory / "agent.sock"
    plant(socket_path, monkeypatch)
    identity = _helper_identity(socket_path)
    entries = _helper_entries(set_project_root)
    attempts = list[str]()
    monkeypatch.setattr(
        socket.socket,
        "connect",
        functools.partialmethod(
            _helper_record_connect, original=socket.socket.connect, attempts=attempts
        ),
    )

    descriptors = _helper_open_descriptors()
    outcomes = _helper_claim_in_a_thread(socket_path)
    descriptors_after = _helper_open_descriptors()

    assert outcomes == [
        f"Cannot lock {directory}/locks/agent.sock.lock for {directory}/agent.sock: {reason}."
    ], outcomes
    assert attempts == [], f"the claim probed the path before it refused: {attempts}"
    assert _helper_identity(socket_path) == identity, "the claim removed the stale socket"
    assert _helper_entries(set_project_root) == entries, "the claim made or removed an entry"
    assert descriptors_after == descriptors, "the refused claim left a descriptor open"


def _helper_make_locks_directory(socket_path: pathlib.Path) -> None:
    _helper_lock_path(socket_path).parent.mkdir()


def _helper_make_read_only_lock_file(socket_path: pathlib.Path) -> None:
    """This user's lock file, at mode 0o444."""
    lock = _helper_lock_path(socket_path)
    lock.parent.mkdir()
    helpers.occupy(lock, "regular_file")
    lock.chmod(0o444)


@pytest.mark.parametrize(
    ("prepare", "opened"),
    [
        pytest.param(_helper_make_locks_directory, [os.O_RDWR | os.O_CREAT], id="read-write"),
        pytest.param(
            _helper_make_read_only_lock_file,
            [os.O_RDWR | os.O_CREAT, os.O_RDONLY],
            id="read-only-fallback",
            marks=_NOT_ROOT,
        ),
    ],
)
def test_the_lock_file_opens_without_waiting_or_following(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    prepare: Callable[[pathlib.Path], None],
    opened: list[int],
) -> None:
    """Each open of the lock file neither waits (a FIFO's open would wait for a writer) nor
    follows a link: the read-write open, and the read-only one that follows where this user may
    not write the lock file."""
    socket_path = set_project_root / serve_test_support.SOCKET
    prepare(socket_path)
    opens = list[int]()

    with monkeypatch.context() as patch:
        patch.setattr(
            os,
            "open",
            functools.partial(
                _helper_record_open,
                original=os.open,
                recorded=_helper_lock_path(socket_path),
                opens=opens,
            ),
        )
        outcome = _helper_claim_outcome(socket_path)

    assert outcome == "claimed", outcome
    assert [flags & (os.O_ACCMODE | os.O_CREAT) for flags in opens] == opened, opens
    assert [flags & (os.O_NONBLOCK | os.O_NOFOLLOW) for flags in opens] == [
        os.O_NONBLOCK | os.O_NOFOLLOW
    ] * len(opened), f"an open of the lock file may wait or follow a link: {opens}"


@_NOT_ROOT
@pytest.mark.parametrize(
    ("holder", "outcome"),
    [
        pytest.param(contextlib.nullcontext, "claimed", id="free"),
        pytest.param(
            functools.partial(_helper_hold_lock, flags=os.O_RDONLY),
            _helper_listening_refusal(".pivot/agent.sock"),
            id="held",
        ),
    ],
)
def test_a_read_only_lock_file_still_locks(
    set_project_root: pathlib.Path,
    holder: Callable[[pathlib.Path], contextlib.AbstractContextManager[object]],
    outcome: str,
) -> None:
    """A lock file this user may not write (mode 0o444) is locked through a read-only
    descriptor: free, the claim takes it; held by another read-only description, the claim
    refuses."""
    socket_path = set_project_root / serve_test_support.SOCKET
    _helper_make_read_only_lock_file(socket_path)

    with holder(socket_path):
        claimed = _helper_claim_outcome(socket_path)

    assert claimed == outcome, claimed


def _helper_hand_nothing(_socket_path: pathlib.Path) -> contextlib.nullcontext[None]:
    """No claim to hand: the source claims the path itself."""
    return contextlib.nullcontext()


@pytest.mark.parametrize(
    ("holder", "plant", "refusal"),
    [
        pytest.param(
            agent_rpc.claim_socket,
            functools.partial(_helper_occupy, kind="directory"),
            _helper_listening_refusal(".pivot/agent.sock"),
            id="held-lock-directory",
        ),
        pytest.param(
            _helper_hand_nothing,
            _helper_locks_is_a_file,
            "Cannot lock .pivot/locks/agent.sock.lock for .pivot/agent.sock:"
            + f" {os.strerror(errno.EEXIST)}.",
            id="locks-is-a-file",
        ),
    ],
)
@pytest.mark.anyio
async def test_a_source_without_a_claim_refuses_as_a_claim_does(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    holder: Callable[[pathlib.Path], contextlib.AbstractContextManager[object]],
    plant: Callable[[pathlib.Path, pytest.MonkeyPatch], None],
    refusal: str,
) -> None:
    """A source handed no claim takes the path's lock itself before it checks the path: while
    another holds the lock, or where the lock cannot be made, it refuses as ``claim_socket``
    does and leaves the path as it stands."""
    socket_path = set_project_root / serve_test_support.SOCKET

    with holder(socket_path):
        plant(socket_path, monkeypatch)
        identity = _helper_identity(socket_path)
        message = await _helper_refusal(socket_path)
        kept = _helper_identity(socket_path)

    assert message == refusal, message
    assert kept == identity, "the source changed the path"


@pytest.mark.parametrize(
    "hand",
    [
        pytest.param(_helper_hand_nothing, id="own-claim"),
        pytest.param(agent_rpc.claim_socket, id="handed-claim"),
    ],
)
@pytest.mark.anyio
async def test_listener_close_releases_claim_in_live_process(
    set_project_root: pathlib.Path,
    hand: Callable[[pathlib.Path], contextlib.AbstractContextManager[agent_rpc.SocketClaim | None]],
) -> None:
    """A server that stops while its process lives releases its lock: a stale socket planted
    then is claimed again in the same process. A handed claim is released by the source, while
    the hander's ``with`` block is still open."""
    socket_path = set_project_root / serve_test_support.SOCKET

    with hand(socket_path) as claim:
        async with (
            serve_test_support.serving(socket_path, claim=claim),
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            replies = await connection.replies_before_probe()
        helpers.occupy(socket_path, "socket")
        reclaimed = _helper_claim_outcome(socket_path)

    assert replies == [], f"the server answered the probe with {replies} first"
    assert reclaimed == "claimed", f"the stopped server kept its lock: {reclaimed}"


def _helper_try_the_lock_first(
    listener: anyio.abc.SocketListener,
    path: pathlib.Path,
    bound: os.stat_result,
    reserve: object,
    *,
    original: Callable[..., None],
    outcomes: list[str],
) -> None:
    """``unix_socket.cleanup_listener``, trying the socket's lock from a new open file
    description before it runs."""
    outcomes.append(_helper_flock_outcome(_helper_lock_path(path)))
    original(listener, path, bound, reserve)


@pytest.mark.anyio
async def test_the_claim_outlives_the_listener_cleanup(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopping server still holds its lock when it withdraws its socket path: a claim tried
    just before ``cleanup_listener`` runs is refused."""
    socket_path = set_project_root / serve_test_support.SOCKET
    outcomes = list[str]()
    monkeypatch.setattr(
        unix_socket,
        "cleanup_listener",
        functools.partial(
            _helper_try_the_lock_first, original=unix_socket.cleanup_listener, outcomes=outcomes
        ),
    )

    async with serve_test_support.serving(socket_path):
        pass

    assert outcomes == ["refused"], f"the lock was free before the cleanup: {outcomes}"


async def _helper_fail_once_armed(
    listener: anyio.abc.SocketListener,
    wake: anyio.Event,
    *,
    original: Callable[[anyio.abc.SocketListener, anyio.Event], Awaitable[bool]],
    armed: threading.Event,
) -> bool:
    """``unix_socket.wait_for_connection``, raising once ``armed`` is set."""
    if armed.is_set():
        raise RuntimeError("injected after readiness")
    return await original(listener, wake)


async def _helper_raise_in_the_source(socket_path: pathlib.Path, armed: threading.Event) -> None:
    """Arm the serving source's next wait for a connection to raise, then connect, so that it
    waits again."""
    armed.set()
    async with await serve_test_support.Connection.open(socket_path):
        await anyio.sleep_forever()


async def _helper_raise_beside_the_source(
    _socket_path: pathlib.Path, _armed: threading.Event
) -> None:
    """Raise beside the serving source, in the host task of its task group, so that the group
    cancels the source."""
    raise RuntimeError("injected after readiness")


@pytest.mark.parametrize(
    ("hand", "end"),
    [
        pytest.param(_helper_hand_nothing, _helper_raise_in_the_source, id="raised-in-source"),
        pytest.param(
            agent_rpc.claim_socket, _helper_raise_in_the_source, id="raised-in-adopted-source"
        ),
        pytest.param(_helper_hand_nothing, _helper_raise_beside_the_source, id="raised-beside"),
    ],
)
@pytest.mark.anyio
async def test_a_source_ended_by_an_exception_releases_its_claim(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    hand: Callable[[pathlib.Path], contextlib.AbstractContextManager[agent_rpc.SocketClaim | None]],
    end: Callable[[pathlib.Path, threading.Event], Awaitable[None]],
) -> None:
    """A source that an exception ends once it serves, raised inside it or beside it in its task
    group, releases its lock, and the exception stands. A handed claim whose hander's ``with``
    block exited while the source served is released by the source alone."""
    socket_path = set_project_root / serve_test_support.SOCKET
    armed = threading.Event()
    monkeypatch.setattr(
        unix_socket,
        "wait_for_connection",
        functools.partial(
            _helper_fail_once_armed, original=unix_socket.wait_for_connection, armed=armed
        ),
    )

    with (
        pytest.RaisesGroup(
            pytest.RaisesExc(RuntimeError, match="^injected after readiness$"),
            allow_unwrapped=True,
            flatten_subgroups=True,
        ),
        contextlib.ExitStack() as hander,
    ):
        claim = hander.enter_context(hand(socket_path))
        async with serve_test_support.serving(socket_path, claim=claim):
            hander.close()
            await end(socket_path, armed)
    helpers.occupy(socket_path, "socket")
    reclaimed = _helper_claim_outcome(socket_path)

    assert reclaimed == "claimed", f"the source kept its lock: {reclaimed}"


def _helper_take_the_path(
    socket_path: pathlib.Path, foreign: contextlib.ExitStack, taken: list[tuple[int, int] | None]
) -> None:
    """Another listener takes ``socket_path`` in place of what stands there."""
    with contextlib.suppress(FileNotFoundError):
        socket_path.unlink()
    foreign.enter_context(_helper_listener(socket_path))
    taken.append(_helper_identity(socket_path))


async def _helper_bind_failing_after_another(
    path: pathlib.Path,
    *,
    original: Callable[[pathlib.Path], Awaitable[anyio.abc.SocketListener]],
    socket_path: pathlib.Path,
    intrude: Callable[[], None],
) -> anyio.abc.SocketListener:
    """``unix_socket.create_unix_listener``: for ``socket_path``, another listener takes the path
    (``intrude``), then the bind fails (``EACCES``, injected)."""
    if path != socket_path:
        return await original(path)
    intrude()
    raise OSError(errno.EACCES, os.strerror(errno.EACCES), str(path))


def _helper_fail_the_bind(
    monkeypatch: pytest.MonkeyPatch, socket_path: pathlib.Path, intrude: Callable[[], None]
) -> None:
    monkeypatch.setattr(
        unix_socket,
        "create_unix_listener",
        functools.partial(
            _helper_bind_failing_after_another,
            original=unix_socket.create_unix_listener,
            socket_path=socket_path,
            intrude=intrude,
        ),
    )


def _helper_chmod_failing_after_another(
    path: pathlib.Path,
    mode: int,
    *,
    follow_symlinks: bool = True,
    original: Callable[..., None],
    socket_path: pathlib.Path,
    intrude: Callable[[], None],
) -> None:
    """``pathlib.Path.chmod``: for ``socket_path``, another listener takes the path
    (``intrude``), then the chmod fails (``EPERM``, injected)."""
    if path != socket_path:
        original(path, mode, follow_symlinks=follow_symlinks)
        return
    intrude()
    raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), str(path))


def _helper_fail_the_chmod(
    monkeypatch: pytest.MonkeyPatch, socket_path: pathlib.Path, intrude: Callable[[], None]
) -> None:
    monkeypatch.setattr(
        pathlib.Path,
        "chmod",
        functools.partialmethod(
            _helper_chmod_failing_after_another,
            original=pathlib.Path.chmod,
            socket_path=socket_path,
            intrude=intrude,
        ),
    )


async def _helper_checkpoint_after_another(
    *,
    original: Callable[[], Awaitable[None]],
    socket_path: pathlib.Path,
    intrude: Callable[[], None],
) -> None:
    """``anyio.lowlevel.checkpoint``, as ``agent_rpc`` calls it: where nothing stands at
    ``socket_path`` yet (the claim permitted it), another listener first takes the path
    (``intrude``)."""
    if not os.path.lexists(socket_path):
        intrude()
    await original()


def _helper_take_the_path_at_the_checkpoint(
    monkeypatch: pytest.MonkeyPatch, socket_path: pathlib.Path, intrude: Callable[[], None]
) -> None:
    monkeypatch.setattr(
        anyio.lowlevel,
        "checkpoint",
        functools.partial(
            _helper_checkpoint_after_another,
            original=anyio.lowlevel.checkpoint,
            socket_path=socket_path,
            intrude=intrude,
        ),
    )


async def _helper_start_ending(source: agent_rpc.AgentRpcSource, scope: anyio.CancelScope) -> str:
    """Run ``source`` under ``scope`` until it ends: "cancelled", "returned", or the name of the
    ``OSError`` it raised."""
    send, engine_queue = anyio.create_memory_object_stream[engine_types.InputEvent](1)
    async with send, engine_queue:
        try:
            with scope:
                await source.run(send)
        except OSError as error:
            return errno.errorcode.get(error.errno or 0, str(error))
    return "cancelled" if scope.cancelled_caught else "returned"


@pytest.mark.parametrize(
    ("inject", "deadline", "ending"),
    [
        pytest.param(_helper_fail_the_bind, math.inf, "EACCES", id="bind"),
        pytest.param(_helper_fail_the_chmod, math.inf, "EPERM", id="chmod"),
        # A stop requested before the start lands at its first checkpoint, the one after the
        # claim and its check, which do not yield
        pytest.param(
            _helper_take_the_path_at_the_checkpoint,
            -math.inf,
            "cancelled",
            id="cancel-at-checkpoint",
        ),
    ],
)
@pytest.mark.anyio
async def test_bind_failure_releases_claim_and_preserves_replacement(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    inject: Callable[[pytest.MonkeyPatch, pathlib.Path, Callable[[], None]], None],
    deadline: float,
    ending: str,
) -> None:
    """A start that the bind, the chmod or a stop at the checkpoint after the claim ends keeps
    its original error (or the stop), keeps the socket another listener put at the path, and
    releases its lock: once that listener is gone, a new claim takes the path."""
    socket_path = set_project_root / serve_test_support.SOCKET
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=socket_path, ready=ready)
    taken = list[tuple[int, int] | None]()

    with contextlib.ExitStack() as foreign:
        with monkeypatch.context() as patch:
            inject(
                patch,
                socket_path,
                functools.partial(_helper_take_the_path, socket_path, foreign, taken),
            )
            ended = await _helper_start_ending(source, anyio.CancelScope(deadline=deadline))
        kept = _helper_identity(socket_path)
    reclaimed = _helper_claim_outcome(socket_path)

    assert ended == ending, f"the start ended {ended}, not as its failure"
    assert not ready.is_set(), "the failed start published readiness"
    assert len(taken) == 1 and kept == taken[0], "the failed start removed the other socket"
    assert reclaimed == "claimed", f"the failed start kept its lock: {reclaimed}"


# A claim that a command's check hands to the source it builds


@pytest.mark.anyio
async def test_a_handed_claim_is_held_from_the_check_until_the_source_stops(
    set_project_root: pathlib.Path,
) -> None:
    """A claim handed to a source that serves: the lock is held before the source binds, while
    it serves and until it stops, then free, although the hander's ``with`` is still open."""
    socket_path = set_project_root / serve_test_support.SOCKET
    lock = _helper_lock_path(socket_path)
    with agent_rpc.claim_socket(socket_path) as claim:
        before = _helper_claim_outcome(socket_path)
        async with (
            serve_test_support.serving(socket_path, claim=claim),
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            replies = await connection.replies_before_probe()
            serving = _helper_flock_outcome(lock)
        stopped = _helper_claim_outcome(socket_path)

    assert before == _helper_listening_refusal(".pivot/agent.sock"), (
        f"a second claim was not refused before the source bound: {before}"
    )
    assert replies == [], f"the source answered the probe with {replies} first"
    assert serving == "refused", f"the serving source does not hold the handed lock: {serving}"
    assert stopped == "claimed", f"the stopped source kept the handed lock: {stopped}"


@pytest.mark.anyio
async def test_a_source_handed_a_claim_refuses_a_listener_that_took_the_path_after_the_check(
    set_project_root: pathlib.Path,
) -> None:
    """A listener takes the path after the hander's check: the source's own check, under the
    handed lock, refuses it, and the source releases the lock."""
    socket_path = set_project_root / serve_test_support.SOCKET
    with agent_rpc.claim_socket(socket_path) as claim, _helper_listener(socket_path):
        ready = threading.Event()
        source = agent_rpc.AgentRpcSource(socket_path=socket_path, ready=ready, claim=claim)
        refusal = await _helper_start_outcome(source, ready)
        released = _helper_flock_outcome(_helper_lock_path(socket_path))

    assert isinstance(refusal, exceptions.PivotError), (
        f"the source served a path a listener took after the check: {refusal!r}"
    )
    assert str(refusal) == _helper_listening_refusal(".pivot/agent.sock"), refusal
    assert released == "acquired", f"the refused source kept the handed lock: {released}"


@pytest.mark.anyio
async def test_a_handed_claim_outlives_its_handers_block_while_the_source_serves(
    set_project_root: pathlib.Path,
) -> None:
    """The hander's ``with`` exits while the source serves, as watch mode's does: the source
    keeps the lock until it stops."""
    socket_path = set_project_root / serve_test_support.SOCKET
    with contextlib.ExitStack() as hander:
        claim = hander.enter_context(agent_rpc.claim_socket(socket_path))
        async with serve_test_support.serving(socket_path, claim=claim):
            hander.close()
            serving = _helper_flock_outcome(_helper_lock_path(socket_path))
    stopped = _helper_claim_outcome(socket_path)

    assert serving == "refused", (
        f"the hander's exit released the lock of the source that serves: {serving}"
    )
    assert stopped == "claimed", f"the stopped source kept the handed lock: {stopped}"


@pytest.mark.anyio
async def test_a_source_handed_a_released_claim_raises_and_binds_nothing(
    set_project_root: pathlib.Path,
) -> None:
    """A source handed a claim that its hander already released refuses to start and binds
    nothing."""
    socket_path = set_project_root / serve_test_support.SOCKET
    with agent_rpc.claim_socket(socket_path) as claim:
        pass
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=socket_path, ready=ready, claim=claim)
    refusal = await _helper_start_outcome(source, ready)

    assert isinstance(refusal, RuntimeError), (
        f"the source served on a claim its hander had released: {refusal!r}"
    )
    assert str(refusal) == (
        "The claim of .pivot/agent.sock was released, so no source may serve on it."
    ), refusal
    assert not os.path.lexists(socket_path), "the refused source left a socket at the path"


@pytest.mark.anyio
async def test_a_failed_release_keeps_the_original_error(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A start whose bind fails releases its claim. Where the unlock fails too (``EIO``,
    injected), the release logs a warning and still closes the lock's descriptor, and the bind's
    error stands: a new claim then takes the lock."""
    socket_path = set_project_root / serve_test_support.SOCKET
    failure = OSError(errno.EACCES, "injected bind failure")
    mocker.patch.object(unix_socket, "create_unix_listener", autospec=True, side_effect=failure)
    source = agent_rpc.AgentRpcSource(socket_path=socket_path)
    send, engine_queue = anyio.create_memory_object_stream[engine_types.InputEvent](1)

    with (
        monkeypatch.context() as patch,
        caplog.at_level(logging.WARNING, logger=agent_rpc.__name__),
    ):
        patch.setattr(fcntl, "flock", functools.partial(_helper_fail_unlock, original=fcntl.flock))
        async with send, engine_queue:
            with pytest.raises(OSError) as raised:
                await source.run(send)
    reclaimed = _helper_claim_outcome(socket_path)
    warnings = [
        record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING
    ]

    assert raised.value is failure, f"the release replaced the bind's error: {raised.value!r}"
    assert len(warnings) == 1, warnings
    assert "locks/agent.sock.lock" in warnings[0], warnings
    assert os.strerror(errno.EIO) in warnings[0], warnings
    assert reclaimed == "claimed", f"the failed unlock left the lock held: {reclaimed}"


# A pipeline whose one stage adds a line to the file LOG each time it runs
_RECORDING_PIPELINE = """\
import pathlib

from pivot.compose import Pipeline, stage


pipeline = Pipeline("test", root=pathlib.Path(__file__).parent)


@stage
def record() -> None:
    with pathlib.Path({log!r}).open("a") as log:
        log.write("ran\\n")


with pipeline:
    record()
"""


# Runs `pivot repro --watch --serve` in the project argv[1], as the console script does. When the
# command builds its engine, after its own check of the socket path, a listener takes the path.
# The worker processes import this file as `__mp_main__` (multiprocessing's spawn), so only the
# main process runs the command.
_LATE_LISTENER = """\
import os
import socket
import sys

from pivot import cli
from pivot.engine import engine

_listeners = list[socket.socket]()
_build = engine.Engine.__init__


def _build_after_a_listener_takes_the_path(self, *args, **kwargs):
    if not _listeners:
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(os.path.join(".pivot", "agent.sock"))
        listener.listen()
        _listeners.append(listener)
    _build(self, *args, **kwargs)


if __name__ == "__main__":
    engine.Engine.__init__ = _build_after_a_listener_takes_the_path
    os.chdir(sys.argv[1])
    sys.argv = ["pivot", "repro", "--watch", "--serve"]
    cli._console_main()
"""


# A pipeline whose one stage, `test/record` as in _RECORDING_PIPELINE, waits until the file
# RELEASE exists (polling every 50 ms, raising after 30 s), then adds a line to the file LOG: a
# one-shot run then cannot end, and close its server, before the test has checked that server.
_BARRIER_PIPELINE = """\
import pathlib
import time

from pivot.compose import Pipeline, stage


pipeline = Pipeline("test", root=pathlib.Path(__file__).parent)


@stage
def record() -> None:
    release = pathlib.Path({release!r})
    deadline = time.monotonic() + 30
    while not release.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("the release file was not written within 30 s")
        time.sleep(0.05)
    with pathlib.Path({log!r}).open("a") as log:
        log.write("ran\\n")


with pipeline:
    record()
"""


_COMMIT_PIPELINE = """\
import pathlib

from pivot.compose import Pipeline, stage


pipeline = Pipeline("test", root=pathlib.Path(__file__).parent)


@stage
def record() -> str:
    return "committed by the real RPC worker\\n"


with pipeline:
    record()
"""


# Runs a pivot command (argv[5:]) in the project argv[1] and tries its socket's lock
# from a new open file description before engine construction and while status answers.
# One-shot TUI commands also try it at synchronous return; watch-TUI commands observe
# AgentRpcSource.run's real cleanup before trying it again, then stay alive until released.
# The held-worker entry takes native_watcher_probe.py before the CLI arguments. An independent
# naming-lock holder keeps its real RPC commit in flight during quit. Reports and barriers stay
# outside the watched project so probe traffic cannot trigger a run. Spawned workers only import
# this file.
_CLAIM_PROBE = """\
import contextlib
import errno
import fcntl
import functools
import json
import os
import pathlib
import runpy
import select
import socket
import sys
import threading
import time
from unittest import mock

import anyio
import pivot_tui.run
import watchfiles.main
from pivot import cli, config
from pivot.engine import agent_rpc, engine
from pivot.storage import naming

_LOCK = pathlib.Path(".pivot", "locks", "agent.sock.lock")
_SOCKET = pathlib.Path(".pivot", "agent.sock")
_build = engine.Engine.__init__
_paths = dict[str, pathlib.Path]()
_reports_lock = threading.Lock()
_source_done = threading.Event()
_worker_entered = threading.Event()
_held_worker = False
_flock = fcntl.flock
_flock_armed = threading.Event()
_naming_identity = None


def _try_the_lock():
    try:
        _LOCK.parent.mkdir(exist_ok=True)
        descriptor = os.open(_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as error:
        return errno.errorcode.get(error.errno or 0, str(error))
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return "refused"
    except OSError as error:
        return errno.errorcode.get(error.errno or 0, str(error))
    finally:
        os.close(descriptor)
    return "acquired"


def _report(name, outcome):
    with _reports_lock:
        report = _paths["reports"] / name
        if report.exists():
            return
        partial = report.with_name(name + ".partial")
        partial.write_text(outcome)
        partial.replace(report)
        with (_paths["reports"] / "claim-events.jsonl").open("a") as events:
            events.write(json.dumps({
                "event": name,
                "outcome": outcome,
                "pid": os.getpid(),
                "thread": threading.current_thread().name,
                "time": time.monotonic(),
            }) + "\\n")


def _wait_for_release(name, timeout=30):
    descriptor = os.open(_paths["reports"] / name, os.O_RDWR | os.O_NONBLOCK)
    try:
        readable, _, _ = select.select([descriptor], [], [], timeout)
        assert readable and os.read(descriptor, 1) == b"x", (
            f"the test did not release {name} within {timeout} s"
        )
    finally:
        os.close(descriptor)


class _ObservedSource(agent_rpc.AgentRpcSource):
    async def run(self, send):
        outcome = "returned"
        try:
            await super().run(send)
        except anyio.get_cancelled_exc_class():
            outcome = "cancelled"
            raise
        except BaseException as error:
            outcome = f"error: {error!r}"
            raise
        finally:
            # Only the real source's cleanup can release its adopted claim.
            _report("source-completed", outcome)
            _source_done.set()


def _observe_flock(descriptor, operation):
    if not _flock_armed.is_set() or operation != fcntl.LOCK_SH:
        return _flock(descriptor, operation)
    info = os.fstat(descriptor)
    if (info.st_dev, info.st_ino) != _naming_identity:
        return _flock(descriptor, operation)
    _flock_armed.clear()
    identity = {"device": info.st_dev, "inode": info.st_ino, "operation": operation}
    try:
        _flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        _report("naming-contention.json", json.dumps(identity))
        _report("worker-entered", "entered")
        _worker_entered.set()
    else:
        _flock(descriptor, fcntl.LOCK_UN)
        _report("worker-uncontended", json.dumps(identity))
        raise AssertionError("RPC commit did not contend on the naming lock")
    result = _flock(descriptor, operation)
    _report("worker-released", "released")
    return result


def _build_after_a_try_of_the_lock(self, *args, **kwargs):
    _report("engine", _try_the_lock())
    _build(self, *args, **kwargs)


def _answers():
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(1)
            client.connect(str(_SOCKET))
            client.sendall(b'{"jsonrpc": "2.0", "method": "status", "id": 1}\\n')
            return b'"result"' in client.recv(65536)
    except OSError:
        return False


def _run_in_place_of_the_tui(_app):
    global _naming_identity
    deadline = time.monotonic() + 10
    answered = _answers()
    while not answered and time.monotonic() < deadline:
        time.sleep(0.05)
        answered = _answers()
    _report("serving", _try_the_lock() if answered else "unanswered")
    _paths["release"].touch()
    if _held_worker:
        _report("cache-dir", str(config.get_cache_dir()))
        with contextlib.ExitStack() as gates:
            query = gates.enter_context((_paths["reports"] / "query").open("r+b", buffering=0))
            abort = gates.enter_context(
                (_paths["reports"] / "abort-query").open("r+b", buffering=0)
            )
            readable, _, _ = select.select([query, abort], [], [], 30)
            assert readable, "the test neither started nor abandoned its commit query"
            if abort in readable:
                assert abort.read(1) == b"x", "invalid commit-query rescue"
                return
            assert query.read(1) == b"x", "invalid commit-query release"
        info = naming.naming_lock_paths(config.get_cache_dir())[1].stat()
        _naming_identity = (info.st_dev, info.st_ino)
        request = json.dumps({"jsonrpc": "2.0", "method": "commit", "id": "held"})
        _report("request.json", request)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(10)
            client.connect(str(_SOCKET))
            _flock_armed.set()
            client.sendall(request.encode() + b"\\n")
            deadline = time.monotonic() + 10
            while not _worker_entered.is_set() and time.monotonic() < deadline:
                readable, _, _ = select.select([client], [], [], 0.01)
                if readable and not _worker_entered.is_set():
                    with client.makefile("rb") as reader:
                        reply = reader.readline(1048577)
                    _report("commit-before-contention.json", reply.decode())
                    raise AssertionError(
                        "real RPC commit completed before reaching naming-lock contention"
                    )
            assert _worker_entered.is_set(), "the socket request did not enter its worker"
            _wait_for_release("quit")
        _report("tui-return", "returned")


if __name__ == "__main__":
    engine.Engine.__init__ = _build_after_a_try_of_the_lock
    _paths["reports"], _paths["release"] = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    os.chdir(sys.argv[1])
    _report("command.json", json.dumps({"argv": sys.argv, "cwd": os.getcwd()}))
    entry, args = sys.argv[4], sys.argv[5:]
    if entry == "console":
        # The console script reads its arguments from sys.argv
        sys.argv = ["pivot", *args]
        cli._console_main()
    else:
        pivot_tui.run.PivotApp.run = _run_in_place_of_the_tui
        if "--watch" not in args:
            try:
                cli.cli.main(args, standalone_mode=False)
            finally:
                _report("after", _try_the_lock())
        else:
            with contextlib.ExitStack() as patches:
                patches.enter_context(mock.patch.object(
                    agent_rpc, "AgentRpcSource", _ObservedSource
                ))
                native = None
                if entry == "held-worker":
                    _held_worker = True
                    native_namespace = runpy.run_path(args[0])
                    args = args[1:]
                    native = native_namespace["_Probe"](_paths["reports"])
                    patches.enter_context(mock.patch.object(
                        watchfiles.main,
                        "RustNotify",
                        functools.partial(native_namespace["_NativeWatch"], native),
                    ))
                    patches.enter_context(mock.patch.object(
                        fcntl, "flock", autospec=True, side_effect=_observe_flock
                    ))
                try:
                    cli.cli.main(args, standalone_mode=False)
                    if native is not None:
                        native.record("cli_return")
                    _report("cli-return", "returned")
                finally:
                    assert _source_done.wait(30), "AgentRpcSource.run did not complete"
                outcome = (_paths["reports"] / "source-completed").read_text()
                assert outcome in ("returned", "cancelled"), outcome
                _report("after-source", _try_the_lock())
                # Process death must not substitute for release by the source.
                _wait_for_release("finish", 60)
"""


@contextlib.contextmanager
def _helper_process(
    cwd: pathlib.Path, logs: pathlib.Path, *argv: str
) -> Iterator[subprocess.Popen[bytes]]:
    """Run ``argv`` in ``cwd`` with its own home and cache, in the environment of an installed
    command (``helpers.cli_env``), and its stderr in ``logs/stderr``. A process still running
    when the block ends gets SIGTERM, then SIGKILL if it does not exit."""
    logs.mkdir()
    home = logs / "home"
    home.mkdir()
    # A short private TMPDIR for each server, as the serve tests of test_serve_cli.py give theirs
    private_tmp = pathlib.Path(tempfile.mkdtemp(prefix="t", dir="/tmp"))
    env = helpers.cli_env(home, TMPDIR=str(private_tmp), PIVOT_CACHE_DIR=str(logs / "cache"))
    try:
        with (logs / "stderr").open("wb") as stderr:
            proc = subprocess.Popen(
                list(argv), cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=stderr
            )
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=10)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    finally:
        shutil.rmtree(private_tmp)


def _helper_wait_answering(proc: subprocess.Popen[bytes]) -> None:
    """Wait until the server ``proc`` answers ``status`` on ``serve_test_support.SOCKET``."""
    deadline = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < deadline:
        if serve_test_support.serve_state(serve_test_support.SOCKET) is not None:
            return
        time.sleep(0.1)
    pytest.fail(
        f"pivot did not answer status on {serve_test_support.SOCKET} (exit code {proc.poll()})"
    )


def _helper_exit_code(proc: subprocess.Popen[bytes]) -> int | None:
    """``proc``'s exit code, or None when it still runs after 30 s."""
    try:
        return proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        return None


def _helper_wait_for_line(log: pathlib.Path) -> None:
    """Wait until the stage that writes ``log`` has run once."""
    deadline = time.monotonic() + 30
    while not (log.exists() and log.read_text()) and time.monotonic() < deadline:
        time.sleep(0.1)


def _helper_read_line(client: socket.socket) -> dict[str, object]:
    """The next line ``client`` receives, parsed."""
    received = b""
    while not received.endswith(b"\n"):
        chunk = client.recv(4096)
        assert chunk, f"the server closed the connection after {received!r}"
        received += chunk
    return cast("dict[str, object]", json.loads(received))


def _helper_peer_pid(socket_path: pathlib.Path) -> int:
    """The process that listens on ``socket_path``, as a new connection's peer."""
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(socket_path))
        credentials = client.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
        )
    pid, _uid, _gid = struct.unpack("3i", credentials)
    return pid


# CI: starts a pivot server and stops it with SIGTERM
def test_server_stop_closes_each_connection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that stops (SIGTERM) closes each connection, an idle one and one that has asked,
    removes its socket, and exits 0."""
    project_root = tmp_path / "project"
    serve_test_support.create_noop_project(project_root)
    monkeypatch.chdir(project_root)

    with (
        _helper_process(
            project_root, tmp_path / "serve", helpers.PIVOT, "repro", "--watch", "--serve"
        ) as server,
        socket.socket(socket.AF_UNIX) as idle,
        socket.socket(socket.AF_UNIX) as asked,
    ):
        _helper_wait_answering(server)
        idle.settimeout(serve_test_support.TIMEOUT)
        asked.settimeout(serve_test_support.TIMEOUT)
        # The server accepts connections in order: once it answers the later one, it holds both
        idle.connect(str(serve_test_support.SOCKET))
        asked.connect(str(serve_test_support.SOCKET))
        asked.sendall(json.dumps(serve_test_support.PROBE).encode() + b"\n")
        probe_reply = _helper_read_line(asked)
        server.send_signal(signal.SIGTERM)
        exit_code = server.wait(timeout=15)
        idle_rest = idle.recv(4096)
        asked_rest = asked.recv(4096)

    assert probe_reply["id"] == "probe", f"the server did not answer: {probe_reply}"
    assert exit_code == 0, f"the stopped server exited {exit_code}"
    assert idle_rest == b"", f"the idle connection got {idle_rest!r}, not its end"
    assert asked_rest == b"", f"the connection that asked got {asked_rest!r}, not its end"
    assert not os.path.lexists(serve_test_support.SOCKET), (
        "the stopped server left its socket behind"
    )


# CI: starts two pivot servers and stops them with SIGTERM
def test_second_server_exits_1_before_any_worker_naming_the_socket(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a server answers on the project's socket, a second ``pivot repro --watch --serve``
    exits 1 and names the socket path, before it runs any stage: even with ``--force`` its stage
    runs no second time."""
    project_root = tmp_path / "project"
    runs = tmp_path / "runs.log"
    serve_test_support.create_project(project_root, _RECORDING_PIPELINE.format(log=str(runs)))
    monkeypatch.chdir(project_root)
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")

    with _helper_process(project_root, tmp_path / "first", *serve) as first:
        _helper_wait_answering(first)
        _helper_wait_for_line(runs)
        runs_before = runs.read_text()
        with _helper_process(project_root, tmp_path / "second", *serve, "--force") as second:
            exit_code = _helper_exit_code(second)
        runs_after = runs.read_text()
    stderr = (tmp_path / "second" / "stderr").read_text(errors="replace")

    assert runs_before == "ran\n", "the first server's startup run did not run its stage once"
    assert exit_code == 1, (
        f"the second server did not exit 1 (exit code {exit_code}; None: it still serves)\n{stderr}"
    )
    assert _helper_listening_refusal(".pivot/agent.sock") in stderr, stderr
    assert runs_after == "ran\n", "the second server ran the stage, so it started a worker"


# CI: starts two pivot servers and stops them with SIGTERM
def test_first_server_keeps_its_socket_when_a_second_one_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a second server refuses, the first keeps its socket file, its connected client goes
    on, and a new client reaches the first server."""
    project_root = tmp_path / "project"
    serve_test_support.create_noop_project(project_root)
    monkeypatch.chdir(project_root)
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")
    status = {"jsonrpc": "2.0", "method": "status", "id": 2}

    with (
        _helper_process(project_root, tmp_path / "first", *serve) as first,
        socket.socket(socket.AF_UNIX) as kept,
    ):
        _helper_wait_answering(first)
        inode = serve_test_support.SOCKET.lstat().st_ino
        kept.settimeout(serve_test_support.TIMEOUT)
        kept.connect(str(serve_test_support.SOCKET))
        with _helper_process(project_root, tmp_path / "second", *serve) as second:
            exit_code = _helper_exit_code(second)
        kept.sendall(json.dumps(status).encode() + b"\n")
        kept_reply = _helper_read_line(kept)
        inode_after = serve_test_support.SOCKET.lstat().st_ino
        peer = _helper_peer_pid(serve_test_support.SOCKET)
        first_exit_code = first.poll()
    stderr = (tmp_path / "second" / "stderr").read_text(errors="replace")

    assert exit_code == 1, f"the second server did not exit 1 (exit code {exit_code})\n{stderr}"
    assert inode_after == inode, "the first server's socket file was replaced"
    assert sorted(kept_reply) == ["id", "jsonrpc", "result"], kept_reply
    assert kept_reply["id"] == 2, f"the first server's client got {kept_reply}"
    assert peer == first.pid, f"a new client reached process {peer}, not the first server"
    assert first_exit_code is None, f"the first server exited {first_exit_code}"


# CI: starts two pivot servers and stops them with SIGTERM
@pytest.mark.parametrize(
    ("project_name", "exceeds_address_limit"),
    [
        pytest.param("project", False, id="short-path"),
        pytest.param("deep-project-" * 10, True, id="long-path"),
    ],
)
def test_second_server_refuses_on_a_long_socket_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    project_name: str,
    exceeds_address_limit: bool,
) -> None:
    """A socket path longer than a socket address holds (108 bytes) is checked as a short one
    is: a second server refuses, the first keeps answering, and the first removes its socket
    when it stops."""
    project_root = tmp_path / project_name
    serve_test_support.create_noop_project(project_root)
    socket_path = project_root / serve_test_support.SOCKET
    assert (len(os.fsencode(socket_path)) > 108) == exceeds_address_limit, socket_path
    monkeypatch.chdir(project_root)
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")

    with _helper_process(project_root, tmp_path / "first", *serve) as first:
        _helper_wait_answering(first)
        inode = serve_test_support.SOCKET.lstat().st_ino
        with _helper_process(project_root, tmp_path / "second", *serve) as second:
            exit_code = _helper_exit_code(second)
        status_after = send_rpc(serve_test_support.SOCKET, "status")
        inode_after = serve_test_support.SOCKET.lstat().st_ino
        first.send_signal(signal.SIGTERM)
        first_exit_code = first.wait(timeout=15)
    stderr = (tmp_path / "second" / "stderr").read_text(errors="replace")

    assert exit_code == 1, f"the second server did not exit 1 (exit code {exit_code})\n{stderr}"
    assert _helper_listening_refusal(".pivot/agent.sock") in stderr, stderr
    assert inode_after == inode, "the first server's socket file was replaced"
    assert sorted(status_after) == ["id", "jsonrpc", "result"], status_after
    assert first_exit_code == 0, f"the first server exited {first_exit_code}"
    assert not os.path.lexists(socket_path), "the first server left its socket as it stopped"


# CI: starts a pivot server
def test_late_socket_refusal_exits_1_naming_the_socket(tmp_path: pathlib.Path) -> None:
    """A listener that takes the socket path after the command checked it, before the server
    binds: the server's own check refuses, and the command exits 1 naming the socket path."""
    project_root = tmp_path / "project"
    serve_test_support.create_noop_project(project_root)
    launcher = tmp_path / "late_listener.py"
    launcher.write_text(_LATE_LISTENER)

    with _helper_process(
        project_root, tmp_path / "serve", sys.executable, str(launcher), str(project_root)
    ) as server:
        exit_code = _helper_exit_code(server)
    stderr = (tmp_path / "serve" / "stderr").read_text(errors="replace")

    assert exit_code == 1, (
        f"the server did not exit 1 (exit code {exit_code}; None: it still serves)\n{stderr}"
    )
    assert _helper_listening_refusal(".pivot/agent.sock") in stderr, stderr


@compose.stage
def _helper_stage() -> str:
    return "served"


def _helper_forbid_engine_and_tui(mocker: MockerFixture) -> tuple[mock.MagicMock, mock.MagicMock]:
    """Make building an engine, and starting the TUI, fail the command. Returns both mocks, whose
    calls show whether the command got that far."""
    built = mocker.patch.object(
        engine, "Engine", autospec=True, side_effect=AssertionError("the command built the engine")
    )
    started = mocker.patch.object(
        pivot_tui.run.PivotApp,
        "run",
        autospec=True,
        side_effect=AssertionError("the command started the TUI"),
    )
    return built, started


# CI: runs pivot commands in this process; one that goes on starts the TUI and its processes
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["repro", "--tui"], id="repro-tui"),
        pytest.param(["run", "--tui", "test/_helper_stage"], id="run-tui"),
        pytest.param(["repro", "--watch", "--tui"], id="repro-watch-tui"),
    ],
)
def test_tui_command_refuses_while_a_server_answers(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    args: list[str],
) -> None:
    """``--tui`` serves the socket too: while a server answers on it, the command exits 1 naming
    the socket path, before it builds the engine or starts the TUI."""
    with mock_discovery:
        _helper_stage()
    engine_built, tui_started = _helper_forbid_engine_and_tui(mocker)

    with _helper_listener(mock_discovery.root / serve_test_support.SOCKET):
        inode = (mock_discovery.root / serve_test_support.SOCKET).lstat().st_ino
        result = runner.invoke(cli.cli, args)
        inode_after = (mock_discovery.root / serve_test_support.SOCKET).lstat().st_ino

    assert result.exit_code == 1, result.output
    assert _helper_listening_refusal(".pivot/agent.sock") in result.output, result.output
    assert engine_built.call_count == 0, "the command built the engine before it checked"
    assert tui_started.call_count == 0, "the command started the TUI before it checked"
    assert inode_after == inode, "the command replaced the listener's socket"


# The five commands that serve the socket: each of the four pre-checks that claim it runs one or
# more of them
_SERVING_COMMANDS = [
    # cli/repro.py, _run_serve_mode
    pytest.param(["repro", "--watch", "--serve"], id="repro-watch-serve"),
    # cli/repro.py, _run_watch_mode with the TUI, with and without --serve
    pytest.param(["repro", "--watch", "--tui"], id="repro-watch-tui"),
    pytest.param(["repro", "--watch", "--serve", "--tui"], id="repro-watch-serve-tui"),
    # cli/repro.py, _run_oneshot_mode with the TUI
    pytest.param(["repro", "--tui"], id="repro-tui"),
    # cli/run.py, _run_with_tui
    pytest.param(["run", "--tui", "test/_helper_stage"], id="run-tui"),
]


# CI: runs pivot commands in this process; one that goes on starts the TUI and its processes
@pytest.mark.parametrize("args", _SERVING_COMMANDS)
def test_every_socket_serving_command_claims_the_socket_before_the_engine(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    args: list[str],
) -> None:
    """Each command that builds an ``AgentRpcSource`` checks the socket path before it builds
    the engine: while a server answers there, it exits 1 naming the path and starts no worker."""
    with mock_discovery:
        _helper_stage()
    engine_built, _tui_started = _helper_forbid_engine_and_tui(mocker)

    with _helper_listener(mock_discovery.root / serve_test_support.SOCKET):
        result = runner.invoke(cli.cli, args)

    assert result.exit_code == 1, result.output
    assert _helper_listening_refusal(".pivot/agent.sock") in result.output, result.output
    assert engine_built.call_count == 0, "the command built the engine before it checked"


# CI: runs pivot commands in this process; one that goes on starts the TUI and its processes
@pytest.mark.parametrize("args", _SERVING_COMMANDS)
def test_every_socket_serving_command_refuses_a_held_claim(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    args: list[str],
) -> None:
    """While another server holds the socket's lock (here this test's own ``flock`` on the lock
    file, as another server's claim holds it), each command that serves the socket exits 1 with
    the live-server message before it builds the engine or starts the TUI, and leaves the stale
    socket at the path as it stands."""
    with mock_discovery:
        _helper_stage()
    engine_built, tui_started = _helper_forbid_engine_and_tui(mocker)
    socket_path = mock_discovery.root / serve_test_support.SOCKET
    helpers.occupy(socket_path, "socket")
    identity = _helper_identity(socket_path)

    with _helper_hold_lock(socket_path):
        result = runner.invoke(cli.cli, args)

    assert result.exit_code == 1, result.output
    assert _helper_listening_refusal(".pivot/agent.sock") in result.output, result.output
    assert engine_built.call_count == 0, "the command built the engine before it checked"
    assert tui_started.call_count == 0, "the command started the TUI before it checked"
    assert _helper_identity(socket_path) == identity, "the command removed the stale socket"


def _helper_report(path: pathlib.Path) -> str:
    """The outcome the claim probe wrote at ``path``, or "missing" where it wrote none."""
    return path.read_text() if path.exists() else "missing"


class _ProbeFiles(TypedDict):
    """The files that a command run by ``_CLAIM_PROBE`` shares with the test."""

    # Where the probe writes each outcome of the lock it tries, one file each
    reports: pathlib.Path
    # The file whose creation releases the stage of _BARRIER_PIPELINE
    release: pathlib.Path
    # The file to which each run of that stage adds a line
    log: pathlib.Path


def _helper_drive_serve(command: subprocess.Popen[bytes], files: _ProbeFiles) -> dict[str, object]:
    """Check a serving command from this process: try the lock once the socket answers, release
    the stage, stop the server with SIGTERM, and try the lock again."""
    _helper_wait_answering(command)
    serving = _helper_flock_outcome(_helper_lock_path(serve_test_support.SOCKET))
    files["release"].touch()
    _helper_wait_for_line(files["log"])
    command.send_signal(signal.SIGTERM)
    exit_code = _helper_exit_code(command)
    return {
        "engine": _helper_report(files["reports"] / "engine"),
        "serving": serving,
        "exit": exit_code,
        "after": _helper_flock_outcome(_helper_lock_path(serve_test_support.SOCKET)),
    }


def _helper_drive_tui(command: subprocess.Popen[bytes], files: _ProbeFiles) -> dict[str, object]:
    """Read what the claim probe found, once it has tried the lock after the command returned."""
    reports = files["reports"]
    deadline = time.monotonic() + 60
    while (
        not (reports / "after").exists() and command.poll() is None and time.monotonic() < deadline
    ):
        time.sleep(0.1)
    return {name: _helper_report(reports / name) for name in ("engine", "serving", "after")}


def _helper_wait_probe(
    command: subprocess.Popen[bytes], ready: Callable[[], bool], timeout: float = 15
) -> bool:
    """Wait for an explicit probe observation, never treating process exit as completion."""
    deadline = time.monotonic() + timeout
    while command.poll() is None and time.monotonic() < deadline:
        if ready():
            return True
        time.sleep(0.01)
    return False


def _helper_drive_watch_tui(
    command: subprocess.Popen[bytes], files: _ProbeFiles
) -> dict[str, object]:
    """Reclaim after the real RPC source ends, while its original process remains alive."""
    reports = files["reports"]
    with (reports / "finish").open("r+b", buffering=0) as finish:
        try:
            assert _helper_wait_probe(command, (reports / "after-source").exists, 60), (
                "watch-TUI did not observe AgentRpcSource.run completion in a live process"
            )
            source = _helper_report(reports / "source-completed")
            assert source in ("returned", "cancelled"), source
            assert _helper_report(reports / "cli-return") == "returned"
            reclaimed = _helper_claim_outcome(serve_test_support.SOCKET)
            alive = command.poll() is None
            (reports / "live-reclaim.json").write_text(
                json.dumps({"source": source, "claim": reclaimed, "alive": alive}) + "\n"
            )
            assert alive, "the claim was checked only after its original process died"
            assert reclaimed == "claimed", reclaimed
            seen: dict[str, object] = {
                name: _helper_report(reports / name)
                for name in ("engine", "serving", "after-source")
            }
        finally:
            finish.write(b"x")
            exit_code = command.wait(timeout=30)
            (reports / "process-exit").write_text(str(exit_code))
            shutil.copyfile(reports.parent / "command" / "stderr", reports / "stderr")
    assert exit_code == 0, f"the claim probe exited {exit_code}"
    return seen


def _helper_native_trace(reports: pathlib.Path) -> list[dict[str, object]]:
    """Read complete records from the reused real-native observer."""
    path = reports / "native.jsonl"
    if not path.exists():
        return []
    return [
        cast("dict[str, object]", json.loads(line))
        for line in path.read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]


def _helper_native_event(reports: pathlib.Path, event: str) -> bool:
    return any(record["event"] == event for record in _helper_native_trace(reports))


def _helper_rpc_quit_snapshot(
    command: subprocess.Popen[bytes], reports: pathlib.Path
) -> dict[str, object]:
    return {
        "alive": command.poll() is None,
        "claim": _helper_flock_outcome(_helper_lock_path(serve_test_support.SOCKET)),
        "native": _helper_native_trace(reports),
        **{
            name: _helper_report(reports / name)
            for name in (
                "engine",
                "serving",
                "worker-entered",
                "worker-released",
                "cli-return",
                "source-completed",
                "after-source",
            )
        },
    }


def _helper_rpc_worker_observed(reports: pathlib.Path) -> bool:
    return (reports / "worker-entered").exists() or (
        reports / "commit-before-contention.json"
    ).exists()


def _helper_startup_timeout(deadline: float, method: str) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"the startup {method} read exhausted its budget")
    return remaining


def _helper_startup_reply(method: str, deadline: float) -> dict[str, object]:
    request: dict[str, object] = {"jsonrpc": "2.0", "method": method, "id": 1}
    if method == "events_since":
        request["params"] = {"version": 0}
    read_deadline = min(deadline, time.monotonic() + 5)
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(_helper_startup_timeout(read_deadline, method))
        client.connect(str(serve_test_support.SOCKET))
        client.settimeout(_helper_startup_timeout(read_deadline, method))
        client.sendall(json.dumps(request).encode() + b"\n")
        response = bytearray()
        while b"\n" not in response:
            assert len(response) <= serve_test_support.ONE_MIB, "oversized startup RPC reply"
            client.settimeout(_helper_startup_timeout(read_deadline, method))
            part = client.recv(serve_test_support.ONE_MIB + 1 - len(response))
            assert part, "the startup RPC reply was incomplete"
            response.extend(part)
    line = response.partition(b"\n")[0]
    assert len(line) < serve_test_support.ONE_MIB, "oversized startup RPC reply"
    reply = cast("dict[str, object]", json.loads(line))
    assert "error" not in reply, reply
    result = reply["result"]
    assert isinstance(result, dict), reply
    return cast("dict[str, object]", result)


def _helper_wait_rpc_startup(command: subprocess.Popen[bytes], reports: pathlib.Path) -> None:
    for method, timeout in (("status", 30), ("events_since", 15)):
        deadline = time.monotonic() + timeout
        while command.poll() is None and time.monotonic() < deadline:
            try:
                result = _helper_startup_reply(method, deadline)
            except (FileNotFoundError, ConnectionRefusedError, TimeoutError):
                pass
            else:
                assert command.poll() is None, f"pivot exited during startup {method}"
                assert time.monotonic() < deadline, f"the startup {method} budget expired"
                if method == "status":
                    assert isinstance(result["state"], str), result
                    break
                if _helper_rpc_startup_finished(reports, result):
                    assert time.monotonic() < deadline, "the startup events_since budget expired"
                    break
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(0.01, remaining))
        else:
            pytest.fail(f"pivot did not finish startup {method} (exit code {command.poll()})")


def _helper_rpc_startup_finished(reports: pathlib.Path, result: dict[str, object]) -> bool:
    entries = cast("list[dict[str, object]]", result["events"])
    completed_run: str | None = None
    for entry in entries:
        event = cast("dict[str, object]", entry["event"])
        if event["type"] == "stage_completed" and event["stage"] == "test/record":
            assert event["status"] == "ran", entries
            completed_run = cast("str", event["run_id"])
            assert completed_run, entries
        elif (
            completed_run is not None
            and event["type"] == "engine_state_changed"
            and event["state"] == "idle"
            and event["run_id"] == completed_run
        ):
            (reports / "startup-run.json").write_text(json.dumps(entries) + "\n")
            return True
    return False


def _helper_naming_holder_snapshot(descriptor: int, path: pathlib.Path) -> dict[str, object]:
    held = os.fstat(descriptor)
    current = path.stat()
    with path.open("rb") as probe:
        independent = os.fstat(probe.fileno())
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            shared = "refused"
        else:
            shared = "acquired"
    return {
        "pid": os.getpid(),
        "device": held.st_dev,
        "inode": held.st_ino,
        "path-identity": [current.st_dev, current.st_ino],
        "probe-identity": [independent.st_dev, independent.st_ino],
        "shared": shared,
    }


def _helper_assert_rpc_committed(
    project_root: pathlib.Path, cache_dir: pathlib.Path, reports: pathlib.Path
) -> None:
    output = project_root / "data" / "test" / "record.txt"
    assert output.read_text() == "committed by the real RPC worker\n"
    materialized = cache.hash_file_record(output, view=workspace.DISK)
    data = lock.StageLock("test/record", lock.get_stages_dir(project_root / ".pivot")).read(
        cache_dir=cache_dir / "files", view=workspace.DISK, foresee=None
    )
    assert data is not None, "the real RPC commit wrote no readable StageLock"
    identity = types.ArtifactIdentity("test/record", None)
    assert data["output_hashes"] == {identity: materialized}, data
    assert "output_paths" in data, data
    assert data["output_paths"] == {identity: "data/test/record.txt"}, data
    with state.StateDB(project_root / ".pivot", readonly=True) as db:
        record = db.get_no_commit_record("test/record")
    assert record is None, record
    (reports / "committed.json").write_text(
        json.dumps(
            {
                "identity": types.identity_to_json(identity),
                "path": data["output_paths"][identity],
                "hash": materialized,
                "no-commit": record,
                "time": time.monotonic(),
            }
        )
        + "\n"
    )


# The lock held from the command's check through its engine and its serving, then free once the
# command's server stopped, in the process that ran the command
_HELD_THEN_FREE = {"engine": "refused", "serving": "refused", "after": "acquired"}
# Watch-TUI returns independently; the source's real completion is its release boundary.
_HELD_THEN_SOURCE_FREE = {"engine": "refused", "serving": "refused", "after-source": "acquired"}


# CI: starts pivot commands in subprocesses, servers and TUI commands, and stops one with SIGTERM
@pytest.mark.parametrize(
    ("argv", "drive", "observed"),
    [
        pytest.param(
            ["console", "repro", "--watch", "--serve"],
            _helper_drive_serve,
            {"engine": "refused", "serving": "refused", "exit": 0, "after": "acquired"},
            id="repro-watch-serve",
        ),
        pytest.param(
            ["click", "repro", "--watch", "--tui"],
            _helper_drive_watch_tui,
            _HELD_THEN_SOURCE_FREE,
            id="repro-watch-tui",
        ),
        pytest.param(
            ["click", "repro", "--watch", "--serve", "--tui"],
            _helper_drive_watch_tui,
            _HELD_THEN_SOURCE_FREE,
            id="repro-watch-serve-tui",
        ),
        pytest.param(
            ["click", "repro", "--tui"], _helper_drive_tui, _HELD_THEN_FREE, id="repro-tui"
        ),
        pytest.param(
            ["click", "run", "--tui", "test/record"],
            _helper_drive_tui,
            _HELD_THEN_FREE,
            id="run-tui",
        ),
    ],
)
def test_every_serving_command_holds_its_claim_from_its_check_to_its_listener(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    drive: Callable[[subprocess.Popen[bytes], _ProbeFiles], dict[str, object]],
    observed: dict[str, object],
) -> None:
    """Each command that serves the socket holds the socket's lock, without a gap, from its check
    of the socket path (before it builds its engine) through its serving, and releases it when
    its server stops: a try of the lock from another open file description is refused when the
    command builds its engine, and while it serves."""
    project_root = tmp_path / "project"
    reports = tmp_path / "reports"
    reports.mkdir()
    os.mkfifo(reports / "finish")
    release = tmp_path / "release"
    log = tmp_path / "runs.log"
    serve_test_support.create_project(
        project_root, _BARRIER_PIPELINE.format(release=str(release), log=str(log))
    )
    launcher = tmp_path / "claim_probe.py"
    launcher.write_text(_CLAIM_PROBE)
    monkeypatch.chdir(project_root)

    with _helper_process(
        project_root,
        tmp_path / "command",
        sys.executable,
        str(launcher),
        str(project_root),
        str(reports),
        str(release),
        *argv,
    ) as command:
        seen = drive(command, _ProbeFiles(reports=reports, release=release, log=log))
    stderr = (tmp_path / "command" / "stderr").read_text(errors="replace")

    assert seen == observed, f"{seen}\n{stderr}"


# CI: a real native watcher and a socket request's shielded worker run in a subprocess.
def test_watch_tui_quit_does_not_wait_for_an_rpc_worker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Watch quit waits for its watcher, but not an entered RPC worker or its adopted claim."""
    project_root = tmp_path / "project"
    serve_test_support.create_project(project_root, _COMMIT_PIPELINE)
    reports = tmp_path / "reports"
    reports.mkdir()
    gate_names = ("query", "abort-query", "quit", "begin-quit", "final-release", "finish")
    for name in gate_names:
        os.mkfifo(reports / name)
    launcher = tmp_path / "claim_probe.py"
    launcher.write_text(_CLAIM_PROBE)
    monkeypatch.chdir(project_root)

    with contextlib.ExitStack() as barriers:
        gates = {
            name: barriers.enter_context((reports / name).open("r+b", buffering=0))
            for name in gate_names
        }
        with _helper_process(
            project_root,
            tmp_path / "command",
            sys.executable,
            str(launcher),
            str(project_root),
            str(reports),
            str(tmp_path / "release"),
            "held-worker",
            native_watcher_probe.__file__,
            "repro",
            "--watch",
            "--tui",
            "--no-commit",
            "--debounce",
            "50",
        ) as command:
            setup_started = time.monotonic()
            holder: int | None = None
            naming_path: pathlib.Path | None = None
            released = False
            query_started = False
            try:
                _helper_wait_rpc_startup(command, reports)
                assert _helper_wait_probe(command, (reports / "cache-dir").exists), (
                    "the child did not report its configured cache directory"
                )
                cache_dir = pathlib.Path((reports / "cache-dir").read_text())
                output = project_root / "data" / "test" / "record.txt"
                assert output.read_text() == "committed by the real RPC worker\n"
                output_hash = cache.hash_file_record(output, view=workspace.DISK)
                with state.StateDB(project_root / ".pivot", readonly=True) as db:
                    record = db.get_no_commit_record("test/record")
                assert record is not None, "the startup run left no no-commit record"
                assert "code_manifest" in record and record["code_manifest"], record
                assert "output_hashes" in record, record
                assert record["output_hashes"] == {"test/record": output_hash["hash"]}, record
                assert "output_paths" in record, record
                assert record["output_paths"] == {"test/record": "data/test/record.txt"}, record
                assert "output_isexec" in record, record
                assert record["output_isexec"] == {"test/record": False}, record
                assert (
                    lock.StageLock(
                        "test/record", lock.get_stages_dir(project_root / ".pivot")
                    ).read(cache_dir=cache_dir / "files", view=workspace.DISK, foresee=None)
                    is None
                )
                (reports / "startup-state.json").write_text(
                    json.dumps({"cache-dir": str(cache_dir), "no-commit": record}) + "\n"
                )
                (reports / "arm").touch()
                assert _helper_wait_probe(
                    command, functools.partial(_helper_native_event, reports, "native_entry")
                ), "the owned real native watcher did not enter its armed callback"
                naming_path = naming.naming_lock_paths(cache_dir)[1]
                naming_path.parent.mkdir(parents=True, exist_ok=True)
                holder = os.open(naming_path, os.O_RDWR | os.O_CREAT, 0o644)
                fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = os.fstat(holder)
                (reports / "naming-holder.json").write_text(
                    json.dumps(
                        {
                            "path": str(naming_path),
                            "device": held.st_dev,
                            "inode": held.st_ino,
                            "pid": os.getpid(),
                            "child": command.pid,
                            "time": time.monotonic(),
                        }
                    )
                    + "\n"
                )
                (reports / "setup.json").write_text(
                    json.dumps({"elapsed": time.monotonic() - setup_started}) + "\n"
                )
                gates["query"].write(b"x")
                query_started = True
                assert _helper_wait_probe(
                    command, functools.partial(_helper_rpc_worker_observed, reports)
                ), "the real RPC commit never reached the observed naming-lock operation"
                assert _helper_report(reports / "worker-entered") == "entered", (
                    "the RPC commit did not reach actual kernel naming-lock contention: "
                    + _helper_report(reports / "worker-uncontended")
                    + _helper_report(reports / "commit-before-contention.json")
                )
                gates["quit"].write(b"x")
                gates["begin-quit"].write(b"x")
                assert _helper_wait_probe(
                    command, functools.partial(_helper_native_event, reports, "stop_observed")
                ), "watch quit did not set the real native watcher's stop event"
                gates["final-release"].write(b"x")

                returned = _helper_wait_probe(command, (reports / "cli-return").exists)
                before = _helper_rpc_quit_snapshot(command, reports)
                before["naming-holder"] = _helper_naming_holder_snapshot(holder, naming_path)
                (reports / "before-worker-release.json").write_text(json.dumps(before) + "\n")
                assert returned, "watch-TUI waited for the RPC worker before returning"
                assert before["alive"], "the original process died instead of returning the CLI"
                assert before["engine"] == "refused", before
                assert before["serving"] == "refused", before
                assert before["worker-entered"] == "entered", before
                assert before["worker-released"] == "missing", before
                assert before["claim"] == "refused", before
                assert before["source-completed"] == "missing", before
                assert before["after-source"] == "missing", before

                native = _helper_native_trace(reports)
                entered = [
                    record["context"]
                    for record in native
                    if record["event"] == "native_context_entered"
                ]
                closed = [
                    record["context"]
                    for record in native
                    if record["event"] == "native_context_closed"
                ]
                assert entered and closed == entered, native
                assert any(record["event"] == "native_return" for record in native), native
                at_return = [record for record in native if record["event"] == "cli_return"]
                assert len(at_return) == 1, native
                assert at_return[0]["active_calls"] == [], native
                assert at_return[0]["active_contexts"] == [], native
                holder_state = before["naming-holder"]
                assert holder_state["device"] == held.st_dev, before
                assert holder_state["inode"] == held.st_ino, before
                assert holder_state["path-identity"] == [held.st_dev, held.st_ino], before
                assert holder_state["probe-identity"] == [held.st_dev, held.st_ino], before
                assert holder_state["shared"] == "refused", before
                contention = json.loads((reports / "naming-contention.json").read_text())
                assert contention == {
                    "device": held.st_dev,
                    "inode": held.st_ino,
                    "operation": fcntl.LOCK_SH,
                }, contention

                (reports / "worker-release-sent.json").write_text(
                    json.dumps({"time": time.monotonic(), "cleanup": False}) + "\n"
                )
                fcntl.flock(holder, fcntl.LOCK_UN)
                released = True
                assert _helper_wait_probe(command, (reports / "after-source").exists, 30), (
                    "the released RPC worker did not permit real source completion"
                )
                after = _helper_rpc_quit_snapshot(command, reports)
                after["public-claim"] = _helper_claim_outcome(serve_test_support.SOCKET)
                after["alive"] = command.poll() is None
                (reports / "after-source-completion.json").write_text(json.dumps(after) + "\n")
                assert after["alive"], "process death substituted for source completion"
                assert after["worker-released"] == "released", after
                assert after["source-completed"] in ("returned", "cancelled"), after
                assert after["after-source"] == "acquired", after
                assert after["claim"] == "acquired", after
                assert after["public-claim"] == "claimed", after
                _helper_assert_rpc_committed(project_root, cache_dir, reports)
            finally:
                try:
                    rescue = _helper_rpc_quit_snapshot(command, reports)
                    if holder is not None and naming_path is not None:
                        rescue["naming-holder"] = _helper_naming_holder_snapshot(
                            holder, naming_path
                        )
                    (reports / "pre-rescue.json").write_text(json.dumps(rescue) + "\n")
                    if not (reports / "before-worker-release.json").exists():
                        (reports / "before-worker-release.json").write_text(
                            json.dumps(rescue) + "\n"
                        )
                    if holder is not None and not (reports / "worker-release-sent.json").exists():
                        (reports / "worker-release-sent.json").write_text(
                            json.dumps({"time": time.monotonic(), "cleanup": True}) + "\n"
                        )
                finally:
                    if holder is not None:
                        if not released:
                            fcntl.flock(holder, fcntl.LOCK_UN)
                        os.close(holder)
                    if (reports / "arm").exists():
                        gates["begin-quit"].write(b"x")
                        gates["final-release"].write(b"x")
                    if query_started:
                        gates["quit"].write(b"x")
                    else:
                        # Returning the TUI substitute requests cleanup without starting commit.
                        gates["abort-query"].write(b"x")
                    gates["finish"].write(b"x")
                    exit_code = command.wait(timeout=40)
                    (reports / "process-exit").write_text(str(exit_code))
                    shutil.copyfile(tmp_path / "command" / "stderr", reports / "stderr")
    stderr = (tmp_path / "command" / "stderr").read_text(errors="replace")
    assert exit_code == 0, f"the RPC-worker quit probe exited {exit_code}\n{stderr}"


# CI: starts two pivot servers, ends the first with SIGTERM or SIGKILL, stops the second
@pytest.mark.parametrize(
    ("stop", "first_exit"),
    [
        pytest.param(signal.SIGTERM, 0, id="normal-exit"),
        pytest.param(signal.SIGKILL, -signal.SIGKILL, id="sigkill"),
    ],
)
def test_killed_owner_releases_socket_claim(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stop: signal.Signals, first_exit: int
) -> None:
    """A server that ends, normally or killed with SIGKILL once its stage has run (so a worker
    of it lives on), releases the socket's lock: a new server binds the path, the stale socket
    included, and answers."""
    project_root = tmp_path / "project"
    runs = tmp_path / "runs.log"
    serve_test_support.create_project(project_root, _RECORDING_PIPELINE.format(log=str(runs)))
    monkeypatch.chdir(project_root)
    serve = (helpers.PIVOT, "repro", "--watch", "--serve")

    with _helper_process(project_root, tmp_path / "first", *serve) as first:
        _helper_wait_answering(first)
        _helper_wait_for_line(runs)
        first.send_signal(stop)
        first_exit_code = _helper_exit_code(first)
    with _helper_process(project_root, tmp_path / "second", *serve) as second:
        _helper_wait_answering(second)
        peer = _helper_peer_pid(serve_test_support.SOCKET)
        second.send_signal(signal.SIGTERM)
        second_exit_code = _helper_exit_code(second)
    stderr = (tmp_path / "second" / "stderr").read_text(errors="replace")

    assert runs.read_text() == "ran\n", "the first server's startup run did not run its stage once"
    assert first_exit_code == first_exit, f"the first server exited {first_exit_code}"
    assert peer == second.pid, f"a new client reached process {peer}, not the new server"
    assert second_exit_code == 0, f"the new server exited {second_exit_code}\n{stderr}"


# CI: forks a child process
def test_a_released_claim_is_free_while_a_forked_child_lives(
    set_project_root: pathlib.Path,
) -> None:
    """A child forked while the claim is held shares the lock's open file description; once the
    claim is released, a new claim takes the lock while that child still lives."""
    socket_path = set_project_root / serve_test_support.SOCKET
    waiting, ending = os.pipe()

    with agent_rpc.claim_socket(socket_path):
        child = os.fork()
        if child == 0:
            try:
                os.close(ending)
                os.read(waiting, 1)
            finally:
                os._exit(0)
    try:
        reclaimed = _helper_claim_outcome(socket_path)
        alive = os.waitpid(child, os.WNOHANG) == (0, 0)
    finally:
        os.close(ending)
        os.close(waiting)
        os.waitpid(child, 0)

    assert alive, "the child ended before the new claim"
    assert reclaimed == "claimed", f"the child kept the released lock: {reclaimed}"
