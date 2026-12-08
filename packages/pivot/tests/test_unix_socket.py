from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

import anyio
import anyio.abc
import pytest
from anyio.abc import SocketAttribute

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

import pivot_tui.unix_socket
from pivot import unix_socket
from pivot_tui.testing import socket_waits

# The child sets one socket method to finish its call and then hang, so the test can kill it
# while create_unix_listener or connect_unix is still running.
_KILLED_CHILD = """\
import pathlib
import socket
import sys
import time

import anyio

from pivot import unix_socket

path = pathlib.Path(sys.argv[1])
method = sys.argv[2]
original = getattr(socket.socket, method)


def _call_then_hang(self, address):
    original(self, address)
    print(method, flush=True)
    time.sleep(60)


async def main():
    listener = await unix_socket.create_unix_listener(path) if method == "connect" else None
    setattr(socket.socket, method, _call_then_hang)
    if listener is None:
        await unix_socket.create_unix_listener(path)
    else:
        await unix_socket.connect_unix(path)


anyio.run(main)
"""


@pytest.fixture
def private_tmp(monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """A temporary directory of the test's own, for tempfile here and in child processes. It is
    short, so an address under it fits however long the test's own directory is."""
    path = pathlib.Path(tempfile.mkdtemp(prefix="t", dir="/tmp"))
    monkeypatch.setenv("TMPDIR", str(path))
    monkeypatch.setattr(tempfile, "tempdir", str(path))
    yield path
    shutil.rmtree(path)


def _helper_deep_socket_path(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return a socket path longer than any platform's socket address, its directory made."""
    path = tmp_path.joinpath(*["nested-directory"] * 8, "agent.sock")
    path.parent.mkdir(parents=True)
    assert len(os.fsencode(path)) > 108, "the path must exceed every platform's address limit"
    return path


def _helper_entries(directory: pathlib.Path) -> list[str]:
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*"))


@pytest.mark.anyio
async def test_socket_past_the_address_limit_accepts_connections(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A listener and a client meet at the socket's own path when it is too long to bind,
    and nothing is written outside the socket's directory."""
    path = _helper_deep_socket_path(tmp_path)

    async with await unix_socket.create_unix_listener(path) as listener:
        async with (
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as server,
        ):
            await client.send(b"ping")
            assert await server.receive() == b"ping"
            assert not _helper_entries(private_tmp), "binding and connecting wrote to TMPDIR"

        assert path.is_socket(), "the socket is created at the path asked for"
    assert sorted(p.name for p in path.parent.iterdir()) == ["agent.sock"]
    assert not _helper_entries(private_tmp), "closing the sockets left entries in TMPDIR"


@pytest.mark.anyio
async def test_connect_to_missing_socket_past_the_address_limit_raises(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A client finds no listener at a long path the way it does at a short one."""
    path = _helper_deep_socket_path(tmp_path)

    with pytest.raises(FileNotFoundError):
        await unix_socket.connect_unix(path)
    assert not _helper_entries(private_tmp), "a failed connect left entries in TMPDIR"


def _helper_fds_naming(directory: pathlib.Path) -> list[str]:
    """Return this process's open descriptors that name ``directory``."""
    names = list[str]()
    for fd in pathlib.Path("/proc/self/fd").iterdir():
        with contextlib.suppress(FileNotFoundError):
            if fd.readlink() == directory:
                names.append(fd.name)
    return names


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/fd")
@pytest.mark.anyio
async def test_long_path_calls_leave_no_descriptor_open(tmp_path: pathlib.Path) -> None:
    """Binding, connecting and a failed connect at a long path each close the descriptor they
    open on the socket's directory."""
    path = _helper_deep_socket_path(tmp_path)
    assert not _helper_fds_naming(path.parent), "the test starts with no descriptor open"

    with pytest.raises(FileNotFoundError):
        await unix_socket.connect_unix(path)
    assert not _helper_fds_naming(path.parent), "a failed connect left a descriptor open"

    async with await unix_socket.create_unix_listener(path) as listener:
        assert not _helper_fds_naming(path.parent), "binding left a descriptor open"
        async with await unix_socket.connect_unix(path), await listener.accept():
            assert not _helper_fds_naming(path.parent), "connecting left a descriptor open"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux's address is 108 bytes")
@pytest.mark.parametrize(
    ("length", "direct"),
    [
        pytest.param(107, True, id="longest-path-bound-as-given"),
        pytest.param(108, False, id="shortest-path-bound-through-its-directory"),
    ],
)
@pytest.mark.anyio
async def test_socket_at_the_address_limit_accepts_connections(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, length: int, direct: bool
) -> None:
    """A 107-byte path is the longest the kernel binds as given; a 108-byte one, the shortest
    it refuses, is still served at its own path. Both paths are relative to the working
    directory."""
    monkeypatch.chdir(tmp_path)
    path = pathlib.Path("x" * (length - len("/agent.sock")), "agent.sock")
    path.parent.mkdir()
    assert len(os.fsencode(path)) == length

    async with await unix_socket.create_unix_listener(path) as listener:
        async with (
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as server,
        ):
            await client.send(b"ping")
            assert await server.receive() == b"ping"
        bound_as_given = listener.extra(SocketAttribute.local_address) == str(path)
        assert bound_as_given is direct, listener.extra(SocketAttribute.local_address)
        assert (tmp_path / path).is_socket(), "the socket is created at the path asked for"


@pytest.mark.anyio
async def test_symlink_branch_serves_a_relative_long_path_and_leaves_nothing_in_tmpdir(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The branch that has no /proc/self/fd (macOS) reaches a long relative path through a
    symlink to the socket's directory, and removes the symlink once the call returns."""
    monkeypatch.setattr(unix_socket, "_LINUX", False)
    monkeypatch.chdir(tmp_path)
    path = pathlib.Path("x" * 120, "agent.sock")
    path.parent.mkdir()

    async with await unix_socket.create_unix_listener(path) as listener:
        async with (
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as server,
        ):
            await client.send(b"ping")
            assert await server.receive() == b"ping"
            assert not _helper_entries(private_tmp), "the symlink outlived the call"
        assert (tmp_path / path).is_socket(), "the socket is created at the path asked for"


@pytest.mark.parametrize("method", ["bind", "connect"])
def test_a_process_killed_inside_a_long_path_call_leaves_nothing_in_tmpdir(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path, method: str
) -> None:
    """SIGKILL while create_unix_listener or connect_unix runs leaves nothing in TMPDIR."""
    path = _helper_deep_socket_path(tmp_path)
    proc = subprocess.Popen(
        [sys.executable, "-c", _KILLED_CHILD, str(path), method],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline() == f"{method}\n", f"the child did not reach {method}"
    finally:
        proc.kill()
        proc.wait()

    assert path.is_socket(), "the socket was bound at its own path"
    left = _helper_entries(private_tmp)
    assert not left, f"a process killed inside {method} left {left} in TMPDIR"


def test_pivot_tui_carries_the_same_socket_module() -> None:
    """pivot-tui carries its own copy, so that a pivot-tui release runs beside a pivot release
    without this module; the two copies stay byte for byte the same."""
    copies = {
        module.__name__: pathlib.Path(module.__file__ or "").read_bytes()
        for module in (unix_socket, pivot_tui.unix_socket)
    }
    assert copies["pivot.unix_socket"] == copies["pivot_tui.unix_socket"], (
        "packages/pivot-tui/src/pivot_tui/unix_socket.py differs from "
        + "packages/pivot/src/pivot/unix_socket.py"
    )


async def _helper_receive_to_end(stream: anyio.abc.SocketStream) -> bytes:
    result = b""
    with pytest.raises(anyio.EndOfStream):
        while True:
            result += await stream.receive()
    return result


async def _helper_end_a_waiting_receive(
    reply: bytes, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> None:
    task = asyncio.create_task(_helper_receive_to_end(client))
    await anyio.wait_all_tasks_blocked()
    raw_peer = peer.extra(anyio.abc.SocketAttribute.raw_socket)
    assert raw_peer.send(reply) == len(reply), "queue the whole test reply in this turn"
    unix_socket.end_waits(client)
    assert await task == reply, "shutdown must preserve bytes already queued before EOF"
    assert await _helper_receive_to_end(peer) == b"", "the peer must see EOF too"


async def _helper_end_a_blocked_send(
    client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> None:
    raw = client.extra(anyio.abc.SocketAttribute.raw_socket)
    raw.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    task = asyncio.create_task(client.send(b"x" * (1024 * 1024)))
    await anyio.wait_all_tasks_blocked()
    assert not task.done(), "the send must be blocked on the full socket buffer"
    unix_socket.end_waits(client)
    with pytest.raises(anyio.BrokenResourceError) as failure:
        await task
    cause = failure.value.__cause__
    assert isinstance(cause, OSError) and cause.errno == errno.EPIPE, cause
    assert await _helper_receive_to_end(peer), "the peer must drain queued data before EOF"


async def _helper_end_before_a_later_call(
    client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> None:
    unix_socket.end_waits(client)
    with pytest.raises(anyio.BrokenResourceError):
        await client.send(b"later")
    with pytest.raises(anyio.BrokenResourceError):
        await peer.send(b"later")
    assert await _helper_receive_to_end(client) == b"", "a later receive must see EOF"
    assert await _helper_receive_to_end(peer) == b"", "the peer must see EOF"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "end",
    [
        pytest.param(
            functools.partial(_helper_end_a_waiting_receive, b""),
            id="waiting-receive-no-reply",
        ),
        pytest.param(
            functools.partial(_helper_end_a_waiting_receive, b'{"id": 1}\n'),
            id="reply-already-on-socket",
        ),
        pytest.param(
            functools.partial(_helper_end_a_waiting_receive, b'{"id":'),
            id="half-reply-then-eof",
        ),
        pytest.param(_helper_end_a_blocked_send, id="send-buffer-full"),
        pytest.param(_helper_end_before_a_later_call, id="no-call-then-a-call"),
    ],
)
async def test_end_waits_ends_a_waiting_receive_and_send(
    tmp_path: pathlib.Path,
    end: Callable[[anyio.abc.SocketStream, anyio.abc.SocketStream], Awaitable[None]],
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        path = tmp_path / "end.sock"
        async with (
            await unix_socket.create_unix_listener(path) as listener,
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as peer,
        ):
            await end(client, peer)
    waits.assert_clean()


async def _helper_end_the_stream_first(
    client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> anyio.abc.SocketStream:
    unix_socket.end_waits(client)
    return peer


async def _helper_close_the_peer(
    client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> anyio.abc.SocketStream:
    await peer.aclose()
    return client


async def _helper_close_the_stream(
    client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> anyio.abc.SocketStream:
    await client.aclose()
    return peer


type _Abandon = Callable[
    [anyio.abc.SocketStream, anyio.abc.SocketStream], Awaitable[anyio.abc.SocketStream]
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "abandon",
    [
        pytest.param(_helper_end_the_stream_first, id="called-twice"),
        pytest.param(_helper_close_the_peer, id="peer-already-closed"),
        pytest.param(_helper_close_the_stream, id="stream-closed"),
    ],
)
async def test_end_waits_on_a_closed_or_abandoned_stream_leaves_the_open_end_reading_eof(
    tmp_path: pathlib.Path, abandon: _Abandon
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        path = tmp_path / "abandoned.sock"
        async with (
            await unix_socket.create_unix_listener(path) as listener,
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as peer,
        ):
            still_open = await abandon(client, peer)
            unix_socket.end_waits(client)
            unix_socket.end_waits(client)
            assert await _helper_receive_to_end(still_open) == b"", "the open end must read EOF"
    waits.assert_clean()


def _helper_shutdown_not_connected(_self: socket.socket, _how: int) -> None:
    raise OSError(errno.ENOTCONN, "not connected")


def _helper_shutdown_io_error(_self: socket.socket, _how: int) -> None:
    raise OSError(errno.EIO, "shutdown failed")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("shutdown", "expected"),
    [
        pytest.param(_helper_shutdown_not_connected, contextlib.nullcontext(), id="enotconn-only"),
        pytest.param(
            _helper_shutdown_io_error,
            pytest.raises(OSError, match="shutdown failed"),
            id="other-error-propagates",
        ),
    ],
)
async def test_end_waits_suppresses_only_enotconn(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shutdown: Callable[[socket.socket, int], None],
    expected: contextlib.AbstractContextManager[object],
) -> None:
    with anyio.fail_after(10):
        path = tmp_path / "errno.sock"
        async with (
            await unix_socket.create_unix_listener(path) as listener,
            await unix_socket.connect_unix(path) as client,
            await listener.accept(),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(socket.socket, "shutdown", shutdown)
                with expected:
                    unix_socket.end_waits(client)


def _helper_connect_and_wake(
    client: socket.socket,
    path: pathlib.Path,
    wake: anyio.Event,
) -> None:
    client.connect(str(path))
    wake.set()


async def _helper_accept_and_close(listener: anyio.abc.SocketListener) -> None:
    async with await listener.accept():
        pass


async def _helper_wait_with_a_queued_connection(
    listener: anyio.abc.SocketListener, path: pathlib.Path, client: socket.socket, wake: anyio.Event
) -> bool:
    client.connect(str(path))
    return await unix_socket.wait_for_connection(listener, wake)


async def _helper_wait_for_a_connect(
    listener: anyio.abc.SocketListener, path: pathlib.Path, client: socket.socket, wake: anyio.Event
) -> bool:
    asyncio.get_running_loop().call_soon(client.connect, str(path))
    return await unix_socket.wait_for_connection(listener, wake)


async def _helper_wait_for_the_wake(
    listener: anyio.abc.SocketListener,
    _path: pathlib.Path,
    _client: socket.socket,
    wake: anyio.Event,
) -> bool:
    asyncio.get_running_loop().call_soon(wake.set)
    return await unix_socket.wait_for_connection(listener, wake)


async def _helper_wait_after_the_wake(
    listener: anyio.abc.SocketListener, path: pathlib.Path, client: socket.socket, wake: anyio.Event
) -> bool:
    client.connect(str(path))
    wake.set()
    result = True
    with anyio.CancelScope() as scope:
        scope.cancel()
        result = await unix_socket.wait_for_connection(listener, wake)
    assert not scope.cancelled_caught, "a pre-set wake must return without a checkpoint"
    await _helper_accept_and_close(listener)
    return result


async def _helper_wait_for_a_connect_and_wake(
    listener: anyio.abc.SocketListener, path: pathlib.Path, client: socket.socket, wake: anyio.Event
) -> bool:
    asyncio.get_running_loop().call_soon(_helper_connect_and_wake, client, path, wake)
    result = await unix_socket.wait_for_connection(listener, wake)
    await _helper_accept_and_close(listener)
    return result


async def _helper_cancel_the_wait(
    listener: anyio.abc.SocketListener, path: pathlib.Path, client: socket.socket, wake: anyio.Event
) -> str:
    task = asyncio.create_task(unix_socket.wait_for_connection(listener, wake))
    await anyio.wait_all_tasks_blocked()
    client.connect(str(path))
    asyncio.get_running_loop().call_soon(task.cancel)
    with pytest.raises(asyncio.CancelledError):
        await task
    await _helper_accept_and_close(listener)
    return "cancelled"


async def _helper_wait_before_late_events(
    listener: anyio.abc.SocketListener, path: pathlib.Path, client: socket.socket, wake: anyio.Event
) -> bool:
    wake.set()
    result = await unix_socket.wait_for_connection(listener, wake)
    wake.set()
    client.connect(str(path))
    await _helper_accept_and_close(listener)
    return result


async def _helper_wait_on_a_closed_listener(
    _listener: anyio.abc.SocketListener,
    path: pathlib.Path,
    _client: socket.socket,
    wake: anyio.Event,
) -> str:
    closed = await unix_socket.create_unix_listener(path.with_name("closed.sock"))
    await closed.aclose()
    with pytest.raises(anyio.ClosedResourceError):
        await unix_socket.wait_for_connection(closed, wake)
    return "ClosedResourceError"


type _ListenerWait = Callable[
    [anyio.abc.SocketListener, pathlib.Path, socket.socket, anyio.Event], Awaitable[bool | str]
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("wait", "expected"),
    [
        pytest.param(_helper_wait_with_a_queued_connection, True, id="connection-queued"),
        pytest.param(_helper_wait_for_a_connect, True, id="client-connects"),
        pytest.param(_helper_wait_for_the_wake, False, id="wake-set"),
        pytest.param(_helper_wait_after_the_wake, False, id="wake-before-call-keeps-backlog"),
        pytest.param(_helper_wait_for_a_connect_and_wake, False, id="connect-and-wake-in-one-turn"),
        pytest.param(_helper_cancel_the_wait, "cancelled", id="cancelled"),
        pytest.param(_helper_wait_before_late_events, False, id="second-wake-and-late-connection"),
        pytest.param(
            _helper_wait_on_a_closed_listener, "ClosedResourceError", id="closed-listener"
        ),
    ],
)
async def test_wait_for_connection_ends_on_a_connection_or_on_its_wake(
    private_tmp: pathlib.Path, wait: _ListenerWait, expected: bool | str
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        loop = asyncio.get_running_loop()
        path = private_tmp / "listener.sock"
        async with await unix_socket.create_unix_listener(path) as listener:
            fd = listener.extra(anyio.abc.SocketAttribute.raw_socket).fileno()
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.setblocking(False)
                assert await wait(listener, path, client, anyio.Event()) == expected, (
                    "wait_for_connection ended with the wrong outcome"
                )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not loop.remove_reader(fd), "wait_for_connection left a reader on the listener"
    assert waits.reports == [], waits.reports
