from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import functools
import os
import pathlib
import random
import shutil
import socket
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any, TypedDict

import anyio
import anyio.abc
import pytest
from anyio.abc import SocketAttribute

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Iterator
    from types import ModuleType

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
    """pivot and pivot-tui each keep their own local copy of the socket module, and the two copies
    stay byte for byte the same."""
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


_COPIES = [
    pytest.param(unix_socket, id="pivot"),
    pytest.param(pivot_tui.unix_socket, id="pivot-tui"),
]
# Far more than a 4096-byte send buffer holds, so a send of it waits until the peer reads. Its bytes
# do not repeat, so a send that restarts from its first byte after a partial send delivers others.
_BLOCKING_PAYLOAD = random.Random(0).randbytes(1 << 20)


class _Transport(TypedDict):
    receive: Callable[[anyio.abc.SocketStream, int], Coroutine[Any, Any, bytes]]
    send: Callable[[anyio.abc.SocketStream, bytes], Coroutine[Any, Any, None]]
    aclose: Callable[[anyio.abc.SocketStream], Coroutine[Any, Any, None]]


async def _helper_stream_receive(stream: anyio.abc.SocketStream, max_bytes: int) -> bytes:
    return await stream.receive(max_bytes)


async def _helper_stream_send(stream: anyio.abc.SocketStream, data: bytes) -> None:
    await stream.send(data)


async def _helper_stream_aclose(stream: anyio.abc.SocketStream) -> None:
    await stream.aclose()


_STREAM = _Transport(
    receive=_helper_stream_receive, send=_helper_stream_send, aclose=_helper_stream_aclose
)


def _helper_transport(module: ModuleType) -> _Transport:
    return _Transport(receive=module.receive, send=module.send, aclose=module.aclose)


_TRANSPORTS = [
    pytest.param(_STREAM, id="stream"),
    pytest.param(_helper_transport(unix_socket), id="helper-pivot"),
    pytest.param(_helper_transport(pivot_tui.unix_socket), id="helper-pivot-tui"),
]


def _helper_raw(stream: anyio.abc.SocketStream) -> socket.socket:
    return stream.extra(anyio.abc.SocketAttribute.raw_socket)


def _helper_queued(stream: anyio.abc.SocketStream) -> bytes:
    """Return the bytes queued for ``stream`` to read, leaving them queued."""
    with contextlib.suppress(BlockingIOError):
        return _helper_raw(stream).recv(65536, socket.MSG_PEEK)
    return b""


type _Failure = tuple[type[BaseException], type[BaseException] | None, int | None]


async def _helper_failure(call: Awaitable[object]) -> _Failure:
    """Await a call that must fail; return its error's type, its cause's type and errno."""
    with pytest.raises(
        (anyio.EndOfStream, anyio.BrokenResourceError, anyio.ClosedResourceError)
    ) as failure:
        await call
    cause = failure.value.__cause__
    return (
        type(failure.value),
        None if cause is None else type(cause),
        cause.errno if isinstance(cause, OSError) else None,
    )


async def _helper_blocked_receive(
    transport: _Transport, stream: anyio.abc.SocketStream
) -> asyncio.Task[bytes]:
    task = asyncio.create_task(transport["receive"](stream, 65536))
    await anyio.wait_all_tasks_blocked()
    return task


async def _helper_blocked_send(
    transport: _Transport, stream: anyio.abc.SocketStream
) -> asyncio.Task[None]:
    _helper_raw(stream).setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    task = asyncio.create_task(transport["send"](stream, _BLOCKING_PAYLOAD))
    await anyio.wait_all_tasks_blocked()
    return task


async def _helper_after_a_delivered_cancel(call: Callable[[], Awaitable[object]]) -> object:
    """Make ``call`` in a task whose cancel is already delivered."""
    task = asyncio.current_task()
    assert task is not None, "the call must run in a task"
    task.cancel()
    return await call()


async def _helper_receive_queued(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    assert _helper_raw(peer).send(b"abcdef") == 6, "queue the whole test data in this turn"
    return await transport["receive"](client, 4), await transport["receive"](client, 4)


async def _helper_receive_after_the_peer_closed(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    await peer.aclose()
    return await _helper_failure(transport["receive"](client, 65536))


async def _helper_receive_then_end_waits(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    task = await _helper_blocked_receive(transport, client)
    assert not task.done(), "the receive must wait on the empty socket"
    reply = b'{"id": 1}\n'
    assert _helper_raw(peer).send(reply) == len(reply), "queue the whole test reply in this turn"
    unix_socket.end_waits(client)
    return await task, await _helper_failure(transport["receive"](client, 65536))


async def _helper_receive_after_a_reset(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    assert _helper_raw(client).send(b"unread") == 6, "queue the whole test data in this turn"
    await peer.aclose()
    return await _helper_failure(transport["receive"](client, 65536))


async def _helper_receive_after_the_close(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    await transport["aclose"](client)
    return await _helper_failure(transport["receive"](client, 65536))


async def _helper_send_after_the_close(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    await transport["aclose"](client)
    return await _helper_failure(transport["send"](client, b"late"))


async def _helper_send_that_fits(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    return await transport["send"](client, b"request"), _helper_raw(peer).recv(65536)


async def _helper_send_then_drain(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    task = await _helper_blocked_send(transport, client)
    assert not task.done(), "the send must wait on the full socket buffer"
    received = bytearray()
    while len(received) < len(_BLOCKING_PAYLOAD):
        received += await peer.receive()
    return await task, bytes(received) == _BLOCKING_PAYLOAD


async def _helper_send_then_end_waits(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    task = await _helper_blocked_send(transport, client)
    assert not task.done(), "the send must wait on the full socket buffer"
    unix_socket.end_waits(client)
    return await _helper_failure(task)


async def _helper_send_after_end_waits(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    unix_socket.end_waits(client)
    return await _helper_failure(transport["send"](client, b"later"))


async def _helper_receive_with_a_cancel_delivered(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    assert _helper_raw(peer).send(b"queued") == 6, "queue the whole test data in this turn"
    receive = functools.partial(transport["receive"], client, 65536)
    task = asyncio.create_task(_helper_after_a_delivered_cancel(receive))
    await asyncio.wait([task])
    return task.cancelled(), _helper_queued(client)


async def _helper_send_with_a_cancel_delivered(
    transport: _Transport, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> object:
    send = functools.partial(transport["send"], client, b"unsent")
    task = asyncio.create_task(_helper_after_a_delivered_cancel(send))
    await asyncio.wait([task])
    return task.cancelled(), _helper_queued(peer)


type _Scenario = Callable[
    [_Transport, anyio.abc.SocketStream, anyio.abc.SocketStream], Awaitable[object]
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        pytest.param(_helper_receive_queued, (b"abcd", b"ef"), id="data"),
        pytest.param(
            _helper_receive_after_the_peer_closed, (anyio.EndOfStream, None, None), id="eof"
        ),
        pytest.param(
            _helper_receive_then_end_waits,
            (b'{"id": 1}\n', (anyio.EndOfStream, None, None)),
            id="queued-then-end-waits",
        ),
        pytest.param(
            _helper_receive_after_a_reset,
            (anyio.BrokenResourceError, ConnectionResetError, errno.ECONNRESET),
            id="reset",
        ),
        pytest.param(
            _helper_receive_after_the_close,
            (anyio.ClosedResourceError, None, None),
            id="closed-receive",
        ),
        pytest.param(
            _helper_send_after_the_close, (anyio.ClosedResourceError, None, None), id="closed-send"
        ),
        pytest.param(_helper_send_that_fits, (None, b"request"), id="send-fits"),
        pytest.param(_helper_send_then_drain, (None, True), id="send-blocked-then-drained"),
        pytest.param(
            _helper_send_then_end_waits,
            (anyio.BrokenResourceError, BrokenPipeError, errno.EPIPE),
            id="send-ended-while-blocked",
        ),
        pytest.param(
            _helper_send_after_end_waits,
            (anyio.BrokenResourceError, BrokenPipeError, errno.EPIPE),
            id="send-after-end-waits",
        ),
        pytest.param(
            _helper_receive_with_a_cancel_delivered, (True, b"queued"), id="cancelled-at-checkpoint"
        ),
        pytest.param(
            _helper_send_with_a_cancel_delivered, (True, b""), id="cancelled-send-at-checkpoint"
        ),
    ],
)
@pytest.mark.parametrize("transport", _TRANSPORTS)
async def test_helpers_end_like_the_stream(
    tmp_path: pathlib.Path, transport: _Transport, scenario: _Scenario, expected: object
) -> None:
    """Each helper call ends as anyio's own stream call ends in the same scenario. The stream row is
    the control: it fails when anyio's stream no longer ends as the scenario records."""
    with anyio.fail_after(10):
        path = tmp_path / "transport.sock"
        async with (
            await unix_socket.create_unix_listener(path) as listener,
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as peer,
        ):
            outcome = await scenario(transport, client, peer)
    assert outcome == expected, "the call must end as anyio's own stream ends in this scenario"


type _Block = Callable[[_Transport, anyio.abc.SocketStream], Awaitable[asyncio.Task[object]]]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "block",
    [
        pytest.param(_helper_blocked_receive, id="receive"),
        pytest.param(_helper_blocked_send, id="send"),
    ],
)
@pytest.mark.parametrize("module", _COPIES)
async def test_a_helper_wait_ends_when_its_stream_closes(
    tmp_path: pathlib.Path, module: ModuleType, block: _Block
) -> None:
    """unix_socket.aclose ends a helper's wait with ClosedResourceError and leaves no wait behind
    on the closed descriptor's number."""
    transport = _helper_transport(module)
    # Made before the close, so the closed number is the lowest free one when it is reused.
    left, right = socket.socketpair()
    with anyio.fail_after(10), left, right:
        path = tmp_path / "close.sock"
        async with (
            await unix_socket.create_unix_listener(path) as listener,
            await unix_socket.connect_unix(path) as client,
            await listener.accept(),
        ):
            closed = _helper_raw(client).fileno()
            waiting = await block(transport, client)
            assert not waiting.done(), "the helper must wait before the close"
            await module.aclose(client)
            done, _ = await asyncio.wait([waiting], timeout=1)
            assert waiting in done, "the close must end the helper's wait within 1 s"
            with pytest.raises(anyio.ClosedResourceError):
                await waiting
            number = fcntl.fcntl(left.fileno(), fcntl.F_DUPFD_CLOEXEC, closed)
            async with await anyio.abc.UNIXSocketStream.from_socket(number) as reused:
                assert number == closed, "the new socket must take the closed descriptor's number"
                again = await block(transport, reused)
                assert not again.done(), f"a wait on the reused number must wait: {again!r}"
                await module.aclose(reused)
                with pytest.raises(anyio.ClosedResourceError):
                    await again
