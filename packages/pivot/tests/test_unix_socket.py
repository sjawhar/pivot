from __future__ import annotations

import asyncio
import contextlib
import errno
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
    from collections.abc import Callable, Iterator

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


async def _helper_end_stream(
    client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream, case: str
) -> bytes:
    match case:
        case "empty-receive" | "queued-reply" | "half-reply":
            task = asyncio.create_task(_helper_receive_to_end(client))
            await anyio.wait_all_tasks_blocked()
            reply = {"empty-receive": b"", "queued-reply": b'{"id": 1}\n', "half-reply": b'{"id":'}[
                case
            ]
            raw_peer = peer.extra(anyio.abc.SocketAttribute.raw_socket)
            if reply:
                assert raw_peer.send(reply) == len(reply), "queue the whole test reply in this turn"
            unix_socket.end_waits(client)
            assert await task == reply, "shutdown must preserve bytes already queued before EOF"
            assert await _helper_receive_to_end(peer) == b"", "the peer must see EOF too"
            return reply
        case "blocked-send":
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
            return b""
        case "later-call":
            unix_socket.end_waits(client)
            with pytest.raises(anyio.BrokenResourceError):
                await client.send(b"later")
            with pytest.raises(anyio.BrokenResourceError):
                await peer.send(b"later")
            assert await _helper_receive_to_end(client) == b"", "a later receive must see EOF"
            assert await _helper_receive_to_end(peer) == b"", "the peer must see EOF"
            return b""
        case _:
            raise AssertionError(case)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        pytest.param("empty-receive", b"", id="waiting-receive-no-reply"),
        pytest.param("queued-reply", b'{"id": 1}\n', id="reply-already-on-socket"),
        pytest.param("half-reply", b'{"id":', id="half-reply-then-eof"),
        pytest.param("blocked-send", b"", id="send-buffer-full"),
        pytest.param("later-call", b"", id="no-call-then-a-call"),
    ],
)
async def test_end_waits_ends_a_waiting_receive_and_send(
    tmp_path: pathlib.Path, case: str, expected: bytes
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        path = tmp_path / "end.sock"
        async with (
            await unix_socket.create_unix_listener(path) as listener,
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as peer,
        ):
            assert await _helper_end_stream(client, peer, case) == expected, case
    waits.assert_clean()


async def _helper_abandon_stream(
    client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream, case: str
) -> None:
    match case:
        case "twice":
            unix_socket.end_waits(client)
        case "peer-closed":
            await peer.aclose()
        case "closed":
            await client.aclose()
        case _:
            raise AssertionError(case)
    unix_socket.end_waits(client)
    unix_socket.end_waits(client)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param("twice", id="called-twice"),
        pytest.param("peer-closed", id="peer-already-closed"),
        pytest.param("closed", id="stream-closed"),
    ],
)
async def test_end_waits_on_a_closed_or_abandoned_stream_raises_nothing(
    tmp_path: pathlib.Path, case: str
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        path = tmp_path / "abandoned.sock"
        async with (
            await unix_socket.create_unix_listener(path) as listener,
            await unix_socket.connect_unix(path) as client,
            await listener.accept() as peer,
        ):
            await _helper_abandon_stream(client, peer, case)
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


async def _helper_listener_case(
    listener: anyio.abc.SocketListener, path: pathlib.Path, case: str
) -> bool | str:
    wake = anyio.Event()
    loop = asyncio.get_running_loop()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.setblocking(False)
        match case:
            case "queued":
                client.connect(str(path))
                return await unix_socket.wait_for_connection(listener, wake)
            case "connect":
                loop.call_soon(client.connect, str(path))
                return await unix_socket.wait_for_connection(listener, wake)
            case "wake":
                loop.call_soon(wake.set)
                return await unix_socket.wait_for_connection(listener, wake)
            case "pre-wake":
                client.connect(str(path))
                wake.set()
                result = True
                with anyio.CancelScope() as scope:
                    scope.cancel()
                    result = await unix_socket.wait_for_connection(listener, wake)
                assert not scope.cancelled_caught, "a pre-set wake must return without a checkpoint"
            case "connect-and-wake":
                loop.call_soon(_helper_connect_and_wake, client, path, wake)
                result = await unix_socket.wait_for_connection(listener, wake)
            case "cancelled":
                task = asyncio.create_task(unix_socket.wait_for_connection(listener, wake))
                await anyio.wait_all_tasks_blocked()
                client.connect(str(path))
                loop.call_soon(task.cancel)
                with pytest.raises(asyncio.CancelledError):
                    await task
                async with await listener.accept():
                    pass
                return "cancelled"
            case "late-events":
                wake.set()
                result = await unix_socket.wait_for_connection(listener, wake)
                wake.set()
                client.connect(str(path))
            case "closed":
                closed = await unix_socket.create_unix_listener(path.with_name("closed.sock"))
                await closed.aclose()
                with pytest.raises(anyio.ClosedResourceError):
                    await unix_socket.wait_for_connection(closed, wake)
                return "ClosedResourceError"
            case _:
                raise AssertionError(case)
        async with await listener.accept():
            pass
        return result


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        pytest.param("queued", True, id="connection-queued"),
        pytest.param("connect", True, id="client-connects"),
        pytest.param("wake", False, id="wake-set"),
        pytest.param("pre-wake", False, id="wake-before-call-keeps-backlog"),
        pytest.param("connect-and-wake", False, id="connect-and-wake-in-one-turn"),
        pytest.param("cancelled", "cancelled", id="cancelled"),
        pytest.param("late-events", False, id="second-wake-and-late-connection"),
        pytest.param("closed", "ClosedResourceError", id="closed-listener"),
    ],
)
async def test_wait_for_connection_ends_on_a_connection_or_on_its_wake(
    private_tmp: pathlib.Path, case: str, expected: bool | str
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        loop = asyncio.get_running_loop()
        path = private_tmp / "listener.sock"
        async with await unix_socket.create_unix_listener(path) as listener:
            fd = listener.extra(anyio.abc.SocketAttribute.raw_socket).fileno()
            assert await _helper_listener_case(listener, path, case) == expected, case
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not loop.remove_reader(fd), "wait_for_connection left a reader on the listener"
    assert waits.reports == [], waits.reports
