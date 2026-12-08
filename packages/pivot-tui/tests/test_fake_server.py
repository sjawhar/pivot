from __future__ import annotations

# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnusedCallResult=false
# pyright: reportInvalidCast=false
# pyright: reportDuplicateImport=false
import asyncio
import builtins
import contextlib
import errno
import functools
import json
import os
import pathlib
import resource
import socket
import time
from typing import TYPE_CHECKING, BinaryIO, Literal, NoReturn, cast

import anyio
import anyio.abc
import pytest

from pivot_tui import rpc_client_impl, unix_socket
from pivot_tui.testing import FakeRpcServer, fake_server, socket_waits
from pivot_tui_test_helpers import wait_for_socket as _wait_for_socket

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator
    from pathlib import Path

    import pytest_mock


async def _send_request(socket_path: Path, request: dict[str, object]) -> dict[str, object]:
    async with await anyio.connect_unix(str(socket_path)) as conn:
        await conn.send(json.dumps(request).encode() + b"\n")
        response_line = await conn.receive(4096)
    return cast("dict[str, object]", json.loads(response_line.decode()))


@pytest.mark.anyio
async def test_fake_rpc_server_run_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "run", "id": 1}
        )
        assert response.get("result") == "accepted", "Run should return accepted"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_cancel_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "cancel", "id": 2}
        )
        assert response.get("result") == "accepted", "Cancel should return accepted"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_status_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_status("active", running=["train"], pending=["eval"])
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "status", "id": 3}
        )
        assert response.get("result") == {
            "state": "active",
            "running": ["train"],
            "pending": ["eval"],
        }, "Status should reflect configured state"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_stages_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_stages(["train", "eval"])
    server.set_templates({"demo/cut": []})
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "stages", "id": 4}
        )
        assert response.get("result") == {
            "stages": ["train", "eval"],
            "templates": {"demo/cut": []},
        }, "Stages should return the configured stages and templates"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_stage_info_known_stage(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_stage_info(
        "train",
        deps=[{"producer": "input", "key": None}],
        outs=[{"producer": "train", "key": None}],
    )
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path,
            {"jsonrpc": "2.0", "method": "stage_info", "params": {"stage": "train"}, "id": 5},
        )
        assert response.get("result") == {
            "name": "train",
            "deps": [{"producer": "input", "key": None}],
            "outs": [{"producer": "train", "key": None}],
        }, "stage_info should return configured info"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_stage_info_unknown_stage(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path,
            {
                "jsonrpc": "2.0",
                "method": "stage_info",
                "params": {"stage": "missing"},
                "id": 6,
            },
        )
        error = response.get("error")
        assert isinstance(error, dict), "Error response should be a dict"
        assert error.get("code") == -32602, "Unknown stage should return invalid params"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_explain_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_explanation(
        "train",
        {
            "stage_name": "train",
            "will_run": True,
            "is_forced": False,
            "reason": "No previous run",
            "code_changes": [],
            "param_changes": [],
            "dep_changes": [],
            "upstream_stale": [],
        },
    )
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path,
            {"jsonrpc": "2.0", "method": "explain", "params": {"stage": "train"}, "id": 7},
        )
        result = response.get("result")
        assert isinstance(result, dict), "Explain should return a result dict"
        assert result.get("reason") == "No previous run", "Explain should return configured data"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_events_since_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.inject_event({"type": "stage_started", "stage": "train", "index": 0, "total": 1})
    server.inject_event({"type": "stage_completed", "stage": "train", "index": 0, "total": 1})
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path,
            {"jsonrpc": "2.0", "method": "events_since", "params": {"version": 0}, "id": 8},
        )
        result = response.get("result")
        assert isinstance(result, dict), "events_since should return a result dict"
        assert result.get("version") == 2, "events_since should return latest version"
        events = result.get("events")
        assert isinstance(events, list), "events_since should return events list"
        assert len(events) == 2, "events_since should return injected events"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_commit_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_commit_result(["train"], failed=["eval"])
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "commit", "id": 9}
        )
        assert response.get("result") == {"committed": ["train"], "failed": ["eval"]}, (
            "Commit should return configured result"
        )
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_set_on_error_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path,
            {
                "jsonrpc": "2.0",
                "method": "set_on_error",
                "params": {"mode": "keep_going"},
                "id": 10,
            },
        )
        assert response.get("result") is True, "set_on_error should return True"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_unknown_method(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "unknown", "id": 11}
        )
        error = response.get("error")
        assert isinstance(error, dict), "Unknown method should return error dict"
        assert error.get("code") == -32601, "Unknown method should return method not found"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_injected_error(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.inject_error("status", -32099, "boom")
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "status", "id": 12}
        )
        error = response.get("error")
        assert isinstance(error, dict), "Injected error should return error dict"
        assert error.get("code") == -32099, "Injected error code should be returned"
        assert error.get("message") == "boom", "Injected error message should be returned"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_parse_error(tmp_path: Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await _wait_for_socket(socket_path)
        async with await anyio.connect_unix(str(socket_path)) as conn:
            await conn.send(b"not valid json\n")
            response_line = await conn.receive(4096)
        response = cast("dict[str, object]", json.loads(response_line.decode()))
        error = response.get("error")
        assert isinstance(error, dict), "Parse error should return error dict"
        assert error.get("code") == -32700, "Invalid JSON should return parse error"
    finally:
        await server.stop()


def _helper_rescue_server(server: FakeRpcServer, failures: list[str]) -> None:
    failures.append("the watchdog had to make the server's sockets ready")
    # Use the actual owned sockets, even if a defect skips close_connections or its wake.
    for conn in tuple(server._connections):
        raw = conn.extra(anyio.abc.SocketAttribute.raw_socket)
        if raw.fileno() != -1:
            raw.shutdown(socket.SHUT_RDWR)
    if server._wake is not None:
        server._wake.set()


@contextlib.contextmanager
def _helper_watchdog(server: FakeRpcServer) -> Iterator[None]:
    failures = list[str]()
    handle = asyncio.get_running_loop().call_later(8, _helper_rescue_server, server, failures)
    try:
        yield
    finally:
        handle.cancel()
        assert failures == [], failures


@pytest.mark.anyio
async def test_a_held_reply_is_written_in_the_releasers_loop_turn(tmp_path: Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                server.hold_reply("status")
                path = tmp_path / "held.sock"
                await server.start(path)
                async with await unix_socket.connect_unix(path) as conn:
                    await conn.send(b'{"jsonrpc":"2.0","method":"status","id":1}\n')
                    await server.wait_for_request("status")
                    raw = conn.extra(anyio.abc.SocketAttribute.raw_socket)
                    with pytest.raises(BlockingIOError):
                        raw.recv(4096, socket.MSG_PEEK)
                    assert server.release_held() == 1, "one reply must be written synchronously"
                    queued = raw.recv(4096, socket.MSG_PEEK)
                    assert json.loads(queued)["id"] == 1, "the reply must already be on the socket"
                    assert await conn.receive() == queued, "release must write the complete reply"
                    assert server.release_held() == 0, (
                        "the released reply must not be written twice"
                    )
                await server.stop()
    waits.assert_clean()


@pytest.mark.anyio
async def test_wait_for_request_returns_once_the_request_arrived(tmp_path: Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                server.hold_reply("status")
                path = tmp_path / "arrival.sock"
                await server.start(path)
                async with (
                    await unix_socket.connect_unix(path) as first,
                    await unix_socket.connect_unix(path) as second,
                ):
                    waiter = asyncio.create_task(server.wait_for_request("status", count=2))
                    await anyio.wait_all_tasks_blocked()
                    assert not waiter.done(), "the arrival wait must not return before any request"
                    before = time.monotonic()
                    await first.send(b'{"jsonrpc":"2.0","method":"status","id":1}\n')
                    await server.wait_for_request("status")
                    assert not waiter.done(), "one arrival must not satisfy count=2"
                    await second.send(b'{"jsonrpc":"2.0","method":"status","id":2}\n')
                    await waiter
                    after = time.monotonic()
                    times = server.request_times("status")
                    assert len(times) == 2 and before <= times[0] <= times[1] <= after, times
                    assert server.request_times("absent") == [], "an unseen method has no arrivals"
                    times.clear()
                    assert len(server.request_times("status")) == 2, "times must be a snapshot"
                    assert server.release_held() == 2, "both waiters return before the held replies"
                    await first.receive()
                    await second.receive()
                await server.stop()
    waits.assert_clean()


@pytest.mark.anyio
async def test_close_connections_gives_a_waiting_client_an_end_of_stream(tmp_path: Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                server.hold_reply("status")
                path = tmp_path / "close.sock"
                await server.start(path)
                client = rpc_client_impl.RpcPivotClient()
                await client.connect(path)
                call = asyncio.create_task(client.status())
                try:
                    await server.wait_for_request("status")
                    server.close_connections()
                    with pytest.raises(anyio.EndOfStream):
                        await call
                finally:
                    await client.disconnect()
                assert path.is_socket(), "closing connections must leave the listener running"
                assert (await _send_request(path, {"jsonrpc": "2.0", "method": "cancel", "id": 2}))[
                    "result"
                ] == "accepted", "the listener must accept a new client"
                await server.stop()
    waits.assert_clean()


async def _helper_stop_scenario(
    server: FakeRpcServer, path: Path, mode: str, waits: socket_waits.SocketWaits
) -> None:
    await server.start(path)
    match mode:
        case "listener":
            await anyio.wait_all_tasks_blocked()
        case "receive" | "held" | "send" | "queued":
            async with await unix_socket.connect_unix(path) as conn:
                match mode:
                    case "receive":
                        await conn.send(b'{"jsonrpc":"2.0","method":"status","id":1}\n')
                        await conn.receive()
                        await anyio.wait_all_tasks_blocked()
                    case "held":
                        server.hold_reply("status")
                        await conn.send(b'{"jsonrpc":"2.0","method":"status","id":1}\n')
                        await server.wait_for_request("status")
                    case "send":
                        server.set_diff_result("large", {"payload": "x" * 900_000})
                        await conn.send(
                            b'{"jsonrpc":"2.0","method":"diff_output","params":{"path":"large"},"id":1}\n'
                        )
                        await server.wait_for_request("diff_output")
                        await anyio.wait_all_tasks_blocked()
                    case "queued":
                        pass
                started = time.monotonic()
                await server.stop()
                assert time.monotonic() - started < 1, (
                    "socket waits must end before the 2 s backstop"
                )
                if mode == "send":
                    sends = [
                        ending
                        for ending in waits.endings
                        if ending["op"] == "send" and ending["stream"] is not conn
                    ]
                    assert len(sends) == 1, "the server must actually have waited on its send"
                    assert sends[0]["outcome"] == socket_waits.Outcome.BROKEN_RESOURCE, sends
                    assert isinstance(sends[0]["cause"], BrokenPipeError), sends
                with pytest.raises(anyio.EndOfStream):
                    while True:
                        await conn.receive()
                return
        case _:
            raise AssertionError(mode)
    await server.stop()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("listener", id="accept"),
        pytest.param("receive", id="receive"),
        pytest.param("held", id="held-reply"),
        pytest.param("send", id="send-buffer-full"),
        pytest.param("queued", id="connection-queued-at-stop"),
    ],
)
async def test_stop_cancels_no_wait_on_a_socket(tmp_path: Path, mode: str) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "stop.sock"
                await _helper_stop_scenario(server, path, mode, waits)
                assert not path.exists(), "stop must remove the socket path"
                await server.stop()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_ends_a_reply_delayed_by_delay_reply(tmp_path: Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                server.delay_reply("status", 60)
                path = tmp_path / "delay.sock"
                await server.start(path)
                client = rpc_client_impl.RpcPivotClient()
                await client.connect(path)
                call = asyncio.create_task(client.status())
                try:
                    await server.wait_for_request("status")
                    before = time.monotonic()
                    await server.stop()
                    assert time.monotonic() - before < 1, (
                        "stop must cancel the delay, not wait 60 s"
                    )
                    with pytest.raises(anyio.EndOfStream):
                        await call
                finally:
                    await client.disconnect()
    waits.assert_clean()


@contextlib.contextmanager
def _helper_descriptor_pressure() -> Iterator[None]:
    original = resource.getrlimit(resource.RLIMIT_NOFILE)
    highest = max(int(path.name) for path in pathlib.Path("/dev/fd").iterdir())
    fillers = list[int]()
    try:
        soft = highest + 16
        if original[0] != resource.RLIM_INFINITY:
            soft = min(original[0], soft)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, original[1]))
        for _ in range(256):
            try:
                fillers.append(os.open(os.devnull, os.O_RDONLY))
            except OSError as error:
                assert error.errno == errno.EMFILE, "descriptor pressure failed for another reason"
                break
        else:
            pytest.fail("256 owned fillers did not exhaust the lowered descriptor limit")
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, original)
        for descriptor in fillers:
            os.close(descriptor)


def _helper_queued_client(path: Path, clients: list[socket.socket], with_request: bool) -> None:
    client = socket.socket(socket.AF_UNIX)
    clients.append(client)
    client.setblocking(False)
    with unix_socket._address(path) as address:
        client.connect(address)
    if with_request:
        client.sendall(b'{"jsonrpc":"2.0","method":"status","id":1}\n')


async def _helper_raw_eof(raw: socket.socket) -> bytes:
    received = bytearray()
    while True:
        try:
            chunk = raw.recv(65536)
        except BlockingIOError:
            await anyio.sleep(0.001)
            continue
        except ConnectionResetError as error:
            pytest.fail(f"the queued connection was reset instead of ended by EOF: {error!r}")
        if not chunk:
            return bytes(received)
        received.extend(chunk)


def _helper_refill_accept(
    original: Callable[[socket.socket], tuple[socket.socket, object]],
    listener_fd: int,
    path: Path,
    candidates: list[socket.socket],
    attempts: list[int],
    raw: socket.socket,
) -> tuple[socket.socket, object]:
    accepted = original(raw)
    if raw.fileno() == listener_fd and len(attempts) < len(candidates):
        # At most four connections, placed exactly where another process could refill the queue.
        candidate = candidates[len(attempts)]
        with unix_socket._address(path) as address:
            attempts.append(candidate.connect_ex(address))
    return accepted


@pytest.mark.anyio
@pytest.mark.parametrize(
    "with_request", [pytest.param(False, id="silent"), pytest.param(True, id="with_a_request")]
)
async def test_queued_clients_read_eof_under_descriptor_pressure(
    tmp_path: Path, with_request: bool
) -> None:
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "pressure.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    for _ in range(3):
                        _helper_queued_client(path, clients, with_request)
                    with _helper_descriptor_pressure():
                        started = time.monotonic()
                        await server.stop()
                        assert time.monotonic() - started < 2, "descriptor pressure delayed stop"
                        for client in clients:
                            assert await _helper_raw_eof(client) == b"", (
                                "a queued client received a reply"
                            )
                    assert not path.exists(), "stop left the listener published"
                finally:
                    for client in clients:
                        client.close()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_withdraws_the_path_before_clients_can_replenish_the_backlog(
    tmp_path: Path, mocker: pytest_mock.MockerFixture
) -> None:
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "refill.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    _helper_queued_client(path, clients, True)
                    candidates = [socket.socket(socket.AF_UNIX) for _ in range(4)]
                    clients.extend(candidates)
                    for candidate in candidates:
                        candidate.setblocking(False)
                    listener = server._listener
                    assert listener is not None, "the ready server has no listener"
                    raw_listener = listener.extra(anyio.abc.SocketAttribute.raw_socket)
                    attempts = list[int]()
                    mocker.patch.object(
                        socket.socket,
                        "accept",
                        autospec=True,
                        side_effect=functools.partial(
                            _helper_refill_accept,
                            socket.socket.accept,
                            raw_listener.fileno(),
                            path,
                            candidates,
                            attempts,
                        ),
                    )
                    started = time.monotonic()
                    await server.stop()
                    assert time.monotonic() - started < 2, "replenishment delayed stop"
                    assert await _helper_raw_eof(clients[0]) == b"", (
                        "the queued request did not end by EOF"
                    )
                    assert attempts == [errno.ENOENT], (
                        f"a client could replenish the backlog during the serial drain: {attempts!r}"
                    )
                finally:
                    for client in clients:
                        client.close()
    waits.assert_clean()


def _helper_open_reserve(opened: list[BinaryIO], path: str, mode: Literal["rb"]) -> BinaryIO:
    stream = builtins.open(path, mode)  # noqa: SIM115 - the server owns and closes this file
    opened.append(stream)
    return stream


@pytest.mark.anyio
@pytest.mark.parametrize(
    "replacement",
    [
        pytest.param("absent", id="path-absent"),
        pytest.param("socket", id="replacement-socket"),
        pytest.param("symlink", id="replacement-symlink"),
    ],
)
async def test_stop_preserves_a_replacement_and_drains_only_its_old_listener(
    tmp_path: Path, replacement: str
) -> None:
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with fake_server.FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "old.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    _helper_queued_client(path, clients, True)
                    path.unlink()
                    with socket.socket(socket.AF_UNIX) as newer:
                        newer.settimeout(1)
                        target = path if replacement == "socket" else tmp_path / "new.sock"
                        with unix_socket._address(target) as address:
                            newer.bind(address)
                        newer.listen()
                        if replacement == "symlink":
                            path.symlink_to(target)
                        identity = None if replacement == "absent" else path.lstat()
                        started = time.monotonic()
                        await server.stop()
                        assert time.monotonic() - started < 2, "a changed pathname delayed stop"
                        assert await _helper_raw_eof(clients[0]) == b"", (
                            "the old backlog did not read EOF"
                        )
                        if identity is None:
                            assert not path.exists(), "stop recreated an absent path"
                        else:
                            current = path.lstat()
                            assert (current.st_dev, current.st_ino) == (
                                identity.st_dev,
                                identity.st_ino,
                            ), "stop removed or replaced the newer socket path"
                            with socket.socket(socket.AF_UNIX) as probe:
                                probe.settimeout(1)
                                with unix_socket._address(path) as address:
                                    probe.connect(address)
                                accepted, _ = newer.accept()
                                accepted.close()
                finally:
                    for client in clients:
                        client.close()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_without_queued_clients_closes_the_reserved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = list[BinaryIO]()
    monkeypatch.setattr(
        fake_server, "open", functools.partial(_helper_open_reserve, opened), raising=False
    )
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with fake_server.FakeRpcServer() as server:
            with _helper_watchdog(server):
                await server.start(tmp_path / "empty.sock")
                assert len(opened) == 1 and not opened[0].closed, "serving must own one reserve"
                listener = server._listener
                assert listener is not None, "the ready server has no listener"
                raw_listener = listener.extra(anyio.abc.SocketAttribute.raw_socket)
                reserved = os.fstat(opened[0].fileno())
                listening = os.fstat(raw_listener.fileno())
                assert (reserved.st_dev, reserved.st_ino) != (listening.st_dev, listening.st_ino), (
                    "the reserve must own a separate file, not alias the listener"
                )
                await server.stop()
                assert opened[0].closed, "an empty backlog leaked the reserved file"
    waits.assert_clean()


@pytest.mark.anyio
async def test_reserve_allocation_failure_does_not_publish_a_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: pytest_mock.MockerFixture
) -> None:
    failure = OSError(errno.EMFILE, "reserve allocation failed")
    monkeypatch.setattr(
        fake_server,
        "open",
        mocker.create_autospec(builtins.open, side_effect=failure),
        raising=False,
    )
    path = tmp_path / "failed.sock"
    with anyio.fail_after(10):
        async with fake_server.FakeRpcServer() as server:
            with pytest.raises(OSError) as raised:
                await server.start(path)
    assert raised.value is failure, "startup replaced the reserve allocation error"
    assert not path.exists(), "failed startup published a socket path"


def _helper_refuse_task(failure: OSError, coroutine: Coroutine[object, object, None]) -> NoReturn:
    coroutine.close()
    raise failure


@pytest.mark.anyio
@pytest.mark.parametrize(
    "failure_step",
    [pytest.param("bind", id="bind"), pytest.param("task", id="task-creation")],
)
async def test_startup_failure_closes_the_reserved_file_and_preserves_the_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    failure_step: str,
) -> None:
    opened = list[BinaryIO]()
    monkeypatch.setattr(
        fake_server, "open", functools.partial(_helper_open_reserve, opened), raising=False
    )
    failure = OSError(errno.EACCES, "startup failed")
    if failure_step == "bind":
        mocker.patch.object(unix_socket, "create_unix_listener", autospec=True, side_effect=failure)
    else:
        mocker.patch.object(
            asyncio,
            "create_task",
            autospec=True,
            side_effect=functools.partial(_helper_refuse_task, failure),
        )
    path = tmp_path / "failed.sock"
    with anyio.fail_after(10):
        async with fake_server.FakeRpcServer() as server:
            with pytest.raises(OSError) as raised:
                await server.start(path)
    assert raised.value is failure, "startup replaced its original error"
    assert len(opened) == 1 and opened[0].closed, "failed startup leaked its reserve"
    assert not path.exists(), "failed startup left its socket path"
