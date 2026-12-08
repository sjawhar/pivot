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
import socket
import time
from typing import TYPE_CHECKING, BinaryIO, Literal, NoReturn, cast

import anyio
import anyio.abc
import pytest

import pivot_tui_rpc_test_helpers as rpc_helpers
from pivot_tui import rpc_client_impl, unix_socket
from pivot_tui.testing import FakeRpcServer, fake_server, socket_waits

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator

    import pytest_mock


async def _send_request(socket_path: pathlib.Path, request: dict[str, object]) -> dict[str, object]:
    async with await anyio.connect_unix(str(socket_path)) as conn:
        await conn.send(json.dumps(request).encode() + b"\n")
        response_line = await conn.receive(4096)
    return cast("dict[str, object]", json.loads(response_line.decode()))


@pytest.mark.anyio
async def test_fake_rpc_server_run_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "run", "id": 1}
        )
        assert response.get("result") == "accepted", "Run should return accepted"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_cancel_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "cancel", "id": 2}
        )
        assert response.get("result") == "accepted", "Cancel should return accepted"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_status_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_status("active", running=["train"], pending=["eval"])
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_stages_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_stages(["train", "eval"])
    server.set_templates({"demo/cut": []})
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_stage_info_known_stage(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_stage_info(
        "train",
        deps=[{"producer": "input", "key": None}],
        outs=[{"producer": "train", "key": None}],
    )
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_stage_info_unknown_stage(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_explain_method(tmp_path: pathlib.Path) -> None:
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
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_events_since_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.inject_event({"type": "stage_started", "stage": "train", "index": 0, "total": 1})
    server.inject_event({"type": "stage_completed", "stage": "train", "index": 0, "total": 1})
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_commit_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.set_commit_result(["train"], failed=["eval"])
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "commit", "id": 9}
        )
        assert response.get("result") == {"committed": ["train"], "failed": ["eval"]}, (
            "Commit should return configured result"
        )
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_set_on_error_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_unknown_method(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
        response: dict[str, object] = await _send_request(
            socket_path, {"jsonrpc": "2.0", "method": "unknown", "id": 11}
        )
        error = response.get("error")
        assert isinstance(error, dict), "Unknown method should return error dict"
        assert error.get("code") == -32601, "Unknown method should return method not found"
    finally:
        await server.stop()


@pytest.mark.anyio
async def test_fake_rpc_server_injected_error(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    server.inject_error("status", -32099, "boom")
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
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
async def test_fake_rpc_server_parse_error(tmp_path: pathlib.Path) -> None:
    socket_path = tmp_path / "fake.sock"
    server = FakeRpcServer()
    await server.start(socket_path)
    try:
        await rpc_helpers.wait_for_socket(socket_path)
        async with await anyio.connect_unix(str(socket_path)) as conn:
            await conn.send(b"not valid json\n")
            response_line = await conn.receive(4096)
        response = cast("dict[str, object]", json.loads(response_line.decode()))
        error = response.get("error")
        assert isinstance(error, dict), "Parse error should return error dict"
        assert error.get("code") == -32700, "Invalid JSON should return parse error"
    finally:
        await server.stop()


_STATUS_REQUEST = b'{"jsonrpc":"2.0","method":"status","id":1}\n'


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
async def test_a_held_reply_is_written_in_the_releasers_loop_turn(tmp_path: pathlib.Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                server.hold_reply("status")
                path = tmp_path / "held.sock"
                await server.start(path)
                async with await unix_socket.connect_unix(path) as conn:
                    await conn.send(_STATUS_REQUEST)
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
async def test_wait_for_request_returns_once_the_request_arrived(tmp_path: pathlib.Path) -> None:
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
                    await first.send(_STATUS_REQUEST)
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
async def test_close_connections_gives_a_waiting_client_an_end_of_stream(
    tmp_path: pathlib.Path,
) -> None:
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


async def _helper_stop_within_1_s(server: FakeRpcServer) -> None:
    started = time.monotonic()
    await server.stop()
    assert time.monotonic() - started < 1, "socket waits must end before the 2 s backstop"


async def _helper_read_to_eof(conn: anyio.abc.SocketStream) -> None:
    with pytest.raises(anyio.EndOfStream):
        while True:
            await conn.receive()


@pytest.mark.anyio
async def test_stop_cancels_no_wait_in_accept(tmp_path: pathlib.Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "stop.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                await server.stop()
                assert not path.exists(), "stop must remove the socket path"
                await server.stop()
    waits.assert_clean()


async def _helper_wait_in_receive(_server: FakeRpcServer, conn: anyio.abc.SocketStream) -> None:
    await conn.send(_STATUS_REQUEST)
    await conn.receive()
    await anyio.wait_all_tasks_blocked()


async def _helper_wait_on_a_held_reply(server: FakeRpcServer, conn: anyio.abc.SocketStream) -> None:
    server.hold_reply("status")
    await conn.send(_STATUS_REQUEST)
    await server.wait_for_request("status")


async def _helper_stop_at_once(_server: FakeRpcServer, _conn: anyio.abc.SocketStream) -> None:
    """Stop right after the connect, which the server may not have accepted yet."""


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_helper_wait_in_receive, id="receive"),
        pytest.param(_helper_wait_on_a_held_reply, id="held-reply"),
        pytest.param(_helper_stop_at_once, id="connection-queued-at-stop"),
    ],
)
async def test_stop_cancels_no_wait_on_a_socket(
    tmp_path: pathlib.Path,
    arrange: Callable[[FakeRpcServer, anyio.abc.SocketStream], Awaitable[None]],
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "stop.sock"
                await server.start(path)
                async with await unix_socket.connect_unix(path) as conn:
                    await arrange(server, conn)
                    await _helper_stop_within_1_s(server)
                    await _helper_read_to_eof(conn)
                assert not path.exists(), "stop must remove the socket path"
                await server.stop()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_ends_a_send_waiting_on_a_full_buffer_by_a_broken_pipe(
    tmp_path: pathlib.Path,
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "stop.sock"
                await server.start(path)
                async with await unix_socket.connect_unix(path) as conn:
                    server.set_diff_result("large", {"payload": "x" * 900_000})
                    await conn.send(
                        b'{"jsonrpc":"2.0","method":"diff_output","params":{"path":"large"},"id":1}\n'
                    )
                    await server.wait_for_request("diff_output")
                    await anyio.wait_all_tasks_blocked()
                    await _helper_stop_within_1_s(server)
                    sends = [
                        ending
                        for ending in waits.endings
                        if ending["op"] == "send" and ending["stream"] is not conn
                    ]
                    assert len(sends) == 1, "the server must actually have waited on its send"
                    assert sends[0]["outcome"] == socket_waits.Outcome.BROKEN_RESOURCE, sends
                    assert isinstance(sends[0]["cause"], BrokenPipeError), sends
                    await _helper_read_to_eof(conn)
                assert not path.exists(), "stop must remove the socket path"
                await server.stop()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_ends_a_reply_delayed_by_delay_reply(tmp_path: pathlib.Path) -> None:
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


def _helper_queued_client(path: pathlib.Path, clients: list[socket.socket]) -> None:
    client = socket.socket(socket.AF_UNIX)
    clients.append(client)
    client.setblocking(False)
    with unix_socket._address(path) as address:
        client.connect(address)
    client.sendall(_STATUS_REQUEST)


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
    path: pathlib.Path,
    candidates: list[socket.socket],
    attempts: list[int],
    raw: socket.socket,
    *,
    delay: float = 0,
) -> tuple[socket.socket, object]:
    accepted = original(raw)
    if raw.fileno() == listener_fd and len(attempts) < len(candidates):
        # Replenishment never exceeds the preallocated test candidates.
        candidate = candidates[len(attempts)]
        with unix_socket._address(path) as address:
            attempts.append(candidate.connect_ex(address))
        time.sleep(delay)
    return accepted


# Work-limit cases inject a small drain limit; the listener keeps its real backlog.
_INJECTED_DRAIN_LIMIT = 8
# A refill fixture stops on its own after this many connections, so an unbounded drain cannot
# hang the test. At 0.03 s each, 70 refills outlast the 2 s end bound.
_REFILLS = 70
_REFILL_DELAY = 0.03
# Far below the listener's queue capacity, so every nonblocking connect queues.
_LARGE_BACKLOG = 100


def _helper_hard_link(path: pathlib.Path) -> pathlib.Path:
    """Hard-link the bound socket; return the link, which still reaches the listener."""
    linked = path.with_name("linked.sock")
    os.link(path, linked)
    return linked


def _helper_rename_behind_a_symlink(path: pathlib.Path) -> pathlib.Path:
    """Move the bound socket behind a symlink at its path, which still reaches the listener."""
    moved = path.with_name("moved.sock")
    path.rename(moved)
    path.symlink_to(moved)
    return path


@pytest.mark.anyio
async def test_stop_withdraws_the_path_before_clients_can_replenish_the_backlog(
    tmp_path: pathlib.Path, mocker: pytest_mock.MockerFixture
) -> None:
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "refill.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    _helper_queued_client(path, clients)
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


def _helper_listen_at(newer: socket.socket, target: pathlib.Path) -> None:
    with unix_socket._address(target) as address:
        newer.bind(address)
    newer.listen()


def _helper_path_stays_absent(path: pathlib.Path) -> None:
    assert not path.exists(), "stop recreated an absent path"


def _helper_replacement_kept(
    path: pathlib.Path, newer: socket.socket, identity: os.stat_result
) -> None:
    current = path.lstat()
    assert (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino), (
        "stop removed or replaced the newer socket path"
    )
    with socket.socket(socket.AF_UNIX) as probe:
        probe.settimeout(1)
        with unix_socket._address(path) as address:
            probe.connect(address)
        accepted, _ = newer.accept()
        accepted.close()


def _helper_leave_the_path_absent(path: pathlib.Path, newer: socket.socket) -> Callable[[], None]:
    _helper_listen_at(newer, path.with_name("new.sock"))
    return functools.partial(_helper_path_stays_absent, path)


def _helper_replace_with_a_socket(path: pathlib.Path, newer: socket.socket) -> Callable[[], None]:
    _helper_listen_at(newer, path)
    return functools.partial(_helper_replacement_kept, path, newer, path.lstat())


def _helper_replace_with_a_symlink(path: pathlib.Path, newer: socket.socket) -> Callable[[], None]:
    target = path.with_name("new.sock")
    _helper_listen_at(newer, target)
    path.symlink_to(target)
    return functools.partial(_helper_replacement_kept, path, newer, path.lstat())


@pytest.mark.anyio
@pytest.mark.parametrize(
    "replace",
    [
        pytest.param(_helper_leave_the_path_absent, id="path-absent"),
        pytest.param(_helper_replace_with_a_socket, id="replacement-socket"),
        pytest.param(_helper_replace_with_a_symlink, id="replacement-symlink"),
    ],
)
async def test_stop_preserves_a_replacement_and_drains_only_its_old_listener(
    tmp_path: pathlib.Path,
    replace: Callable[[pathlib.Path, socket.socket], Callable[[], None]],
) -> None:
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with fake_server.FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "old.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    _helper_queued_client(path, clients)
                    path.unlink()
                    with socket.socket(socket.AF_UNIX) as newer:
                        newer.settimeout(1)
                        observe = replace(path, newer)
                        started = time.monotonic()
                        await server.stop()
                        assert time.monotonic() - started < 2, "a changed pathname delayed stop"
                        assert await _helper_raw_eof(clients[0]) == b"", (
                            "the old backlog did not read EOF"
                        )
                        observe()
                finally:
                    for client in clients:
                        client.close()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_without_queued_clients_closes_the_reserved_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: pytest_mock.MockerFixture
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


def _helper_fail_the_bind(mocker: pytest_mock.MockerFixture, failure: OSError) -> None:
    mocker.patch.object(unix_socket, "create_unix_listener", autospec=True, side_effect=failure)


def _helper_fail_the_task_creation(mocker: pytest_mock.MockerFixture, failure: OSError) -> None:
    mocker.patch.object(
        asyncio,
        "create_task",
        autospec=True,
        side_effect=functools.partial(_helper_refuse_task, failure),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "inject",
    [
        pytest.param(_helper_fail_the_bind, id="bind"),
        pytest.param(_helper_fail_the_task_creation, id="task-creation"),
    ],
)
async def test_startup_failure_closes_the_reserved_file_and_preserves_the_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    inject: Callable[[pytest_mock.MockerFixture, OSError], None],
) -> None:
    opened = list[BinaryIO]()
    monkeypatch.setattr(
        fake_server, "open", functools.partial(_helper_open_reserve, opened), raising=False
    )
    failure = OSError(errno.EACCES, "startup failed")
    inject(mocker, failure)
    path = tmp_path / "failed.sock"
    with anyio.fail_after(10):
        async with fake_server.FakeRpcServer() as server:
            with pytest.raises(OSError) as raised:
                await server.start(path)
    assert raised.value is failure, "startup replaced its original error"
    assert len(opened) == 1 and opened[0].closed, "failed startup leaked its reserve"
    assert not path.exists(), "failed startup left its socket path"


def _helper_fail_unlink(
    original: Callable[..., None],
    target: pathlib.Path,
    failure: OSError,
    path: pathlib.Path,
    *,
    missing_ok: bool = False,
) -> None:
    if path == target:
        raise failure
    original(path, missing_ok=missing_ok)


def _helper_fail_lstat(
    original: Callable[[pathlib.Path], os.stat_result],
    target: pathlib.Path,
    failure: OSError,
    path: pathlib.Path,
) -> os.stat_result:
    if path == target:
        raise failure
    return original(path)


def _helper_fail_cleanup_accept(
    original: Callable[[socket.socket], tuple[socket.socket, object]],
    listener_fd: int,
    path: pathlib.Path,
    failure: OSError,
    raw: socket.socket,
) -> tuple[socket.socket, object]:
    if raw.fileno() == listener_fd and not path.exists():
        raise failure
    return original(raw)


def _helper_fail_path_lookup(
    mocker: pytest_mock.MockerFixture,
    _listening: socket.socket,
    path: pathlib.Path,
    failure: OSError,
) -> None:
    mocker.patch.object(
        pathlib.Path,
        "lstat",
        autospec=True,
        side_effect=functools.partial(_helper_fail_lstat, pathlib.Path.lstat, path, failure),
    )


def _helper_fail_path_withdrawal(
    mocker: pytest_mock.MockerFixture,
    _listening: socket.socket,
    path: pathlib.Path,
    failure: OSError,
) -> None:
    mocker.patch.object(
        pathlib.Path,
        "unlink",
        autospec=True,
        side_effect=functools.partial(_helper_fail_unlink, pathlib.Path.unlink, path, failure),
    )


def _helper_fail_cleanup_accepts(
    mocker: pytest_mock.MockerFixture,
    listening: socket.socket,
    path: pathlib.Path,
    failure: OSError,
) -> None:
    mocker.patch.object(
        socket.socket,
        "accept",
        autospec=True,
        side_effect=functools.partial(
            _helper_fail_cleanup_accept, socket.socket.accept, listening.fileno(), path, failure
        ),
    )


async def _helper_raw_closed(raw: socket.socket) -> None:
    while True:
        try:
            chunk = raw.recv(65536)
        except BlockingIOError:
            await anyio.sleep(0.001)
            continue
        except ConnectionResetError:
            return
        if not chunk:
            return


async def _helper_drained_by_eof(raw: socket.socket) -> None:
    assert await _helper_raw_eof(raw) == b"", "a drained client was reset"


async def _helper_context_end(server: FakeRpcServer, trigger: anyio.Event) -> None:
    async with server:
        await trigger.wait()
        raise RuntimeError("original context failure")


type _End = Callable[[], Awaitable[None]]
type _EndContext = Callable[[FakeRpcServer], contextlib.AbstractAsyncContextManager[_End]]


@contextlib.asynccontextmanager
async def _helper_end_by_stop(server: FakeRpcServer) -> AsyncIterator[_End]:
    yield server.stop


async def _helper_raise_in_the_context(trigger: anyio.Event, end: asyncio.Task[None]) -> None:
    trigger.set()
    with pytest.raises(RuntimeError, match="original context failure"):
        await end


async def _helper_cancel_the_context(_trigger: anyio.Event, end: asyncio.Task[None]) -> None:
    end.cancel()
    with pytest.raises(asyncio.CancelledError):
        await end


@contextlib.asynccontextmanager
async def _helper_end_inside_the_context(
    finish: Callable[[anyio.Event, asyncio.Task[None]], Awaitable[None]], server: FakeRpcServer
) -> AsyncIterator[_End]:
    trigger = anyio.Event()
    end = asyncio.create_task(_helper_context_end(server, trigger))
    await anyio.wait_all_tasks_blocked()
    try:
        yield functools.partial(finish, trigger, end)
    finally:
        trigger.set()
        await asyncio.gather(end, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("code", "inject", "observe_queued", "path_remains"),
    [
        pytest.param(
            errno.EACCES,
            _helper_fail_path_lookup,
            _helper_drained_by_eof,
            True,
            id="path-lookup",
        ),
        pytest.param(
            errno.EACCES,
            _helper_fail_path_withdrawal,
            _helper_drained_by_eof,
            True,
            id="path-withdrawal",
        ),
        pytest.param(
            errno.EMFILE,
            _helper_fail_cleanup_accepts,
            _helper_raw_closed,
            False,
            id="accept-emfile",
        ),
        pytest.param(
            errno.ENFILE,
            _helper_fail_cleanup_accepts,
            _helper_raw_closed,
            False,
            id="accept-enfile",
        ),
        pytest.param(
            errno.EIO,
            _helper_fail_cleanup_accepts,
            _helper_raw_closed,
            False,
            id="accept-other-oserror",
        ),
    ],
)
@pytest.mark.parametrize(
    "end_context",
    [
        pytest.param(_helper_end_by_stop, id="normal-end"),
        pytest.param(
            functools.partial(_helper_end_inside_the_context, _helper_raise_in_the_context),
            id="existing-exception",
        ),
        pytest.param(
            functools.partial(_helper_end_inside_the_context, _helper_cancel_the_context),
            id="existing-cancellation",
        ),
    ],
)
async def test_cleanup_errors_keep_the_original_end_and_warn_once(
    tmp_path: pathlib.Path,
    mocker: pytest_mock.MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    code: int,
    inject: Callable[[pytest_mock.MockerFixture, socket.socket, pathlib.Path, OSError], None],
    observe_queued: Callable[[socket.socket], Awaitable[None]],
    path_remains: bool,
    end_context: _EndContext,
) -> None:
    clients = list[socket.socket]()
    opened = list[BinaryIO]()
    monkeypatch.setattr(
        fake_server, "open", functools.partial(_helper_open_reserve, opened), raising=False
    )
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "errors.sock"
                await server.start(path)
                listener = server._listener
                assert listener is not None, "a ready server must own its listener"
                listening = listener.extra(anyio.abc.SocketAttribute.raw_socket)
                async with await unix_socket.connect_unix(path) as active:
                    await active.send(_STATUS_REQUEST)
                    await active.receive()
                    await anyio.wait_all_tasks_blocked()
                    async with end_context(server) as end:
                        try:
                            for _ in range(3):
                                _helper_queued_client(path, clients)
                            failure = OSError(code, "injected cleanup failure")
                            inject(mocker, listening, path, failure)
                            started = time.monotonic()
                            await end()
                            assert time.monotonic() - started < 2, "cleanup exceeded the end bound"
                            with pytest.raises(anyio.EndOfStream):
                                await active.receive()
                            for client in clients:
                                await observe_queued(client)
                            assert len(opened) == 1 and opened[0].closed, (
                                "cleanup leaked the reserve"
                            )
                            assert listening.fileno() == -1, "cleanup leaked the listener"
                            warnings = [r for r in caplog.records if r.levelname == "WARNING"]
                            assert len(warnings) == 1, "cleanup must warn once, not per client"
                            assert "injected cleanup failure" in warnings[0].getMessage()
                            assert path.exists() == path_remains
                        finally:
                            for client in clients:
                                client.close()
    waits.assert_clean()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("count", "delay", "drained", "accepted"),
    [
        pytest.param(
            _INJECTED_DRAIN_LIMIT - 1,
            0,
            _INJECTED_DRAIN_LIMIT - 1,
            _INJECTED_DRAIN_LIMIT,
            id="limit-minus-1",
        ),
        pytest.param(
            _INJECTED_DRAIN_LIMIT,
            0,
            _INJECTED_DRAIN_LIMIT,
            _INJECTED_DRAIN_LIMIT,
            id="limit",
        ),
        pytest.param(
            _INJECTED_DRAIN_LIMIT + 1,
            0,
            _INJECTED_DRAIN_LIMIT,
            _INJECTED_DRAIN_LIMIT,
            id="limit-plus-1",
        ),
        pytest.param(4, 0.3, 1, 1, id="time-limit"),
    ],
)
async def test_failed_withdrawal_bounds_a_finitely_replenished_backlog(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    caplog: pytest.LogCaptureFixture,
    count: int,
    delay: float,
    drained: int,
    accepted: int,
) -> None:
    monkeypatch.setattr(unix_socket, "_DRAIN_LIMIT", _INJECTED_DRAIN_LIMIT)
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "finite.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    _helper_queued_client(path, clients)
                    candidates = [socket.socket(socket.AF_UNIX) for _ in range(count - 1)]
                    clients.extend(candidates)
                    for candidate in candidates:
                        candidate.setblocking(False)
                    listener = server._listener
                    assert listener is not None
                    raw = listener.extra(anyio.abc.SocketAttribute.raw_socket)
                    attempts = list[int]()
                    failure = OSError(errno.EACCES, "injected withdrawal failure")
                    mocker.patch.object(
                        pathlib.Path,
                        "unlink",
                        autospec=True,
                        side_effect=functools.partial(
                            _helper_fail_unlink, pathlib.Path.unlink, path, failure
                        ),
                    )
                    accepts = mocker.patch.object(
                        socket.socket,
                        "accept",
                        autospec=True,
                        side_effect=functools.partial(
                            _helper_refill_accept,
                            socket.socket.accept,
                            raw.fileno(),
                            path,
                            candidates,
                            attempts,
                            delay=delay,
                        ),
                    )
                    started = time.monotonic()
                    await server.stop()
                    assert time.monotonic() - started < 2, "finite replenishment delayed stop"
                    assert await _helper_raw_eof(clients[0]) == b""
                    assert attempts == [0] * min(count - 1, drained), (
                        "replenishment did not connect"
                    )
                    assert accepts.call_count == accepted, "drain exceeded its work or time limit"
                    for client in candidates[: drained - 1]:
                        assert await _helper_raw_eof(client) == b"", "an accepted client was reset"
                    for client in candidates[drained - 1 : len(attempts)]:
                        await _helper_raw_closed(client)
                    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1
                    assert path.exists(), "the withdrawal failure did not leave its pathname"
                finally:
                    for client in clients:
                        client.close()
    waits.assert_clean()


def _helper_own_path_withdrawn(path: pathlib.Path, _identity: os.stat_result) -> None:
    assert not path.exists(), "stop left its own pathname published"


def _helper_symlink_kept(path: pathlib.Path, identity: os.stat_result) -> None:
    current = path.lstat()
    assert (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino), (
        "stop removed the symlink that replaced its pathname"
    )


def _helper_drained_to_the_work_limit(drained: int) -> None:
    assert drained == _INJECTED_DRAIN_LIMIT, "the work limit did not end the drain"


def _helper_drained_until_the_deadline(_drained: int) -> None:
    """The deadline, not a count, ends this drain; the timing and refill checks observe it."""


def _helper_bound_by_the_work_limit(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    monkeypatch.setattr(unix_socket, "_DRAIN_LIMIT", _INJECTED_DRAIN_LIMIT)
    return _helper_drained_to_the_work_limit


def _helper_bound_by_the_deadline(_monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    return _helper_drained_until_the_deadline


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("second_path", "observe_path"),
    [
        pytest.param(_helper_hard_link, _helper_own_path_withdrawn, id="hard-link"),
        pytest.param(
            _helper_rename_behind_a_symlink, _helper_symlink_kept, id="renamed-behind-symlink"
        ),
    ],
)
@pytest.mark.parametrize(
    ("bound", "delay"),
    [
        pytest.param(_helper_bound_by_the_work_limit, 0, id="work-limit"),
        pytest.param(_helper_bound_by_the_deadline, _REFILL_DELAY, id="time-limit"),
    ],
)
async def test_stop_bounds_a_drain_that_another_path_refills(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    caplog: pytest.LogCaptureFixture,
    second_path: Callable[[pathlib.Path], pathlib.Path],
    observe_path: Callable[[pathlib.Path, os.stat_result], None],
    bound: Callable[[pytest.MonkeyPatch], Callable[[int], None]],
    delay: float,
) -> None:
    observe_drained = bound(monkeypatch)
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "aliased.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    _helper_queued_client(path, clients)
                    reach = second_path(path)
                    identity = path.lstat()
                    candidates = [socket.socket(socket.AF_UNIX) for _ in range(_REFILLS)]
                    clients.extend(candidates)
                    for candidate in candidates:
                        candidate.setblocking(False)
                    listener = server._listener
                    assert listener is not None, "the ready server has no listener"
                    raw = listener.extra(anyio.abc.SocketAttribute.raw_socket)
                    attempts = list[int]()
                    accepts = mocker.patch.object(
                        socket.socket,
                        "accept",
                        autospec=True,
                        side_effect=functools.partial(
                            _helper_refill_accept,
                            socket.socket.accept,
                            raw.fileno(),
                            reach,
                            candidates,
                            attempts,
                            delay=delay,
                        ),
                    )
                    started = time.monotonic()
                    await server.stop()
                    assert time.monotonic() - started < 2, "a refilled drain delayed stop"
                    drained = accepts.call_count
                    assert len(attempts) < len(candidates), (
                        "the drain ran until the test stopped refilling"
                    )
                    assert attempts == [0] * drained, (
                        "an accept did not refill through the second path"
                    )
                    observe_drained(drained)
                    assert await _helper_raw_eof(clients[0]) == b"", "an accepted client was reset"
                    for client in candidates[: drained - 1]:
                        assert await _helper_raw_eof(client) == b"", "an accepted client was reset"
                    await _helper_raw_closed(candidates[drained - 1])
                    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
                    assert len(warnings) == 1, f"a limited drain must warn once: {warnings!r}"
                    observe_path(path, identity)
                finally:
                    for client in clients:
                        client.close()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_ends_each_client_of_a_large_finite_backlog_by_eof(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    clients = list[socket.socket]()
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with FakeRpcServer() as server:
            with _helper_watchdog(server):
                path = tmp_path / "large.sock"
                await server.start(path)
                await anyio.wait_all_tasks_blocked()
                try:
                    for _ in range(_LARGE_BACKLOG):
                        _helper_queued_client(path, clients)
                    started = time.monotonic()
                    await server.stop()
                    assert time.monotonic() - started < 2, "a finite backlog delayed stop"
                    for client in clients:
                        assert await _helper_raw_eof(client) == b"", "a queued client was reset"
                    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
                    assert warnings == [], f"a finite backlog drained with a warning: {warnings!r}"
                    assert not path.exists(), "stop left its pathname published"
                finally:
                    for client in clients:
                        client.close()
    waits.assert_clean()
