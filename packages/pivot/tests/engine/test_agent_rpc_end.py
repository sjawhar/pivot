from __future__ import annotations

import asyncio
import builtins
import contextlib
import dataclasses
import errno
import functools
import os
import pathlib
import socket
import threading
import time
from typing import TYPE_CHECKING, BinaryIO, Literal, final, override

import anyio
import anyio.abc
import pytest

from pivot import compose, types, unix_socket
from pivot.cli import _run_common
from pivot.engine import agent_rpc, engine, stage_queries
from pivot.engine import types as engine_types
from pivot.executor import commit
from pivot.show import data
from pivot_tui.testing import socket_waits
from tests import helpers
from tests.integration import serve_test_support as support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    import pytest_mock
    from anyio.streams.memory import MemoryObjectSendStream

    from pivot.registry import PipelineLike


@final
class _ObservedSource(agent_rpc.AgentRpcSource):
    def __init__(
        self,
        *,
        socket_path: pathlib.Path,
        handler: agent_rpc.AgentRpcHandler,
        ready: threading.Event,
    ) -> None:
        super().__init__(socket_path=socket_path, handler=handler, ready=ready)
        self.connections = list[anyio.abc.SocketStream]()
        self.listener: anyio.abc.SocketListener | None = None
        self.ended = 0.0
        self.handler_tasks = set[asyncio.Task[None]]()

    @override
    async def _listen(self) -> anyio.abc.SocketListener:
        self.listener = await super()._listen()
        return self.listener

    @override
    async def _handle_connection(
        self, conn: anyio.abc.SocketStream, send: MemoryObjectSendStream[engine_types.InputEvent]
    ) -> None:
        # Retain references even after row 18a removes its stream from the production open set.
        self.connections.append(conn)
        task = asyncio.current_task()
        assert task is not None, "an observed connection must run in an owned task"
        self.handler_tasks.add(task)
        try:
            await super()._handle_connection(conn, send)
        finally:
            self.handler_tasks.remove(task)

    @override
    async def run(self, send: MemoryObjectSendStream[engine_types.InputEvent]) -> None:
        try:
            await super().run(send)
        finally:
            self.ended = time.monotonic()


class _BigHandler(agent_rpc.AgentRpcHandler):
    @override
    async def handle_query(
        self, method: str, params: dict[str, object] | None = None
    ) -> agent_rpc.QueryResult:
        if method == "status":
            return agent_rpc.QueryStatusResult(state="idle", running=["x" * 900_000], pending=[])
        return await super().handle_query(method, params)


@final
class _FailureSource:
    def __init__(self) -> None:
        self.trigger = anyio.Event()

    async def run(self, send: MemoryObjectSendStream[engine_types.InputEvent]) -> None:
        await self.trigger.wait()
        raise RuntimeError("failure beside the RPC source")


@dataclasses.dataclass
class _Server:
    eng: engine.Engine
    source: _ObservedSource
    ready: threading.Event
    mode: str
    clients: list[support.Connection] = dataclasses.field(default_factory=list)
    raw_clients: list[socket.socket] = dataclasses.field(default_factory=list)
    releases: list[threading.Event] = dataclasses.field(default_factory=list)
    scope: anyio.CancelScope | None = None
    task: asyncio.Task[None] = dataclasses.field(init=False)
    stop_engine: threading.Event = dataclasses.field(default_factory=threading.Event)
    failures: list[str] = dataclasses.field(default_factory=list)
    failure_source: _FailureSource | None = None
    started: float = 0.0

    async def engine_fn(self, _ready: threading.Event) -> None:
        await self.eng.run(exit_on_completion=False)

    async def run(self) -> None:
        if self.mode == "source":
            send = self.eng._input_send
            assert send is not None
            async with anyio.create_task_group() as group:
                self.scope = group.cancel_scope
                await self.source.run(send)
        elif self.mode == "quit":
            record = _run_common._EngineRecord()
            await _run_common._run_engine(self.engine_fn, self.ready, self.stop_engine, record)
            assert not record.errors, record.errors
        elif self.mode == "serve":
            async with anyio.create_task_group() as group:
                self.scope = group.cancel_scope
                await self.eng.run(exit_on_completion=False)
        else:
            await self.eng.run(exit_on_completion=self.mode == "run")

    async def connect(self) -> support.Connection:
        connection = await support.Connection.open(self.source._socket_path)
        self.clients.append(connection)
        return connection

    async def accepted(self, count: int = 1) -> None:
        while len(self.source.connections) < count:
            await anyio.sleep(0.001)
        await anyio.wait_all_tasks_blocked()

    async def end(self) -> float:
        self.started = time.monotonic()
        if self.mode == "run":
            trigger = await self.connect()
            await trigger.send({"jsonrpc": "2.0", "method": "run", "id": "end"})
            reply = await trigger.reply()
            assert reply["result"] == "accepted", "the empty pipeline's real run did not start"
        elif self.mode == "quit":
            self.stop_engine.set()
        elif self.mode in ("source", "serve"):
            assert self.scope is not None
            self.scope.cancel()
        else:
            self.task.cancel()
        return self.started

    async def joined(self, bound: float = 2.0) -> None:
        done, _ = await asyncio.wait({self.task}, timeout=bound + 0.5)
        assert done, f"the server did not end within {bound} s"
        self.task.result()
        assert self.source.ended and self.source.ended - self.started < bound, (
            "the server exceeded its end bound"
        )

    def rescue(self) -> None:
        self.failures.append("watchdog rescued shielded server sockets after 8 s")
        self.rescue_owned_handlers()

    def rescue_owned_handlers(self) -> None:
        for release in self.releases:
            release.set()
        # connections also holds row 18a's removed stream, independently of source._open.
        for conn in self.source.connections:
            unix_socket.end_waits(conn)
        for conn in self.clients:
            unix_socket.end_waits(conn.stream)
        for raw in self.raw_clients:
            if raw.fileno() != -1:
                with contextlib.suppress(OSError):
                    raw.shutdown(socket.SHUT_RDWR)
        wake = getattr(self.source, "_wake", None)
        if isinstance(wake, anyio.Event):
            wake.set()
        # Also wake a mutant listener that omitted the end's wake event.
        listener = self.source.listener
        if listener is not None:
            raw_listener = listener.extra(anyio.abc.SocketAttribute.raw_socket)
            if raw_listener.fileno() != -1:
                with socket.socket(socket.AF_UNIX) as client:
                    client.setblocking(False)
                    with (
                        unix_socket._address(self.source._socket_path) as address,
                        contextlib.suppress(OSError),
                    ):
                        client.connect(address)
        # Native cancellation also reaches a mutant's shielded memory-reply wait.
        # Only this source's retained handlers are cancelled, after its sockets are ready.
        for task in tuple(self.source.handler_tasks):
            task.cancel()


@contextlib.asynccontextmanager
async def _helper_server(
    root: pathlib.Path,
    *,
    mode: str = "source",
    big: bool = False,
    pipeline: PipelineLike | None = None,
    failing: bool = False,
) -> AsyncIterator[_Server]:
    # Every repetition enters this scope separately, including the 20-run guards.
    with anyio.fail_after(10):
        manager = (
            support.empty_engine(root) if pipeline is None else engine.Engine(pipeline=pipeline)
        )
        async with manager as eng:
            ready = threading.Event()
            buffer = agent_rpc.EventBuffer()
            eng.add_sink(buffer)
            handler_type = _BigHandler if big else agent_rpc.AgentRpcHandler
            source = _ObservedSource(
                socket_path=root / "e.sock",
                handler=handler_type(engine=eng, event_buffer=buffer),
                ready=ready,
            )
            eng.add_source(source)
            server = _Server(eng, source, ready, mode)
            if failing:
                server.failure_source = _FailureSource()
                eng.add_source(server.failure_source)
            watchdog = asyncio.get_running_loop().call_later(8, server.rescue)
            server.task = asyncio.create_task(server.run())
            failed_row = False
            try:
                while not ready.is_set():
                    if server.task.done():
                        server.task.result()
                    await anyio.sleep(0.001)
                yield server
            except BaseException:
                failed_row = True
                raise
            finally:
                for release in server.releases:
                    release.set()
                for conn in source.connections:
                    unix_socket.end_waits(conn)
                if server.scope is not None:
                    server.scope.cancel()
                server.stop_engine.set()
                if not server.task.done() and mode not in ("source", "quit"):
                    server.task.cancel()
                if failed_row:
                    # Preserve the row's failure instead of waiting for the 8 s watchdog.
                    server.rescue_owned_handlers()
                    with anyio.fail_after(1, shield=True):
                        await asyncio.gather(server.task, return_exceptions=True)
                else:
                    await asyncio.gather(server.task, return_exceptions=True)
                assert not source.handler_tasks, "server teardown left an owned handler task alive"
                for conn in server.clients:
                    await conn.stream.aclose()
                for raw in server.raw_clients:
                    raw.close()
                watchdog.cancel()
                assert not server.failures, server.failures


async def _helper_eof(connection: support.Connection) -> bytes:
    received = bytearray()
    while True:
        try:
            received.extend(await connection.reader.receive())
        except anyio.EndOfStream:
            return bytes(received)
        except anyio.BrokenResourceError as error:
            pytest.fail(f"the server reset its client instead of sending EOF: {error.__cause__!r}")


async def _helper_raw_eof(raw: socket.socket) -> bytes:
    received = bytearray()
    while True:
        try:
            chunk = raw.recv(1_048_576)
        except BlockingIOError:
            await anyio.sleep(0.001)
            continue
        except ConnectionResetError as error:
            pytest.fail(f"the queued connection was reset instead of ended by EOF: {error!r}")
        if not chunk:
            return bytes(received)
        received.extend(chunk)


_STATUS_REQUEST = b'{"jsonrpc":"2.0","method":"status","id":1}\n'


def _helper_raw_connect(server: _Server, sent: bytes) -> socket.socket:
    raw = socket.socket(socket.AF_UNIX)
    raw.setblocking(False)
    server.raw_clients.append(raw)
    with unix_socket._address(server.source._socket_path) as address:
        raw.connect(address)
    raw.sendall(sent)
    return raw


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
    set_project_root: pathlib.Path, mocker: pytest_mock.MockerFixture
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root) as server:
            await anyio.wait_all_tasks_blocked()
            client = _helper_raw_connect(server, _STATUS_REQUEST)
            candidates = [socket.socket(socket.AF_UNIX) for _ in range(4)]
            server.raw_clients.extend(candidates)
            for candidate in candidates:
                candidate.setblocking(False)
            listener = server.source.listener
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
                    server.source._socket_path,
                    candidates,
                    attempts,
                ),
            )
            await server.end()
            await server.joined()
            assert await _helper_raw_eof(client) == b"", "the queued request did not end by EOF"
            assert attempts == [errno.ENOENT], (
                f"a client could replenish the backlog during the serial drain: {attempts!r}"
            )
    waits.assert_clean()


@pytest.mark.anyio
async def test_a_request_in_the_loop_turn_of_the_end_meets_no_cancelled_wait(
    set_project_root: pathlib.Path,
) -> None:
    for _ in range(20):
        with socket_waits.record_socket_waits() as waits:
            async with _helper_server(set_project_root) as server:
                connection = await server.connect()
                await server.accepted()
                # Send and cancel without a checkpoint: the reproduction's ordering.
                connection.raw_socket.sendall(
                    b'{"jsonrpc":"2.0","method":"events_since","params":{"version":0},"id":1}\n'
                )
                await server.end()
                await server.joined()
                await _helper_eof(connection)
        waits.assert_clean()


async def _helper_poll(
    connection: support.Connection, ended: anyio.Event, times: list[float]
) -> None:
    try:
        while True:
            times.append(time.monotonic())
            try:
                await connection.send(
                    {"jsonrpc": "2.0", "method": "events_since", "params": {"version": 0}, "id": 1}
                )
            except anyio.BrokenResourceError:
                await _helper_eof(connection)
                return
            try:
                await connection.reader.receive_until(b"\n", support.ONE_MIB)
            except anyio.EndOfStream:
                return
            await anyio.sleep(0.1)
    finally:
        ended.set()


@contextlib.asynccontextmanager
async def _helper_silent_until_the_end(silent: support.Connection) -> AsyncIterator[None]:
    yield
    assert await _helper_eof(silent) == b"", "the silent client received a reply"


@contextlib.asynccontextmanager
async def _helper_gone_before_the_end(silent: support.Connection) -> AsyncIterator[None]:
    await silent.stream.aclose()
    yield


async def _helper_polling_end(
    root: pathlib.Path,
    mode: str,
    silent_client: Callable[[support.Connection], contextlib.AbstractAsyncContextManager[None]],
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(root, mode=mode) as server:
            polling = await server.connect()
            silent = await server.connect()
            await server.accepted(2)
            async with silent_client(silent):
                ended = anyio.Event()
                times = list[float]()
                poll = asyncio.create_task(_helper_poll(polling, ended, times))
                try:
                    await anyio.sleep(0.25)
                    assert len(times) >= 2, "the connected client never polled every 100 ms"
                    await server.end()
                    await server.joined()
                    await ended.wait()
                    await poll
                finally:
                    unix_socket.end_waits(polling.stream)
                    await asyncio.gather(poll, return_exceptions=True)
    waits.assert_clean()


@pytest.mark.anyio
async def test_the_end_of_a_run_with_a_client_polling_every_100_ms_cancels_no_wait(
    set_project_root: pathlib.Path,
) -> None:
    for _ in range(10):
        await _helper_polling_end(set_project_root, "run", _helper_silent_until_the_end)


@pytest.mark.anyio
async def test_the_end_of_a_run_with_a_silent_client_cancels_no_wait(
    set_project_root: pathlib.Path,
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root, mode="run") as server:
            silent = await server.connect()
            await server.accepted()
            await server.end()
            await server.joined()
            assert await _helper_eof(silent) == b"", "a silent client got a reply at the end"
    waits.assert_clean()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "sent", [pytest.param(b"", id="silent"), pytest.param(_STATUS_REQUEST, id="with_a_request")]
)
async def test_a_connection_in_the_loop_turn_of_the_end_reads_an_end_of_stream(
    set_project_root: pathlib.Path, sent: bytes
) -> None:
    for _ in range(20):
        with socket_waits.record_socket_waits() as waits:
            async with _helper_server(set_project_root) as server:
                await anyio.wait_all_tasks_blocked()
                raw = _helper_raw_connect(server, sent)
                await server.end()
                await server.joined()
                assert await _helper_raw_eof(raw) == b"", (
                    "the new connection got a reply instead of EOF"
                )
        waits.assert_clean()


@pytest.mark.anyio
async def test_a_send_that_waits_at_the_end_ends_by_a_broken_pipe(
    set_project_root: pathlib.Path,
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root, mode="run", big=True) as server:
            unread = await server.connect()
            await unread.send({"jsonrpc": "2.0", "method": "status", "id": 1})
            await server.accepted()
            await server.end()
            await server.joined()
            sends = [
                e
                for e in waits.endings
                if e["stream"] is server.source.connections[0] and e["op"] == "send"
            ]
            assert len(sends) == 1, "the real 900 KB reply never entered send"
            assert sends[0]["started"] < server.started, "the send did not wait across the end"
            assert sends[0]["outcome"] == socket_waits.Outcome.BROKEN_RESOURCE, (
                f"the waiting send was cancelled instead of ended by a broken pipe: {sends!r}"
            )
            assert isinstance(sends[0]["cause"], BrokenPipeError), sends
            await _helper_eof(unread)
    waits.assert_clean()


@pytest.mark.anyio
async def test_a_handling_that_waits_on_the_engine_is_cancelled_at_the_end(
    set_project_root: pathlib.Path,
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root) as server:
            client = await server.connect()
            await client.send(
                {"jsonrpc": "2.0", "method": "run", "params": {"return_run_id": True}, "id": 1}
            )
            receive = server.eng._input_recv
            assert receive is not None
            request = await receive.receive()
            assert request["type"] == "run_requested" and request["reply"] is not None
            await server.accepted()
            await server.end()
            await server.joined()
            assert await _helper_eof(client) == b"", (
                "the engine never answered but the server replied"
            )
    waits.assert_clean()


def _helper_stage_never_run() -> str:
    raise AssertionError("no server-end test may run a stage")


@dataclasses.dataclass
class _HeldMethod:
    entered: threading.Event = dataclasses.field(default_factory=threading.Event)
    release: threading.Event = dataclasses.field(default_factory=threading.Event)

    def hold(self) -> None:
        self.entered.set()
        assert self.release.wait(8), "test did not release the real request's worker thread"

    def commit(self, _pipeline: object, *, fingerprinting: object) -> tuple[list[str], list[str]]:
        del fingerprinting
        self.hold()
        return [], []

    def diff(
        self, _old: object, _new: object, path: str, **_kwargs: object
    ) -> types.DataDiffResult:
        self.hold()
        return types.DataDiffResult(
            path=path,
            change_type=types.ChangeType.MODIFIED,
            old_rows=0,
            new_rows=0,
            old_cols=[],
            new_cols=[],
            schema_changes=[],
            row_changes=[],
            reorder_only=False,
            truncated=False,
            summary_only=False,
        )

    def explain(
        self,
        _fingerprinting: object,
        _pipeline: object,
        stage: str,
        _template: object,
        _remote: object,
        _targets: object,
    ) -> types.StageExplanation:
        self.hold()
        return types.StageExplanation(
            stage_name=stage,
            will_run=False,
            is_forced=False,
            reason="held",
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=[],
        )


def _helper_restore_none(_path: str, _hash: str) -> None:
    return None


def _helper_empty_pipeline(root: pathlib.Path) -> compose.Pipeline:
    return compose.Pipeline("test", root=root)


def _helper_pipeline_with_a_held_stage(root: pathlib.Path) -> compose.Pipeline:
    pipeline = compose.Pipeline("test", root=root)
    helpers.register_test_stage(_helper_stage_never_run, name="held", pipeline=pipeline)
    return pipeline


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("method", "mode", "make_pipeline"),
    [
        pytest.param("commit", "source", _helper_empty_pipeline, id="commit"),
        pytest.param("diff_output", "run", _helper_empty_pipeline, id="diff_output"),
        pytest.param("explain", "source", _helper_pipeline_with_a_held_stage, id="explain"),
        pytest.param("commit", "quit", _helper_empty_pipeline, id="commit-quit"),
        pytest.param("explain", "quit", _helper_pipeline_with_a_held_stage, id="explain-quit"),
    ],
)
async def test_the_end_waits_for_a_worker_thread_then_ends_within_2_s(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    mode: str,
    make_pipeline: Callable[[pathlib.Path], compose.Pipeline],
) -> None:
    held = _HeldMethod()
    monkeypatch.setattr(commit, "commit_stages", held.commit)
    monkeypatch.setattr(data, "restore_data_from_cache", _helper_restore_none)
    monkeypatch.setattr(data, "diff_data_files", held.diff)
    monkeypatch.setattr(stage_queries, "_decided_explanation", held.explain)
    pipeline = make_pipeline(set_project_root)
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root, mode=mode, pipeline=pipeline) as server:
            server.releases.append(held.release)
            client = await server.connect()
            await client.send(
                {
                    "jsonrpc": "2.0",
                    "method": method,
                    "params": {
                        "stage": "test/held",
                        "path": "output.csv",
                        "old_hash": "old",
                        "new_hash": "new",
                    },
                    "id": 1,
                }
            )
            while not held.entered.is_set():
                await anyio.sleep(0.001)
            await server.end()
            await anyio.sleep(2.5)
            assert not server.source.ended and not server.task.done(), (
                "the server abandoned a live worker thread"
            )
            await anyio.sleep(0.5)
            released = time.monotonic()
            held.release.set()
            await server.joined(5)
            assert server.source.ended - released < 2, (
                "the server outlasted its released worker by 2 s"
            )
            assert await _helper_eof(client) == b"", "the server replied after its end began"
            connection = server.source.connections[0]
            late = [
                e
                for e in waits.endings
                if e["stream"] is connection and e["started"] >= server.started
            ]
            assert late == [], f"the handler began a new socket wait after the end: {late!r}"
    waits.assert_clean()


@pytest.mark.anyio
async def test_a_run_mode_quit_cancels_no_wait_of_the_server(
    set_project_root: pathlib.Path,
) -> None:
    await _helper_polling_end(set_project_root, "quit", _helper_silent_until_the_end)


@pytest.mark.anyio
async def test_a_cancel_of_the_serve_task_group_cancels_no_wait(
    set_project_root: pathlib.Path,
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root, mode="serve") as server:
            client = await server.connect()
            await server.accepted()
            client.raw_socket.sendall(_STATUS_REQUEST)
            # This is the cancel repro's stop task makes of the group holding _serve.
            await server.end()
            await server.joined()
            await _helper_eof(client)
    waits.assert_clean()


@pytest.mark.anyio
async def test_an_exception_beside_the_server_ends_it_without_a_cancelled_wait(
    set_project_root: pathlib.Path,
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root, mode="exception", failing=True) as server:
            client = await server.connect()
            await server.accepted()
            assert server.failure_source is not None
            server.started = time.monotonic()
            server.failure_source.trigger.set()
            with pytest.raises(ExceptionGroup, match="unhandled errors") as raised:
                await server.joined()
            assert "failure beside the RPC source" in str(raised.value.exceptions), raised.value
            assert server.source.ended - server.started < 2, "the exception left the server alive"
            assert await _helper_eof(client) == b"", "the silent connection got a reply"
    waits.assert_clean()


@pytest.mark.anyio
async def test_a_first_keyboard_interrupt_cancel_of_the_servers_task_cancels_no_wait(
    set_project_root: pathlib.Path,
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root, mode="native") as server:
            client = await server.connect()
            await server.accepted()
            started = time.monotonic()
            server.task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await server.task
            assert server.source.ended - started < 2, (
                "the runner's first native cancel did not end the server"
            )
            assert await _helper_eof(client) == b"", "the silent connection got a reply"
    waits.assert_clean()


@pytest.mark.anyio
async def test_ctrl_c_while_the_command_waits_stops_the_server_without_a_cancelled_wait(
    set_project_root: pathlib.Path,
) -> None:
    await _helper_polling_end(set_project_root, "quit", _helper_gone_before_the_end)


@pytest.mark.anyio
async def test_with_no_end_the_server_answers_each_request(set_project_root: pathlib.Path) -> None:
    async with _helper_server(set_project_root) as server:
        # The end is outside this row's recording: it tests an open server, not another end.
        with socket_waits.record_socket_waits() as waits:
            clients = [await server.connect() for _ in range(3)]
            for connection in clients:
                for method in ("status", "stages", "events_since"):
                    await connection.send(
                        {"jsonrpc": "2.0", "method": method, "params": {"version": 0}, "id": method}
                    )
                    reply = await connection.reply()
                    assert reply["id"] == method and "result" in reply, reply
        waits.assert_clean()


@pytest.mark.anyio
async def test_the_backstop_ends_a_wait_that_the_end_missed(set_project_root: pathlib.Path) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root, mode="run") as server:
            silent = await server.connect()
            await server.accepted()
            missed = server.source.connections[0]
            # The watchdog retains missed in source.connections even after this removal.
            opened = server.source._open
            opened.remove(missed)
            await server.end()
            await server.joined(2.5)
            elapsed = server.source.ended - server.started
            assert 1.9 <= elapsed <= 2.5, f"the 2 s backstop fired at {elapsed:.3f} s"
            assert await _helper_eof(silent) == b"", "the missed connection never reached EOF"
            cancelled = [
                e
                for e in waits.endings
                if e["stream"] is missed and e["outcome"] == socket_waits.Outcome.CANCELLED
            ]
            assert len(cancelled) == 1, "the planted missed wait did not meet the backstop's cancel"
    assert len(waits.reports) <= 1, waits.reports
    assert all(
        isinstance(report.get("exception"), asyncio.InvalidStateError) for report in waits.reports
    ), waits.reports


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
    set_project_root: pathlib.Path,
    replace: Callable[[pathlib.Path, socket.socket], Callable[[], None]],
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root) as server:
            await anyio.wait_all_tasks_blocked()
            client = _helper_raw_connect(server, _STATUS_REQUEST)
            path = server.source._socket_path
            path.unlink()
            with socket.socket(socket.AF_UNIX) as newer:
                newer.settimeout(1)
                observe = replace(path, newer)
                await server.end()
                await server.joined()
                assert await _helper_raw_eof(client) == b"", "the old backlog did not read EOF"
                observe()
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_without_queued_clients_closes_the_reserved_file(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = list[BinaryIO]()
    monkeypatch.setattr(
        agent_rpc, "open", functools.partial(_helper_open_reserve, opened), raising=False
    )
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root) as server:
            assert len(opened) == 1 and not opened[0].closed, "serving must own one reserve"
            listener = server.source.listener
            assert listener is not None, "the ready server has no listener"
            raw_listener = listener.extra(anyio.abc.SocketAttribute.raw_socket)
            reserved = os.fstat(opened[0].fileno())
            listening = os.fstat(raw_listener.fileno())
            assert (reserved.st_dev, reserved.st_ino) != (listening.st_dev, listening.st_ino), (
                "the reserve must own a separate file, not alias the listener"
            )
            await server.end()
            await server.joined()
            assert opened[0].closed, "an empty backlog leaked the reserved file"
    waits.assert_clean()


@pytest.mark.anyio
async def test_reserve_allocation_failure_does_not_publish_readiness(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    failure = OSError(errno.EMFILE, "reserve allocation failed")
    monkeypatch.setattr(
        agent_rpc, "open", mocker.create_autospec(builtins.open, side_effect=failure), raising=False
    )
    path = set_project_root / "failed.sock"
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=path, ready=ready)
    send, receive = anyio.create_memory_object_stream[engine_types.InputEvent]()
    with anyio.fail_after(10):
        async with send, receive:
            with pytest.raises(OSError) as raised:
                await source.run(send)
    assert raised.value is failure, "startup replaced the reserve allocation error"
    assert not ready.is_set(), "failed startup published readiness"
    assert not path.exists(), "failed startup published a socket path"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "failure_target",
    [
        pytest.param("pivot.engine.agent_rpc.unix_socket.create_unix_listener", id="bind"),
        pytest.param("pathlib.Path.chmod", id="permissions"),
    ],
)
async def test_startup_failure_closes_the_reserved_file_and_preserves_the_error(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    failure_target: str,
) -> None:
    opened = list[BinaryIO]()
    monkeypatch.setattr(
        agent_rpc, "open", functools.partial(_helper_open_reserve, opened), raising=False
    )
    failure = OSError(errno.EACCES, "startup failed")
    mocker.patch(failure_target, autospec=True, side_effect=failure)
    path = set_project_root / "failed.sock"
    ready = threading.Event()
    source = agent_rpc.AgentRpcSource(socket_path=path, ready=ready)
    send, receive = anyio.create_memory_object_stream[engine_types.InputEvent]()
    with anyio.fail_after(10):
        async with send, receive:
            with pytest.raises(OSError) as raised:
                await source.run(send)
    assert raised.value is failure, "startup replaced its original error"
    assert len(opened) == 1 and opened[0].closed, "failed startup leaked its reserve"
    assert not ready.is_set(), "failed startup published readiness"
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


@final
class _NormalEnd:
    """Complete the end watcher's nonsocket wait, with no exception or cancel in flight."""

    mode = "source"
    failing = False

    def __init__(self, mocker: pytest_mock.MockerFixture) -> None:
        self.release = anyio.Event()
        mocker.patch.object(anyio, "sleep_forever", autospec=True, side_effect=self.release.wait)

    async def end(self, server: _Server) -> None:
        self.release.set()
        await server.joined()


@final
class _FailureBesideEnd:
    """End the engine by a failure beside the server, which the cleanup error must not replace."""

    mode = "exception"
    failing = True

    def __init__(self, _mocker: pytest_mock.MockerFixture) -> None:
        pass

    async def end(self, server: _Server) -> None:
        assert server.failure_source is not None
        server.failure_source.trigger.set()
        with pytest.raises(ExceptionGroup) as raised:
            await server.task
        assert "failure beside the RPC source" in str(raised.value.exceptions)
        assert "injected cleanup failure" not in str(raised.value.exceptions)


@final
class _NativeCancelEnd:
    """Cancel the server's task natively, which the cleanup error must not replace."""

    mode = "native"
    failing = False

    def __init__(self, _mocker: pytest_mock.MockerFixture) -> None:
        pass

    async def end(self, server: _Server) -> None:
        server.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server.task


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
    "end_type",
    [
        pytest.param(_NormalEnd, id="normal-end"),
        pytest.param(_FailureBesideEnd, id="existing-exception"),
        pytest.param(_NativeCancelEnd, id="existing-cancellation"),
    ],
)
async def test_cleanup_errors_keep_the_original_end_and_warn_once(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    caplog: pytest.LogCaptureFixture,
    code: int,
    inject: Callable[[pytest_mock.MockerFixture, socket.socket, pathlib.Path, OSError], None],
    observe_queued: Callable[[socket.socket], Awaitable[None]],
    path_remains: bool,
    end_type: type[_NormalEnd | _FailureBesideEnd | _NativeCancelEnd],
) -> None:
    opened = list[BinaryIO]()
    monkeypatch.setattr(
        agent_rpc, "open", functools.partial(_helper_open_reserve, opened), raising=False
    )
    ending = end_type(mocker)
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(
            set_project_root, mode=ending.mode, failing=ending.failing
        ) as server:
            active = await server.connect()
            await server.accepted()
            queued = [_helper_raw_connect(server, _STATUS_REQUEST) for _ in range(3)]
            path = server.source._socket_path
            listener = server.source.listener
            assert listener is not None, "a ready server must own its listener"
            listening = listener.extra(anyio.abc.SocketAttribute.raw_socket)
            failure = OSError(code, "injected cleanup failure")
            # Inject only filesystem/socket errors. Never change a process limit here.
            inject(mocker, listening, path, failure)
            server.started = time.monotonic()
            await ending.end(server)
            assert server.source.ended - server.started < 2, "cleanup exceeded the end bound"
            assert await _helper_eof(active) == b"", "an accepted client did not read EOF"
            for client in queued:
                await observe_queued(client)
            assert len(opened) == 1 and opened[0].closed, "cleanup leaked the reserve"
            assert listening.fileno() == -1, "cleanup leaked the listener"
            warnings = [record for record in caplog.records if record.levelname == "WARNING"]
            assert len(warnings) == 1, f"cleanup must warn once, not per client: {warnings!r}"
            assert "injected cleanup failure" in warnings[0].getMessage()
            assert path.exists() == path_remains, "only a path error may leave the path published"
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
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    caplog: pytest.LogCaptureFixture,
    count: int,
    delay: float,
    drained: int,
    accepted: int,
) -> None:
    monkeypatch.setattr(unix_socket, "_DRAIN_LIMIT", _INJECTED_DRAIN_LIMIT)
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root) as server:
            await anyio.wait_all_tasks_blocked()
            path = server.source._socket_path
            first = _helper_raw_connect(server, _STATUS_REQUEST)
            candidates = [socket.socket(socket.AF_UNIX) for _ in range(count - 1)]
            server.raw_clients.extend(candidates)
            for candidate in candidates:
                candidate.setblocking(False)
            listener = server.source.listener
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
            await server.end()
            await server.joined()
            assert await _helper_raw_eof(first) == b""
            assert attempts == [0] * min(count - 1, drained), "replenishment did not connect"
            assert accepts.call_count == accepted, "drain exceeded its work or time limit"
            for client in candidates[: drained - 1]:
                assert await _helper_raw_eof(client) == b"", "an accepted client was reset"
            for client in candidates[drained - 1 : len(attempts)]:
                await _helper_raw_closed(client)
            assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1
            assert path.exists(), "the withdrawal failure did not leave its pathname"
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
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    caplog: pytest.LogCaptureFixture,
    second_path: Callable[[pathlib.Path], pathlib.Path],
    observe_path: Callable[[pathlib.Path, os.stat_result], None],
    bound: Callable[[pytest.MonkeyPatch], Callable[[int], None]],
    delay: float,
) -> None:
    observe_drained = bound(monkeypatch)
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root) as server:
            await anyio.wait_all_tasks_blocked()
            path = server.source._socket_path
            first = _helper_raw_connect(server, _STATUS_REQUEST)
            reach = second_path(path)
            identity = path.lstat()
            candidates = [socket.socket(socket.AF_UNIX) for _ in range(_REFILLS)]
            server.raw_clients.extend(candidates)
            for candidate in candidates:
                candidate.setblocking(False)
            listener = server.source.listener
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
            await server.end()
            await server.joined()
            drained = accepts.call_count
            assert len(attempts) < len(candidates), "the drain ran until the test stopped refilling"
            assert attempts == [0] * drained, "an accept did not refill through the second path"
            observe_drained(drained)
            assert await _helper_raw_eof(first) == b"", "an accepted client was reset"
            for client in candidates[: drained - 1]:
                assert await _helper_raw_eof(client) == b"", "an accepted client was reset"
            await _helper_raw_closed(candidates[drained - 1])
            warnings = [record for record in caplog.records if record.levelname == "WARNING"]
            assert len(warnings) == 1, f"a limited drain must warn once: {warnings!r}"
            observe_path(path, identity)
    waits.assert_clean()


@pytest.mark.anyio
async def test_stop_ends_each_client_of_a_large_finite_backlog_by_eof(
    set_project_root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    with socket_waits.record_socket_waits() as waits:
        async with _helper_server(set_project_root) as server:
            await anyio.wait_all_tasks_blocked()
            path = server.source._socket_path
            queued = [_helper_raw_connect(server, _STATUS_REQUEST) for _ in range(_LARGE_BACKLOG)]
            await server.end()
            await server.joined()
            for client in queued:
                assert await _helper_raw_eof(client) == b"", "a queued client was reset"
            warnings = [record for record in caplog.records if record.levelname == "WARNING"]
            assert warnings == [], f"a finite backlog drained with a warning: {warnings!r}"
            assert not path.exists(), "stop left its pathname published"
    waits.assert_clean()
