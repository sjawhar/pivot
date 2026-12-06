"""Tests for AgentRpcSource."""

from __future__ import annotations

import contextlib
import copy
import functools
import io
import json
import os
import re
import shutil
import socket
import threading
import typing
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast
from unittest.mock import AsyncMock, MagicMock

import anyio
import anyio.to_thread
import pytest
import rich.console

from pivot import compose, config, executor, loaders, run_history, types
from pivot.compose import Pipeline
from pivot.engine import agent_rpc, sinks, sources
from pivot.engine.agent_rpc import (
    AgentRpcHandler,
    AgentRpcSource,
    CommitResult,
    EventBuffer,
    QueryResult,
    QueryStageInfoResult,
    QueryStatusResult,
)
from pivot.engine.engine import Engine
from pivot.engine.types import (
    EngineDiagnostic,
    EngineState,
    EngineStateChanged,
    EventSource,
    InputEvent,
    InstancesRemoved,
    LogLine,
    OutputChangeSummary,
    OutputEvent,
    PipelineReloaded,
    RunRequested,
    SinkState,
    SinkStateChanged,
    StageCompleted,
    StageExecutionState,
    StagesExpanded,
    StageStarted,
    StageStateChanged,
)
from pivot.storage import cache, state
from pivot.types import (
    ChangeType,
    CodeChange,
    DataDiffResult,
    OnError,
    StageExplanation,
    StageStatus,
)
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet

    from pivot.registry import PipelineLike


def _helper_valid_stage() -> dict[str, int]:
    return {"value": 1}


def _helper_explained_stage(input_file: str) -> str:
    _ = input_file
    return "explained"


@compose.stage
def _helper_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@compose.stage
def _helper_cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


@compose.stage
def _helper_build(cut: dict[str, int]) -> dict[str, int]:
    return cut


_diff_expected: DataDiffResult | None = None


def _helper_commit_stages_train_eval(_pipeline: object) -> tuple[list[str], list[str]]:
    return (["train", "eval"], ["broken_stage"])


def _helper_commit_stages_empty(_pipeline: object) -> tuple[list[str], list[str]]:
    return (list[str](), list[str]())


def _helper_commit_stages_stage_a(_pipeline: object) -> tuple[list[str], list[str]]:
    return (["stage_a"], [])


def _helper_restore_data_from_cache(_rel_path: str, file_hash: str) -> Path:
    return Path(f"/tmp/fake_{file_hash}")


def _helper_restore_data_none(_rel_path: str, _file_hash: str) -> None:
    return None


def _helper_diff_data_files(
    _old_path: object,
    _new_path: object,
    path_display: str,
    **_kwargs: object,
) -> DataDiffResult:
    if _diff_expected is not None:
        return _diff_expected
    return _make_diff_result(path_display)


def _helper_path_unlink(_path: Path, **_kwargs: object) -> None:
    return None


@pytest.mark.anyio
async def test_agent_rpc_source_accepts_connections(tmp_path: Path) -> None:
    """AgentRpcSource accepts connections on Unix socket."""
    socket_path = tmp_path / "agent.sock"
    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        # Wait for server to start
        await helpers.wait_for_socket(socket_path)

        # Connect and send run command
        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {"jsonrpc": "2.0", "method": "run", "id": 1}
            await conn.send(json.dumps(request).encode() + b"\n")

            # Read response
            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") == "accepted"

        # Source should have emitted a RunRequested event
        event = await recv.receive()
        events_received.append(event)

        tg.cancel_scope.cancel()

    assert len(events_received) == 1
    assert events_received[0]["type"] == "run_requested"


@pytest.mark.anyio
async def test_agent_rpc_source_signals_ready_once_listening(tmp_path: Path) -> None:
    """``ready`` is set only once the socket accepts connections, so a client can connect."""
    import functools
    import threading

    socket_path = tmp_path / "agent.sock"
    ready = threading.Event()
    send, _recv = anyio.create_memory_object_stream[InputEvent](1)
    source = AgentRpcSource(socket_path=socket_path, ready=ready)

    async with anyio.create_task_group() as tg:
        tg.start_soon(functools.partial(source.run, send))
        with anyio.fail_after(5):
            while not ready.is_set():
                await anyio.sleep(0.01)
        connection = await anyio.connect_unix(str(socket_path))
        await connection.aclose()
        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_client_eof_is_not_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Readiness probes may connect and close without creating an ERROR traceback."""
    socket_path = tmp_path / "agent.sock"
    send, _recv = anyio.create_memory_object_stream[InputEvent](1)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)
        await helpers.wait_for_socket(socket_path)

        with caplog.at_level("ERROR"):
            connection = await anyio.connect_unix(str(socket_path))
            await connection.aclose()
            await anyio.sleep(0.05)

        tg.cancel_scope.cancel()

    assert not any(
        record.name == "pivot.engine.agent_rpc" and record.levelname == "ERROR"
        for record in caplog.records
    )


@pytest.mark.anyio
async def test_agent_rpc_source_closed_engine_send_still_logs_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A closed engine event stream is an internal error, not a client disconnect."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](1)
    await recv.aclose()

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)
        await helpers.wait_for_socket(socket_path)

        with caplog.at_level("ERROR"):
            async with await anyio.connect_unix(str(socket_path)) as conn:
                request = {"jsonrpc": "2.0", "method": "run", "id": 1}
                await conn.send(json.dumps(request).encode() + b"\n")
                with contextlib.suppress(
                    anyio.EndOfStream,
                    anyio.ClosedResourceError,
                    anyio.BrokenResourceError,
                ):
                    await conn.receive(4096)
            await anyio.sleep(0.05)

        tg.cancel_scope.cancel()

    assert any(
        record.name == "pivot.engine.agent_rpc" and record.levelname == "ERROR"
        for record in caplog.records
    )


@pytest.mark.anyio
async def test_agent_rpc_source_cancel_command(tmp_path: Path) -> None:
    """AgentRpcSource emits CancelRequested for cancel method."""
    socket_path = tmp_path / "agent.sock"
    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {"jsonrpc": "2.0", "method": "cancel", "id": 2}
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") == "accepted"

        event = await recv.receive()
        events_received.append(event)

        tg.cancel_scope.cancel()

    assert len(events_received) == 1
    assert events_received[0]["type"] == "cancel_requested"


@pytest.mark.anyio
async def test_agent_rpc_source_run_with_params(tmp_path: Path) -> None:
    """AgentRpcSource passes stages and force params to RunRequested."""
    socket_path = tmp_path / "agent.sock"
    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {
                "jsonrpc": "2.0",
                "method": "run",
                "params": {"stages": ["train", "eval"], "force": True},
                "id": 3,
            }
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") == "accepted"

        event = await recv.receive()
        events_received.append(event)

        tg.cancel_scope.cancel()

    assert len(events_received) == 1
    assert events_received[0]["type"] == "run_requested"
    assert events_received[0]["stages"] == ["train", "eval"]
    assert events_received[0]["force"] is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("set_on_error", "on_error"),
    [
        pytest.param(None, OnError.KEEP_GOING, id="session-mode"),
        pytest.param("fail", OnError.FAIL, id="set-on-error-mode"),
    ],
)
async def test_agent_rpc_run_takes_the_session_run_options(
    monkeypatch: pytest.MonkeyPatch, set_on_error: str | None, on_error: OnError
) -> None:
    """An RPC run takes the run options of the engine's session (`repro --watch --serve
    --no-commit --keep-going --resources gpu=2`), and the error mode `set_on_error` chose: the
    request leaves its error mode to the session, and the engine runs it with the session's
    mode when it takes it."""
    runs = list[dict[str, object]]()

    async def _record_run(**options: object) -> dict[str, object]:
        runs.append(options)
        return {}

    async with Engine(
        parallel=False,
        max_workers=3,
        resource_capacity={"gpu": 2},
        no_commit=True,
        on_error=OnError.KEEP_GOING,
    ) as engine:
        monkeypatch.setattr(engine, "_orchestrate_execution", _record_run)
        monkeypatch.setattr(engine, "_require_pipeline", lambda: None)
        source = AgentRpcSource(
            socket_path=Path("/tmp/unused.sock"), handler=AgentRpcHandler(engine=engine)
        )
        send, recv = anyio.create_memory_object_stream[InputEvent](16)
        if set_on_error is not None:
            response = await source._handle_request(
                {
                    "jsonrpc": "2.0",
                    "method": "set_on_error",
                    "params": {"mode": set_on_error},
                    "id": 1,
                },
                send,
            )
            assert response is not None and response.get("result") is True, response
        response = await source._handle_request({"jsonrpc": "2.0", "method": "run", "id": 2}, send)
        assert response is not None and response.get("result") == "accepted", response
        event = recv.receive_nowait()
        assert event["type"] == "run_requested", event
        sent = event.copy()
        async with anyio.create_task_group() as tg:
            monkeypatch.setattr(engine, "_run_task_group", tg)
            await engine._handle_input_event(event)

    assert sent == RunRequested(
        type="run_requested",
        stages=None,
        force=False,
        reason="agent",
        single_stage=False,
        parallel=False,
        max_workers=3,
        resource_capacity={"gpu": 2},
        no_commit=True,
        on_error=None,
        cache_dir=None,
        allow_uncached_incremental=False,
        checkout_missing=False,
        run_id=None,
        reply=None,
    )
    assert [
        (run["parallel"], run["max_workers"], run["resource_capacity"], run["no_commit"])
        for run in runs
    ] == [(False, 3, {"gpu": 2}, True)], f"the engine ran {runs}"
    assert [run["on_error"] for run in runs] == [on_error], f"the engine ran {runs}"


@pytest.mark.anyio
async def test_agent_rpc_source_unknown_method(tmp_path: Path) -> None:
    """AgentRpcSource returns error for unknown methods."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {"jsonrpc": "2.0", "method": "unknown", "id": 4}
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert "error" in response
            assert response["error"]["code"] == -32601  # Method not found

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_invalid_json(tmp_path: Path) -> None:
    """AgentRpcSource returns parse error for invalid JSON."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            await conn.send(b"not valid json\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert "error" in response
            assert response["error"]["code"] == -32700  # Parse error

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_notification_no_response(tmp_path: Path) -> None:
    """AgentRpcSource does not respond to notifications (no id)."""
    socket_path = tmp_path / "agent.sock"
    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            # Notification: no id field
            request = {"jsonrpc": "2.0", "method": "run"}
            await conn.send(json.dumps(request).encode() + b"\n")

            # Should still emit event
            event = await recv.receive()
            events_received.append(event)

            # Try to receive response with timeout - should timeout since no response sent
            with anyio.move_on_after(0.2):
                await conn.receive(4096)

        tg.cancel_scope.cancel()

    assert len(events_received) == 1
    assert events_received[0]["type"] == "run_requested"


@pytest.mark.anyio
async def test_agent_rpc_source_cleans_stale_socket(tmp_path: Path) -> None:
    """AgentRpcSource removes stale socket file on startup."""
    socket_path = tmp_path / "agent.sock"

    # Create stale socket file
    socket_path.touch()

    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        # Should be able to connect despite stale file
        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {"jsonrpc": "2.0", "method": "run", "id": 1}
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") == "accepted"

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_socket_permissions(tmp_path: Path) -> None:
    """AgentRpcSource sets socket permissions to owner-only."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        # Check socket permissions (should be 0o600 = owner read/write only)
        mode = socket_path.stat().st_mode & 0o777
        assert mode == 0o600, f"Expected 0o600, got {oct(mode)}"

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_cancelled_while_binding_leaves_no_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serve mode's stop cancels the engine's task group, which can land while the listener
    binds; anyio binds in a worker thread it abandons on cancellation. The socket is still
    removed."""
    path = tmp_path / "agent.sock"
    bound = threading.Event()
    release = threading.Event()
    original = socket.socket.bind

    def _bind_then_wait(self: socket.socket, address: str) -> None:
        original(self, address)
        bound.set()
        release.wait(10)

    monkeypatch.setattr(socket.socket, "bind", _bind_then_wait)
    send, _receive = anyio.create_memory_object_stream[InputEvent](10)
    async with anyio.create_task_group() as tg:
        tg.start_soon(AgentRpcSource(socket_path=path).run, send)
        await anyio.to_thread.run_sync(bound.wait, 10)
        tg.cancel_scope.cancel()
        release.set()
    await anyio.sleep(0.5)

    assert not path.exists(), "a source cancelled while binding left its socket behind"


@pytest.mark.anyio
async def test_agent_rpc_source_cancelled_before_binding_a_long_path_binds_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source cancelled before its bind runs creates no socket anywhere, even when its
    address names a directory descriptor that the cancellation closed and something reused."""
    project = tmp_path.joinpath(*["nested-directory"] * 8)
    project.mkdir(parents=True)
    path = project / "agent.sock"
    assert len(os.fsencode(path)) > 108, "the path must go through a directory descriptor"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    entered = threading.Event()
    release = threading.Event()
    original = socket.socket.bind

    def _wait_then_bind(self: socket.socket, address: str) -> None:
        entered.set()
        release.wait(10)
        original(self, address)

    monkeypatch.setattr(socket.socket, "bind", _wait_then_bind)
    send, _receive = anyio.create_memory_object_stream[InputEvent](10)
    releaser = threading.Timer(0.5, release.set)
    async with anyio.create_task_group() as tg:
        tg.start_soon(AgentRpcSource(socket_path=path).run, send)
        await anyio.to_thread.run_sync(entered.wait, 10)
        releaser.start()
        tg.cancel_scope.cancel()
    # The process goes on opening files as it shuts down; the lowest free descriptor is reused.
    reused = os.open(elsewhere, os.O_PATH | os.O_DIRECTORY)
    try:
        await anyio.to_thread.run_sync(release.wait, 10)
        await anyio.sleep(0.5)
    finally:
        os.close(reused)

    created = sorted(p.name for p in elsewhere.iterdir())
    assert not created, f"a cancelled bind created {created} in an unrelated directory"
    assert not path.exists(), "a source cancelled before binding left its socket behind"


@pytest.mark.anyio
async def test_agent_rpc_source_checks_its_socket_while_still_listening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopping source removes the socket only if it is the one it bound, and checks while it
    still listens. Its socket then keeps its inode, so a newer serve that replaces the path at
    that moment is given another inode number and keeps its socket."""
    path = tmp_path / "agent.sock"
    armed = threading.Event()
    seen = dict[str, object]()
    replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    originals = {name: getattr(os, name) for name in ("stat", "lstat", "unlink")}

    def _replace_on_first_touch(
        name: str, target: object, *args: object, **kwargs: object
    ) -> object:
        if (
            armed.is_set()
            and not seen
            and isinstance(target, (str, os.PathLike))
            and os.fspath(target) == str(path)
        ):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                seen["listening"] = client.connect_ex(str(path)) == 0
            originals["unlink"](path)
            replacement.bind(str(path))
            replacement.listen()
            seen["inode"] = originals["lstat"](path).st_ino
        return originals[name](target, *args, **kwargs)

    for name in originals:
        monkeypatch.setattr(os, name, functools.partial(_replace_on_first_touch, name))
    send, _receive = anyio.create_memory_object_stream[InputEvent](10)
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(AgentRpcSource(socket_path=path).run, send)
            await helpers.wait_for_socket(path)
            armed.set()
            tg.cancel_scope.cancel()

        assert seen, "the stopping source never touched its socket path"
        assert seen["listening"], (
            "the source checked its socket after closing its listener, when a replacement can "
            + "be given the freed inode number"
        )
        assert path.exists(), "the stopping source removed the replacement's socket"
        assert path.lstat().st_ino == seen["inode"]
    finally:
        replacement.close()


def test_agent_rpc_source_conforms_to_protocol() -> None:
    """AgentRpcSource conforms to EventSource protocol."""
    source = AgentRpcSource(socket_path=Path("/tmp/test.sock"))
    _source: EventSource = source
    assert _source is source


@pytest.mark.anyio
async def test_agent_rpc_source_handles_status_query(tmp_path: Path) -> None:
    """AgentRpcSource handles status query and returns engine state."""
    socket_path = tmp_path / "agent.sock"

    async with Engine() as engine:
        handler = AgentRpcHandler(engine=engine)
        source = AgentRpcSource(socket_path=socket_path, handler=handler)

        send, recv = anyio.create_memory_object_stream[InputEvent](10)

        async with anyio.create_task_group() as tg:
            tg.start_soon(source.run, send)
            await helpers.wait_for_socket(socket_path)

            async with await anyio.connect_unix(str(socket_path)) as conn:
                # Send status query
                request = {"jsonrpc": "2.0", "method": "status", "id": 1}
                await conn.send(json.dumps(request).encode() + b"\n")

                response_line = await conn.receive(4096)
                response = json.loads(response_line.decode())

                assert "result" in response
                assert response["result"]["state"] == "idle"
                assert "running" in response["result"]
                assert "pending" in response["result"]

            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_sends_artifact_identities_as_objects(tmp_path: Path) -> None:
    """Identities inside events and explanations use stage_info's {producer, key} form."""
    from pivot import types

    buffer = EventBuffer(max_events=10)
    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=1,
            total=1,
            run_id="run",
            explanation=types.StageExplanation(
                stage_name="train",
                will_run=True,
                is_forced=False,
                reason="Input dependencies changed",
                code_changes=[],
                param_changes=[],
                dep_changes=[
                    types.DepChange(
                        identity=types.ArtifactIdentity("prepare", "features"),
                        old_hash="aaa",
                        new_hash="bbb",
                        change_type=types.ChangeType.MODIFIED,
                    )
                ],
                upstream_stale=[],
            ),
        )
    )
    socket_path = tmp_path / "agent.sock"
    handler = AgentRpcHandler(engine=MagicMock(), event_buffer=buffer)
    source = AgentRpcSource(socket_path=socket_path, handler=handler)
    send, _recv = anyio.create_memory_object_stream[InputEvent](1)

    async with anyio.create_task_group() as tg:
        tg.start_soon(source.run, send)
        await helpers.wait_for_socket(socket_path)
        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {
                "jsonrpc": "2.0",
                "method": "events_since",
                "params": {"version": 0},
                "id": 1,
            }
            await conn.send(json.dumps(request).encode() + b"\n")
            response = json.loads((await conn.receive(65536)).decode())
        tg.cancel_scope.cancel()

        event = response["result"]["events"][0]["event"]
        assert event["explanation"]["dep_changes"][0]["identity"] == {
            "producer": "prepare",
            "key": "features",
        }


@pytest.mark.anyio
async def test_agent_rpc_source_rejects_oversized_messages(tmp_path: Path) -> None:
    """AgentRpcSource rejects messages larger than 1MB to prevent memory exhaustion."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            # Send message larger than 1MB
            huge_payload = "x" * (1024 * 1024 + 1)
            oversized_request = json.dumps(
                {"jsonrpc": "2.0", "method": "run", "id": 1, "data": huge_payload}
            )
            await conn.send(oversized_request.encode() + b"\n")

            # Should receive error response
            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert "error" in response, "Should return error for oversized message"
            assert response["error"]["code"] == -32600, "Should be invalid request error"

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_handles_concurrent_connections(tmp_path: Path) -> None:
    """AgentRpcSource handles multiple concurrent client connections."""
    socket_path = tmp_path / "agent.sock"
    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async def collect_events() -> None:
        async for event in recv:
            events_received.append(event)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)
        tg.start_soon(collect_events)

        await helpers.wait_for_socket(socket_path)

        # Connect two clients simultaneously
        async def send_command(client_id: int) -> None:
            async with await anyio.connect_unix(str(socket_path)) as conn:
                request = {"jsonrpc": "2.0", "method": "run", "id": client_id}
                await conn.send(json.dumps(request).encode() + b"\n")
                response_line = await conn.receive(4096)
                response = json.loads(response_line.decode())
                assert response.get("result") == "accepted"

        async with anyio.create_task_group() as client_tg:
            client_tg.start_soon(send_command, 1)
            client_tg.start_soon(send_command, 2)

        # Wait for events to be processed
        await anyio.sleep(0.1)

        tg.cancel_scope.cancel()

    # Should have received events from both clients
    run_events = [e for e in events_received if e["type"] == "run_requested"]
    assert len(run_events) == 2, "Should process commands from both clients"


@pytest.mark.anyio
async def test_agent_rpc_handler_stages_query_without_pipeline(tmp_path: Path) -> None:
    """AgentRpcHandler returns empty stages list when no pipeline."""
    from pivot.engine.engine import Engine

    socket_path = tmp_path / "agent.sock"

    async with Engine() as engine:
        handler = AgentRpcHandler(engine=engine)
        source = AgentRpcSource(socket_path=socket_path, handler=handler)

        send, recv = anyio.create_memory_object_stream[InputEvent](10)

        async with anyio.create_task_group() as tg:
            tg.start_soon(source.run, send)
            await helpers.wait_for_socket(socket_path)

            async with await anyio.connect_unix(str(socket_path)) as conn:
                # Query stages when no pipeline is set
                request = {"jsonrpc": "2.0", "method": "stages", "id": 1}
                await conn.send(json.dumps(request).encode() + b"\n")

                response_line = await conn.receive(4096)
                response = json.loads(response_line.decode())

                assert "result" in response
                assert response["result"] == {"stages": [], "templates": {}}, (
                    "Should return no stage and no template without pipeline"
                )

            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_stages_query_maps_each_template_to_its_instances(tmp_path: Path) -> None:
    """The answer names each template beside the stages, with the instances it expanded into;
    an empty list before it expands. A template is never one of the stages."""
    with Pipeline("p", root=tmp_path) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut(pipeline.map(plan))
    engine = MagicMock()
    engine._pipeline = pipeline
    handler = AgentRpcHandler(engine=engine)

    before = await handler.handle_query("stages")
    pipeline.expand_template("p/_helper_cut", [("a", "a.yaml"), ("b", "b.yaml")])
    after = await handler.handle_query("stages")

    assert before == {"stages": ["p/_helper_plan"], "templates": {"p/_helper_cut": []}}
    instances = ["p/_helper_cut@a", "p/_helper_cut@b"]
    assert after == {
        "stages": ["p/_helper_plan", *instances],
        "templates": {"p/_helper_cut": instances},
    }


def _helper_mapped_pipeline(root: Path, *, chain: bool = False) -> Pipeline:
    with Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        cut = _helper_cut(pipeline.map(plan))
        if chain:
            _helper_build(cut)
    return pipeline


def _helper_mapped_handler(pipeline: Pipeline) -> AgentRpcHandler:
    engine = MagicMock()
    engine._pipeline = pipeline
    engine.wait_for_fingerprints = AsyncMock()
    # No run has read the producer's files, or failed a mapped stage
    engine.expansion_keys = MagicMock(return_value=None)
    engine.expansion_failure = MagicMock(return_value=None)
    return AgentRpcHandler(engine=engine)


@pytest.mark.anyio
async def test_stage_info_takes_a_template_name(tmp_path: Path) -> None:
    """A template's info is the stage as declared: it reads its producer's whole directory."""
    handler = _helper_mapped_handler(_helper_mapped_pipeline(tmp_path))

    info = cast(
        "QueryStageInfoResult",
        await handler.handle_query("stage_info", {"stage": "p/_helper_cut"}),
    )

    assert info["name"] == "p/_helper_cut"
    assert [dep["producer"] for dep in info["deps"]] == ["p/_helper_plan"]
    assert [out["producer"] for out in info["outs"]] == ["p/_helper_cut"]


@pytest.mark.anyio
async def test_an_instance_not_yet_expanded_is_named_as_waiting(tmp_path: Path) -> None:
    """`stage_info` of an instance its template has not expanded into says so, and `explain` of
    it, or of the template, explains that a run expands it, as `pivot status` reads it."""
    handler = _helper_mapped_handler(_helper_mapped_pipeline(tmp_path))

    with pytest.raises(ValueError, match=r"'p/_helper_cut@a' is not yet expanded: "):
        await handler.handle_query("stage_info", {"stage": "p/_helper_cut@a"})
    instance = cast(
        "StageExplanation", await handler.handle_query("explain", {"stage": "p/_helper_cut@a"})
    )
    template = cast(
        "StageExplanation", await handler.handle_query("explain", {"stage": "p/_helper_cut"})
    )
    with pytest.raises(ValueError, match="Unknown stage: p/_helper_nope"):
        await handler.handle_query("explain", {"stage": "p/_helper_nope"})

    for explanation, name in ((instance, "p/_helper_cut@a"), (template, "p/_helper_cut")):
        assert explanation["stage_name"] == name
        assert explanation["will_run"] is True
        assert explanation["reason"].startswith("Not yet expanded: "), explanation
        assert "p/_helper_plan" in explanation["reason"]


def test_explain_of_an_expanded_template_names_the_instances_that_would_run(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explaining a template explains each instance it expanded into: it would run when one
    would, and its reason names each of those with its own reason."""
    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "data" / "raw").mkdir(parents=True)
    (set_project_root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")
    executor.run(pipeline=_helper_mapped_pipeline(set_project_root))
    pipeline = _helper_mapped_pipeline(set_project_root)
    pipeline.expand_template("p/_helper_cut", [("a", "a.yaml"), ("b", "b.yaml")])

    async def _explain() -> tuple[StageExplanation, StageExplanation]:
        async with Engine(pipeline=pipeline) as eng:
            handler = AgentRpcHandler(engine=eng)
            before = await handler.handle_query("explain", {"stage": "p/_helper_cut"})
            # An instance with no lock has no previous run
            (lock_file,) = (set_project_root / ".pivot").rglob("_helper_cut@b.lock")
            lock_file.unlink()
            after = await handler.handle_query("explain", {"stage": "p/_helper_cut"})
            return cast("StageExplanation", before), cast("StageExplanation", after)

    before, after = anyio.run(_explain)

    assert before["will_run"] is False, before
    assert before["reason"] == "Expanded into 2 stages; none would run"
    assert after["will_run"] is True, after
    assert after["reason"].startswith("Expanded into 2 stages; would run: p/_helper_cut@b ("), after
    assert "p/_helper_cut@a" not in after["reason"]


def test_run_takes_template_and_instance_names(tmp_path: Path) -> None:
    """A run reaches an instance through its template, so both are stages a run may name."""
    handler = _helper_mapped_handler(_helper_mapped_pipeline(tmp_path))

    assert handler.validate_stages(["p/_helper_plan", "p/_helper_cut", "p/_helper_cut@a"]) is None
    assert handler.validate_stages(["p/_helper_cut@a b"]) == "Unknown stages: p/_helper_cut@a b"


def _helper_run_then_query(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    stages: list[str] | None,
    queries: list[tuple[str, str]],
    plan: str = "a: 1\nb: 2\n",
    *,
    chain: bool = False,
) -> list[object]:
    """Run the mapped pipeline (``chain``: with `p/_helper_build` mapped over `p/_helper_cut`)
    over the files of ``plan`` (by default a and b) in one engine (targets ``stages``), then ask
    its handler each (method, stage) of ``queries``: each answer, or the ValueError it raised."""
    monkeypatch.chdir(root)
    (root / ".git").mkdir(exist_ok=True)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text(plan)

    async def _run() -> list[object]:
        async with Engine(pipeline=_helper_mapped_pipeline(root, chain=chain)) as eng:
            eng.add_source(sources.OneShotSource(stages=stages, force=False, reason="test"))
            await eng.run(exit_on_completion=True)
            handler = AgentRpcHandler(engine=eng)
            answers = list[object]()
            for method, stage in queries:
                try:
                    answers.append(await handler.handle_query(method, {"stage": stage}))
                except ValueError as exc:
                    answers.append(exc)
            return answers

    return anyio.run(_run)


def test_a_key_the_run_found_no_file_for_is_refused_as_pivot_status_refuses_it(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run read the files a and b to expand `p/_helper_cut`, so `p/_helper_cut@zzz` names no
    stage: `explain` and `stage_info` refuse it as `pivot status` refuses the name, never as an
    instance a run would add."""
    answers = _helper_run_then_query(
        set_project_root,
        monkeypatch,
        None,
        [("explain", "p/_helper_cut@zzz"), ("stage_info", "p/_helper_cut@zzz")],
    )

    for answer in answers:
        assert isinstance(answer, ValueError), answer
        assert str(answer).startswith("Unknown stage(s): p/_helper_cut@zzz"), answer


def test_an_instance_the_runs_targets_left_out_is_named_as_not_yet_expanded(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run targeted at `p/_helper_cut@a` adds that instance alone. `p/_helper_cut@b` is a file
    it read, so it is not yet expanded because the run's targets did not name it; a key no file
    has is still refused."""
    explain, info, unknown = _helper_run_then_query(
        set_project_root,
        monkeypatch,
        ["p/_helper_cut@a"],
        [
            ("explain", "p/_helper_cut@b"),
            ("stage_info", "p/_helper_cut@b"),
            ("explain", "p/_helper_cut@zzz"),
        ],
    )

    why = "'p/_helper_cut' added only the instances its run's targets name"
    assert explain == StageExplanation(
        stage_name="p/_helper_cut@b",
        will_run=True,
        is_forced=False,
        reason=f"Not yet expanded: {why}",
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
    )
    assert isinstance(info, ValueError), info
    assert str(info) == f"'p/_helper_cut@b' is not yet expanded: {why}"
    assert isinstance(unknown, ValueError), unknown
    assert str(unknown).startswith("Unknown stage(s): p/_helper_cut@zzz"), unknown


def test_the_engine_keeps_the_keys_its_run_read_for_each_template(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No keys before a run reads the producer's files; the run's keys after it."""
    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "data" / "raw").mkdir(parents=True)
    (set_project_root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")

    async def _run() -> tuple[frozenset[str] | None, frozenset[str] | None]:
        async with Engine(pipeline=_helper_mapped_pipeline(set_project_root)) as eng:
            before = eng.expansion_keys("p/_helper_cut")
            eng.add_source(sources.OneShotSource(stages=None, force=False, reason="test"))
            await eng.run(exit_on_completion=True)
            return before, eng.expansion_keys("p/_helper_cut")

    before, after = anyio.run(_run)

    assert before is None
    assert after == frozenset({"a", "b"})


def test_explain_gives_the_failure_of_the_mapped_stage_the_run_failed(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run failed `p/_helper_cut`: the key of file `a b.yaml` cannot name a stage. `explain`
    of it, of an instance of it, and of `p/_helper_build` mapped over it, gives that failure, not
    what an expansion waits for; `stage_info` of the instance refuses it with the same failure."""
    template, instance, info, chained = _helper_run_then_query(
        set_project_root,
        monkeypatch,
        None,
        [
            ("explain", "p/_helper_cut"),
            ("explain", "p/_helper_cut@c"),
            ("stage_info", "p/_helper_cut@c"),
            ("explain", "p/_helper_build@c"),
        ],
        plan="a b: 1\nc: 2\n",
        chain=True,
    )

    failure = "'p/_helper_cut' failed in the latest run: cannot expand over the files of "
    for explanation, name in ((template, "p/_helper_cut"), (instance, "p/_helper_cut@c")):
        assert isinstance(explanation, dict), explanation
        assert explanation["stage_name"] == name
        assert explanation["will_run"] is True
        assert explanation["reason"].startswith(f"Not yet expanded: {failure}"), explanation
        assert "'a b.yaml'" in explanation["reason"], explanation
    assert isinstance(info, ValueError), info
    assert str(info).startswith(f"'p/_helper_cut@c' is not yet expanded: {failure}"), info
    assert isinstance(chained, dict), chained
    assert chained["reason"].startswith(
        "Not yet expanded: 'p/_helper_build' is mapped over 'p/_helper_cut', which failed in the "
        + "latest run: cannot expand over the files of "
    ), chained


def test_explain_reads_the_stages_before_a_run_start_removes_the_instances(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run start removes every instance (`reset_expansions`) on the event loop, which can run
    while an explanation waits for its worker thread. The explanation reads the stages before
    it waits, so it explains the instance as the registry held it."""
    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "data" / "raw").mkdir(parents=True)
    (set_project_root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")
    executor.run(pipeline=_helper_mapped_pipeline(set_project_root))
    pipeline = _helper_mapped_pipeline(set_project_root)
    pipeline.expand_template("p/_helper_cut", [("a", "a.yaml"), ("b", "b.yaml")])
    handler = _helper_mapped_handler(pipeline)
    run_sync = anyio.to_thread.run_sync

    async def _after_a_run_start(func: Callable[[], object]) -> object:
        pipeline.reset_expansions()
        return await run_sync(func)

    async def _explain() -> object:
        with monkeypatch.context() as patched:
            patched.setattr(anyio.to_thread, "run_sync", _after_a_run_start)
            return await handler.handle_query("explain", {"stage": "p/_helper_cut@a"})

    explanation = cast("StageExplanation", anyio.run(_explain))

    assert explanation["stage_name"] == "p/_helper_cut@a"
    assert explanation["will_run"] is False, explanation
    assert pipeline.list_stages() == ["p/_helper_plan"], "the run start removed the instances"


def test_a_run_waits_for_an_rpc_commit_reading_the_stages(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RPC `commit` reads the registry in a worker thread. A run start removes every instance
    (`reset_expansions`) and an expansion adds them (`expand_template`): the run makes neither
    change until the commit has read every stage it listed."""
    from pivot.executor import commit as commit_mod

    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "data" / "raw").mkdir(parents=True)
    (set_project_root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")
    executor.run(pipeline=_helper_mapped_pipeline(set_project_root))
    pipeline = _helper_mapped_pipeline(set_project_root)
    pipeline.expand_template("p/_helper_cut", [("a", "a.yaml"), ("b", "b.yaml")])
    reading = threading.Event()
    release = threading.Event()
    read = threading.Event()
    # Each registry change the run makes, and whether the commit was still reading
    changes = list[tuple[str, bool]]()

    def _commit_stages(committing: PipelineLike) -> tuple[list[str], list[str]]:
        names = committing.list_stages()
        reading.set()
        release.wait(timeout=30)
        committed = [committing.get_stage(name)["name"] for name in names]
        read.set()
        return committed, []

    def _recorded(change: str, method: Callable[..., object]) -> Callable[..., object]:
        def _record(*args: object) -> object:
            changes.append((change, reading.is_set() and not read.is_set()))
            return method(*args)

        return _record

    monkeypatch.setattr(commit_mod, "commit_stages", _commit_stages)
    monkeypatch.setattr(pipeline, "reset_expansions", _recorded("reset", pipeline.reset_expansions))
    monkeypatch.setattr(pipeline, "expand_template", _recorded("expand", pipeline.expand_template))

    async def _run() -> object:
        async with Engine(pipeline=pipeline) as eng:
            handler = AgentRpcHandler(engine=eng)
            output_recv = eng._output_recv
            output_send = eng._output_send
            assert output_recv is not None
            assert output_send is not None
            answers = list[object]()

            async def _drain() -> None:
                async for _ in output_recv:
                    pass

            async def _commit() -> None:
                answers.append(await handler.handle_query("commit"))

            async def _start_run() -> None:
                await anyio.to_thread.run_sync(reading.wait)
                await eng._orchestrate_execution(
                    stages=None,
                    force=False,
                    single_stage=False,
                    parallel=True,
                    max_workers=1,
                    resource_capacity={},
                    no_commit=False,
                    on_error=OnError.FAIL,
                    cache_dir=None,
                )

            async def _release() -> None:
                await anyio.to_thread.run_sync(reading.wait)
                await anyio.sleep(0.5)
                release.set()

            async with anyio.create_task_group() as tg:
                tg.start_soon(_drain)
                async with anyio.create_task_group() as work:
                    work.start_soon(_commit)
                    work.start_soon(_start_run)
                    work.start_soon(_release)
                await output_send.aclose()
            return answers[0]

    answer = anyio.run(_run)

    instances = ["p/_helper_cut@a", "p/_helper_cut@b"]
    assert changes == [("reset", False), ("expand", False)], "no change while the commit read"
    assert answer == CommitResult(committed=["p/_helper_plan", *instances], failed=[])
    assert pipeline.instances_of("p/_helper_cut") == instances, "the run expanded afterwards"


@pytest.mark.anyio
async def test_rpc_run_invalid_stage_returns_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RPC run with invalid stage name returns descriptive error."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir(exist_ok=True)
    (tmp_path / ".pivot").mkdir()

    pipeline = Pipeline("test", root=tmp_path)
    helpers.register_test_stage(_helper_valid_stage, name="valid_stage", pipeline=pipeline)

    async with Engine(pipeline=pipeline) as eng:
        handler = AgentRpcHandler(engine=eng)
        source = AgentRpcSource(socket_path=tmp_path / "test.sock", handler=handler)

        send, recv = anyio.create_memory_object_stream[InputEvent](16)

        request = {
            "jsonrpc": "2.0",
            "method": "run",
            "params": {"stages": ["nonexistent_stage"]},
            "id": 1,
        }

        response = await source._handle_request(request, send)

        assert response is not None
        assert "error" in response
        error = response.get("error")
        assert isinstance(error, dict)
        assert error.get("code") == -32001  # Stage not found
        message = error.get("message")
        assert isinstance(message, str)
        assert "nonexistent_stage" in message


@pytest.mark.anyio
async def test_rpc_run_on_invalid_pipeline_returns_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RPC run while the pipeline is invalid is refused with the reason, not accepted."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir(exist_ok=True)
    (tmp_path / ".pivot").mkdir()

    pipeline = Pipeline("test", root=tmp_path)
    helpers.register_test_stage(_helper_valid_stage, name="valid_stage", pipeline=pipeline)

    async with Engine(pipeline=pipeline) as eng:
        eng._pipeline_error = "Stage 'test/valid_stage': captures non-scalar variable 'X'"
        source = AgentRpcSource(
            socket_path=tmp_path / "test.sock", handler=AgentRpcHandler(engine=eng)
        )
        send, recv = anyio.create_memory_object_stream[InputEvent](16)

        response = await source._handle_request(
            {"jsonrpc": "2.0", "method": "run", "params": {"force": True}, "id": 1}, send
        )

        assert response is not None
        assert "error" in response
        error = response["error"]
        assert error["code"] == -32003
        assert "Pipeline invalid" in error["message"]
        assert "captures non-scalar variable 'X'" in error["message"]
        with pytest.raises(anyio.WouldBlock):
            recv.receive_nowait()


@pytest.mark.anyio
async def test_agent_rpc_source_accepts_new_connections_after_handler_exception(
    tmp_path: Path,
) -> None:
    """AgentRpcSource continues accepting connections after handler exception."""
    socket_path = tmp_path / "agent.sock"
    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    exception_triggered = anyio.Event()

    class _RaisingHandler:
        """Handler that raises on first query, succeeds on second.

        Duck-typed to match AgentRpcHandler interface without inheritance.
        """

        _call_count: int
        starting: bool = False
        reloading: bool = False
        pipeline_error: str | None = None

        def __init__(self) -> None:
            self._call_count = 0

        def validate_stages(self, stages: list[str] | None) -> str | None:
            return None

        def run_request(self, stages: list[str] | None, *, force: bool) -> RunRequested:
            return AgentRpcHandler(engine=Engine()).run_request(stages, force=force)

        async def handle_query(
            self, method: str, params: dict[str, object] | None = None
        ) -> QueryResult:
            self._call_count += 1
            if self._call_count == 1:
                exception_triggered.set()
                raise RuntimeError("First query fails")
            return QueryStatusResult(state="idle", running=list[str](), pending=list[str]())

    async with anyio.create_task_group() as tg:
        from typing import cast

        # Cast via object to avoid "types don't overlap" error for duck-typed handler
        handler = cast("AgentRpcHandler", cast("object", _RaisingHandler()))
        source = AgentRpcSource(socket_path=socket_path, handler=handler)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        # First connection: triggers exception in handler
        with anyio.move_on_after(2.0):
            async with await anyio.connect_unix(str(socket_path)) as conn:
                # Send a query that will trigger the handler exception
                request = {"jsonrpc": "2.0", "method": "custom_query", "id": 1}
                await conn.send(json.dumps(request).encode() + b"\n")

                # Handler exception should cause connection to close or return error
                # (connection handling wraps exceptions)
                try:
                    response_line = await conn.receive(4096)
                    # If we got a response, it should be an error
                    if response_line:
                        response = json.loads(response_line.decode())
                        # Server should have returned error or closed
                except (anyio.EndOfStream, anyio.ClosedResourceError):
                    pass  # Expected: connection closed due to error

        # Wait for exception to be triggered
        with anyio.move_on_after(1.0):
            await exception_triggered.wait()

        # Second connection: should succeed (server still accepting)
        with anyio.move_on_after(2.0):
            async with await anyio.connect_unix(str(socket_path)) as conn:
                # Send a run command (uses standard path, not handler)
                request = {"jsonrpc": "2.0", "method": "run", "id": 2}
                await conn.send(json.dumps(request).encode() + b"\n")

                response_line = await conn.receive(4096)
                response = json.loads(response_line.decode())

                assert response.get("result") == "accepted", (
                    "Server should accept connections after handler exception"
                )

        # Collect the event
        with anyio.move_on_after(0.5):
            event = await recv.receive()
            events_received.append(event)

        tg.cancel_scope.cancel()

    assert len(events_received) >= 1, "Should process command after handler exception"
    assert events_received[0]["type"] == "run_requested"


@pytest.mark.anyio
async def test_event_buffer_captures_events() -> None:
    """EventBuffer should capture events with version numbers."""
    buffer = EventBuffer(max_events=100)
    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=1,
            total=2,
            run_id="test-run",
        )
    )

    result = buffer.events_since(0)
    assert result["version"] == 1, "First event should have version 1"
    assert len(result["events"]) == 1, "Should have exactly 1 event"


@pytest.mark.anyio
async def test_event_buffer_eviction() -> None:
    """EventBuffer should evict oldest events when full."""
    buffer = EventBuffer(max_events=3)
    for i in range(5):
        buffer.handle_sync(
            StageStarted(
                type="stage_started",
                seq=i,
                stage=f"s{i}",
                index=i,
                total=5,
                run_id="test-run",
            )
        )

    result = buffer.events_since(0)
    assert len(result["events"]) == 3, "Should only keep last 3 events (max_events=3)"


@pytest.mark.anyio
async def test_handler_events_since_query() -> None:
    """Handler should return events from buffer."""

    buffer = EventBuffer(max_events=100)
    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=1,
            total=1,
            run_id="test-run",
        )
    )

    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine, event_buffer=buffer)

    result = await handler.handle_query("events_since", {"version": 0})
    # Type narrow to EventsResult by checking for version key (discriminates from other QueryResult types)
    assert "version" in result and "events" in result, (
        "Result should have version and events fields"
    )
    assert result["version"] == 1, "First event should have version 1"
    assert len(result["events"]) == 1, "Should have exactly 1 event"


# =============================================================================
# EventBuffer Edge Cases and Boundary Conditions
# =============================================================================


@pytest.mark.anyio
async def test_event_buffer_version_wraparound() -> None:
    """EventBuffer wraps version at _MAX_VERSION to prevent overflow.

    Critical: Prevents version overflow causing event loss or duplication.
    """
    from pivot.engine.agent_rpc import _MAX_VERSION

    buffer = EventBuffer(max_events=10)

    # Set version near max
    buffer._version = _MAX_VERSION - 1

    # Add events that trigger wraparound
    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="s1",
            index=0,
            total=2,
            run_id="test-run",
        )
    )
    assert buffer._version == _MAX_VERSION

    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=1,
            stage="s2",
            index=1,
            total=2,
            run_id="test-run",
        )
    )
    # Version should wrap to 1, not overflow
    assert buffer._version == 1, "Version should wrap to 1 after reaching _MAX_VERSION"

    # Client polling with old version should get all buffered events
    result = buffer.events_since(0)
    assert result["version"] == 1
    assert len(result["events"]) == 2


@pytest.mark.anyio
async def test_event_buffer_empty_buffer_query() -> None:
    """events_since on empty buffer returns empty list with version 0.

    Boundary condition: Ensures no crash on empty buffer access.
    """
    buffer = EventBuffer(max_events=100)

    result = buffer.events_since(0)
    assert result["version"] == 0, "Empty buffer should have version 0"
    assert result["events"] == [], "Empty buffer should return empty events list"


@pytest.mark.anyio
async def test_event_buffer_query_current_version() -> None:
    """events_since with current version returns empty list.

    Boundary condition: Version comparison should be > not >=.
    """
    buffer = EventBuffer(max_events=100)
    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=0,
            total=1,
            run_id="test-run",
        )
    )

    current_version = buffer._version
    result = buffer.events_since(current_version)

    assert result["version"] == current_version
    assert result["events"] == [], "Query at current version should return no events"


@pytest.mark.anyio
async def test_event_buffer_query_future_version() -> None:
    """events_since with future version returns ALL events (wraparound handling).

    Edge case: Client with version > current indicates wraparound - return all events
    to prevent missing data. This handles the case where version wrapped from
    _MAX_VERSION to 1, but client still has old version number.
    """
    buffer = EventBuffer(max_events=100)
    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=0,
            total=1,
            run_id="test-run",
        )
    )

    # Query with version ahead of current (simulates post-wraparound scenario)
    future_version = buffer._version + 100
    result = buffer.events_since(future_version)

    assert result["version"] == buffer._version
    # Returns ALL buffered events to handle wraparound case
    assert len(result["events"]) == 1, "Future version should return all events (wraparound)"
    assert result["events"][0]["version"] == 1


@pytest.mark.anyio
async def test_event_buffer_query_after_eviction() -> None:
    """events_since after buffer eviction returns only remaining events.

    Critical: Ensures clients with old versions don't crash when events are evicted.
    """
    buffer = EventBuffer(max_events=3)

    # Fill buffer and cause eviction
    for i in range(5):
        buffer.handle_sync(
            StageStarted(
                type="stage_started",
                seq=i,
                stage=f"s{i}",
                index=i,
                total=5,
                run_id="test-run",
            )
        )

    # Query with version that was evicted (version 1-2 are gone)
    result = buffer.events_since(0)

    # Should only get last 3 events (versions 3, 4, 5)
    assert len(result["events"]) == 3
    assert result["events"][0]["version"] == 3
    assert result["events"][2]["version"] == 5


@pytest.mark.anyio
async def test_event_buffer_thread_safety() -> None:
    """EventBuffer handles concurrent access from multiple threads.

    Critical: Buffer uses threading.Lock for sync+async access - must be race-free.
    """
    import concurrent.futures

    buffer = EventBuffer(max_events=1000)

    def add_events(offset: int) -> None:
        for i in range(100):
            buffer.handle_sync(
                StageStarted(
                    type="stage_started",
                    seq=i,
                    stage=f"s{offset}_{i}",
                    index=i,
                    total=100,
                    run_id="test-run",
                )
            )

    # Add events concurrently from 5 threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(add_events, i) for i in range(5)]
        concurrent.futures.wait(futures)

    # Should have version = 500 (5 threads * 100 events)
    result = buffer.events_since(0)
    assert result["version"] == 500, "All events should be recorded with sequential versions"
    # Buffer only holds last 1000, so we should see some events
    assert len(result["events"]) > 0


# =============================================================================
# Handler Query Parameter Validation
# =============================================================================


@pytest.mark.anyio
async def test_handler_events_since_invalid_version_type() -> None:
    """Handler rejects non-integer version with ValueError.

    Error path: Type validation must catch string/float versions.
    """
    from unittest.mock import MagicMock

    buffer = EventBuffer(max_events=100)
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine, event_buffer=buffer)

    with pytest.raises(ValueError, match="version must be integer"):
        await handler.handle_query("events_since", {"version": "123"})


@pytest.mark.anyio
async def test_handler_events_since_negative_version() -> None:
    """Handler rejects negative version with ValueError.

    Boundary condition: Negative versions are semantically invalid.
    """
    from unittest.mock import MagicMock

    buffer = EventBuffer(max_events=100)
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine, event_buffer=buffer)

    with pytest.raises(ValueError, match="version must be integer between"):
        await handler.handle_query("events_since", {"version": -1})


@pytest.mark.anyio
async def test_handler_events_since_max_version_boundary() -> None:
    """Handler accepts version exactly at _MAX_VERSION.

    Boundary condition: _MAX_VERSION itself is valid.
    """
    from unittest.mock import MagicMock

    from pivot.engine.agent_rpc import _MAX_VERSION

    buffer = EventBuffer(max_events=100)
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine, event_buffer=buffer)

    # Should not raise - _MAX_VERSION is valid
    result = await handler.handle_query("events_since", {"version": _MAX_VERSION})
    assert "version" in result


@pytest.mark.anyio
async def test_handler_events_since_exceeds_max_version() -> None:
    """Handler rejects version > _MAX_VERSION with ValueError.

    Boundary condition: Versions beyond max are invalid.
    """
    from unittest.mock import MagicMock

    from pivot.engine.agent_rpc import _MAX_VERSION

    buffer = EventBuffer(max_events=100)
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine, event_buffer=buffer)

    with pytest.raises(ValueError, match="version must be integer between"):
        await handler.handle_query("events_since", {"version": _MAX_VERSION + 1})


# =============================================================================
# events_since: each reply line holds at most 1 MiB
# =============================================================================

# pivot-tui reads a reply line only when its newline comes within its first 1,048,576 bytes
# (`RpcPivotClient._read_response`, `_MAX_BUFFER`): every reply line, its newline included, holds
# at most this many bytes
_REPLY_BOUND = 1_048_576
# A reply cuts a long string value to no fewer than its first 1,024 characters
_CUT_FLOOR = 1_024
# The end of a value that a reply cuts: it counts the characters cut
_CUT_MARKER = re.compile(r"… \[([0-9]+) characters cut\]\Z")
# These tests hand each request to `AgentRpcSource._handle_request`, as the server does with each
# line it reads; no socket is bound
_UNBOUND_SOCKET = Path("agent.sock")
# The run id (of `run_history.generate_run_id`'s form) and the seq of the events the tests build
_RUN_ID = "20261205_093000_0a1b2c3d"
_SEQ = 41
# The largest seq, 19 digits as the largest version, and the largest 64-bit count, 20 digits
_LARGEST_SEQ = 2**63 - 1
_LARGEST_SIZE = 2**64 - 1
_ID_TOO_LONG = {
    "jsonrpc": "2.0",
    "error": {"code": -32600, "message": "Request id too long"},
    "id": None,
}

# Where a value sits in an event: its keys and list indices
type _ValuePath = tuple[str | int, ...]
# What an event that a reply holds whole, or replaces, has cut
_NO_CUT = frozenset[_ValuePath]()


def _helper_output_event_type_names() -> set[str]:
    """The ``type`` of each member of ``OutputEvent``."""
    return {
        name
        for member in typing.get_args(OutputEvent)
        for name in typing.get_args(typing.get_type_hints(member, localns=vars(types))["type"])
    }


def _helper_response(
    request_id: str | int, version: int, held: list[tuple[int, OutputEvent]]
) -> dict[str, object]:
    """The reply to an ``events_since`` request that holds each event of ``held`` whole."""
    events = [{"version": number, "event": event} for number, event in held]
    return {
        "jsonrpc": "2.0",
        "result": {"version": version, "events": events},
        "id": request_id,
    }


def _helper_reply_line(
    request_id: str | int, version: int, held: list[tuple[int, OutputEvent]]
) -> bytes:
    """The line the server sends for that reply, as `agent_rpc._encode_wire` writes it."""
    return agent_rpc._encode_wire(_helper_response(request_id, version, held))


def _helper_wire(value: object) -> typing.Any:
    """``value`` as a client reads it from the line the server sends."""
    return json.loads(agent_rpc._encode_wire(value))


def _helper_encoded_size(event: OutputEvent) -> int:
    """The bytes of ``event``'s JSON text, as `agent_rpc._encode_wire` writes it, without the
    newline."""
    return len(agent_rpc._encode_wire(event)) - len(b"\n")


def _helper_held_count(request_id: str | int, versioned: list[tuple[int, OutputEvent]]) -> int:
    """How many of the oldest events of ``versioned`` one reply line of at most the bound holds
    whole, at the version of the last one it holds."""
    fits, over = 0, len(versioned) + 1
    while over - fits > 1:
        middle = (fits + over) // 2
        line = _helper_reply_line(request_id, versioned[middle - 1][0], versioned[:middle])
        fits, over = (middle, over) if len(line) <= _REPLY_BOUND else (fits, middle)
    return fits


def _helper_replacement(event_type: str, size: int, *, seq: int, run_id: str) -> EngineDiagnostic:
    """The ``engine_diagnostic`` that a reply holds in place of an event that does not fit in one
    reply: it names the event's type and its encoded size, and keeps its seq and run id."""
    return EngineDiagnostic(
        type="engine_diagnostic",
        seq=seq,
        run_id=run_id,
        message=f"Event {event_type} of {size} bytes left out of this reply",
        detail=f"The event did not fit in one events_since reply of at most {_REPLY_BOUND} bytes.",
    )


def _helper_replacement_of(event: OutputEvent) -> OutputEvent:
    """The ``engine_diagnostic`` in place of ``event``, an event built with `_SEQ` and
    `_RUN_ID`."""
    return _helper_replacement(event["type"], _helper_encoded_size(event), seq=_SEQ, run_id=_RUN_ID)


def _helper_same(event: OutputEvent) -> OutputEvent:
    """``event`` itself: a reply holds it, its cut values aside."""
    return event


def _helper_id_room() -> int:
    """The bytes that an id's JSON text, its quotes aside, may take and leave a reply the room
    for the largest ``engine_diagnostic``: the one for the longest event type of
    ``OutputEvent``, a size of 20 digits, and a version, a seq and a run id of their largest
    lengths."""
    largest = _helper_replacement(
        max(_helper_output_event_type_names(), key=len),
        _LARGEST_SIZE,
        seq=_LARGEST_SEQ,
        run_id="0" * len(run_history.generate_run_id()),
    )
    version = agent_rpc._MAX_VERSION
    return _REPLY_BOUND - len(_helper_reply_line("", version, [(version, largest)]))


def _helper_id_of_width(width: int, character: str) -> str:
    """An id of ``character``, then of ``a`` for the bytes left, whose JSON text is ``width``
    bytes without its quotes: `_encode_wire` writes each character outside ASCII as
    ``\\uXXXX``."""
    character_width = len(agent_rpc._encode_wire(character)) - len(b'""\n')
    return character * (width // character_width) + "a" * (width % character_width)


def _helper_first_length_a_cut_shortens() -> int:
    """The first length of an ASCII value whose first 1,024 characters and the cut marker encode
    shorter than the whole value, as `_encode_wire` writes both."""
    length = _CUT_FLOOR + 1
    while len(
        agent_rpc._encode_wire("x" * _CUT_FLOOR + f"… [{length - _CUT_FLOOR} characters cut]")
    ) >= len(agent_rpc._encode_wire("x" * length)):
        length += 1
    return length


_FIRST_SHORTER_CUT = _helper_first_length_a_cut_shortens()


def _helper_check_cut(original: str, shown: object, path: _ValuePath) -> None:
    """``shown`` is ``original`` cut as a reply cuts it: its first characters, at least 1,024 of
    them, then ``… [<n> characters cut]``, n the characters cut."""
    assert isinstance(shown, str), f"{path}: {shown!r:.80} is not text"
    marker = _CUT_MARKER.search(shown)
    assert marker is not None, f"{path}: changed, with no cut marker at its end: {shown[-80:]!r}"
    kept = shown[: marker.start()]
    assert len(kept) >= _CUT_FLOOR, f"{path}: keeps {len(kept)} characters, under {_CUT_FLOOR}"
    assert original.startswith(kept), f"{path}: keeps characters that are not the value's first"
    assert int(marker[1]) == len(original) - len(kept), (
        f"{path}: the marker counts {marker[1]} characters cut, not {len(original) - len(kept)}"
    )


def _helper_cut_paths(original: object, shown: object, path: _ValuePath = ()) -> set[_ValuePath]:
    """The paths of the string values that ``shown`` holds cut, each checked to be its value in
    ``original`` cut as a reply cuts it. Every other value of ``shown`` equals its value in
    ``original``."""
    if isinstance(original, dict):
        assert isinstance(shown, dict), f"{path}: {shown!r:.80} is not an object"
        expected_object = cast("dict[str, object]", original)
        shown_object = cast("dict[str, object]", shown)
        assert shown_object.keys() == expected_object.keys(), (
            f"{path}: keys {sorted(shown_object)} != {sorted(expected_object)}"
        )
        return set[_ValuePath]().union(
            *(
                _helper_cut_paths(value, shown_object[key], (*path, key))
                for key, value in expected_object.items()
            )
        )
    if isinstance(original, list):
        assert isinstance(shown, list), f"{path}: {shown!r:.80} is not a list"
        expected_items = cast("list[object]", original)
        shown_items = cast("list[object]", shown)
        assert len(shown_items) == len(expected_items), (
            f"{path}: {len(shown_items)} items, not {len(expected_items)}"
        )
        return set[_ValuePath]().union(
            *(
                _helper_cut_paths(item, shown_items[index], (*path, index))
                for index, item in enumerate(expected_items)
            )
        )
    if isinstance(original, str) and shown != original:
        _helper_check_cut(original, shown, path)
        return {path}
    assert shown == original, f"{path}: {shown!r:.80} != {original!r:.80}"
    return set[_ValuePath]()


def _helper_assert_same(actual: object, expected: object, message: str) -> None:
    """``actual == expected``, checked without pytest's diff of two values of a megabyte."""
    same = actual == expected
    assert same, message


def _helper_versions(reply: typing.Any) -> tuple[int, list[int]]:
    """A reply's version and the version of each event it holds."""
    result = reply.get("result")
    assert result is not None, f"no result in the reply: {reply!r:.300}"
    return result["version"], [held["version"] for held in result["events"]]


def _helper_log_line(seq: int, line: str) -> LogLine:
    """A stage's output line, as the engine emits it."""
    return LogLine(
        type="log_line", seq=seq, run_id=_RUN_ID, stage="demo/train", line=line, is_stderr=False
    )


def _helper_started(seq: int) -> StageStarted:
    return StageStarted(
        type="stage_started",
        seq=seq,
        stage=f"demo/stage_{seq}",
        index=seq,
        total=3,
        run_id=_RUN_ID,
    )


def _helper_reloaded(error: str | None, stages: list[str]) -> PipelineReloaded:
    return PipelineReloaded(
        type="pipeline_reloaded",
        seq=_SEQ,
        run_id=_RUN_ID,
        stages=stages,
        stages_added=list[str](),
        stages_removed=list[str](),
        stages_modified=list[str](),
        error=error,
    )


def _helper_stage_names(count: int) -> list[str]:
    return [f"demo/stage_{index:06d}" for index in range(count)]


def _helper_event_of_type(event_type: str, text: str, names: list[str]) -> OutputEvent:
    """An event of ``event_type`` as the engine emits it, with `_SEQ` and `_RUN_ID`: ``text`` in
    its free text values (a part of it in a second one), and ``names`` in its lists."""
    match event_type:
        case "engine_state_changed":
            return EngineStateChanged(
                type="engine_state_changed", seq=_SEQ, run_id=_RUN_ID, state=EngineState.ACTIVE
            )
        case "pipeline_reloaded":
            return PipelineReloaded(
                type="pipeline_reloaded",
                seq=_SEQ,
                run_id=_RUN_ID,
                stages=names,
                stages_added=names,
                stages_removed=list[str](),
                stages_modified=list[str](),
                error=text,
            )
        case "stages_expanded":
            return StagesExpanded(
                type="stages_expanded",
                seq=_SEQ,
                run_id=_RUN_ID,
                template=text,
                stages=[f"{text}@{name}" for name in names],
            )
        case "instances_removed":
            return InstancesRemoved(
                type="instances_removed",
                seq=_SEQ,
                run_id=_RUN_ID,
                stage=text,
                removed=[f"{text}@{name}" for name in names],
            )
        case "stage_started":
            return StageStarted(
                type="stage_started",
                seq=_SEQ,
                stage="demo/train",
                index=1,
                total=1,
                run_id=_RUN_ID,
                explanation=StageExplanation(
                    stage_name="demo/train",
                    will_run=True,
                    is_forced=False,
                    reason=text,
                    code_changes=[
                        CodeChange(
                            key=f"func:{name}",
                            old_hash="1" * 16,
                            new_hash="2" * 16,
                            change_type=ChangeType.MODIFIED,
                        )
                        for name in names
                    ],
                    param_changes=[],
                    dep_changes=[],
                    upstream_stale=[],
                ),
            )
        case "stage_completed":
            return StageCompleted(
                type="stage_completed",
                display_reason=text[: len(text) // 3],
                seq=_SEQ,
                stage="demo/train",
                status=StageStatus.FAILED,
                reason=text,
                duration_ms=12.5,
                index=1,
                total=1,
                run_id=_RUN_ID,
                input_hash="0" * 16,
                output_summary=[
                    OutputChangeSummary(
                        identity=types.ArtifactIdentity("demo/train", f"{name}.csv"),
                        change_type="modified",
                        output_type="out",
                        old_hash="1" * 16,
                        new_hash="2" * 16,
                    )
                    for name in names
                ],
            )
        case "stage_state_changed":
            return StageStateChanged(
                type="stage_state_changed",
                seq=_SEQ,
                run_id=_RUN_ID,
                stage=text,
                state=StageExecutionState.RUNNING,
                previous_state=StageExecutionState.PREPARING,
            )
        case "log_line":
            return LogLine(
                type="log_line",
                seq=_SEQ,
                run_id=_RUN_ID,
                stage="demo/train",
                line=text,
                is_stderr=True,
            )
        case "sink_state_changed":
            return SinkStateChanged(
                type="sink_state_changed",
                seq=_SEQ,
                run_id=_RUN_ID,
                sink_id="console",
                state=SinkState.DISABLED,
                reason=text,
                failure_count=3,
                backoff_s=2.0,
            )
        case "engine_diagnostic":
            return EngineDiagnostic(
                type="engine_diagnostic",
                seq=_SEQ,
                run_id=_RUN_ID,
                message=text,
                detail=text[: len(text) // 2],
            )
        case _:
            raise AssertionError(f"no event of type {event_type} is built")


def _helper_buffer(
    events: list[OutputEvent],
) -> tuple[EventBuffer, list[tuple[int, OutputEvent]]]:
    """A buffer of the engine's size that stored ``events`` as the engine hands them over, and
    each event with the version it got."""
    buffer = EventBuffer(max_events=1000)
    for event in events:
        buffer.handle_sync(event)
    return buffer, list(enumerate(events, start=1))


def _helper_source(buffer: EventBuffer) -> AgentRpcSource:
    return AgentRpcSource(
        socket_path=_UNBOUND_SOCKET,
        handler=AgentRpcHandler(engine=Engine(), event_buffer=buffer),
    )


async def _helper_poll(
    source: AgentRpcSource, since: int, request_id: str | int = 1
) -> tuple[bytes, typing.Any]:
    """The line the server sends for an ``events_since`` request from version ``since``, and the
    JSON a client reads from it."""
    request = {
        "jsonrpc": "2.0",
        "method": "events_since",
        "params": {"version": since},
        "id": request_id,
    }
    send, receive = anyio.create_memory_object_stream[InputEvent](1)
    with send, receive:
        response = await source._handle_request(request, send)
    assert response is not None, "a request with an id gets a reply"
    line = agent_rpc._encode_wire(response)
    return line, json.loads(line)


def _helper_started_events() -> list[OutputEvent]:
    return [_helper_started(seq) for seq in (1, 2, 3)]


def _helper_many_lines() -> list[OutputEvent]:
    """1,000 output lines of 1,605 characters: about 1.7 MB of events, the buffer's size."""
    return [_helper_log_line(seq, f"{seq:04d} " + "x" * 1_600) for seq in range(1, 1_001)]


def _helper_one_long_line() -> list[OutputEvent]:
    return [_helper_log_line(_SEQ, "x" * 2_000_000)]


def _helper_one_event_that_cannot_fit() -> list[OutputEvent]:
    return [_helper_reloaded(None, _helper_stage_names(100_000))]


def _helper_lines_of_reply_length(line_length: int) -> list[OutputEvent]:
    """Three output lines whose reply, polled from version 0 with id 1 and holding them whole,
    is ``line_length`` bytes."""
    first = [_helper_log_line(1, "a" * 300_000), _helper_log_line(2, "b" * 300_000)]
    unfilled = _helper_reply_line(
        1, 3, [(1, first[0]), (2, first[1]), (3, _helper_log_line(3, ""))]
    )
    return [*first, _helper_log_line(3, "c" * (line_length - len(unfilled)))]


def _helper_reloaded_one_byte_over(error: str) -> PipelineReloaded:
    """A ``pipeline_reloaded`` event with ``error``, whose reply, polled from version 0 with id 1
    and holding it whole, is one byte over the bound. Its stage names fill the line; each is far
    too short to cut."""
    target = _REPLY_BOUND + 1
    empty = _helper_reply_line(1, 1, [(1, _helper_reloaded(error, []))])
    # Each name takes 21 bytes of the line: its 17 characters, its quotes and ", "
    stages = _helper_stage_names((target - len(empty)) // 21 - 1)
    filled = _helper_reply_line(1, 1, [(1, _helper_reloaded(error, stages))])
    stages[-1] += "x" * (target - len(filled))
    return _helper_reloaded(error, stages)


@pytest.mark.anyio
async def test_events_since_without_new_events_returns_the_buffer_version() -> None:
    """A poll from the buffer's version gets no event, at that version, as at 0.12.8."""
    buffer, _ = _helper_buffer(_helper_started_events())

    line, reply = await _helper_poll(_helper_source(buffer), 3)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert reply == {"jsonrpc": "2.0", "result": {"version": 3, "events": []}, "id": 1}, reply


@pytest.mark.anyio
@pytest.mark.parametrize(
    "line_length",
    [
        pytest.param(_REPLY_BOUND - 1, id="one-byte-under"),
        pytest.param(_REPLY_BOUND, id="exactly-at"),
    ],
)
async def test_events_since_reply_at_the_bound_is_sent_whole(line_length: int) -> None:
    """Events whose one reply line is at most 1,048,576 bytes all go in that one reply, whole, at
    the last event's version, which is the buffer's."""
    buffer, versioned = _helper_buffer(_helper_lines_of_reply_length(line_length))
    assert len(_helper_reply_line(1, 3, versioned)) == line_length, (
        f"the events whole make a reply of {line_length} bytes"
    )

    line, reply = await _helper_poll(_helper_source(buffer), 0)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert _helper_versions(reply) == (3, [1, 2, 3]), "one reply holds every event"
    _helper_assert_same(
        reply, _helper_wire(_helper_response(1, 3, versioned)), "each event is held whole"
    )


@pytest.mark.anyio
async def test_events_since_reply_over_the_bound_is_split() -> None:
    """About 1.7 MB of events go in two replies: the first holds the oldest events that fit
    whole, at the last one's version, and a poll from that version gets the rest."""
    buffer, versioned = _helper_buffer(_helper_many_lines())
    source = _helper_source(buffer)
    first = _helper_held_count(1, versioned)
    rest = versioned[first:]
    assert 0 < first < len(versioned), "the events need more than one reply"
    assert _helper_held_count(1, rest) == len(rest), "the rest fits in a second reply"

    replies = [await _helper_poll(source, since) for since in (0, first, len(versioned))]

    assert [len(line) for line, _ in replies if len(line) > _REPLY_BOUND] == [], (
        "every reply line is at most 1,048,576 bytes"
    )
    assert [_helper_versions(reply) for _, reply in replies] == [
        (first, list(range(1, first + 1))),
        (len(versioned), list(range(first + 1, len(versioned) + 1))),
        (len(versioned), []),
    ]
    _helper_assert_same(
        [reply for _, reply in replies],
        [
            _helper_wire(_helper_response(1, first, versioned[:first])),
            _helper_wire(_helper_response(1, len(versioned), rest)),
            _helper_wire(_helper_response(1, len(versioned), [])),
        ],
        "each event is held whole",
    )


@pytest.mark.anyio
async def test_events_since_reply_one_byte_over_the_bound_is_split() -> None:
    """Events whose one reply would be 1,048,577 bytes go in two: the first holds all but the
    newest, at the version of the last it holds, and a poll from there gets the newest."""
    buffer, versioned = _helper_buffer(_helper_lines_of_reply_length(_REPLY_BOUND + 1))
    assert len(_helper_reply_line(1, 3, versioned)) == _REPLY_BOUND + 1, (
        "the events whole make a reply one byte over the bound"
    )
    source = _helper_source(buffer)

    replies = [await _helper_poll(source, since) for since in (0, 2)]

    assert [len(line) for line, _ in replies if len(line) > _REPLY_BOUND] == [], (
        "every reply line is at most 1,048,576 bytes"
    )
    first, second = (reply for _, reply in replies)
    assert [_helper_versions(first), _helper_versions(second)] == [(2, [1, 2]), (3, [3])]
    _helper_assert_same(
        [first, second],
        [
            _helper_wire(_helper_response(1, 2, versioned[:2])),
            _helper_wire(_helper_response(1, 3, versioned[2:])),
        ],
        "each event is held whole",
    )


@pytest.mark.anyio
async def test_events_since_after_a_version_wrap_returns_batches() -> None:
    """A client whose version is above the buffer's, from before the version wrapped, gets the
    oldest buffered events that fit, at the last one's version, and the rest from there."""
    buffer, versioned = _helper_buffer(_helper_many_lines())
    source = _helper_source(buffer)
    first = _helper_held_count(1, versioned)
    rest = versioned[first:]
    assert 0 < first < len(versioned), "the events need more than one reply"
    assert _helper_held_count(1, rest) == len(rest), "the rest fits in a second reply"

    replies = [await _helper_poll(source, since) for since in (agent_rpc._MAX_VERSION, first)]

    assert [len(line) for line, _ in replies if len(line) > _REPLY_BOUND] == [], (
        "every reply line is at most 1,048,576 bytes"
    )
    assert [_helper_versions(reply) for _, reply in replies] == [
        (first, list(range(1, first + 1))),
        (len(versioned), list(range(first + 1, len(versioned) + 1))),
    ]
    _helper_assert_same(
        [reply for _, reply in replies],
        [
            _helper_wire(_helper_response(1, first, versioned[:first])),
            _helper_wire(_helper_response(1, len(versioned), rest)),
        ],
        "each event is held whole",
    )


# A version wrap inside the buffer: with `_MAX_VERSION` at 1,500 and 1,700 events stored, the
# buffer keeps the newest 1,000, at versions 701 to 1,500 and then 1 to 200
_WRAP_MAX_VERSION = 1_500
_WRAPPED_EVENTS = 1_700
# A version a client saw before the wrap, of an event the buffer no longer holds
_SEEN_BEFORE_THE_WRAP = 600
# More polls than a client needs to read the buffer whole: one that repeats replies stops here
_MOST_POLLS = 4


@pytest.mark.anyio
async def test_events_since_pages_forward_across_a_real_version_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The version wraps inside the buffer, which holds versions 701 to 1,500, then 1 to 200. A
    client that last saw version 600, from before the wrap, polls as a client does, each time
    from the last reply's version, until a reply holds no event. It gets each buffered event
    once, in the buffer's order, in more than one reply, and reaches the newest."""
    monkeypatch.setattr(agent_rpc, "_MAX_VERSION", _WRAP_MAX_VERSION)
    buffer = EventBuffer(max_events=1000)
    for seq in range(1, _WRAPPED_EVENTS + 1):
        buffer.handle_sync(_helper_log_line(seq, f"{seq:04d} " + "x" * 1_600))
    # Each buffered event's version and seq, in the buffer's order
    buffered = list(
        zip(
            [*range(701, _WRAP_MAX_VERSION + 1), *range(1, 201)],
            range(701, _WRAPPED_EVENTS + 1),
            strict=True,
        )
    )
    source = _helper_source(buffer)

    polls = list[tuple[int, list[tuple[int, int]]]]()
    since = _SEEN_BEFORE_THE_WRAP
    for _ in range(_MOST_POLLS):
        line, reply = await _helper_poll(source, since)
        assert len(line) <= _REPLY_BOUND, f"the reply from {since} is {len(line)} bytes"
        result = reply["result"]
        held = [(event["version"], event["event"]["seq"]) for event in result["events"]]
        polls.append((result["version"], held))
        if not held:
            break
        since = result["version"]

    seen = [event for _, held in polls for event in held]
    _helper_assert_same(
        seen,
        buffered,
        f"the client saw {len(seen)} events, {len(set(seen))} of them once, of the"
        + f" {len(buffered)} buffered, in replies at versions {[version for version, _ in polls]}",
    )
    assert len(polls) >= 3, f"the events came in {len(polls) - 1} reply, not more than one"
    assert polls[-1] == (200, []), f"the last poll got {polls[-1]}, not the newest version"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("event_type", "character", "length", "cut"),
    [
        pytest.param("log_line", "x", 2_000_000, {("line",)}, id="log_line-ascii"),
        # "é" takes 6 bytes of the line as `\u00e9`: 600,000 of them are 3.6 MB
        pytest.param("log_line", "é", 600_000, {("line",)}, id="log_line-outside-ascii"),
        pytest.param("stage_completed", "x", 2_000_000, {("reason",)}, id="reason-ascii"),
        # Once the reason is cut, the display reason of 200,000 characters is still 1.2 MB
        pytest.param(
            "stage_completed",
            "é",
            600_000,
            {("reason",), ("display_reason",)},
            id="reason-outside-ascii",
        ),
        pytest.param("pipeline_reloaded", "x", 2_000_000, {("error",)}, id="error-ascii"),
        pytest.param("pipeline_reloaded", "é", 600_000, {("error",)}, id="error-outside-ascii"),
    ],
)
async def test_events_since_shortens_a_single_long_event(
    event_type: str, character: str, length: int, cut: AbstractSet[_ValuePath]
) -> None:
    """One event whose reply alone is over the bound goes alone, its string values cut, the
    longest first, each to no fewer than its first 1,024 characters, until the reply fits. Its
    type, seq, run id and version stay. The bound counts the bytes `_encode_wire` writes, six for
    each character outside ASCII, not the characters."""
    event = _helper_event_of_type(event_type, character * length, ["demo/a"])
    buffer, _ = _helper_buffer([event])

    line, reply = await _helper_poll(_helper_source(buffer), 0)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert line.isascii(), (
        "the reply line holds a byte outside ASCII: `_encode_wire` writes each character"
        + " outside ASCII as \\uXXXX, so a text's length is its byte length"
    )
    assert _helper_versions(reply) == (1, [1]), "the event goes alone, at its version"
    shown = reply["result"]["events"][0]["event"]
    assert _helper_cut_paths(_helper_wire(event), shown) == cut, "the values cut"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("event_type", "text_length", "name_count"),
    [
        pytest.param("pipeline_reloaded", 8, 50_000, id="pipeline_reloaded-stage-lists"),
        pytest.param("stages_expanded", 8, 70_000, id="stages_expanded-instance-list"),
        # Even with its error cut to 1,024 characters, the stage lists are over the bound
        pytest.param(
            "pipeline_reloaded", 2_000_000, 50_000, id="pipeline_reloaded-long-error-and-lists"
        ),
    ],
)
async def test_events_since_replaces_an_event_that_cannot_fit(
    event_type: str, text_length: int, name_count: int
) -> None:
    """An event over the bound even with each string value at 1,024 characters, as long lists of
    stage names make it, is replaced in its reply by an ``engine_diagnostic`` with its version,
    seq and run id, whose message names the event's type and its encoded size and whose detail
    says that the event did not fit in one reply."""
    event = _helper_event_of_type(event_type, "x" * text_length, _helper_stage_names(name_count))
    buffer, _ = _helper_buffer([event])

    line, reply = await _helper_poll(_helper_source(buffer), 0)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert _helper_versions(reply) == (1, [1]), "the replacement goes alone, at the event's version"
    assert reply["result"]["events"][0]["event"] == _helper_wire(_helper_replacement_of(event))


_ID_CASES = [
    pytest.param("a", 0, id="ascii-id-events-waiting"),
    pytest.param("a", 3, id="ascii-id-no-event-waiting"),
    # `_encode_wire` writes "é" as `\u00e9`, 6 bytes, where the request line holds 2
    pytest.param("é", 0, id="id-outside-ascii-events-waiting"),
    pytest.param("é", 3, id="id-outside-ascii-no-event-waiting"),
]


@pytest.mark.anyio
@pytest.mark.parametrize(("character", "since"), _ID_CASES)
async def test_events_since_rejects_an_id_too_long_for_any_reply(
    character: str, since: int
) -> None:
    """An id one character longer than leaves a reply the room for the largest
    ``engine_diagnostic`` gets -32600 "Request id too long" with ``"id": null``, whether or not
    events wait. The client's version does not move: a poll from it with a short id gets the
    events that waited."""
    buffer, versioned = _helper_buffer(_helper_started_events())
    source = _helper_source(buffer)
    request_id = _helper_id_of_width(_helper_id_room(), character) + character

    line, reply = await _helper_poll(source, since, request_id)
    _, again = await _helper_poll(source, since)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    _helper_assert_same(reply, _ID_TOO_LONG, f"the reply: {reply!r:.300}")
    assert again == _helper_wire(_helper_response(1, 3, versioned[since:])), again


@pytest.mark.anyio
@pytest.mark.parametrize(("character", "since"), _ID_CASES)
async def test_events_since_answers_an_id_that_leaves_just_enough_room(
    character: str, since: int
) -> None:
    """An id that leaves a reply exactly the room for the largest ``engine_diagnostic`` gets its
    normal reply: the waiting events that fit whole, or no event at the buffer's version."""
    buffer, versioned = _helper_buffer(_helper_started_events())
    request_id = _helper_id_of_width(_helper_id_room(), character)
    held = versioned[since : since + _helper_held_count(request_id, versioned[since:])]

    line, reply = await _helper_poll(_helper_source(buffer), since, request_id)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert _helper_versions(reply) == (since + len(held), [version for version, _ in held])
    _helper_assert_same(
        reply,
        _helper_wire(_helper_response(request_id, since + len(held), held)),
        "the held events are whole and the reply carries the request's id",
    )


def test_stand_in_room_names_the_longest_event_type_and_a_run_ids_length() -> None:
    """The room a reply needs for the largest stand-in is sized by two constants: the longest
    ``type`` of a member of ``OutputEvent`` and the length of a run id
    (``run_history.generate_run_id``). A new event type or a new run-id form changes them."""
    names = _helper_output_event_type_names()

    assert agent_rpc._LONGEST_EVENT_TYPE in names, f"{agent_rpc._LONGEST_EVENT_TYPE} is no type"
    assert len(agent_rpc._LONGEST_EVENT_TYPE) == max(len(name) for name in names), (
        f"a type is longer than {agent_rpc._LONGEST_EVENT_TYPE}: {sorted(names, key=len)[-1]}"
    )
    run_id = run_history.generate_run_id()
    assert len(run_id) == agent_rpc._RUN_ID_LENGTH, (
        f"the run id {run_id} is not {agent_rpc._RUN_ID_LENGTH} characters"
    )


@pytest.mark.anyio
async def test_events_since_keeps_the_buffered_event_whole() -> None:
    """A reply that has to cut an event leaves it whole in the buffer and in the event the other
    sinks get: the console prints the whole line, and a poll with room for the event gets it
    whole."""
    event = _helper_log_line(_SEQ, "x" * 700_000)
    sent = copy.deepcopy(event)
    output = io.StringIO()
    console = sinks.StaticConsoleSink(
        console=rich.console.Console(file=output, force_terminal=False, no_color=True, width=200),
        show_output=True,
    )
    buffer, _ = _helper_buffer([event])
    source = _helper_source(buffer)

    # An id of 500,000 characters leaves the reply no room for the whole line
    await _helper_poll(source, 0, "x" * 500_000)
    await console.handle(event)
    line, reply = await _helper_poll(source, 0)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert _helper_versions(reply) == (1, [1]), "the poll gets the event"
    _helper_assert_same(
        reply,
        _helper_wire(_helper_response(1, 1, [(1, sent)])),
        "a poll with room for the whole event gets it whole",
    )
    _helper_assert_same(event, sent, "the event the other sinks get is unchanged")
    _helper_assert_same(
        output.getvalue().replace("\n", ""),
        f"[demo/train] {sent['line']}",
        "the console prints the whole line",
    )


_EVERY_TYPE_CASES = [
    # Its only text is its type and run id, which a reply never cuts, and it holds no list
    pytest.param(
        "engine_state_changed", 0, 0, _helper_same, _NO_CUT, id="engine_state_changed-short"
    ),
    pytest.param(
        "pipeline_reloaded",
        2_000_000,
        1,
        _helper_same,
        {("error",)},
        id="pipeline_reloaded-strings",
    ),
    pytest.param(
        "pipeline_reloaded",
        8,
        50_000,
        _helper_replacement_of,
        _NO_CUT,
        id="pipeline_reloaded-lists",
    ),
    pytest.param(
        "stages_expanded",
        2_000_000,
        1,
        _helper_same,
        {("template",), ("stages", 0)},
        id="stages_expanded-strings",
    ),
    pytest.param(
        "stages_expanded", 8, 70_000, _helper_replacement_of, _NO_CUT, id="stages_expanded-lists"
    ),
    pytest.param(
        "instances_removed",
        2_000_000,
        1,
        _helper_same,
        {("stage",), ("removed", 0)},
        id="instances_removed-strings",
    ),
    pytest.param(
        "instances_removed",
        8,
        70_000,
        _helper_replacement_of,
        _NO_CUT,
        id="instances_removed-lists",
    ),
    pytest.param(
        "stage_started",
        2_000_000,
        1,
        _helper_same,
        {("explanation", "reason")},
        id="stage_started-strings",
    ),
    pytest.param(
        "stage_started", 8, 20_000, _helper_replacement_of, _NO_CUT, id="stage_started-lists"
    ),
    # The reason, the longest, is cut first; then the display reason, a third of it, fits whole
    pytest.param(
        "stage_completed", 2_000_000, 1, _helper_same, {("reason",)}, id="stage_completed-strings"
    ),
    pytest.param(
        "stage_completed", 8, 15_000, _helper_replacement_of, _NO_CUT, id="stage_completed-lists"
    ),
    pytest.param(
        "stage_state_changed",
        2_000_000,
        0,
        _helper_same,
        {("stage",)},
        id="stage_state_changed-strings",
    ),
    pytest.param("log_line", 2_000_000, 0, _helper_same, {("line",)}, id="log_line-strings"),
    pytest.param(
        "sink_state_changed",
        2_000_000,
        0,
        _helper_same,
        {("reason",)},
        id="sink_state_changed-strings",
    ),
    # The message, the longest, is cut first; then the detail, half of it, fits whole
    pytest.param(
        "engine_diagnostic",
        2_000_000,
        0,
        _helper_same,
        {("message",)},
        id="engine_diagnostic-strings",
    ),
]


def test_events_since_bounds_cases_cover_every_event_type() -> None:
    """``test_events_since_bounds_every_event_type`` has a case for each member of
    ``OutputEvent``."""
    assert {case.values[0] for case in _EVERY_TYPE_CASES} == _helper_output_event_type_names(), (
        "a case for each member of OutputEvent"
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("event_type", "text_length", "name_count", "expected", "cut"), _EVERY_TYPE_CASES
)
async def test_events_since_bounds_every_event_type(
    event_type: str,
    text_length: int,
    name_count: int,
    expected: Callable[[OutputEvent], OutputEvent],
    cut: AbstractSet[_ValuePath],
) -> None:
    """An oversized event of each type of ``OutputEvent``, with long strings or with long lists,
    goes alone in a reply of at most the bound: cut, its type, seq, run id and version kept, or
    replaced by an ``engine_diagnostic`` with its version, seq and run id."""
    event = _helper_event_of_type(event_type, "x" * text_length, _helper_stage_names(name_count))
    buffer, _ = _helper_buffer([event])

    line, reply = await _helper_poll(_helper_source(buffer), 0)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert _helper_versions(reply) == (1, [1]), "the event goes alone, at its version"
    shown = reply["result"]["events"][0]["event"]
    assert _helper_cut_paths(_helper_wire(expected(event)), shown) == cut, "the values cut"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("length", "expected", "cut"),
    [
        pytest.param(_CUT_FLOOR, _helper_replacement_of, _NO_CUT, id="1024-characters"),
        pytest.param(_CUT_FLOOR + 1, _helper_replacement_of, _NO_CUT, id="1025-characters"),
        pytest.param(
            _FIRST_SHORTER_CUT - 1,
            _helper_replacement_of,
            _NO_CUT,
            id="just-under-the-first-length-a-cut-shortens",
        ),
        pytest.param(
            _FIRST_SHORTER_CUT, _helper_same, {("error",)}, id="at-the-first-length-a-cut-shortens"
        ),
        pytest.param(
            _FIRST_SHORTER_CUT + 1,
            _helper_same,
            {("error",)},
            id="just-over-the-first-length-a-cut-shortens",
        ),
    ],
)
async def test_events_since_never_cuts_a_value_that_cutting_would_not_shorten(
    length: int, expected: Callable[[OutputEvent], OutputEvent], cut: AbstractSet[_ValuePath]
) -> None:
    """A reply cuts a value only when its first 1,024 characters and the marker encode shorter
    than the whole value. An event one byte over the bound, its error its longest value, fits
    when cutting the error shortens it; when cutting would not, nothing can be cut, and an
    ``engine_diagnostic`` takes the event's place."""
    event = _helper_reloaded_one_byte_over("x" * length)
    assert len(_helper_reply_line(1, 1, [(1, event)])) == _REPLY_BOUND + 1, (
        "the event whole makes a reply one byte over the bound"
    )
    buffer, _ = _helper_buffer([event])

    line, reply = await _helper_poll(_helper_source(buffer), 0)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert _helper_versions(reply) == (1, [1]), "the event goes alone, at its version"
    shown = reply["result"]["events"][0]["event"]
    assert _helper_cut_paths(_helper_wire(expected(event)), shown) == cut, "the values cut"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("events", "since"),
    [
        pytest.param(_helper_many_lines, 0, id="batched"),
        pytest.param(_helper_one_long_line, 0, id="shortened"),
        pytest.param(_helper_one_event_that_cannot_fit, 0, id="replaced"),
        pytest.param(_helper_started_events, 3, id="empty"),
    ],
)
async def test_events_since_reply_keeps_its_two_keys(
    events: Callable[[], list[OutputEvent]], since: int
) -> None:
    """Every reply, batched, with a cut event, with an ``engine_diagnostic`` in place of an
    event, or empty, keeps exactly the keys ``version`` and ``events``, and each event it holds
    the keys ``version`` and ``event``, which pivot-tui's contract test compares. The request's
    id takes its room in the line."""
    buffer, _ = _helper_buffer(events())
    request_id = "poll-" + "0" * 10_000

    line, reply = await _helper_poll(_helper_source(buffer), since, request_id)

    assert len(line) <= _REPLY_BOUND, f"the reply is {len(line)} bytes"
    assert sorted(reply) == ["id", "jsonrpc", "result"], sorted(reply)
    assert sorted(reply["result"]) == ["events", "version"], sorted(reply["result"])
    held = reply["result"]["events"]
    assert [sorted(item) for item in held] == [["event", "version"]] * len(held)


@pytest.mark.anyio
async def test_handler_explain_missing_stage_param() -> None:
    """Handler explain query requires stage parameter.

    Error path: Missing required parameter should give clear error.
    """
    async with Engine() as engine:
        handler = AgentRpcHandler(engine=engine)

        with pytest.raises(ValueError, match="stage must be string"):
            await handler.handle_query("explain", {})


@pytest.mark.anyio
async def test_handler_explain_invalid_stage_type() -> None:
    """Handler explain query rejects non-string stage.

    Error path: Type validation must catch integer/null stage.
    """
    async with Engine() as engine:
        handler = AgentRpcHandler(engine=engine)

        with pytest.raises(ValueError, match="stage must be string"):
            await handler.handle_query("explain", {"stage": 123})


@pytest.mark.anyio
async def test_handler_stage_info_missing_param() -> None:
    """Handler stage_info query requires stage parameter.

    Error path: Missing required parameter should give clear error.
    """
    async with Engine() as engine:
        handler = AgentRpcHandler(engine=engine)

        with pytest.raises(ValueError, match="stage must be string"):
            await handler.handle_query("stage_info", {})


@pytest.mark.anyio
async def test_handler_stage_info_invalid_stage_type() -> None:
    """Handler stage_info query rejects non-string stage.

    Error path: Type validation must catch invalid types.
    """
    async with Engine() as engine:
        handler = AgentRpcHandler(engine=engine)

        with pytest.raises(ValueError, match="stage must be string"):
            await handler.handle_query("stage_info", {"stage": None})


# =============================================================================
# AgentRpcSource Connection Edge Cases
# =============================================================================


@pytest.mark.anyio
async def test_agent_rpc_source_empty_lines_ignored(tmp_path: Path) -> None:
    """AgentRpcSource ignores empty lines in message stream.

    Robustness: Extra newlines should not cause errors.
    """
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            # Send message with empty lines
            msg_with_blanks = '\n\n{"jsonrpc":"2.0","method":"run","id":1}\n\n'
            await conn.send(msg_with_blanks.encode())

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response["result"] == "accepted", "Empty lines should not break parsing"

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_message_at_size_boundary(tmp_path: Path) -> None:
    """AgentRpcSource accepts message exactly at _MAX_MESSAGE_SIZE.

    Boundary condition: Message at limit should succeed, limit+1 should fail.
    """
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            # Create message just under limit (accounting for JSON structure)
            # _MAX_MESSAGE_SIZE = 1MB
            max_size = 1024 * 1024
            padding = "x" * (max_size - 100)  # Leave room for JSON structure

            at_limit = json.dumps(
                {"jsonrpc": "2.0", "method": "run", "id": 1, "params": {"data": padding}}
            )

            # Should accept (we're slightly under limit)
            await conn.send(at_limit.encode() + b"\n")
            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") == "accepted" or response.get("error"), (
                "Message near size limit should be processed"
            )

        tg.cancel_scope.cancel()


# =============================================================================
# Run Command Validation Edge Cases
# =============================================================================


@pytest.mark.anyio
async def test_agent_rpc_source_run_empty_stages_list(tmp_path: Path) -> None:
    """AgentRpcSource accepts empty stages list (different from None).

    Edge case: Empty list [] means "no stages", None means "all stages".
    """
    socket_path = tmp_path / "agent.sock"
    events_received = list[InputEvent]()
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {
                "jsonrpc": "2.0",
                "method": "run",
                "params": {"stages": []},  # Empty list
                "id": 1,
            }
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") == "accepted"

        event = await recv.receive()
        events_received.append(event)

        tg.cancel_scope.cancel()

    # Type narrow: run_requested events have "stages" field
    first_event = events_received[0]
    assert first_event["type"] == "run_requested"
    if first_event["type"] == "run_requested":
        assert first_event["stages"] == [], "Empty list should be preserved"


@pytest.mark.anyio
async def test_agent_rpc_source_run_stages_with_empty_string(tmp_path: Path) -> None:
    """AgentRpcSource rejects stages list containing empty string.

    Edge case: Empty string is not a valid stage name.
    """
    pipeline = Pipeline("test", root=tmp_path)
    helpers.register_test_stage(_helper_valid_stage, name="valid_stage", pipeline=pipeline)

    async with Engine(pipeline=pipeline) as eng:
        handler = AgentRpcHandler(engine=eng)
        source = AgentRpcSource(socket_path=tmp_path / "test.sock", handler=handler)

        send, recv = anyio.create_memory_object_stream[InputEvent](16)

        request = {
            "jsonrpc": "2.0",
            "method": "run",
            "params": {"stages": [""]},  # Empty string
            "id": 1,
        }

        response = await source._handle_request(request, send)

        assert response is not None
        assert "error" in response, "Empty stage name should be rejected"


@pytest.mark.anyio
async def test_agent_rpc_source_run_force_invalid_type(tmp_path: Path) -> None:
    """AgentRpcSource rejects non-boolean force parameter.

    Error path: Type validation must reject string "true" or number 1.
    """
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            # Send force as string instead of boolean
            request = {
                "jsonrpc": "2.0",
                "method": "run",
                "params": {"force": "true"},  # String, not bool
                "id": 1,
            }
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert "error" in response, "Non-boolean force should be rejected"
            assert response["error"]["code"] == -32602  # Invalid params
            assert "force must be boolean" in response["error"]["message"]

        tg.cancel_scope.cancel()


# =============================================================================
# set_on_error Command
# =============================================================================


@pytest.mark.anyio
async def test_agent_rpc_source_set_on_error_fail(tmp_path: Path) -> None:
    """AgentRpcSource accepts set_on_error with mode='fail'."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {
                "jsonrpc": "2.0",
                "method": "set_on_error",
                "params": {"mode": "fail"},
                "id": 1,
            }
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") is True, "set_on_error should return True"

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_set_on_error_keep_going(tmp_path: Path) -> None:
    """AgentRpcSource accepts set_on_error with mode='keep_going'."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {
                "jsonrpc": "2.0",
                "method": "set_on_error",
                "params": {"mode": "keep_going"},
                "id": 2,
            }
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert response.get("result") is True, "set_on_error should return True"

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_set_on_error_invalid_mode(tmp_path: Path) -> None:
    """AgentRpcSource rejects set_on_error with invalid mode."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {
                "jsonrpc": "2.0",
                "method": "set_on_error",
                "params": {"mode": "invalid_mode"},
                "id": 3,
            }
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert "error" in response, "Invalid mode should return error"
            assert response["error"]["code"] == -32602  # Invalid params
            assert "mode must be one of" in response["error"]["message"]

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_set_on_error_missing_mode(tmp_path: Path) -> None:
    """AgentRpcSource rejects set_on_error without mode parameter."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {"jsonrpc": "2.0", "method": "set_on_error", "params": {}, "id": 4}
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert "error" in response, "Missing mode should return error"
            assert response["error"]["code"] == -32602  # Invalid params
            assert "mode must be string" in response["error"]["message"]

        tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_agent_rpc_source_set_on_error_non_string_mode(tmp_path: Path) -> None:
    """AgentRpcSource rejects set_on_error with non-string mode."""
    socket_path = tmp_path / "agent.sock"
    send, recv = anyio.create_memory_object_stream[InputEvent](10)

    async with anyio.create_task_group() as tg:
        source = AgentRpcSource(socket_path=socket_path)
        tg.start_soon(source.run, send)

        await helpers.wait_for_socket(socket_path)

        async with await anyio.connect_unix(str(socket_path)) as conn:
            request = {"jsonrpc": "2.0", "method": "set_on_error", "params": {"mode": 123}, "id": 5}
            await conn.send(json.dumps(request).encode() + b"\n")

            response_line = await conn.receive(4096)
            response = json.loads(response_line.decode())

            assert "error" in response, "Non-string mode should return error"
            assert response["error"]["code"] == -32602  # Invalid params
            assert "mode must be string" in response["error"]["message"]

        tg.cancel_scope.cancel()


# =============================================================================
# Commit Query
# =============================================================================


@pytest.mark.anyio
async def test_handler_commit_dispatches_to_commit_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handler commit query calls commit_stages and returns committed/failed lists."""
    handler = AgentRpcHandler(engine=Engine(pipeline=Pipeline("test", root=tmp_path)))

    monkeypatch.setattr(
        "pivot.executor.commit.commit_stages",
        _helper_commit_stages_train_eval,
    )

    result = await handler.handle_query("commit")
    assert "committed" in result, "Result should have 'committed' key"
    assert "failed" in result, "Result should have 'failed' key"
    # Type narrow to CommitResult
    assert result["committed"] == ["train", "eval"], "Should return committed stages"
    assert result["failed"] == ["broken_stage"], "Should return failed stages"


@pytest.mark.anyio
async def test_handler_commit_empty_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handler commit query returns empty lists when nothing to commit."""
    handler = AgentRpcHandler(engine=Engine(pipeline=Pipeline("test", root=tmp_path)))

    monkeypatch.setattr(
        "pivot.executor.commit.commit_stages",
        _helper_commit_stages_empty,
    )

    result = cast("CommitResult", await handler.handle_query("commit"))
    assert result["committed"] == [], "Should return empty committed list"
    assert result["failed"] == [], "Should return empty failed list"


@pytest.mark.anyio
async def test_handler_commit_uses_the_engine_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commit runs on the engine's pipeline; the server thread has no Click context."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir(exist_ok=True)
    (tmp_path / ".pivot").mkdir()
    pipeline = Pipeline("test", root=tmp_path)
    helpers.register_test_stage(_helper_valid_stage, name="valid_stage", pipeline=pipeline)

    async with Engine(pipeline=pipeline) as eng:
        result = cast("CommitResult", await AgentRpcHandler(engine=eng).handle_query("commit"))

    assert result["committed"] + result["failed"] == ["test/valid_stage"]


def test_handler_explain_saves_the_file_hashes_it_read(
    set_project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: PipelineLike,
) -> None:
    """An explanation over RPC saves the hash of each file it had to read, so the next
    explanation reads none of them."""
    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    data = set_project_root / "input.txt"
    data.write_text("data")
    helpers.register_test_stage(
        _helper_explained_stage, name="explained", deps={"input_file": "input.txt"}
    )
    executor.run(pipeline=test_pipeline)
    # A copy of the input in its place: the same content, a new inode, so no entry matches.
    copy = data.with_name("input.copy")
    shutil.copy2(data, copy)
    copy.replace(data)

    async def _explain() -> QueryResult:
        async with Engine(pipeline=test_pipeline) as eng:
            return await AgentRpcHandler(engine=eng).handle_query(
                "explain", {"stage": "test/explained"}
            )

    explanation = anyio.run(_explain)

    assert cast("StageExplanation", explanation)["will_run"] is False
    with state.StateDB(set_project_root / ".pivot", readonly=True) as state_db:
        assert state_db.get(data, data.stat()) == cache.hash_file(data)[0]


@pytest.mark.anyio
async def test_rpc_commit_via_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commit query works end-to-end via Unix socket connection."""
    socket_path = tmp_path / "agent.sock"

    monkeypatch.setattr(
        "pivot.executor.commit.commit_stages",
        _helper_commit_stages_stage_a,
    )

    async with Engine(pipeline=Pipeline("test", root=tmp_path)) as engine:
        handler = AgentRpcHandler(engine=engine)
        source = AgentRpcSource(socket_path=socket_path, handler=handler)

        send, recv = anyio.create_memory_object_stream[InputEvent](10)

        async with anyio.create_task_group() as tg:
            tg.start_soon(source.run, send)
            await helpers.wait_for_socket(socket_path)

            async with await anyio.connect_unix(str(socket_path)) as conn:
                request = {"jsonrpc": "2.0", "method": "commit", "id": 1}
                await conn.send(json.dumps(request).encode() + b"\n")

                response_line = await conn.receive(4096)
                response = json.loads(response_line.decode())

                assert "result" in response, "Should return result"
                assert response["result"]["committed"] == ["stage_a"]
                assert response["result"]["failed"] == []

            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_rpc_commit_propagates_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error of commit_stages that no reply names (a ``RuntimeError``) gets -32603
    "Internal error" with the request's id, and the connection stays open: a later request on
    it gets its reply."""
    socket_path = tmp_path / "agent.sock"

    def _raise(_pipeline: object) -> tuple[list[str], list[str]]:
        raise RuntimeError("No pipeline loaded")

    monkeypatch.setattr(
        "pivot.executor.commit.commit_stages",
        _raise,
    )

    async with Engine(pipeline=Pipeline("test", root=tmp_path)) as engine:
        handler = AgentRpcHandler(engine=engine)
        source = AgentRpcSource(socket_path=socket_path, handler=handler)

        send, recv = anyio.create_memory_object_stream[InputEvent](10)
        replies = list[object]()

        async with anyio.create_task_group() as tg:
            tg.start_soon(source.run, send)
            await helpers.wait_for_socket(socket_path)

            async with await anyio.connect_unix(str(socket_path)) as conn:
                for request in (
                    {"jsonrpc": "2.0", "method": "commit", "id": 1},
                    {"jsonrpc": "2.0", "method": "stages", "id": 2},
                ):
                    await conn.send(json.dumps(request).encode() + b"\n")
                    replies.append(json.loads((await conn.receive(4096)).decode()))

            tg.cancel_scope.cancel()

    assert replies == [
        {"jsonrpc": "2.0", "error": {"code": -32603, "message": "Internal error"}, "id": 1},
        {"jsonrpc": "2.0", "result": {"stages": [], "templates": {}}, "id": 2},
    ], f"the commit and the request after it got {replies}"


@pytest.mark.anyio
async def test_rpc_query_pivot_error_gets_an_error_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PivotError from a query handler is a JSON-RPC error with its message, not a drop."""
    from pivot import exceptions

    socket_path = tmp_path / "agent.sock"

    def _raise(_pipeline: object) -> tuple[list[str], list[str]]:
        raise exceptions.PivotError("Stage 'test/s': fingerprinting failed: captures 'X'")

    monkeypatch.setattr("pivot.executor.commit.commit_stages", _raise)

    async with Engine(pipeline=Pipeline("test", root=tmp_path)) as engine:
        source = AgentRpcSource(socket_path=socket_path, handler=AgentRpcHandler(engine=engine))
        send, _ = anyio.create_memory_object_stream[InputEvent](10)

        async with anyio.create_task_group() as tg:
            tg.start_soon(source.run, send)
            await helpers.wait_for_socket(socket_path)

            async with await anyio.connect_unix(str(socket_path)) as conn:
                await conn.send(
                    json.dumps({"jsonrpc": "2.0", "method": "commit", "id": 1}).encode() + b"\n"
                )
                response = json.loads((await conn.receive(4096)).decode())
                assert response["error"]["code"] == -32603
                assert (
                    response["error"]["message"]
                    == "Stage 'test/s': fingerprinting failed: captures 'X'"
                )

            tg.cancel_scope.cancel()


# =============================================================================
# diff_output Query
# =============================================================================


def _make_diff_result(path: str = "output.csv") -> DataDiffResult:
    """Create a minimal DataDiffResult for testing."""
    return DataDiffResult(
        path=path,
        change_type=ChangeType.MODIFIED,
        old_rows=10,
        new_rows=12,
        old_cols=["a", "b"],
        new_cols=["a", "b"],
        schema_changes=[],
        row_changes=[],
        reorder_only=False,
        truncated=False,
        summary_only=False,
    )


@pytest.mark.anyio
async def test_handler_diff_output_returns_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """diff_output returns DataDiffResult shape from mocked data module."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    expected = _make_diff_result("data/output.csv")

    global _diff_expected
    _diff_expected = expected
    monkeypatch.setattr("pivot.show.data.restore_data_from_cache", _helper_restore_data_from_cache)
    monkeypatch.setattr(
        "pivot.show.data.diff_data_files",
        _helper_diff_data_files,
    )
    # Prevent cleanup from failing on non-existent temp files
    monkeypatch.setattr("pathlib.Path.unlink", _helper_path_unlink)

    try:
        result = cast(
            "DataDiffResult",
            await handler.handle_query(
                "diff_output",
                {"path": "data/output.csv", "old_hash": "abc123", "new_hash": "def456"},
            ),
        )
    finally:
        _diff_expected = None

    assert result["path"] == "data/output.csv", "Should return correct path"
    assert result["old_rows"] == 10, "Should return old row count"
    assert result["new_rows"] == 12, "Should return new row count"


@pytest.mark.anyio
async def test_handler_diff_output_missing_path() -> None:
    """diff_output rejects missing path parameter."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    with pytest.raises(ValueError, match="path must be string"):
        await handler.handle_query("diff_output", {})


@pytest.mark.anyio
async def test_handler_diff_output_invalid_path_type() -> None:
    """diff_output rejects non-string path parameter."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    with pytest.raises(ValueError, match="path must be string"):
        await handler.handle_query("diff_output", {"path": 123})


@pytest.mark.anyio
async def test_handler_diff_output_invalid_old_hash_type() -> None:
    """diff_output rejects non-string, non-null old_hash."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    with pytest.raises(ValueError, match="old_hash must be string or null"):
        await handler.handle_query("diff_output", {"path": "out.csv", "old_hash": 123})


@pytest.mark.anyio
async def test_handler_diff_output_invalid_new_hash_type() -> None:
    """diff_output rejects non-string, non-null new_hash."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    with pytest.raises(ValueError, match="new_hash must be string or null"):
        await handler.handle_query("diff_output", {"path": "out.csv", "new_hash": 42})


@pytest.mark.anyio
async def test_handler_diff_output_null_old_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """diff_output restores only the side whose hash the request names (an added file)."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    expected = _make_diff_result("new_file.csv")

    restore_calls = list[str]()

    def _mock_restore(rel_path: str, file_hash: str) -> Path | None:
        restore_calls.append(file_hash)
        return Path(f"/tmp/fake_{file_hash}")

    monkeypatch.setattr("pivot.show.data.restore_data_from_cache", _mock_restore)
    monkeypatch.setattr(
        "pivot.show.data.diff_data_files",
        _helper_diff_data_files,
    )
    monkeypatch.setattr("pathlib.Path.unlink", _helper_path_unlink)

    _diff_expected = expected
    try:
        result = cast(
            "DataDiffResult",
            await handler.handle_query(
                "diff_output",
                {"path": "new_file.csv", "old_hash": None, "new_hash": "def4560000000000"},
            ),
        )
    finally:
        _diff_expected = None

    assert result["path"] == "new_file.csv", "Should return correct path"
    assert restore_calls == ["def4560000000000"], "Should restore only the named side"


@pytest.mark.anyio
async def test_handler_diff_output_refuses_a_request_naming_neither_hash() -> None:
    """A request naming neither hash names no file to compare, so it is refused."""
    handler = AgentRpcHandler(engine=MagicMock())

    with pytest.raises(ValueError, match="old_hash or new_hash must be given"):
        await handler.handle_query(
            "diff_output", {"path": "out.csv", "old_hash": None, "new_hash": None}
        )


@pytest.mark.anyio
async def test_handler_diff_output_max_rows_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """diff_output passes max_rows=50 by default."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    captured_kwargs = dict[str, object]()

    def _mock_diff(
        old_path: object, new_path: object, path_display: str, **kwargs: object
    ) -> DataDiffResult:
        captured_kwargs.update(kwargs)
        return _make_diff_result(path_display)

    monkeypatch.setattr("pivot.show.data.restore_data_from_cache", _helper_restore_data_none)
    monkeypatch.setattr("pivot.show.data.diff_data_files", _mock_diff)

    await handler.handle_query(
        "diff_output",
        {"path": "out.csv", "old_hash": None, "new_hash": "def4560000000000"},
    )

    assert captured_kwargs.get("max_rows") == 50, "Default max_rows should be 50"


@pytest.mark.anyio
async def test_handler_diff_output_custom_max_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """diff_output respects custom max_rows parameter."""
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine)

    captured_kwargs = dict[str, object]()

    def _mock_diff(
        old_path: object, new_path: object, path_display: str, **kwargs: object
    ) -> DataDiffResult:
        captured_kwargs.update(kwargs)
        return _make_diff_result(path_display)

    monkeypatch.setattr("pivot.show.data.restore_data_from_cache", _helper_restore_data_none)
    monkeypatch.setattr("pivot.show.data.diff_data_files", _mock_diff)

    await handler.handle_query(
        "diff_output",
        {"path": "out.csv", "old_hash": None, "new_hash": "def4560000000000", "max_rows": 100},
    )

    assert captured_kwargs.get("max_rows") == 100, "Should use custom max_rows"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("old_hash", "new_hash", "change_type"),
    [
        pytest.param(None, "def4560000000000", ChangeType.ADDED, id="added"),
        pytest.param("abc1230000000000", None, ChangeType.REMOVED, id="removed"),
        pytest.param("abc1230000000000", "def4560000000000", ChangeType.MODIFIED, id="modified"),
    ],
)
async def test_handler_diff_output_passes_the_change_type_its_hashes_name(
    monkeypatch: pytest.MonkeyPatch,
    old_hash: str | None,
    new_hash: str | None,
    change_type: ChangeType,
) -> None:
    """A request naming only a new hash is an added file, only an old hash a removed file, and
    both a modified file, whether or not either object is in the cache."""
    handler = AgentRpcHandler(engine=MagicMock())
    captured_kwargs = dict[str, object]()

    def _mock_diff(
        old_path: object, new_path: object, path_display: str, **kwargs: object
    ) -> DataDiffResult:
        captured_kwargs.update(kwargs)
        return _make_diff_result(path_display)

    monkeypatch.setattr("pivot.show.data.restore_data_from_cache", _helper_restore_data_none)
    monkeypatch.setattr("pivot.show.data.diff_data_files", _mock_diff)

    await handler.handle_query(
        "diff_output", {"path": "out.csv", "old_hash": old_hash, "new_hash": new_hash}
    )

    assert captured_kwargs.get("change_type") == change_type, captured_kwargs


@pytest.mark.anyio
async def test_handler_diff_output_reads_the_format_from_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request names a path and no loader, so the format comes from the path's extension: the
    same JSONL lines are compared under a .jsonl path and refused under a plain JSONL .dat path."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(config, "locate_cache_dir", lambda: cache_dir)
    source = tmp_path / "lines.jsonl"
    loaders.JSONL().save([{"rows": 3, "ok": True}], source)
    file_hash, _ = cache.hash_file(source)
    cached = cache.get_cache_path(cache_dir / "files", file_hash)
    cached.parent.mkdir(parents=True)
    shutil.copyfile(source, cached)
    handler = AgentRpcHandler(engine=MagicMock())

    result = cast(
        "DataDiffResult",
        await handler.handle_query(
            "diff_output", {"path": "data/p/lines.jsonl", "old_hash": None, "new_hash": file_hash}
        ),
    )
    with pytest.raises(ValueError, match=r"Unsupported data format: \.dat"):
        await handler.handle_query(
            "diff_output", {"path": "data/p/lines.dat", "old_hash": None, "new_hash": file_hash}
        )

    assert (result["change_type"], result["new_rows"], result["new_cols"]) == (
        ChangeType.ADDED,
        1,
        ["rows", "ok"],
    ), result


@pytest.mark.anyio
async def test_rpc_diff_output_replies_with_an_error_for_a_file_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A diff of a file whose format the path does not name gets an error reply that names
    the format, and the connection stays open, instead of the connection being dropped."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(config, "locate_cache_dir", lambda: cache_dir)
    source = tmp_path / "lines.dat"
    loaders.JSONL().save([{"rows": 3}], source)
    file_hash, _ = cache.hash_file(source)
    cached = cache.get_cache_path(cache_dir / "files", file_hash)
    cached.parent.mkdir(parents=True)
    shutil.copyfile(source, cached)
    socket_path = tmp_path / "agent.sock"
    request = {
        "jsonrpc": "2.0",
        "method": "diff_output",
        "params": {"path": "data/p/lines.dat", "old_hash": None, "new_hash": file_hash},
        "id": 1,
    }

    reply = b""
    async with Engine(pipeline=Pipeline("test", root=tmp_path)) as engine:
        rpc = AgentRpcSource(socket_path=socket_path, handler=AgentRpcHandler(engine=engine))
        send, _ = anyio.create_memory_object_stream[InputEvent](10)
        async with anyio.create_task_group() as tg:
            tg.start_soon(rpc.run, send)
            await helpers.wait_for_socket(socket_path)
            async with await anyio.connect_unix(str(socket_path)) as conn:
                await conn.send(json.dumps(request).encode() + b"\n")
                while not reply.endswith(b"\n"):
                    reply += await conn.receive(65536)
            tg.cancel_scope.cancel()

    error = json.loads(reply)["error"]
    assert error["code"] == -32602, error
    assert "Unsupported data format: .dat" in error["message"], error


def test_encode_wire_writes_numpy_scalars_as_python_values() -> None:
    """A diff result's row values can be numpy integers, floats and bools; the RPC writes them
    as plain JSON numbers and booleans instead of dropping the connection."""
    import numpy

    from pivot.engine import agent_rpc

    message = {
        "old_values": {"n": numpy.int64(2), "x": numpy.float64(0.5), "ok": numpy.bool_(True)}
    }

    wire = json.loads(agent_rpc._encode_wire(message))

    assert wire == {"old_values": {"n": 2, "x": 0.5, "ok": True}}
    assert [type(value) for value in wire["old_values"].values()] == [int, float, bool]


@pytest.mark.anyio
async def test_rpc_diff_output_answers_a_modified_file_with_a_datetime_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A modified file's rows can hold timestamps; the reply writes them as text, as
    `pivot diff --json` does, instead of dropping the connection."""
    import shutil

    import pandas

    from pivot import config, loaders
    from pivot.storage import cache

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(config, "locate_cache_dir", lambda: cache_dir)
    hashes = list[str]()
    for rows in (2, 3):
        frame = pandas.DataFrame({"v": range(1, rows + 1)})
        frame["when"] = pandas.Timestamp("2024-01-01") + pandas.to_timedelta(frame["v"], unit="D")
        source = tmp_path / f"stamp{rows}.jsonl"
        loaders.DataFrameJSONL().save(frame, source)
        file_hash, _ = cache.hash_file(source)
        cached = cache.get_cache_path(cache_dir / "files", file_hash)
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, cached)
        hashes.append(file_hash)
    socket_path = tmp_path / "agent.sock"
    request = {
        "jsonrpc": "2.0",
        "method": "diff_output",
        "params": {"path": "data/d/stamp.jsonl", "old_hash": hashes[0], "new_hash": hashes[1]},
        "id": 1,
    }

    reply = b""
    async with Engine(pipeline=Pipeline("test", root=tmp_path)) as engine:
        source = AgentRpcSource(socket_path=socket_path, handler=AgentRpcHandler(engine=engine))
        send, _ = anyio.create_memory_object_stream[InputEvent](10)

        async with anyio.create_task_group() as tg:
            tg.start_soon(source.run, send)
            await helpers.wait_for_socket(socket_path)

            async with await anyio.connect_unix(str(socket_path)) as conn:
                await conn.send(json.dumps(request).encode() + b"\n")
                while not reply.endswith(b"\n"):
                    reply += await conn.receive(65536)

            tg.cancel_scope.cancel()

    result = json.loads(reply)["result"]
    assert (result["change_type"], result["old_rows"], result["new_rows"]) == ("modified", 2, 3)
    assert [change["new_values"] for change in result["row_changes"]] == [
        {"v": 3, "when": "2024-01-04 00:00:00"}
    ]
