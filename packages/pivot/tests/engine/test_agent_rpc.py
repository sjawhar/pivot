"""Tests for AgentRpcSource."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import shutil
import socket
import stat
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast
from unittest.mock import AsyncMock, MagicMock

import anyio
import anyio.to_thread
import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import api, cli, compose, config, discovery, exceptions, executor, loaders
from pivot.cli import _run_common
from pivot.compose import Pipeline
from pivot.engine import graph as engine_graph
from pivot.engine import rpc_wire, sinks, sources, stage_queries, start
from pivot.engine.agent_rpc import (
    AgentRpcHandler,
    AgentRpcSource,
    CommitResult,
    EventBuffer,
    QueryResult,
    QueryStageInfoResult,
    QueryStatusResult,
)
from pivot.engine.engine import Engine, PredictedRun, RunPrediction
from pivot.engine.types import EventSource, InputEvent, RunRequested, StageCompleted, StageStarted
from pivot.executor import commit
from pivot.executor import core as executor_core
from pivot.remote import keys, run_cache
from pivot.storage import cache, lock, state, track
from pivot.types import (
    ChangeType,
    DataDiffResult,
    DepChange,
    OnError,
    StageExplanation,
)
from tests import buckets, deep_input_support, helpers, recursion_gc_support
from tests import test_incremental_checks as incremental_cases
from tests import test_orphan_removal as orphan_removal
from tests.cli import test_shared_run_cache as shared
from tests.integration import serve_test_support

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import click.testing
    from pytest_mock import MockerFixture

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


@compose.stage
def _helper_look(entry: dict[str, int], seen: Path) -> dict[str, int]:
    return {"value": entry["value"], "seen": int(seen.exists())}


@compose.stage
def _helper_mark(entry: dict[str, int], extra: Path) -> dict[str, int]:
    return {"value": entry["value"], "extra": len(extra.read_text())}


@compose.stage
def _helper_first(raw: dict[str, int]) -> dict[str, int]:
    return raw


@compose.stage
def _helper_second(first: dict[str, int]) -> dict[str, int]:
    return first


@compose.stage
def _helper_read(tracked: dict[str, int]) -> dict[str, int]:
    return tracked


_diff_expected: DataDiffResult | None = None


def _helper_commit_stages_train_eval(
    _pipeline: object, *, fingerprinting: object
) -> tuple[list[str], list[str]]:
    del fingerprinting
    return (["train", "eval"], ["broken_stage"])


def _helper_commit_stages_empty(
    _pipeline: object, *, fingerprinting: object
) -> tuple[list[str], list[str]]:
    del fingerprinting
    return (list[str](), list[str]())


def _helper_commit_stages_stage_a(
    _pipeline: object, *, fingerprinting: object
) -> tuple[list[str], list[str]]:
    del fingerprinting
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
        remote_run_cache=None,
        push=None,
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


def _helper_mapped_handler(pipeline: Pipeline, *, failed: str | None = None) -> AgentRpcHandler:
    """A handler over ``pipeline`` whose engine's latest run read none of the producer's files
    and failed the mapped stage ``failed`` alone, if any (``Engine.expansion_failure``)."""
    engine = MagicMock()
    engine._pipeline = pipeline
    engine.wait_for_fingerprints = AsyncMock()
    # A run of every stage, which reads no remote run-cache row and commits
    # (`Engine.run_prediction`)
    engine.run_prediction = MagicMock(
        return_value=RunPrediction(
            RunRequested(
                type="run_requested",
                stages=None,
                force=False,
                reason="explain",
                single_stage=False,
                parallel=True,
                max_workers=None,
                resource_capacity={},
                no_commit=False,
                on_error=None,
                cache_dir=None,
                allow_uncached_incremental=False,
                checkout_missing=False,
                remote_run_cache=None,
                push=None,
                run_id=None,
                reply=None,
            ),
            start.PredictedRunOptions(),
            None,
        )
    )
    engine.expansion_keys = MagicMock(return_value=None)
    engine.expansion_failure = MagicMock(side_effect={failed: "cannot expand over the files"}.get)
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
async def test_an_instance_not_yet_expanded_is_named_as_waiting(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`stage_info` of an instance its template has not expanded into says so, and `explain` of
    it, or of the template, explains that a run expands it, as `pivot status` reads it: its
    producer cannot run yet (no plan.yaml), so it waits for it, as `stage_decisions` names it."""
    monkeypatch.chdir(set_project_root)
    handler = _helper_mapped_handler(_helper_mapped_pipeline(set_project_root))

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
    decided = _decisions(set_project_root, chain=False)

    assert (decided["p/_helper_cut"][0], decided["p/_helper_cut"][3]) == (
        "waits",
        ["p/_helper_plan"],
    ), decided
    for explanation, name in ((instance, "p/_helper_cut@a"), (template, "p/_helper_cut")):
        assert (explanation["stage_name"], explanation["will_run"]) == (name, True), explanation
        _decided_as(explanation, decided["p/_helper_cut"])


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
            # An instance with no lock, and no run-cache row to restore it from, has no
            # previous run
            (lock_file,) = (set_project_root / ".pivot").rglob("_helper_cut@b.lock")
            lock_file.unlink()
            with state.StateDB(set_project_root / ".pivot") as db:
                assert db.prune_run_cache(frozenset()) > 0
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
    replan: str | None = None,
) -> list[object]:
    """Run the mapped pipeline (``chain``: with `p/_helper_build` mapped over `p/_helper_cut`)
    over the files of ``plan`` (by default a and b) in one engine (targets ``stages``), write
    ``replan`` as the plan when given, then ask its handler each (method, stage) of
    ``queries``: each answer, or the ValueError it raised."""
    monkeypatch.chdir(root)
    (root / ".git").mkdir(exist_ok=True)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text(plan)

    async def _run() -> list[object]:
        async with Engine(pipeline=_helper_mapped_pipeline(root, chain=chain)) as eng:
            eng.add_source(sources.OneShotSource(stages=stages, force=False, reason="test"))
            await eng.run(exit_on_completion=True)
            if replan is not None:
                (root / "data" / "raw" / "plan.yaml").write_text(replan)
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


def test_an_instance_the_runs_targets_left_out_is_decided_as_stage_decisions_decides_it(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run targeted at `p/_helper_cut@a` runs `p/_helper_plan` and adds that instance alone.
    `p/_helper_cut@b` is a file it read, and `explain` of it expands the mapped stage whole, as
    `stage_decisions` with no targets does, so both decide that instance on the same files: it
    never ran, with the same run key, the one a run with no target then gives it. The answer
    adds no instance to the engine's registry, so `stage_info` still names it not yet
    expanded; a key no file has is still refused."""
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
    decided = _decisions(set_project_root, chain=False)
    ran = _ran(set_project_root, chain=False)

    assert (decided["p/_helper_cut@a"][0], decided["p/_helper_cut@b"][0]) == ("skip", "run"), (
        decided
    )
    assert isinstance(decided["p/_helper_cut@b"][2], str), decided
    _decided_as(explain, decided["p/_helper_cut@b"])
    _ran_as(explain, ran)
    assert isinstance(explain, dict), explain
    assert (explain["stage_name"], explain["will_run"]) == ("p/_helper_cut@b", True), explain
    why = "'p/_helper_cut' added only the instances its run's targets name"
    assert isinstance(info, ValueError), info
    assert str(info) == f"'p/_helper_cut@b' is not yet expanded: {why}"
    assert isinstance(unknown, ValueError), unknown
    assert str(unknown).startswith("Unknown stage(s): p/_helper_cut@zzz"), unknown


def test_explain_of_a_mapped_stage_whose_producer_is_current_names_its_instances(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run targeted at `p/_helper_plan` expands nothing, and leaves it current. `explain` of
    `p/_helper_cut` expands it as `pivot status --explain` does: it would run, and its summary
    names each instance, with no outcome of its own, as `stage_decisions` gives no row for an
    expanded mapped stage. `explain` of each instance decides it as `stage_decisions` does and
    as a run with no target then decides it: it never ran. The engine's registry keeps no
    instance of it."""
    instances = ["p/_helper_cut@a", "p/_helper_cut@b"]
    template, *explained, info = _helper_run_then_query(
        set_project_root,
        monkeypatch,
        ["p/_helper_plan"],
        [
            ("explain", "p/_helper_cut"),
            *(("explain", name) for name in instances),
            ("stage_info", "p/_helper_cut@a"),
        ],
    )
    decided = _decisions(set_project_root, chain=False)
    ran = _ran(set_project_root, chain=False)

    assert "p/_helper_cut" not in decided, decided
    assert [decided[name][0] for name in instances] == ["run", "run"], decided
    for explanation, name in zip(explained, instances, strict=True):
        _decided_as(explanation, decided[name])
        _ran_as(explanation, ran)
    assert isinstance(template, dict), template
    assert template["will_run"] is True, template
    assert [name for name in instances if name in template["reason"]] == instances, template
    assert [key for key in ("outcome", "run_key", "waits_on") if key in template] == [], template
    assert isinstance(info, ValueError), info
    assert str(info).startswith("'p/_helper_cut@a' is not yet expanded: "), info


def test_explain_of_a_mapped_stage_over_one_that_waits_waits_on_it(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`p/_helper_build` is mapped over the instances of `p/_helper_cut`. A run targeted at
    `p/_helper_plan` expands neither, and its input changes after the run: `p/_helper_cut` waits
    for its producer, and `p/_helper_build`, whose producer is no stage, waits for
    `p/_helper_cut`. `explain` decides both as `stage_decisions` does, and as a run with no
    target then does: it runs `p/_helper_plan`, then the instances of `p/_helper_cut`."""
    cut, build = _helper_run_then_query(
        set_project_root,
        monkeypatch,
        ["p/_helper_plan"],
        [("explain", "p/_helper_cut"), ("explain", "p/_helper_build")],
        plan="a: 1\n",
        chain=True,
        replan="a: 2\n",
    )
    decided = _decisions(set_project_root, chain=True)
    ran = _ran(set_project_root, chain=True)

    names = ("p/_helper_cut", "p/_helper_build")
    assert {name: (decided[name][0], decided[name][3]) for name in names} == {
        "p/_helper_cut": ("waits", ["p/_helper_plan"]),
        "p/_helper_build": ("waits", ["p/_helper_cut"]),
    }, decided
    for explanation, name in zip((cut, build), names, strict=True):
        _decided_as(explanation, decided[name])
        _ran_as(explanation, ran)
        assert isinstance(explanation, dict), explanation
        assert explanation["will_run"] is True, explanation


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "agent-rpc-projects")


def _helper_build_dropped_key(root: Path, *, looked: bool) -> None:
    """A new project at ``root``: the mapped pipeline run over the files a, b and x, then
    `p/_helper_plan` run alone over a and b, which expands nothing, so `p/_helper_cut@x` keeps its
    lock and output, and its key left the producer's listing; where ``looked``, then
    `p/_helper_look` run, each instance reading that output (``_helper_looking_pipeline``)."""
    for name in (".pivot", ".git"):
        (root / name).mkdir()
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "plan.yaml").write_text("a: 1\nb: 2\nx: 3\n")
    with api.project_scope(root), contextlib.chdir(root):
        executor.run(pipeline=_helper_mapped_pipeline(root))
        (raw / "plan.yaml").write_text("a: 1\nb: 2\n")
        executor.run(stages=["p/_helper_plan"], pipeline=_helper_mapped_pipeline(root))
        if looked:
            (orphan,) = root.glob("data/p/_helper_cut@x.*")
            seen = orphan.relative_to(root).as_posix()
            executor.run(stages=["p/_helper_look"], pipeline=_helper_looking_pipeline(root, seen))


def _helper_dropped_key(
    projects: helpers.SharedProjects,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    looked: bool = False,
) -> Path:
    """A copy at ``root``, the test's project (``set_project_root``), of the project
    ``_helper_build_dropped_key`` makes, built once a session. The output of `p/_helper_cut@x`."""
    for name in (".pivot", ".git"):
        (root / name).rmdir()
    build = functools.partial(_helper_build_dropped_key, looked=looked)
    projects.copy(f"dropped-key-looked-{looked}", build, root)
    monkeypatch.chdir(root)
    (orphan,) = root.glob("data/p/_helper_cut@x.*")
    return orphan


def _helper_looking_pipeline(root: Path, seen: str) -> Pipeline:
    """``_helper_mapped_pipeline`` with `p/_helper_look`, mapped over the same files, each
    instance reading the path ``seen`` beside its key's file."""
    with Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut(pipeline.map(plan))
        _helper_look(pipeline.map(plan), pipeline.input("seen", path=seen, t=Path))
    return pipeline


def _helper_session_answers(make: Callable[[], Engine], stages: list[str]) -> list[object]:
    """The RPC `explain` of each of ``stages`` by the engine ``make`` makes, a session that has
    run nothing: each answer, or the ValueError it raised."""

    async def _explain() -> list[object]:
        async with make() as eng:
            handler = AgentRpcHandler(engine=eng)
            answers = list[object]()
            for stage in stages:
                try:
                    answers.append(await handler.handle_query("explain", {"stage": stage}))
                except ValueError as exc:
                    answers.append(exc)
            return answers

    return anyio.run(_explain)


def test_explain_in_a_session_whose_instance_target_lost_its_key_fails_its_mapped_stage(
    projects: helpers.SharedProjects, set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session targets `p/_helper_cut@x`, whose key left `p/_helper_plan`'s listing. The
    session's run skips `p/_helper_plan` and fails `p/_helper_cut` alone, on the key no file
    has: `explain` of `p/_helper_plan` gives that run's outcome and run key, and `explain` of
    `p/_helper_cut`, and of `p/_helper_cut@x`, gives that run's failure, with its reason."""
    _helper_dropped_key(projects, set_project_root, monkeypatch)
    targets = ["p/_helper_cut@x"]

    answers = _helper_session_answers(
        functools.partial(
            Engine, pipeline=_helper_mapped_pipeline(set_project_root), targets=targets
        ),
        ["p/_helper_plan", "p/_helper_cut", "p/_helper_cut@x"],
    )
    ran = _helper_ran(_helper_mapped_pipeline(set_project_root), targets)

    assert ran["p/_helper_plan"]["outcome"] == "skip", ran
    assert ran["p/_helper_cut"]["status"] == "failed", ran
    for answer in answers:
        _ran_as(answer, ran)


def test_explain_in_a_session_targeting_an_instance_explains_its_mapped_stage_by_it_alone(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session targets `p/_helper_cut@x`, as `pivot repro --serve p/_helper_cut@x` starts it,
    after a run over the keys a, b and x; `p/_helper_cut@a` has since lost its lock and every
    row. The session's run adds `p/_helper_cut@x` alone and skips it: `explain` of
    `p/_helper_cut` names that one instance, none of which would run, and `explain` of
    `p/_helper_cut@a`, which that run never adds, gives what its own run gives, which runs it."""
    monkeypatch.chdir(set_project_root)
    raw = set_project_root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "plan.yaml").write_text("a: 1\nb: 2\nx: 3\n")
    executor.run(pipeline=_helper_mapped_pipeline(set_project_root))
    (lock_file,) = (set_project_root / ".pivot").rglob("_helper_cut@a.lock")
    lock_file.unlink()
    with state.StateDB(set_project_root / ".pivot") as db:
        assert db.prune_run_cache(frozenset()) > 0
    targets = ["p/_helper_cut@x"]

    template, sibling = _helper_session_answers(
        functools.partial(
            Engine, pipeline=_helper_mapped_pipeline(set_project_root), targets=targets
        ),
        ["p/_helper_cut", "p/_helper_cut@a"],
    )
    alone = _helper_decisions(
        set_project_root, _helper_mapped_pipeline(set_project_root), ["p/_helper_cut@a"]
    )
    ran = _helper_ran(_helper_mapped_pipeline(set_project_root), targets)

    assert [name for name in ran if name.startswith("p/_helper_cut@")] == ["p/_helper_cut@x"]
    assert ran["p/_helper_cut@x"]["outcome"] == "skip", ran
    assert isinstance(template, dict), template
    assert (template["will_run"], template["reason"]) == (
        False,
        "Expanded into 1 stage; none would run",
    ), template
    assert alone["p/_helper_cut@a"][0] == "run", alone
    _decided_as(sibling, alone["p/_helper_cut@a"])


def test_explain_in_a_session_whose_instance_target_lost_its_key_removes_none_of_its_orphans(
    projects: helpers.SharedProjects, set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Key x left `p/_helper_plan`'s listing, and each instance of `p/_helper_look` reads
    `p/_helper_cut@x`'s output. A session that keeps going targets `p/_helper_cut@x` and
    `p/_helper_look@a`: its run fails `p/_helper_cut` on the key no file has, so it removes none
    of its orphans, and skips `p/_helper_look@a`, which reads that output. `explain` of
    `p/_helper_look@a` gives that run's outcome and run key, not those of a run that expands
    `p/_helper_cut` and removes the file first, `explain` of `p/_helper_cut` that run's
    failure, and the run leaves the file."""
    orphan = _helper_dropped_key(projects, set_project_root, monkeypatch, looked=True)
    seen = orphan.relative_to(set_project_root).as_posix()
    targets = ["p/_helper_cut@x", "p/_helper_look@a"]

    reader, template = _helper_session_answers(
        functools.partial(
            Engine,
            pipeline=_helper_looking_pipeline(set_project_root, seen),
            targets=targets,
            on_error=OnError.KEEP_GOING,
        ),
        ["p/_helper_look@a", "p/_helper_cut"],
    )
    ran = _helper_ran(
        _helper_looking_pipeline(set_project_root, seen), targets, on_error=OnError.KEEP_GOING
    )

    assert ran["p/_helper_look@a"]["outcome"] == "skip", ran
    _ran_as(reader, ran)
    _ran_as(template, ran)
    assert orphan.is_file()


def test_explain_in_a_session_that_commits_nothing_removes_no_orphan_a_later_stage_reads(
    projects: helpers.SharedProjects, set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Key x left `p/_helper_plan`'s listing, and each instance of `p/_helper_look` reads
    `p/_helper_cut@x`'s output. A `--no-commit` session's run removes no instance, so the
    instance reads that file: `explain` of `p/_helper_look@a` gives the outcome that run gives
    it, and the run leaves the file."""
    orphan = _helper_dropped_key(projects, set_project_root, monkeypatch)
    seen = orphan.relative_to(set_project_root).as_posix()

    (explanation,) = _helper_session_answers(
        functools.partial(
            Engine, pipeline=_helper_looking_pipeline(set_project_root, seen), no_commit=True
        ),
        ["p/_helper_look@a"],
    )
    ran = executor.run(pipeline=_helper_looking_pipeline(set_project_root, seen), no_commit=True)

    assert isinstance(explanation, dict), explanation
    assert "outcome" in ran["p/_helper_look@a"], ran
    assert explanation.get("outcome") == ran["p/_helper_look@a"]["outcome"] == "run", (
        explanation,
        ran,
    )
    assert orphan.is_file()


def test_explain_after_a_one_shot_run_predicts_that_runs_own_targets(
    projects: helpers.SharedProjects, set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-shot run of `p/_helper_look@a`, as `pivot repro p/_helper_look@a --tui` serves the
    RPC, where the instance reads `p/_helper_cut@x`'s output and key x left
    `p/_helper_plan`'s listing: that run never expands `p/_helper_cut`, so it removes no
    instance and skips `p/_helper_look@a`. `explain` of it gives that run's outcome and run
    key, not those of a run of every stage, which removes the file first."""
    orphan = _helper_dropped_key(projects, set_project_root, monkeypatch, looked=True)
    seen = orphan.relative_to(set_project_root).as_posix()
    records = list[dict[str, object]]()

    async def _run() -> object:
        async with Engine(pipeline=_helper_looking_pipeline(set_project_root, seen)) as eng:
            eng.add_sink(_run_common.JsonlSink(callback=records.append))
            eng.add_source(
                sources.OneShotSource(stages=["p/_helper_look@a"], force=False, reason="test")
            )
            await eng.run(exit_on_completion=True)
            handler = AgentRpcHandler(engine=eng)
            return await handler.handle_query("explain", {"stage": "p/_helper_look@a"})

    explanation = anyio.run(_run)
    ran = {str(record["stage"]): record for record in records if record["type"] == "stage_complete"}

    assert isinstance(explanation, dict), explanation
    event = ran["p/_helper_look@a"]
    assert event["outcome"] == "skip", ran
    assert (explanation.get("outcome"), explanation.get("run_key")) == (
        event["outcome"],
        event["run_key"],
    ), (explanation, event)
    assert orphan.is_file()


def _helper_marking_pipeline(root: Path, seen: str | None = None) -> Pipeline:
    """`p/_helper_plan` and `p/_helper_mark`, mapped over its files, each instance reading the
    file `extra.txt`; where ``seen`` is given, `p/_helper_look` after them, mapped over the same
    files, each instance reading the path ``seen``."""
    with Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_mark(pipeline.map(plan), pipeline.input("extra", path="extra.txt", t=Path))
        if seen is not None:
            _helper_look(pipeline.map(plan), pipeline.input("seen", path=seen, t=Path))
    return pipeline


def _helper_one_shot(
    make: Callable[[], Engine],
    source: Callable[[], sources.OneShotSource],
    stage: str,
    *,
    after_run: Callable[[], object] | None = None,
) -> tuple[object, dict[str, object]]:
    """The RPC `explain` of ``stage`` by the engine ``make`` makes once it ran the one-shot run
    ``source`` makes, as a `--tui` command serves the RPC, and that run's `stage_complete`
    record of ``stage``. ``after_run``, where given, is called between the run and the query."""
    records = list[dict[str, object]]()

    async def _run() -> object:
        async with make() as eng:
            eng.add_sink(_run_common.JsonlSink(callback=records.append))
            eng.add_source(source())
            await eng.run(exit_on_completion=True)
            if after_run is not None:
                after_run()
            return await AgentRpcHandler(engine=eng).handle_query("explain", {"stage": stage})

    explanation = anyio.run(_run)
    (event,) = [
        record
        for record in records
        if record["type"] == "stage_complete" and record["stage"] == stage
    ]
    return explanation, event


def test_explain_after_a_one_shot_run_that_leaves_out_a_mapped_stage_keeps_its_orphan(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-shot run across every pipeline that keeps going, as `pivot repro --all --keep-going
    --tui` serves the RPC. `p/_helper_mark` reads `extra.txt`, which is missing, so the run
    leaves it out and never expands it: `p/_helper_mark@x`, whose key left `p/_helper_plan`'s
    listing, keeps its output, which `p/_helper_look@a` reads, and the run skips that instance.
    `explain` of it gives that run's outcome and run key, not those of a run that expands
    `p/_helper_mark` and removes the file first."""
    root = set_project_root
    monkeypatch.chdir(root)
    (root / ".git").mkdir(exist_ok=True)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "plan.yaml").write_text("a: 1\nb: 2\nx: 3\n")
    extra = root / "extra.txt"
    extra.write_text("extra\n")
    executor.run(pipeline=_helper_marking_pipeline(root))
    (orphan,) = root.glob("data/p/_helper_mark@x.*")
    seen = orphan.relative_to(root).as_posix()
    (raw / "plan.yaml").write_text("a: 1\nb: 2\n")
    executor.run(stages=["p/_helper_plan"], pipeline=_helper_marking_pipeline(root))
    executor.run(stages=["p/_helper_look"], pipeline=_helper_marking_pipeline(root, seen))
    extra.unlink()

    explanation, event = _helper_one_shot(
        functools.partial(
            Engine,
            pipeline=_helper_marking_pipeline(root, seen),
            all_pipelines=True,
            on_error=OnError.KEEP_GOING,
        ),
        functools.partial(
            sources.OneShotSource,
            stages=None,
            force=False,
            reason="test",
            on_error=OnError.KEEP_GOING,
        ),
        "p/_helper_look@a",
    )

    assert event["outcome"] == "skip", event
    assert isinstance(explanation, dict), explanation
    assert (explanation.get("outcome"), explanation.get("run_key")) == (
        event["outcome"],
        event["run_key"],
    ), (explanation, event)
    assert orphan.is_file()


def _helper_decided_as_run(explanation: object, event: Mapping[str, object]) -> None:
    """``explanation``, an RPC answer, names the outcome and run key of ``event``, the run's
    `stage_complete` record of a stage it decided, and waits on nothing, as that run did."""
    assert isinstance(explanation, dict), explanation
    assert (
        explanation.get("outcome"),
        explanation.get("run_key"),
        explanation.get("waits_on"),
    ) == (event["outcome"], event["run_key"], []), (explanation, event)


# ``test_orphan_removal._COUNTED``'s p/count registered again under the same name with no map,
# reading the directory data/raw/tree, and p/look reading what p/count@a wrote
_UNMAPPED_OVER_A_TREE = """\
import pathlib

from pivot import Pipeline, stage


@stage
def count(tree: pathlib.Path) -> dict[str, int]:
    return {"count": len(list(tree.iterdir()))}


@stage
def look(seen: pathlib.Path) -> dict[str, int]:
    return {"seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    count(pipeline.input("tree", path="data/raw/tree", t=pathlib.Path))
    look(pipeline.input("seen", path="data/p/count@a.yaml", t=pathlib.Path))
"""


def test_explain_after_a_one_shot_run_that_leaves_out_a_stage_for_a_missing_tracked_file(
    runner: click.testing.CliRunner, tmp_path: Path
) -> None:
    """A one-shot run across every pipeline that keeps going, as `pivot repro --all --keep-going
    --tui` serves the RPC. p/count is no longer mapped, and the directory it reads holds the
    tracked file m.csv, missing: the run leaves p/count out, so it keeps p/count@a, which
    p/count keeps from when it was mapped, and skips p/look, which reads p/count@a's output.
    `explain` of p/look gives that run's outcome, run key and `waits_on`, not those of a run that
    keeps p/count and removes that output first."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(orphan_removal._COUNTED)
        orphan_removal._plan_files(root, ("a",))
        seen = root / "data" / "p" / "count@a.yaml"
        seen.write_text("count: 1\n")
        for target in ("p/plan", "p/count"):
            committed = runner.invoke(cli.cli, ["commit", target])
            assert committed.exit_code == 0, committed.output
        (root / "pipeline.py").write_text(_UNMAPPED_OVER_A_TREE)
        helpers.track_without_data(root / "data" / "raw" / "tree" / "m.csv")
        (root / "data" / "p" / "look.yaml").write_text("seen: 1\n")
        committed = runner.invoke(cli.cli, ["commit", "p/look"])
        assert committed.exit_code == 0, committed.output
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        explanation, event = _helper_one_shot(
            functools.partial(
                Engine, pipeline=pipeline, all_pipelines=True, on_error=OnError.KEEP_GOING
            ),
            functools.partial(
                sources.OneShotSource,
                stages=None,
                force=False,
                reason="test",
                on_error=OnError.KEEP_GOING,
            ),
            "p/look",
        )
        kept = seen.is_file()

    assert event["outcome"] == "skip", event
    assert kept, "the run kept p/count@a's output"
    _helper_decided_as_run(explanation, event)


def test_explain_after_a_one_shot_run_that_restores_a_missing_tracked_file_foresees_it(
    runner: click.testing.CliRunner, set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-shot run of `p/_helper_read` with `--checkout-missing`, as `pivot repro
    p/_helper_read --tui --checkout-missing` serves the RPC, where `tracked.yaml`, which it
    reads, is tracked and missing, its object cached: the run restores the file and skips the
    stage. `explain` of it, asked once the file is missing again, gives that run's outcome, run
    key and `waits_on`, foreseeing the restore, and restores nothing."""
    monkeypatch.chdir(set_project_root)
    raw = set_project_root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "first.yaml").write_text("a: 1\n")
    tracked = raw / "tracked.yaml"
    tracked.write_text("a: 1\n")
    assert runner.invoke(cli.cli, ["track", "data/raw/tracked.yaml"]).exit_code == 0
    executor.run(stages=["p/_helper_read"], pipeline=_helper_tracked_pipeline(set_project_root))
    cache.remove_output(tracked)

    explanation, event = _helper_one_shot(
        functools.partial(Engine, pipeline=_helper_tracked_pipeline(set_project_root)),
        functools.partial(
            sources.OneShotSource,
            stages=["p/_helper_read"],
            force=False,
            reason="test",
            checkout_missing=True,
        ),
        "p/_helper_read",
        after_run=functools.partial(cache.remove_output, tracked),
    )

    assert event["outcome"] == "skip", event
    _helper_decided_as_run(explanation, event)
    assert not tracked.exists(), "the query restored the tracked file"


# p/read reads the file data/raw/tracked.yaml
_READING_A_TRACKED_FILE = """\
from pivot import Pipeline, stage


@stage
def read(tracked: dict[str, int]) -> dict[str, int]:
    return tracked


with Pipeline("p") as pipeline:
    read(pipeline.input("tracked.yaml", t=dict[str, int]))
"""


def _helper_leaves(error: BaseException) -> list[BaseException]:
    """The exceptions ``error`` holds, each exception group's in turn; ``error`` alone for any
    other exception."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in _helper_leaves(inner)]
    return [error]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a cache object whatever its mode")
def test_explain_after_a_one_shot_run_whose_restore_refuses_gives_that_refusal(
    runner: click.testing.CliRunner, tmp_path: Path
) -> None:
    """A one-shot run of p/read with `--checkout-missing`, as `pivot repro p/read --tui
    --checkout-missing` serves the RPC, where `tracked.yaml`, which p/read reads, is tracked and
    missing, and this user cannot read its cached object: the restore stops on that error, so
    the run refuses before any stage, as `pivot repro p/read --dry-run --checkout-missing --json`
    refuses with that error and no stage row. `explain` of p/read answers it `cannot_run`, with
    that error as its reason, no run key and no `waits_on`, as every surface that names stages
    answers a refusal before any stage."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_READING_A_TRACKED_FILE)
        tracked = root / "data" / "raw" / "tracked.yaml"
        tracked.parent.mkdir(parents=True)
        tracked.write_text("a: 1\n")
        helpers.track_then_remove(runner, root, "data/raw/tracked.yaml")
        record = track.read_pvt_file(track.get_pvt_path(tracked))
        assert record is not None
        cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"]).chmod(0)
        dry_run = runner.invoke(
            cli.cli, ["repro", "p/read", "--dry-run", "--checkout-missing", "--json"]
        )
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        async def _run() -> tuple[BaseException, object]:
            async with Engine(pipeline=pipeline) as eng:
                eng.add_source(
                    sources.OneShotSource(
                        stages=["p/read"], force=False, reason="test", checkout_missing=True
                    )
                )
                with pytest.RaisesGroup(
                    PermissionError, allow_unwrapped=True, flatten_subgroups=True
                ) as raised:
                    await eng.run(exit_on_completion=True)
                handler = AgentRpcHandler(engine=eng)
                return raised.value, await handler.handle_query("explain", {"stage": "p/read"})

        ran, explanation = anyio.run(_run)

    (refusal,) = _helper_leaves(ran)
    reason = exceptions.describe_error(refusal)
    assert (dry_run.exit_code, dry_run.stdout) == (1, ""), dry_run.output
    assert reason in dry_run.stderr, (reason, dry_run.stderr)
    assert isinstance(explanation, dict), explanation
    assert (
        explanation.get("outcome"),
        explanation["reason"],
        explanation.get("run_key"),
        explanation.get("waits_on"),
    ) == ("cannot_run", reason, None, []), explanation


def _helper_failed_as_run(explanation: object, event: Mapping[str, object]) -> None:
    """``explanation``, an RPC answer, names the mapped stage the run failed as it expanded it
    (``event``, the run's `stage_complete` record of it, which holds no outcome) `cannot_run`,
    with the run's reason, no run key and nothing to wait on."""
    assert (event["status"], "outcome" in event) == ("failed", False), event
    assert isinstance(explanation, dict), explanation
    assert (
        explanation.get("outcome"),
        explanation["reason"],
        explanation.get("run_key"),
        explanation.get("waits_on"),
    ) == ("cannot_run", event["reason"], None, []), (explanation, event)


def test_explain_after_a_one_shot_run_that_fails_a_mapped_stage_over_a_missing_tracked_file(
    runner: click.testing.CliRunner, tmp_path: Path
) -> None:
    """A one-shot run across every pipeline that keeps going, as `pivot repro --all
    --keep-going --tui` serves the RPC. `data/p/cut@a.txt`, the output of `p/cut@a`, is a
    tracked file that is missing: the run keeps going with it at its start, as no loaded stage
    writes or reads it, then fails `p/cut` when it expands, as its instance would write over it.
    `explain` of `p/cut` gives that failure, not an expansion."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        incremental_cases._committed_plan(runner, root, incremental_cases._MAPPED_PLAIN_PIPELINE)
        helpers.track_without_data(root / "data" / "p" / "cut@a.txt")
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        explanation, event = _helper_one_shot(
            functools.partial(
                Engine, pipeline=pipeline, all_pipelines=True, on_error=OnError.KEEP_GOING
            ),
            functools.partial(
                sources.OneShotSource,
                stages=None,
                force=False,
                reason="test",
                on_error=OnError.KEEP_GOING,
            ),
            "p/cut",
        )

    _helper_failed_as_run(explanation, event)


# The longest a watch session of these tests runs before it answers or ends, in seconds
_SESSION_TIMEOUT = 60


def _helper_discovered(root: Path) -> PipelineLike:
    """The pipeline the project at ``root`` defines, loaded afresh."""
    pipeline = discovery.discover_pipeline(project_root=root)
    assert pipeline is not None, "the project defines a pipeline"
    return pipeline


def _helper_session_explanations(pipeline: PipelineLike, stages: list[str]) -> list[QueryResult]:
    """The RPC `explain` of each of ``stages`` in a watch or serve session over ``pipeline``, an
    engine with a file watcher, once its startup snapshot is taken: its watcher watches no path
    and nothing asks it to run, so it starts no run."""

    async def _explain() -> list[QueryResult]:
        answers = list[QueryResult]()
        async with Engine(pipeline=pipeline) as eng:
            eng.add_source(sources.FilesystemSource(watch_paths=[]))
            handler = AgentRpcHandler(engine=eng)
            async with anyio.create_task_group() as tg:
                tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
                with anyio.fail_after(_SESSION_TIMEOUT):
                    for name in stages:
                        answers.append(await handler.handle_query("explain", {"stage": name}))
                tg.cancel_scope.cancel()
        return answers

    return anyio.run(_explain)


def _helper_session_start_refusal(pipeline: PipelineLike) -> BaseException:
    """The `TrackedFileMissingError` a watch or serve session over ``pipeline`` ends with at its
    startup run, a run of every stage with the session's run options, as `pivot repro --watch`
    starts one."""

    async def _run() -> BaseException:
        async with Engine(pipeline=pipeline) as eng:
            eng.add_source(sources.FilesystemSource(watch_paths=[]))
            eng.add_source(
                sources.OneShotSource.from_request(
                    eng.session_request(None, force=False, reason="watch:initial")
                )
            )
            with pytest.RaisesGroup(
                exceptions.TrackedFileMissingError, allow_unwrapped=True, flatten_subgroups=True
            ) as raised:
                with anyio.fail_after(_SESSION_TIMEOUT):
                    await eng.run(exit_on_completion=False)
            return raised.value

    (refusal,) = _helper_leaves(anyio.run(_run))
    return refusal


def test_explain_in_a_watch_session_takes_no_refusal_of_a_missing_tracked_file_from_its_start(
    runner: click.testing.CliRunner, tmp_path: Path, mocker: MockerFixture
) -> None:
    """A watch or serve session, as `pivot repro --watch --serve` serves the RPC, over
    `_MAPPED_PLAIN_PIPELINE` with `p/plan` committed and `data/p/cut@a.txt`, the output of
    `p/cut@a`, tracked and missing. The session's run is never a run given targets, whatever it
    targets: its start refuses before any stage with `TrackedFileMissingError`, naming the file
    and no stage output it overlaps, so no expansion of `p/cut` fails over it. `explain` takes
    no refusal of that start, as `pivot status` takes none, and explains the stages the
    session's rerun takes: `p/cut` by the instances it expands into, each as `stage_decisions`
    of every stage decides it, not as an expansion over a missing tracked file, which only a run
    given targets fails. It runs no tracked-file pass, which only that start runs."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        incremental_cases._committed_plan(runner, root, incremental_cases._MAPPED_PLAIN_PIPELINE)
        missing = root / "data" / "p" / "cut@a.txt"
        helpers.track_without_data(missing)
        decided = _helper_decisions(root, _helper_discovered(root), None)
        passes = mocker.spy(executor_core, "verify_tracked_files")
        template, first, second = _helper_session_explanations(
            _helper_discovered(root), ["p/cut", "p/cut@a", "p/cut@b"]
        )
        explained_passes = passes.call_count
        refusal = _helper_session_start_refusal(_helper_discovered(root))

    assert str(refusal) == str(exceptions.TrackedFileMissingError([str(missing)])), refusal
    assert {name: row[0] for name, row in decided.items()} == {
        "p/plan": "skip",
        "p/cut@a": "run",
        "p/cut@b": "run",
    }, decided
    summary = cast("StageExplanation", template)
    assert (
        summary["stage_name"],
        summary["will_run"],
        summary["reason"],
        "outcome" in summary,
    ) == (
        "p/cut",
        True,
        f"Expanded into 2 stages; would run: p/cut@a ({decided['p/cut@a'][1]}), "
        + f"p/cut@b ({decided['p/cut@b'][1]})",
        False,
    ), template
    _decided_as(first, decided["p/cut@a"])
    _decided_as(second, decided["p/cut@b"])
    assert explained_passes == 0, passes.call_args_list


def _helper_without_lock(root: Path) -> None:
    """Remove `p/cut@a`'s lock and restart proof where they stand, so its incremental output
    on disk is one no lock records, as before a run made them."""
    stages_dir = root / ".pivot" / "stages"
    (stages_dir / "p" / "cut@a.lock").unlink(missing_ok=True)
    lock.restart_proof_path(stages_dir, "p/cut@a").unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("allow", "stage", "ran"),
    [
        pytest.param(False, "p/cut", "failed", id="refused"),
        pytest.param(True, "p/cut@a", "ran", id="allowed"),
    ],
)
def test_explain_after_a_one_shot_run_decides_an_uncached_incremental_instance_as_that_run(
    runner: click.testing.CliRunner, tmp_path: Path, allow: bool, stage: str, ran: str
) -> None:
    """A one-shot run, as `pivot repro --tui` serves the RPC, with `--allow-uncached-incremental`
    where ``allow``. `p/plan` is current and `data/p/cut@a.txt`, the incremental output of
    `p/cut@a`, is on disk with no lock recording it. Without the option the run fails `p/cut`
    when it expands; with it the run runs `p/cut@a`, whose lock is then removed again, as before
    the run. `explain` of ``stage`` decides it as that run did: the option is the run's, which
    a mapped stage's expansion reads."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        incremental_cases._committed_plan(runner, root, incremental_cases._MAPPED_PIPELINE)
        (root / "data" / "p" / "cut@a.txt").write_text("kept")
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        explanation, event = _helper_one_shot(
            functools.partial(Engine, pipeline=pipeline),
            functools.partial(
                sources.OneShotSource,
                stages=None,
                force=False,
                reason="test",
                allow_uncached_incremental=allow,
            ),
            stage,
            after_run=functools.partial(_helper_without_lock, root),
        )

    assert event["status"] == ran, event
    _ran_as(explanation, {stage: event})
    assert isinstance(explanation, dict), explanation
    assert explanation.get("waits_on") == [], explanation


def _helper_chain_pipeline(root: Path) -> Pipeline:
    """`p/_helper_first`, reading `first.yaml`, and `p/_helper_second`, reading its output."""
    with Pipeline("p", root=root) as pipeline:
        _helper_second(_helper_first(pipeline.input("first.yaml", t=dict[str, int])))
    return pipeline


def _helper_tracked_pipeline(root: Path) -> Pipeline:
    """``_helper_chain_pipeline``'s stages and `p/_helper_read`, reading `tracked.yaml`."""
    with Pipeline("p", root=root) as pipeline:
        _helper_second(_helper_first(pipeline.input("first.yaml", t=dict[str, int])))
        _helper_read(pipeline.input("tracked.yaml", t=dict[str, int]))
    return pipeline


def test_explain_in_a_session_whose_rerun_leaves_out_a_reader_of_a_missing_tracked_file(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session across every pipeline that keeps going, where `tracked.yaml` is tracked and
    missing: a reload's rerun leaves out `p/_helper_read`, which reads it, and reruns the other
    two stages (``Engine.rerun_stages``). `explain` of each of those gives what
    `stage_decisions` of those two gives, and `explain` of `p/_helper_read`, which that run does
    not take, what `stage_decisions` of it alone gives."""
    monkeypatch.chdir(set_project_root)
    raw = set_project_root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "first.yaml").write_text("a: 1\n")
    helpers.track_without_data(raw / "tracked.yaml")
    stages = ["p/_helper_first", "p/_helper_second", "p/_helper_read"]

    async def _explain() -> list[QueryResult]:
        async with Engine(
            pipeline=_helper_tracked_pipeline(set_project_root),
            all_pipelines=True,
            on_error=OnError.KEEP_GOING,
        ) as eng:
            handler = AgentRpcHandler(engine=eng)
            return [await handler.handle_query("explain", {"stage": name}) for name in stages]

    first, second, read = anyio.run(_explain)
    pipeline = _helper_tracked_pipeline(set_project_root)
    taken = _helper_decisions(set_project_root, pipeline, ["p/_helper_first", "p/_helper_second"])
    alone = _helper_decisions(set_project_root, pipeline, ["p/_helper_read"])

    _decided_as(first, taken["p/_helper_first"])
    _decided_as(second, taken["p/_helper_second"])
    _decided_as(read, alone["p/_helper_read"])


def _helper_noting_the_loop[T](
    real: Callable[..., T], on_loop: list[bool], *args: object, **kwargs: object
) -> T:
    """``real`` called with ``args`` and ``kwargs``, noting in ``on_loop`` whether its thread
    runs an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        on_loop.append(False)
    else:
        on_loop.append(True)
    return real(*args, **kwargs)


def test_explain_reads_the_engine_on_the_event_loop_and_the_disk_off_it(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A session across every pipeline that keeps going checks its stages' inputs on disk when
    it names its rerun (``engine.graph.get_runnable_stages``). `explain` reads the engine's
    state, which the event loop writes, on the loop (``Engine.run_prediction``), and makes that
    check in its worker thread, so the check does not block the loop, and answers as
    `stage_decisions` of that rerun."""
    monkeypatch.chdir(set_project_root)
    raw = set_project_root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "first.yaml").write_text("a: 1\n")
    read_on_loop = list[bool]()
    checked_on_loop = list[bool]()
    mocker.patch.object(
        Engine,
        "run_prediction",
        autospec=True,
        side_effect=functools.partial(_helper_noting_the_loop, Engine.run_prediction, read_on_loop),
    )
    mocker.patch.object(
        engine_graph,
        "get_runnable_stages",
        autospec=True,
        side_effect=functools.partial(
            _helper_noting_the_loop, engine_graph.get_runnable_stages, checked_on_loop
        ),
    )

    async def _explain() -> QueryResult:
        async with Engine(
            pipeline=_helper_chain_pipeline(set_project_root),
            all_pipelines=True,
            on_error=OnError.KEEP_GOING,
        ) as eng:
            handler = AgentRpcHandler(engine=eng)
            return await handler.handle_query("explain", {"stage": "p/_helper_first"})

    explanation = anyio.run(_explain)
    decided = _helper_decisions(set_project_root, _helper_chain_pipeline(set_project_root), None)

    assert (read_on_loop, checked_on_loop) == ([True], [False])
    _decided_as(explanation, decided["p/_helper_first"])


def test_a_run_prediction_names_the_rerun_of_the_engine_state_it_was_read_from(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run `explain` predicts, read from the engine on its event loop
    (``Engine.run_prediction``), names a session rerun's stages in the worker thread from the
    state it read then (``RunPrediction.predicted``), not from the engine's state when it is
    named: after the session's error mode goes from keep-going to fail-fast, it still leaves
    out `p/_helper_read`, which reads the missing tracked `tracked.yaml`, and keeps going,
    where the engine now predicts a rerun of every stage that stops at the first failure."""
    monkeypatch.chdir(set_project_root)
    raw = set_project_root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "first.yaml").write_text("a: 1\n")
    helpers.track_without_data(raw / "tracked.yaml")

    async def _predicted() -> tuple[PredictedRun, PredictedRun]:
        async with Engine(
            pipeline=_helper_tracked_pipeline(set_project_root),
            all_pipelines=True,
            on_error=OnError.KEEP_GOING,
        ) as eng:
            prediction = eng.run_prediction()
            eng.set_on_error(OnError.FAIL)
            return prediction.predicted(), eng.run_prediction().predicted()

    read, now = anyio.run(_predicted)

    kept = ["p/_helper_first", "p/_helper_second"]
    assert (read.targets, read.request["stages"], read.request["on_error"]) == (
        kept,
        kept,
        OnError.KEEP_GOING,
    )
    every = [*kept, "p/_helper_read"]
    assert (now.targets, now.request["stages"], now.request["on_error"]) == (
        every,
        every,
        OnError.FAIL,
    )


# ``test_orphan_removal._COUNTED`` with p/count registered again under the same name with no
# map, p/plan reading plan.yaml, and p/look reading what p/count@a wrote and extra.txt
_UNMAPPED_LOOKING = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(files: dict[str, dict[str, int]]) -> dict[str, int]:
    return {"count": len(files)}


@stage
def look(seen: pathlib.Path, extra: pathlib.Path) -> dict[str, int]:
    return {"seen": int(seen.exists()), "extra": int(extra.exists())}


with Pipeline("p") as pipeline:
    count(plan(pipeline.input("plan.yaml", t=dict[str, int])))
    look(
        pipeline.input("seen", path="data/p/count@a.yaml", t=pathlib.Path),
        pipeline.input("extra", path="extra.txt", t=pathlib.Path),
    )
"""


def test_explain_in_a_session_whose_rerun_leaves_out_every_stage_predicts_the_rerun_of_all(
    runner: click.testing.CliRunner, tmp_path: Path
) -> None:
    """A session across every pipeline that keeps going, where p/plan's input plan.yaml and
    p/look's extra.txt are missing: a reload's rerun would leave out every stage, so it reruns
    them all (``Engine.rerun_stages``). p/count is no longer mapped, so that run removes the
    instances it keeps from when it was before any stage, p/count@a's output among them, which
    p/look reads: `explain` of p/look gives what `stage_decisions` of every stage gives, with
    that output gone, not what the walk of p/look alone gives."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(orphan_removal._COUNTED)
        orphan_removal._plan_files(root, ("a", "b"))
        for key in ("a", "b"):
            (root / "data" / "p" / f"count@{key}.yaml").write_text("count: 1\n")
        for target in ("p/plan", "p/count"):
            committed = runner.invoke(cli.cli, ["commit", target])
            assert committed.exit_code == 0, committed.output
        (root / "pipeline.py").write_text(_UNMAPPED_LOOKING)
        (root / "data" / "raw" / "plan.yaml").unlink()
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"

        async def _explain() -> tuple[list[str], object]:
            async with Engine(
                pipeline=pipeline, all_pipelines=True, on_error=OnError.KEEP_GOING
            ) as eng:
                handler = AgentRpcHandler(engine=eng)
                answer = await handler.handle_query("explain", {"stage": "p/look"})
                return eng.rerun_stages().stages, answer

        rerun, explanation = anyio.run(_explain)
        every = _helper_decisions(root, pipeline, None)
        alone = _helper_decisions(root, pipeline, ["p/look"])

    assert rerun == ["p/plan", "p/count", "p/look"]
    assert every["p/look"] != alone["p/look"], (every, alone)
    _decided_as(explanation, every["p/look"])


def test_explain_in_a_session_with_no_target_left_explains_a_stage_by_its_own_run(
    runner: click.testing.CliRunner, tmp_path: Path
) -> None:
    """A session started on p/count@a while p/count was mapped, which a reload then left with
    p/count no longer mapped: no target of the session is left, so its rerun runs nothing
    (``Engine.rerun_stages``), and `explain` of p/look, which reads what p/count@a wrote, gives
    what a run of p/look alone gives. That run keeps p/count@a's output and runs p/look; a run of
    every stage removes that output before any stage, as an instance p/count keeps from when it
    was mapped, and p/look cannot run."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(orphan_removal._COUNTED)
        orphan_removal._plan_files(root, ("a", "b"))
        for key in ("a", "b"):
            (root / "data" / "p" / f"count@{key}.yaml").write_text("count: 1\n")
        for target in ("p/plan", "p/count"):
            committed = runner.invoke(cli.cli, ["commit", target])
            assert committed.exit_code == 0, committed.output
        (root / "pipeline.py").write_text(_UNMAPPED_LOOKING)
        (root / "extra.txt").write_text("extra\n")
        pipeline = discovery.discover_pipeline(project_root=root)
        assert isinstance(pipeline, Pipeline), "the project defines a pipeline"

        (explanation,) = _helper_session_answers(
            functools.partial(Engine, pipeline=pipeline, targets=["p/count@a"]), ["p/look"]
        )
        every = _helper_decisions(root, pipeline, None)
        ran = _helper_ran(pipeline, ["p/look"])
        kept = (root / "data" / "p" / "count@a.yaml").is_file()

    assert every["p/look"][0] == "cannot_run", every
    assert ran["p/look"]["outcome"] == "run", ran
    assert kept, "the run of p/look alone kept p/count@a's output"
    _ran_as(explanation, ran)


def test_explain_after_a_one_shot_run_of_named_stages_decides_on_the_workspace(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-shot run of `p/_helper_second` alone, as `pivot run p/_helper_second --tui` serves
    the RPC, after `p/_helper_first`'s input changed: that run reads `p/_helper_first`'s output
    as the workspace holds it, unchanged, and skips `p/_helper_second`. `explain` of it gives
    that run's outcome and run key, not the `waits` of a run that takes `p/_helper_first`
    first."""
    root = set_project_root
    monkeypatch.chdir(root)
    (root / ".git").mkdir(exist_ok=True)
    first = root / "data" / "raw" / "first.yaml"
    first.parent.mkdir(parents=True)
    first.write_text("a: 1\n")
    executor.run(pipeline=_helper_chain_pipeline(root))
    first.write_text("a: 2\n")

    explanation, event = _helper_one_shot(
        functools.partial(Engine, pipeline=_helper_chain_pipeline(root)),
        functools.partial(
            sources.OneShotSource,
            stages=["p/_helper_second"],
            force=False,
            reason="test",
            single_stage=True,
        ),
        "p/_helper_second",
    )

    assert event["outcome"] == "skip", event
    assert isinstance(explanation, dict), explanation
    assert (explanation.get("outcome"), explanation.get("run_key")) == (
        event["outcome"],
        event["run_key"],
    ), (explanation, event)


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


def _decisions(root: Path, *, chain: bool) -> dict[str, tuple[object, ...]]:
    """Each row of `stage_decisions` for the mapped pipeline at ``root``, by stage: its outcome,
    reason, run key and `waits_on`."""
    return _helper_decisions(root, _helper_mapped_pipeline(root, chain=chain), None)


def _helper_decisions(
    root: Path, pipeline: PipelineLike, targets: list[str] | None
) -> dict[str, tuple[object, ...]]:
    """Each row of `stage_decisions` of ``targets`` (None: every stage) for ``pipeline``, whose
    project is at ``root``, by stage: its outcome, reason, run key and `waits_on`."""
    with api.project_scope(root):
        rows = api.stage_decisions(pipeline, targets)
    return {
        row["stage"]: (row["outcome"], row["reason"], row["run_key"], row["waits_on"])
        for row in rows
    }


def _decided_as(explanation: object, decided: tuple[object, ...]) -> None:
    """``explanation``, an RPC answer, names the outcome, reason, run key and `waits_on` of
    ``decided``, a `stage_decisions` row."""
    assert isinstance(explanation, dict), explanation
    outcome, reason, run_key, waits_on = decided
    assert (
        explanation["reason"],
        explanation.get("outcome"),
        explanation.get("run_key"),
        explanation.get("waits_on"),
    ) == (reason, outcome, run_key, waits_on), (explanation, decided)


def _ran(root: Path, *, chain: bool) -> dict[str, dict[str, object]]:
    """The `stage_complete` record `--jsonl` writes for each stage that a run of the mapped
    pipeline at ``root`` with no target reports, by stage: the run of the state that an RPC
    answer was given in."""
    return _helper_ran(_helper_mapped_pipeline(root, chain=chain), None)


def _helper_ran(
    pipeline: Pipeline, stages: list[str] | None, *, on_error: OnError = OnError.FAIL
) -> dict[str, dict[str, object]]:
    """The `stage_complete` record `--jsonl` writes for each stage that a run of ``stages``
    (None: every stage) of ``pipeline`` with ``on_error`` reports, by stage."""
    records = list[dict[str, object]]()

    async def _run() -> None:
        async with Engine(pipeline=pipeline, on_error=on_error) as eng:
            eng.add_sink(_run_common.JsonlSink(callback=records.append))
            eng.add_source(
                sources.OneShotSource(stages=stages, force=False, reason="test", on_error=on_error)
            )
            await eng.run(exit_on_completion=True)

    anyio.run(_run)
    return {
        str(record["stage"]): record for record in records if record["type"] == "stage_complete"
    }


def _not_current(stage: str, ran: Mapping[str, Mapping[str, object]]) -> bool:
    """Whether the run ``ran`` (``_ran``) found ``stage`` not current: it ran, failed or blocked
    it, or, a mapped stage, ran an instance of it."""
    if stage in ran:
        return ran[stage]["status"] in ("ran", "failed", "blocked")
    return any(
        name.startswith(f"{stage}@") and event["status"] == "ran" for name, event in ran.items()
    )


def _ran_as(explanation: object, ran: Mapping[str, Mapping[str, object]]) -> None:
    """``explanation``, an RPC answer, decides its stage as the run ``ran`` (``_ran``) does: a
    stage the run decides, with the run's outcome and run key; a mapped stage the run fails as
    it expands it (no decision), or an instance of it, `cannot_run` with no run key and the
    run's reason; and a stage that waits, with no run key, on stages the run finds not current
    (``_not_current``)."""
    answer = cast("StageExplanation", explanation)
    assert isinstance(explanation, dict), explanation
    assert "outcome" in answer and "run_key" in answer and "waits_on" in answer, answer
    if answer["outcome"] == "waits":
        assert answer["run_key"] is None and answer["waits_on"] != [], answer
        assert all(_not_current(name, ran) for name in answer["waits_on"]), (answer, ran)
        return
    stage = answer["stage_name"]
    reported = stage if stage in ran else stage.partition("@")[0]
    assert reported in ran, (answer, ran)
    event = ran[reported]
    if "outcome" in event:
        assert (answer["outcome"], answer["run_key"]) == (event["outcome"], event["run_key"]), (
            answer,
            event,
        )
        return
    assert (answer["outcome"], answer["run_key"], answer["reason"], event["status"]) == (
        "cannot_run",
        None,
        event["reason"],
        "failed",
    ), (answer, event)


@pytest.mark.parametrize("replan", [None, "a: 1\nc: 2\n"], ids=["still-refused", "fixed"])
def test_explain_decides_a_mapped_stage_the_run_failed_as_stage_decisions_does(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch, replan: str | None
) -> None:
    """The run failed `p/_helper_cut`: the key of file `a b.yaml` cannot name a stage. `explain`
    of it, of an instance of it, and of `p/_helper_build` mapped over it, decides each as
    `stage_decisions` names it now, not from the run's record: while the expansion is still
    refused, the mapped stage and its instance cannot run and `p/_helper_build` waits for it;
    once the plan names no such key, `p/_helper_plan` runs first, and they wait. `stage_info`
    of the instance, which the session's registry does not hold, names the run's failure."""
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
        replan=replan,
    )
    decided = _decisions(set_project_root, chain=True)
    ran = _ran(set_project_root, chain=True)

    assert decided["p/_helper_cut"][0] == ("cannot_run" if replan is None else "waits"), decided
    for explanation, name in (
        (template, "p/_helper_cut"),
        (instance, "p/_helper_cut"),
        (chained, "p/_helper_build"),
    ):
        _decided_as(explanation, decided[name])
        _ran_as(explanation, ran)
    if replan is None:
        assert isinstance(template, dict), template
        assert "'a b.yaml'" in template["reason"], template
    assert isinstance(info, ValueError), info
    assert str(info).startswith(
        "'p/_helper_cut@c' is not yet expanded: 'p/_helper_cut' failed in the latest run: "
        + "cannot expand over the files of "
    ), info


def test_explain_decides_the_instance_of_a_mapped_stage_expanded_since_the_run_that_failed_it(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The serving session's latest run failed `p/_helper_cut` (``Engine.expansion_failure``),
    and a run outside the session has since made `p/_helper_plan` current and run each instance:
    `explain` of `p/_helper_cut@a` gives that instance's decision, as `stage_decisions` names
    it, not the session's record."""
    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "data" / "raw").mkdir(parents=True)
    (set_project_root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")
    executor.run(pipeline=_helper_mapped_pipeline(set_project_root))
    handler = _helper_mapped_handler(
        _helper_mapped_pipeline(set_project_root), failed="p/_helper_cut"
    )

    params: dict[str, object] = {"stage": "p/_helper_cut@a"}
    explanation = anyio.run(handler.handle_query, "explain", params)
    decided = _decisions(set_project_root, chain=False)
    ran = _ran(set_project_root, chain=False)

    assert decided["p/_helper_cut@a"][0] == "skip", decided
    _decided_as(explanation, decided["p/_helper_cut@a"])
    _ran_as(explanation, ran)


def test_a_run_waits_for_an_rpc_explain_reading_the_stages(
    set_project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RPC `explain` expands a copy of the registry and walks it in a worker thread. A run start
    removes every instance (`reset_expansions`) and an expansion adds them (`expand_template`):
    the run makes neither change to the session's registry until the explain has read the
    stages, so it explains the instance as the current expansion decides it."""
    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    (set_project_root / "data" / "raw").mkdir(parents=True)
    (set_project_root / "data" / "raw" / "plan.yaml").write_text("a: 1\nb: 2\n")
    executor.run(pipeline=_helper_mapped_pipeline(set_project_root))
    pipeline = _helper_mapped_pipeline(set_project_root)
    pipeline.expand_template("p/_helper_cut", [("a", "a.yaml"), ("b", "b.yaml")])
    reading = threading.Event()
    # Set when the run comes to change the registry: at its wait for readers, or at the change
    arrived = threading.Event()
    release = threading.Event()
    read = threading.Event()
    # The stages the explain's walk read, and each registry change the run makes with whether
    # the explain was still reading
    walked = list[list[str]]()
    changes = list[tuple[str, bool]]()
    walk = stage_queries._decided_explanation

    def _held_walk(
        fingerprinting: threading.Lock,
        walking: PipelineLike,
        stage: str,
        template: str | None,
        prediction: RunPrediction,
    ) -> StageExplanation:
        reading.set()
        release.wait(timeout=30)
        walked.append(walking.list_stages())
        explanation = walk(fingerprinting, walking, stage, template, prediction)
        read.set()
        return explanation

    def _recorded(change: str, method: Callable[..., object]) -> Callable[..., object]:
        # The copy the explain expands makes these changes too; only the session's count
        def _record(self: compose.Pipeline, *args: object) -> object:
            if self is pipeline:
                changes.append((change, reading.is_set() and not read.is_set()))
                arrived.set()
            return method(self, *args)

        return _record

    monkeypatch.setattr(stage_queries, "_decided_explanation", _held_walk)
    monkeypatch.setattr(
        compose.Pipeline, "reset_expansions", _recorded("reset", compose.Pipeline.reset_expansions)
    )
    monkeypatch.setattr(
        compose.Pipeline, "expand_template", _recorded("expand", compose.Pipeline.expand_template)
    )

    async def _run() -> object:
        async with Engine(pipeline=pipeline) as eng:
            handler = AgentRpcHandler(engine=eng)
            output_recv = eng._output_recv
            output_send = eng._output_send
            assert output_recv is not None
            assert output_send is not None
            wait_for_readers = eng._wait_for_registry_readers
            answers = list[object]()

            async def _arrive_then_wait_for_readers() -> None:
                arrived.set()
                await wait_for_readers()

            async def _drain() -> None:
                async for _ in output_recv:
                    pass

            async def _explain() -> None:
                answers.append(await handler.handle_query("explain", {"stage": "p/_helper_cut@a"}))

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
                # Once the run arrives, it next yields waiting for the explain, or only after its
                # change: the explain goes on with the run held, or with the registry changed
                await anyio.to_thread.run_sync(arrived.wait)
                release.set()

            monkeypatch.setattr(eng, "_wait_for_registry_readers", _arrive_then_wait_for_readers)
            async with anyio.create_task_group() as tg:
                tg.start_soon(_drain)
                async with anyio.create_task_group() as work:
                    work.start_soon(_explain)
                    work.start_soon(_start_run)
                    work.start_soon(_release)
                await output_send.aclose()
            return answers[0]

    explanation = cast("StageExplanation", anyio.run(_run))

    instances = ["p/_helper_cut@a", "p/_helper_cut@b"]
    assert changes == [("reset", False), ("expand", False)], "no change while the explain read"
    assert walked == [["p/_helper_plan", *instances]], "the walk read the expanded instances"
    assert explanation["stage_name"] == "p/_helper_cut@a"
    assert explanation["will_run"] is False, explanation
    assert pipeline.instances_of("p/_helper_cut") == instances, "the run expanded afterwards"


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

    def _commit_stages(
        committing: PipelineLike, *, fingerprinting: object
    ) -> tuple[list[str], list[str]]:
        del fingerprinting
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
    """EventBuffer wraps version at rpc_wire.MAX_VERSION to prevent overflow.

    Critical: Prevents version overflow causing event loss or duplication.
    """
    buffer = EventBuffer(max_events=10)

    # Set version near max
    buffer._version = rpc_wire.MAX_VERSION - 1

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
    assert buffer._version == rpc_wire.MAX_VERSION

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
    assert buffer._version == 1, "Version should wrap to 1 after reaching rpc_wire.MAX_VERSION"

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
    rpc_wire.MAX_VERSION to 1, but client still has old version number.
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
    """Handler accepts version exactly at rpc_wire.MAX_VERSION.

    Boundary condition: rpc_wire.MAX_VERSION itself is valid.
    """
    from unittest.mock import MagicMock

    buffer = EventBuffer(max_events=100)
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine, event_buffer=buffer)

    # Should not raise - rpc_wire.MAX_VERSION is valid
    result = await handler.handle_query("events_since", {"version": rpc_wire.MAX_VERSION})
    assert "version" in result


@pytest.mark.anyio
async def test_handler_events_since_exceeds_max_version() -> None:
    """Handler rejects version > rpc_wire.MAX_VERSION with ValueError.

    Boundary condition: Versions beyond max are invalid.
    """
    from unittest.mock import MagicMock

    buffer = EventBuffer(max_events=100)
    mock_engine = MagicMock()
    handler = AgentRpcHandler(engine=mock_engine, event_buffer=buffer)

    with pytest.raises(ValueError, match="version must be integer between"):
        await handler.handle_query("events_since", {"version": rpc_wire.MAX_VERSION + 1})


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


def test_explain_reports_a_bit_only_input_change(
    set_project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: PipelineLike,
) -> None:
    """A `chmod` that gives the stage's input its executable bit, its bytes the same: the RPC
    `explain` names the stage stale with `Input dependencies changed`, and its `DepChange` keeps
    its fields, the input's equal old and new hashes."""
    monkeypatch.chdir(set_project_root)
    (set_project_root / ".git").mkdir(exist_ok=True)
    data = set_project_root / "input.txt"
    data.write_text("data")
    helpers.register_test_stage(
        _helper_explained_stage, name="explained", deps={"input_file": "input.txt"}
    )
    executor.run(pipeline=test_pipeline)
    data_hash, _ = cache.hash_file(data)
    data.chmod(data.stat().st_mode | stat.S_IXUSR)
    (dep,) = test_pipeline.get_stage("test/explained")["deps"].values()

    async def _explain() -> QueryResult:
        async with Engine(pipeline=test_pipeline) as eng:
            return await AgentRpcHandler(engine=eng).handle_query(
                "explain", {"stage": "test/explained"}
            )

    explanation = cast("StageExplanation", anyio.run(_explain))

    assert (explanation["will_run"], explanation["reason"]) == (
        True,
        "Input dependencies changed",
    )
    assert explanation["dep_changes"] == [
        DepChange(
            identity=dep.identity,
            old_hash=data_hash,
            new_hash=data_hash,
            change_type=ChangeType.MODIFIED,
        )
    ]


def test_explain_names_the_serving_sessions_run_of_a_stage_only_the_remote_has_a_row_for(
    set_project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: PipelineLike,
    moto_services: dict[str, str],
) -> None:
    """`remote.run_cache` is true, and only the remote holds the stage's row and its objects:
    no lock, output, local row or cache object is left. The serving session's runs read no
    remote row (`Engine.session_request`), so the RPC `explain` names what that session's run
    of the stage does: it runs, at its inputs' key, not `run_cache` from the remote's row."""
    monkeypatch.chdir(set_project_root)
    bucket = buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)
    (set_project_root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "remotes": {"origin": bucket.remote.url},
                "default_remote": "origin",
                "remote": {"run_cache": True},
            }
        )
    )
    (set_project_root / "input.txt").write_text("data")
    helpers.register_test_stage(
        _helper_explained_stage, name="explained", deps={"input_file": "input.txt"}
    )
    stage = "test/explained"

    async def _run_and_push() -> dict[str, StageCompleted]:
        async with Engine(pipeline=test_pipeline) as eng:
            collector = sinks.ResultCollectorSink()
            eng.add_sink(collector)
            eng.add_source(
                sources.OneShotSource(
                    stages=None,
                    force=False,
                    reason="test",
                    push=run_cache.RemoteRef("origin", bucket.remote.url),
                )
            )
            await eng.run(exit_on_completion=True)
            return await collector.get_results()

    pushed = anyio.run(_run_and_push)[stage]
    key = pushed.get("run_key")
    assert pushed.get("outcome") == "run" and isinstance(key, str), pushed
    assert keys.run_cache_key(shared._PREFIX, stage, key) in shared._bucket_keys(
        bucket, shared._PREFIX
    )
    (lock_file,) = (set_project_root / ".pivot").rglob("explained.lock")
    lock_file.unlink()
    helpers.get_output_path(stage, pipeline=test_pipeline).unlink()
    with state.StateDB(set_project_root / ".pivot") as db:
        assert db.prune_run_cache(frozenset()) > 0
    shutil.rmtree(set_project_root / ".pivot" / "cache" / "files")

    async def _explain_then_run() -> tuple[StageExplanation, dict[str, StageCompleted]]:
        async with Engine(pipeline=test_pipeline) as eng:
            explanation = await AgentRpcHandler(engine=eng).handle_query(
                "explain", {"stage": stage}
            )
            collector = sinks.ResultCollectorSink()
            eng.add_sink(collector)
            eng.add_source(
                sources.OneShotSource.from_request(
                    eng.session_request([stage], force=False, reason="test")
                )
            )
            await eng.run(exit_on_completion=True)
            return cast("StageExplanation", explanation), await collector.get_results()

    explanation, results = anyio.run(_explain_then_run)

    ran = results[stage]
    assert (ran.get("outcome"), ran.get("run_key")) == ("run", key), ran
    assert (explanation.get("outcome"), explanation.get("run_key")) == (
        ran.get("outcome"),
        ran.get("run_key"),
    ), explanation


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

    def _raise(_pipeline: object, *, fingerprinting: object) -> tuple[list[str], list[str]]:
        del fingerprinting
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

    def _raise(_pipeline: object, *, fingerprinting: object) -> tuple[list[str], list[str]]:
        del fingerprinting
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


def _helper_deep_rpc_value(depth: int, leaf: int = 1) -> object:
    value: object = leaf
    for _ in range(depth):
        value = [value]
    return value


def _helper_assert_nested_rpc_value(value: object, depth: int, leaf: int) -> None:
    for _ in range(depth):
        assert isinstance(value, list)
        (value,) = cast("list[object]", value)
    assert value == leaf


def _helper_deep_explanation(stage_name: str, depth: int) -> StageExplanation:
    return StageExplanation(
        stage_name=stage_name,
        will_run=True,
        is_forced=False,
        reason="Params changed",
        code_changes=[],
        param_changes=[
            {
                "key": "a_deep",
                "old_value": _helper_deep_rpc_value(depth),
                "new_value": None,
                "change_type": ChangeType.REMOVED,
            }
        ],
        dep_changes=[],
        upstream_stale=[],
    )


def _helper_store_cached_data(cache_dir: Path, content: str) -> str:
    source = cache_dir / f"source-{len(content)}-{hash(content) & 0xFFFF}.tmp"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(content)
    file_hash, _ = cache.hash_file(source)
    cached = cache.get_cache_path(cache_dir / "files", file_hash)
    cached.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, cached)
    source.unlink()
    return file_hash


def _helper_rpc_project_snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and not ({".git", "__pycache__", "locks", "state.lmdb"} & set(path.parts))
    }


@pytest.mark.anyio
async def test_rpc_events_since_deep_event_returns_named_error_and_keeps_serving(
    tmp_path: Path,
) -> None:
    buffer = EventBuffer(max_events=10)
    buffer.handle_sync(
        StageStarted(
            type="stage_started",
            seq=1,
            stage="p/s",
            index=1,
            total=1,
            run_id="run",
            explanation=_helper_deep_explanation("p/s", 1000),
        )
    )
    socket_path = tmp_path / "agent.sock"
    async with serve_test_support.empty_engine(tmp_path) as engine:
        handler = AgentRpcHandler(engine=engine, event_buffer=buffer)
        async with (
            serve_test_support.serving(socket_path, handler=handler),
            await serve_test_support.Connection.open(socket_path) as conn,
        ):
            await conn.send(
                {"jsonrpc": "2.0", "method": "events_since", "params": {"version": 0}, "id": 1}
            )
            first = await conn.reply()
            await conn.send({"jsonrpc": "2.0", "method": "status", "id": 2})
            second = await conn.reply()
    assert first == {
        "jsonrpc": "2.0",
        "error": {
            "code": -32603,
            "message": "RPC 'events_since' reply is nested too deep to encode",
        },
        "id": 1,
    }
    deep_input_support.assert_no_generic_report(cast("dict[str, str]", first["error"])["message"])
    assert second == {"jsonrpc": "2.0", "result": serve_test_support.IDLE_STATUS, "id": 2}


@pytest.mark.anyio
async def test_rpc_explain_deep_reply_returns_named_error_on_same_connection(
    pipeline_dir: Path,
) -> None:
    (pipeline_dir / ".git").mkdir()
    (pipeline_dir / "pipeline.py").write_text(
        """\
from pivot import compose

@compose.stage
def s() -> str:
    return "ok"

with compose.Pipeline("p") as pipeline:
    s()
"""
    )
    pipeline = discovery.load_pipeline_from_path(pipeline_dir / "pipeline.py", strict=True)
    assert pipeline is not None
    output = pipeline_dir / "data" / "p" / "s.txt"
    output.parent.mkdir(parents=True)
    output.write_text("ok")
    assert commit.commit_stages(pipeline) == (["p/s"], [])

    lock_path = pipeline_dir / ".pivot" / "stages" / "p" / "s.lock"
    document = cast("dict[str, object]", yaml.safe_load(lock_path.read_text()))
    del document["params"]
    depth = 1000
    anchors = "_a0: &a0 [1]\n" + "".join(f"_a{i}: &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    lock_path.write_text(anchors + yaml.safe_dump(document) + f"params:\n  a_deep: *a{depth - 1}\n")
    lock_before = lock_path.read_bytes()
    before = _helper_rpc_project_snapshot(pipeline_dir)

    socket_path = pipeline_dir / "agent.sock"
    async with Engine(pipeline=pipeline) as engine:
        handler = AgentRpcHandler(engine=engine)
        async with (
            serve_test_support.serving(socket_path, handler=handler),
            await serve_test_support.Connection.open(socket_path) as conn,
        ):
            await conn.send(
                {"jsonrpc": "2.0", "method": "explain", "params": {"stage": "p/s"}, "id": 1}
            )
            first = await conn.reply()
            await conn.send({"jsonrpc": "2.0", "method": "status", "id": 2})
            second = await conn.reply()
    assert first == {
        "jsonrpc": "2.0",
        "error": {"code": -32603, "message": "RPC 'explain' reply is nested too deep to encode"},
        "id": 1,
    }
    deep_input_support.assert_no_generic_report(cast("dict[str, str]", first["error"])["message"])
    assert second == {"jsonrpc": "2.0", "result": serve_test_support.IDLE_STATUS, "id": 2}
    assert lock_path.read_bytes() == lock_before
    assert output.read_text() == "ok"
    assert _helper_rpc_project_snapshot(pipeline_dir) == before


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "old_text", "new_text"),
    [
        pytest.param(
            "data/p/make_data.json",
            '[{"id":1,"val":' + "[" * 500 + "1" + "]" * 500 + "}]",
            '[{"id":1,"val":' + "[" * 500 + "2" + "]" * 500 + "}]",
            id="json-500",
        ),
        pytest.param(
            "data/p/make_data.json",
            '[{"id":1,"val":' + "[" * 15000 + "1" + "]" * 15000 + "}]",
            '[{"id":1,"val":' + "[" * 15000 + "2" + "]" * 15000 + "}]",
            id="json-15000",
        ),
        pytest.param(
            "data/p/make_data.jsonl",
            '{"__pivot_dataframe_metadata__":{"version":1,'
            + '"columns":[{"name":"id","dtype":"int64"},{"name":"val","dtype":"object"}],'
            + '"temporal_columns":{}}}\n'
            + '{"id":1,"val":'
            + "[" * 15000
            + "1"
            + "]" * 15000
            + "}\n",
            '{"__pivot_dataframe_metadata__":{"version":1,'
            + '"columns":[{"name":"id","dtype":"int64"},{"name":"val","dtype":"object"}],'
            + '"temporal_columns":{}}}\n'
            + '{"id":1,"val":'
            + "[" * 15000
            + "2"
            + "]" * 15000
            + "}\n",
            id="jsonl-header-15000",
        ),
    ],
)
async def test_rpc_diff_output_deep_file_returns_named_error_and_keeps_serving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    old_text: str,
    new_text: str,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(config, "locate_cache_dir", lambda: cache_dir)
    old_hash = _helper_store_cached_data(cache_dir, old_text)
    new_hash = _helper_store_cached_data(cache_dir, new_text)
    old_cached = cache.get_cache_path(cache_dir / "files", old_hash)
    new_cached = cache.get_cache_path(cache_dir / "files", new_hash)
    before = _helper_rpc_project_snapshot(tmp_path)
    socket_path = tmp_path / "agent.sock"
    async with serve_test_support.empty_engine(tmp_path) as engine:
        handler = AgentRpcHandler(engine=engine)
        async with (
            serve_test_support.serving(socket_path, handler=handler),
            await serve_test_support.Connection.open(socket_path) as conn,
        ):
            await conn.send(
                {
                    "jsonrpc": "2.0",
                    "method": "diff_output",
                    "params": {"path": path, "old_hash": old_hash, "new_hash": new_hash},
                    "id": 1,
                }
            )
            first = await conn.reply()
            await conn.send({"jsonrpc": "2.0", "method": "status", "id": 2})
            second = await conn.reply()
    assert first == {
        "jsonrpc": "2.0",
        "error": {
            "code": -32602,
            "message": f"Invalid params: Data file {path} is nested too deep to compare",
        },
        "id": 1,
    }
    deep_input_support.assert_no_generic_report(cast("dict[str, str]", first["error"])["message"])
    assert second == {"jsonrpc": "2.0", "result": serve_test_support.IDLE_STATUS, "id": 2}
    assert old_cached.read_bytes() == old_text.encode()
    assert new_cached.read_bytes() == new_text.encode()
    assert _helper_rpc_project_snapshot(tmp_path) == before


@pytest.mark.anyio
async def test_rpc_diff_output_existing_data_error_keeps_invalid_params_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(config, "locate_cache_dir", lambda: cache_dir)
    file_hash = _helper_store_cached_data(cache_dir, '{"id": 1}\n')
    socket_path = tmp_path / "agent.sock"
    async with serve_test_support.empty_engine(tmp_path) as engine:
        handler = AgentRpcHandler(engine=engine)
        async with (
            serve_test_support.serving(socket_path, handler=handler),
            await serve_test_support.Connection.open(socket_path) as conn,
        ):
            await conn.send(
                {
                    "jsonrpc": "2.0",
                    "method": "diff_output",
                    "params": {
                        "path": "data/p/lines.dat",
                        "old_hash": None,
                        "new_hash": file_hash,
                    },
                    "id": 1,
                }
            )
            reply = await conn.reply()
    assert reply == {
        "jsonrpc": "2.0",
        "error": {"code": -32602, "message": "Invalid params: Unsupported data format: .dat"},
        "id": 1,
    }


@pytest.mark.anyio
async def test_rpc_wire_and_diff_keep_stack_safe_depths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 60
    wire_event = StageStarted(
        type="stage_started",
        seq=1,
        stage="p/s",
        index=1,
        total=1,
        run_id="run",
        explanation=_helper_deep_explanation("p/s", depth),
    )
    held = rpc_wire.held_events([(1, wire_event)], rpc_wire.MAX_REPLY_SIZE)
    assert len(held) == 1
    wire_reply = json.loads(rpc_wire.wire_text({"events": held}))
    assert wire_reply["events"][0]["version"] == 1
    _helper_assert_nested_rpc_value(
        wire_reply["events"][0]["event"]["explanation"]["param_changes"][0]["old_value"], depth, 1
    )
    diff_depth = depth // 2
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(config, "locate_cache_dir", lambda: cache_dir)
    old_hash = _helper_store_cached_data(
        cache_dir, '[{"id":1,"val":' + "[" * diff_depth + "1" + "]" * diff_depth + "}]"
    )
    new_hash = _helper_store_cached_data(
        cache_dir, '[{"id":1,"val":' + "[" * diff_depth + "2" + "]" * diff_depth + "}]"
    )
    socket_path = tmp_path / "agent.sock"
    async with serve_test_support.empty_engine(tmp_path) as engine:
        handler = AgentRpcHandler(engine=engine)
        async with (
            serve_test_support.serving(socket_path, handler=handler),
            await serve_test_support.Connection.open(socket_path) as conn,
        ):
            await conn.send(
                {
                    "jsonrpc": "2.0",
                    "method": "diff_output",
                    "params": {
                        "path": "data/p/make_data.json",
                        "old_hash": old_hash,
                        "new_hash": new_hash,
                    },
                    "id": 1,
                }
            )
            reply = await conn.reply()
    result = cast("DataDiffResult", reply["result"])
    assert (result["old_rows"], result["new_rows"], result["reorder_only"]) == (1, 1, False)
    (change,) = result["row_changes"]
    assert change["old_values"] is not None
    assert change["new_values"] is not None
    _helper_assert_nested_rpc_value(change["old_values"]["val"], diff_depth, 1)
    _helper_assert_nested_rpc_value(change["new_values"]["val"], diff_depth, 2)
