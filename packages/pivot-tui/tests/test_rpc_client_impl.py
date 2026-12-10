from __future__ import annotations

# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownParameterType=false
# pyright: reportAny=false
# pyright: reportUnusedCallResult=false
# pyright: reportUntypedFunctionDecorator=false
import asyncio
import contextlib
import functools
import json
import logging
import math
import time
from typing import TYPE_CHECKING, Any, TypedDict

import anyio
import anyio.abc
import pytest
from anyio._backends import _asyncio as backend

import pivot_tui_rpc_test_helpers as rpc_helpers
from pivot_tui import rpc_client_impl
from pivot_tui.rpc_client_impl import RpcError, RpcPivotClient, RpcProtocolError
from pivot_tui.testing import FakeRpcServer, socket_waits

if TYPE_CHECKING:
    import socket
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
    from pathlib import Path


@contextlib.asynccontextmanager
async def _connected(
    socket_path: Path,
) -> AsyncGenerator[tuple[FakeRpcServer, RpcPivotClient]]:
    server = FakeRpcServer()
    await server.start(socket_path)
    await rpc_helpers.wait_for_socket(socket_path)
    client = RpcPivotClient()
    await client.connect(socket_path)
    try:
        yield server, client
    finally:
        await client.disconnect()
        await server.stop()


# --- run ---


@pytest.mark.anyio
async def test_run_all_stages(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (_server, client):
        result = await client.run()
        assert result is True


@pytest.mark.anyio
async def test_run_specific_stages(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        result = await client.run(["train", "eval"], force=True)
        assert result is True
        assert len(server._run_requests) == 1
        assert server._run_requests[0]["stages"] == ["train", "eval"]
        assert server._run_requests[0]["force"] is True


# --- cancel ---


@pytest.mark.anyio
async def test_cancel(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (_server, client):
        result = await client.cancel()
        assert result is True


# --- commit ---


@pytest.mark.anyio
async def test_commit(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_commit_result(["train", "eval"], failed=["broken"])
        result = await client.commit()
        assert result["committed"] == ["train", "eval"]
        assert result["failed"] == ["broken"]


# --- status ---


@pytest.mark.anyio
async def test_status_idle(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_status("idle")
        result = await client.status()
        assert result["state"] == "idle"
        assert result["running"] == []
        assert result["pending"] == []


@pytest.mark.anyio
async def test_status_active(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_status("active", running=["train"], pending=["eval"])
        result = await client.status()
        assert result["state"] == "active"
        assert result["running"] == ["train"]
        assert result["pending"] == ["eval"]


# --- stages ---


@pytest.mark.anyio
async def test_stages(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_stages(["train", "eval", "demo/cut@a"])
        server.set_templates({"demo/cut": ["demo/cut@a"], "demo/build": []})
        result = await client.stages()
        assert result == {
            "stages": ["train", "eval", "demo/cut@a"],
            "templates": {"demo/cut": ["demo/cut@a"], "demo/build": []},
        }


@pytest.mark.anyio
async def test_stages_empty(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (_server, client):
        result = await client.stages()
        assert result == {"stages": [], "templates": {}}


@pytest.mark.anyio
async def test_stages_template_without_an_instance_list_raises_rpc_protocol_error() -> None:
    """A template mapped to anything but a list of names is a protocol error."""
    from pivot_tui.rpc_client_impl import _as_templates

    with pytest.raises(RpcProtocolError, match="expected list"):
        _as_templates({"demo/cut": "demo/cut@a"})
    with pytest.raises(RpcProtocolError, match="expected dict"):
        _as_templates(["demo/cut"])


# --- stage_info ---


@pytest.mark.anyio
async def test_stage_info(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_stage_info(
            "train",
            deps=[{"producer": "input", "key": None}],
            outs=[{"producer": "train", "key": None}],
        )
        result = await client.stage_info("train")
        assert result["name"] == "train"
        assert len(result["deps"]) == 1
        assert len(result["outs"]) == 1


@pytest.mark.anyio
async def test_stage_info_structured_identity(tmp_path: Path) -> None:
    """stage_info returns ArtifactIdentity instances, not strings."""
    from pivot.types import ArtifactIdentity

    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_stage_info(
            "train",
            deps=[{"producer": "input", "key": None}],
            outs=[{"producer": "train", "key": "metrics"}],
        )
        result = await client.stage_info("train")
        assert result["deps"][0] == ArtifactIdentity("input", None)
        assert result["outs"][0] == ArtifactIdentity("train", "metrics")


# --- explain ---


@pytest.mark.anyio
async def test_explain(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_explanation(
            "train",
            {
                "stage_name": "train",
                "will_run": True,
                "is_forced": False,
                "reason": "Code changed",
                "code_changes": [{"file": "train.py", "change": "modified"}],
                "param_changes": [],
                "dep_changes": [],
                "upstream_stale": ["prepare"],
            },
        )
        result = await client.explain("train")
        assert result["stage_name"] == "train"
        assert result["will_run"] is True
        assert result["is_forced"] is False
        assert result["reason"] == "Code changed"
        assert len(result["code_changes"]) == 1
        assert result["upstream_stale"] == ["prepare"]


@pytest.mark.anyio
async def test_explain_dep_changes_carry_artifact_identity(tmp_path: Path) -> None:
    """explain() rebuilds dep_changes identities from the {producer, key} wire form."""
    from pivot.types import ArtifactIdentity, ChangeType

    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_explanation(
            "train",
            {
                "stage_name": "train",
                "will_run": True,
                "is_forced": False,
                "reason": "Input dependencies changed",
                "code_changes": [],
                "param_changes": [],
                "dep_changes": [
                    {
                        "identity": {"producer": "prepare", "key": "features"},
                        "old_hash": "aaa",
                        "new_hash": "bbb",
                        "change_type": "modified",
                    }
                ],
                "upstream_stale": [],
            },
        )
        result = await client.explain("train")

    dep = result["dep_changes"][0]
    assert dep["identity"] == ArtifactIdentity("prepare", "features")
    assert dep["change_type"] == ChangeType.MODIFIED


@pytest.mark.anyio
async def test_explain_rejects_array_identity(tmp_path: Path) -> None:
    """The wire has one identity encoding; a [producer, key] array is a protocol error."""
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_explanation(
            "train",
            {
                "stage_name": "train",
                "will_run": True,
                "is_forced": False,
                "reason": "Input dependencies changed",
                "code_changes": [],
                "param_changes": [],
                "dep_changes": [
                    {
                        "identity": ["prepare", "features"],
                        "old_hash": "aaa",
                        "new_hash": "bbb",
                        "change_type": "modified",
                    }
                ],
                "upstream_stale": [],
            },
        )
        with pytest.raises(RpcProtocolError, match="expected dict"):
            await client.explain("train")


# --- events_since ---


@pytest.mark.anyio
async def test_events_since(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.inject_event({"type": "stage_started", "stage": "train"})
        server.inject_event({"type": "stage_completed", "stage": "train"})
        result = await client.events_since(0)
        assert result["version"] == 2
        assert len(result["events"]) == 2
        assert result["events"][0]["event"]["type"] == "stage_started"
        assert result["events"][1]["event"]["type"] == "stage_completed"


@pytest.mark.anyio
async def test_events_since_partial(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.inject_event({"type": "stage_started", "stage": "train"})
        server.inject_event({"type": "stage_completed", "stage": "train"})
        result = await client.events_since(1)
        assert result["version"] == 2
        assert len(result["events"]) == 1
        assert result["events"][0]["version"] == 2


# --- set_on_error ---


@pytest.mark.anyio
async def test_set_on_error(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        result = await client.set_on_error("keep_going")
        assert result is True
        assert server._on_error_mode == "keep_going"


# --- diff_output ---


@pytest.mark.anyio
async def test_diff_output(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.set_diff_result("output.csv", {"added": 5, "removed": 2, "rows": []})
        result = await client.diff_output("output.csv", "abc123", "def456", max_rows=100)
        assert result["added"] == 5
        assert result["removed"] == 2


# --- error handling ---


@pytest.mark.anyio
async def test_rpc_error_raised_on_server_error(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (server, client):
        server.inject_error("status", -32099, "Something broke")
        with pytest.raises(RpcError) as exc_info:
            await client.status()
        assert exc_info.value.code == -32099
        assert exc_info.value.message == "Something broke"


@pytest.mark.anyio
async def test_rpc_error_on_unknown_stage(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (_server, client):
        with pytest.raises(RpcError) as exc_info:
            await client.stage_info("nonexistent")
        assert exc_info.value.code == -32602


@pytest.mark.anyio
async def test_rpc_error_on_unknown_explain(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (_server, client):
        with pytest.raises(RpcError) as exc_info:
            await client.explain("nonexistent")
        assert exc_info.value.code == -32602


@pytest.mark.anyio
async def test_rpc_error_on_missing_diff(tmp_path: Path) -> None:
    async with _connected(tmp_path / "t.sock") as (_server, client):
        with pytest.raises(RpcError) as exc_info:
            await client.diff_output("missing.csv", None, None)
        assert exc_info.value.code == -32602


@pytest.mark.anyio
async def test_not_connected_raises_runtime_error() -> None:
    client = RpcPivotClient()
    with pytest.raises(RuntimeError, match="Not connected"):
        await client.run()


@pytest.mark.anyio
async def test_disconnect_when_not_connected() -> None:
    client = RpcPivotClient()
    await client.disconnect()


# --- buffer: two JSON responses in one TCP segment ---


@pytest.mark.anyio
async def test_two_responses_in_one_tcp_segment(tmp_path: Path) -> None:
    socket_path = tmp_path / "buf.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            line, buf = buf.split(b"\n", 1)
            req1 = json.loads(line.decode())
            req1_id = req1["id"]
            next_id = req1_id + 1
            resp1 = json.dumps({"jsonrpc": "2.0", "result": "first", "id": req1_id})
            resp2 = json.dumps({"jsonrpc": "2.0", "result": "second", "id": next_id})
            await conn.send((resp1 + "\n" + resp2 + "\n").encode())
            # Still need to read request 2 to keep connection alive
            while b"\n" not in buf:
                buf += await conn.receive(4096)

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            r1 = await client._call("a")
            r2 = await client._call("b")
            assert r1 == "first"
            assert r2 == "second"
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_call_lock_serializes_requests(tmp_path: Path) -> None:
    socket_path = tmp_path / "lock.sock"
    second_request_early = anyio.Event()

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            line, buf = buf.split(b"\n", 1)
            req1 = json.loads(line.decode())
            req1_id = req1["id"]
            with anyio.move_on_after(0.2):
                while b"\n" not in buf:
                    buf += await conn.receive(4096)
            if b"\n" in buf:
                second_request_early.set()
            resp1 = json.dumps({"jsonrpc": "2.0", "result": "first", "id": req1_id})
            await conn.send((resp1 + "\n").encode())
            with anyio.fail_after(1.0):
                while b"\n" not in buf:
                    buf += await conn.receive(4096)
            line2, _ = buf.split(b"\n", 1)
            req2 = json.loads(line2.decode())
            resp2 = json.dumps({"jsonrpc": "2.0", "result": "second", "id": req2["id"]})
            await conn.send((resp2 + "\n").encode())

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        results: list[str] = []

        async def _call(method: str) -> None:
            result = await client._call(method)
            assert isinstance(result, str)
            results.append(result)

        try:
            async with anyio.create_task_group() as call_tg:
                call_tg.start_soon(_call, "a")
                call_tg.start_soon(_call, "b")
            assert not second_request_early.is_set(), "Second request sent before first response"
            assert sorted(results) == ["first", "second"]
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


# --- response ID correlation ---


@pytest.mark.anyio
async def test_mismatched_response_id_skipped(tmp_path: Path) -> None:
    """Client skips responses with wrong ID and returns the matching one."""
    socket_path = tmp_path / "id.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            line, _ = buf.split(b"\n", 1)
            req = json.loads(line.decode())
            req_id = req["id"]
            # Send a response with WRONG id first, then the correct one
            wrong = json.dumps({"jsonrpc": "2.0", "result": "wrong", "id": req_id + 999})
            correct = json.dumps({"jsonrpc": "2.0", "result": "correct", "id": req_id})
            await conn.send((wrong + "\n" + correct + "\n").encode())

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            result = await client._call("test")
            assert result == "correct", f"Expected 'correct', got {result!r}"
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


# --- malformed response raises RpcError, not AssertionError ---


@pytest.mark.anyio
async def test_malformed_status_state_raises_rpc_protocol_error(tmp_path: Path) -> None:
    """status() with invalid state type raises RpcError, not AssertionError."""
    socket_path = tmp_path / "mal.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            line, _ = buf.split(b"\n", 1)
            req = json.loads(line.decode())
            # Send result with invalid state (int instead of str)
            resp = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "result": {"state": 42, "running": [], "pending": []},
                    "id": req["id"],
                }
            )
            await conn.send((resp + "\n").encode())

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            with pytest.raises(RpcProtocolError):
                await client.status()
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_malformed_stage_info_name_raises_rpc_protocol_error(tmp_path: Path) -> None:
    """stage_info() with non-string name raises RpcProtocolError, not AssertionError."""
    socket_path = tmp_path / "mal2.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            line, _ = buf.split(b"\n", 1)
            req = json.loads(line.decode())
            resp = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "result": {"name": 123, "deps": [], "outs": []},
                    "id": req["id"],
                }
            )
            await conn.send((resp + "\n").encode())

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            with pytest.raises(RpcProtocolError):
                await client.stage_info("train")
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_malformed_events_raises_rpc_protocol_error(tmp_path: Path) -> None:
    """events_since() with non-list events raises RpcProtocolError, not AssertionError."""
    socket_path = tmp_path / "mal3.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            line, _ = buf.split(b"\n", 1)
            req = json.loads(line.decode())
            resp = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "result": {"events": "not-a-list", "version": 1},
                    "id": req["id"],
                }
            )
            await conn.send((resp + "\n").encode())

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            with pytest.raises(RpcProtocolError):
                await client.events_since(0)
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
@pytest.mark.parametrize("field", ["code_changes", "param_changes", "dep_changes"])
async def test_explain_non_list_changes_raises_rpc_protocol_error(
    tmp_path: Path,
    field: str,
) -> None:
    async with _connected(tmp_path / f"{field}.sock") as (server, client):
        explanation: dict[str, object] = {
            "stage_name": "train",
            "will_run": True,
            "is_forced": False,
            "reason": "Code changed",
            "code_changes": [{"file": "train.py", "change": "modified"}],
            "param_changes": [],
            "dep_changes": [],
            "upstream_stale": [],
        }
        explanation[field] = "not-a-list"
        server.set_explanation("train", explanation)
        with pytest.raises(RpcProtocolError, match="expected list"):
            await client.explain("train")


@pytest.mark.anyio
async def test_as_dict_non_dict_raises_rpc_protocol_error() -> None:
    """_as_dict with non-dict raises RpcProtocolError, not AssertionError."""
    from pivot_tui.rpc_client_impl import _as_dict

    with pytest.raises(RpcProtocolError, match="expected dict"):
        _as_dict("not-a-dict")


@pytest.mark.anyio
async def test_as_str_list_non_list_raises_rpc_protocol_error() -> None:
    """_as_str_list with non-list raises RpcProtocolError, not AssertionError."""
    from pivot_tui.rpc_client_impl import _as_str_list

    with pytest.raises(RpcProtocolError, match="expected list"):
        _as_str_list(42)


def test_as_str_list_non_str_items_raise_rpc_protocol_error() -> None:
    from pivot_tui.rpc_client_impl import _as_str_list

    with pytest.raises(RpcProtocolError, match=r"expected list\[str\]"):
        _as_str_list(["ok", 1])


# --- corrupted JSON and buffer overflow ---


@pytest.mark.anyio
async def test_corrupted_json_raises_rpc_protocol_error(tmp_path: Path) -> None:
    """Corrupted JSON in response raises RpcProtocolError, not json.JSONDecodeError."""
    socket_path = tmp_path / "corrupt.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            _ = buf.split(b"\n", 1)
            await conn.send(b"not valid json\n")

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            with pytest.raises(RpcProtocolError, match="valid UTF-8 JSON"):
                await client._call("test")
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_invalid_utf8_json_raises_rpc_protocol_error(tmp_path: Path) -> None:
    socket_path = tmp_path / "utf8.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            await conn.send(b"\xff\xfe\n")

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            with pytest.raises(RpcProtocolError, match="valid UTF-8 JSON"):
                await client._call("test")
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_non_object_json_raises_rpc_protocol_error(tmp_path: Path) -> None:
    socket_path = tmp_path / "obj.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            await conn.send(b"[]\n")

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            with pytest.raises(RpcProtocolError, match="expected JSON object"):
                await client._call("test")
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_buffer_exceeds_1mb_raises_rpc_protocol_error(tmp_path: Path) -> None:
    """Buffer exceeding 1MB raises RpcProtocolError on pre-receive check."""
    socket_path = tmp_path / "overflow.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            _ = buf.split(b"\n", 1)
            # Send data in chunks: first chunk fills buffer to exactly 1MB,
            # second chunk triggers pre-receive check (buffer >= 1MB)
            chunk1 = b"x" * 1_048_576
            chunk2 = b"y" * 100
            await conn.send(chunk1)
            await anyio.sleep(0.01)  # Small delay to ensure separate receives
            await conn.send(chunk2)

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            with pytest.raises(RpcProtocolError, match="message under 1MB"):
                await client._call("test")
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_near_limit_message_with_early_newline_succeeds(tmp_path: Path) -> None:
    """Valid message near 1MB limit with early newline should NOT raise."""
    socket_path = tmp_path / "near_limit.sock"

    async def _raw_server(listener: anyio.abc.SocketListener) -> None:
        conn = await listener.accept()
        async with conn:
            buf = b""
            while b"\n" not in buf:
                buf += await conn.receive(4096)
            line, _ = buf.split(b"\n", 1)
            req = json.loads(line.decode())
            # Send a valid response: large JSON object with newline early in chunk
            # Total size under 1MB, newline appears before buffer fills
            large_value = "x" * 500_000
            resp = json.dumps({"jsonrpc": "2.0", "result": {"data": large_value}, "id": req["id"]})
            await conn.send((resp + "\n").encode())

    listener = await anyio.create_unix_listener(socket_path)
    async with anyio.create_task_group() as tg:
        tg.start_soon(_raw_server, listener)
        client = RpcPivotClient()
        await client.connect(socket_path)
        try:
            result = await client._call("test")
            assert isinstance(result, dict)
            assert "data" in result
            assert len(result["data"]) == 500_000
        finally:
            await client.disconnect()
            tg.cancel_scope.cancel()


@contextlib.asynccontextmanager
async def _helper_ending_client(
    path: Path,
) -> AsyncIterator[tuple[FakeRpcServer, RpcPivotClient, socket_waits.SocketWaits]]:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        server = FakeRpcServer()
        client = RpcPivotClient()
        with rpc_helpers.socket_watchdog(server, [client]):
            await server.start(path)
            await client.connect(path)
            try:
                yield server, client, waits
            finally:
                server.close_connections()
                # Let a failed assertion's pending call observe EOF before closing its stream.
                await anyio.sleep(0.01)
                await client.disconnect()
                await server.stop()
    waits.assert_clean()


@pytest.mark.anyio
async def test_end_calls_ends_a_waiting_call_by_end_of_stream(tmp_path: Path) -> None:
    async with _helper_ending_client(tmp_path / "end.sock") as (server, client, _waits):
        server.hold_reply("status")
        call = asyncio.create_task(client.status())
        try:
            await server.wait_for_request("status")
            await anyio.wait_all_tasks_blocked()
            client.end_calls()
            with pytest.raises(anyio.EndOfStream):
                await call
        finally:
            server.close_connections()
            await asyncio.gather(call, return_exceptions=True)


@pytest.mark.anyio
async def test_end_calls_lets_a_reply_already_on_the_socket_be_read(tmp_path: Path) -> None:
    async with _helper_ending_client(tmp_path / "reply.sock") as (server, client, _waits):
        server.hold_reply("status")
        call = asyncio.create_task(client.status())
        try:
            await server.wait_for_request("status")
            await anyio.wait_all_tasks_blocked()
            assert server.release_held() == 1, "the reply must already be on the real socket"
            client.end_calls()
            assert (await call)["state"] == "idle", "end_calls discarded an already queued reply"
        finally:
            server.close_connections()
            await asyncio.gather(call, return_exceptions=True)


@pytest.mark.anyio
async def test_end_calls_with_half_a_reply_on_the_socket_ends_by_end_of_stream(
    tmp_path: Path,
) -> None:
    async with _helper_ending_client(tmp_path / "half.sock") as (server, client, waits):
        server.hold_reply("status")
        call = asyncio.create_task(client.status())
        try:
            await server.wait_for_request("status")
            held = server._held[0]
            payload = held["payload"]
            raw = held["connection"].extra(anyio.abc.SocketAttribute.raw_socket)
            assert raw.send(payload[: len(payload) // 2]) > 0, (
                "a partial real reply was not written"
            )
            await anyio.wait_all_tasks_blocked()
            client.end_calls()
            with pytest.raises(anyio.EndOfStream):
                await call
            assert any(e["data"] == payload[: len(payload) // 2] for e in waits.endings), (
                "the client never consumed the half reply"
            )
        finally:
            server.close_connections()
            await asyncio.gather(call, return_exceptions=True)


@pytest.mark.anyio
async def test_end_calls_makes_a_later_call_fail_at_once(tmp_path: Path) -> None:
    async with _helper_ending_client(tmp_path / "later.sock") as (_server, client, _waits):
        client.end_calls()
        started = time.monotonic()
        with pytest.raises(anyio.BrokenResourceError):
            await client.status()
        assert time.monotonic() - started < 0.2, "a later call waited for the RPC timeout"


@pytest.mark.anyio
async def test_disconnect_ends_a_waiting_call_by_end_of_stream_before_it_closes(
    tmp_path: Path,
) -> None:
    async with _helper_ending_client(tmp_path / "disconnect.sock") as (server, client, _waits):
        server.hold_reply("status")
        call = asyncio.create_task(client.status())
        try:
            await server.wait_for_request("status")
            await anyio.wait_all_tasks_blocked()
            await client.disconnect()
            with pytest.raises(anyio.EndOfStream):
                await call
        finally:
            server.close_connections()
            await asyncio.gather(call, return_exceptions=True)


@pytest.mark.anyio
async def test_disconnect_closes_the_socket_also_when_it_is_cancelled(tmp_path: Path) -> None:
    async with _helper_ending_client(tmp_path / "cancel-close.sock") as (_server, client, _waits):
        conn = client._conn
        lock = client._call_lock
        assert conn is not None and lock is not None
        raw = conn.extra(anyio.abc.SocketAttribute.raw_socket)
        async with lock, anyio.create_task_group() as group:
            group.start_soon(client.disconnect)
            await anyio.sleep(0.05)
            group.cancel_scope.cancel()
        assert raw.fileno() == -1, "cancel of disconnect leaked its socket"


@pytest.mark.anyio
async def test_disconnect_closes_at_0_2_s_when_the_lock_is_held(tmp_path: Path) -> None:
    async with _helper_ending_client(tmp_path / "lock-close.sock") as (_server, client, _waits):
        conn = client._conn
        lock = client._call_lock
        assert conn is not None and lock is not None
        raw = conn.extra(anyio.abc.SocketAttribute.raw_socket)
        async with lock:
            started = time.monotonic()
            # AnyIO locks are not reentrant; the holder must be a different task.
            await asyncio.create_task(client.disconnect())
            elapsed = time.monotonic() - started
        assert 0.19 <= elapsed < 0.5, f"disconnect's 0.2 s lock budget took {elapsed:.3f} s"
        assert raw.fileno() == -1, "the lock budget ended without closing the socket"


# --- the call deadline ---


class _Deadline(TypedDict):
    """A client connected to a raw peer socket under the recorder, with its deadline's handles."""

    client: RpcPivotClient
    stream: anyio.abc.SocketStream
    peer: socket.socket
    waits: socket_waits.SocketWaits
    raw_waits: list[tuple[object, str]]
    scopes: list[anyio.CancelScope]


def _helper_enter_raw_wait(
    owner: object,
    loop: asyncio.AbstractEventLoop,
    *,
    original: Callable[..., asyncio.Future[Any]],
    name: str,
    entered: list[tuple[object, str]],
) -> asyncio.Future[Any]:
    entered.append((owner, name))
    return original(owner, loop)


def _helper_spy_raw_waits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, str]]:
    """List each stream's entry into anyio's own raw-socket waits, whose callback is unguarded."""
    entered = list[tuple[object, str]]()
    for name in ("_wait_until_readable", "_wait_until_writable"):
        original = getattr(backend._RawSocketMixin, name)
        spy = functools.partialmethod(
            _helper_enter_raw_wait, original=original, name=name, entered=entered
        )
        monkeypatch.setattr(backend._RawSocketMixin, name, spy, raising=True)
    return entered


@contextlib.contextmanager
def _helper_fail_after(
    delay: float | None,
    shield: bool = False,
    *,
    original: Callable[[float | None, bool], contextlib.AbstractContextManager[anyio.CancelScope]],
    scopes: list[anyio.CancelScope],
) -> Iterator[anyio.CancelScope]:
    with original(delay, shield) as scope:
        scopes.append(scope)
        yield scope


def _helper_capture_fail_after_scopes(monkeypatch: pytest.MonkeyPatch) -> list[anyio.CancelScope]:
    """List the scope of each ``anyio.fail_after`` entered from now on, so a test can expire it."""
    scopes = list[anyio.CancelScope]()
    wrapper = functools.partial(_helper_fail_after, original=anyio.fail_after, scopes=scopes)
    monkeypatch.setattr(anyio, "fail_after", wrapper, raising=True)
    return scopes


@contextlib.asynccontextmanager
async def _helper_deadline_client(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[_Deadline]:
    # The spy goes in before the recorder opens, so the recorder wraps it and both restore in order.
    raw_waits = _helper_spy_raw_waits(monkeypatch)
    with socket_waits.record_socket_waits() as waits:
        scopes = _helper_capture_fail_after_scopes(monkeypatch)
        async with await anyio.create_unix_listener(path) as listener:
            client = RpcPivotClient()
            await client.connect(path)
            # Kept here: the client's own stream, which disconnect later takes from the client.
            stream = client._conn
            assert stream is not None, "connect must leave the client a stream"
            try:
                async with await listener.accept() as peer:
                    yield _Deadline(
                        client=client,
                        stream=stream,
                        peer=peer.extra(anyio.abc.SocketAttribute.raw_socket),
                        waits=waits,
                        raw_waits=raw_waits,
                        scopes=scopes,
                    )
            finally:
                await client.disconnect()


def _helper_status_reply(request_id: int, running: str) -> bytes:
    """A status reply that only the stage it reports as running tells apart."""
    result = {"state": "idle", "running": [running], "pending": []}
    return json.dumps({"jsonrpc": "2.0", "result": result, "id": request_id}).encode() + b"\n"


def _helper_read_request(peer: socket.socket) -> dict[str, Any]:
    """Read the one request the client has sent, whole."""
    buffer = b""
    while b"\n" not in buffer:
        data = peer.recv(65536)
        assert data, f"the client closed its connection after sending {buffer!r}"
        buffer += data
    line, rest = buffer.split(b"\n", 1)
    assert rest == b"", f"the client sent more than one request: {rest!r}"
    return json.loads(line)


def _helper_write(peer: socket.socket, data: bytes) -> None:
    assert peer.send(data) == len(data), "the peer must write all of its bytes at once"


def _helper_drain(peer: socket.socket) -> None:
    drained = 0
    with contextlib.suppress(BlockingIOError):
        while chunk := peer.recv(1 << 20):
            drained += len(chunk)
    assert drained > 0, "the drain must make the client's socket writable"


def _helper_expire(scope: anyio.CancelScope) -> None:
    scope.deadline = asyncio.get_running_loop().time()


def _helper_ready_then_expire(ready: Callable[[], None], scope: anyio.CancelScope) -> None:
    ready()
    # Queued now, the expiry runs ahead of the readiness callback that the next loop turn queues.
    asyncio.get_running_loop().call_soon(_helper_expire, scope)


async def _helper_time_out_when_ready(
    deadline: _Deadline, call: asyncio.Task[Any], ready: Callable[[], None], raw_waits_before: int
) -> None:
    """End ``call`` by its own deadline in the loop turn in which ``ready`` readies its socket."""
    (scope,) = deadline["scopes"]
    loop = asyncio.get_running_loop()
    loop.call_soon(_helper_ready_then_expire, ready, scope)
    with pytest.raises(TimeoutError):
        await call
    handler = loop.get_exception_handler()
    reports = deadline["waits"].reports
    raw_waits = [
        name
        for owner, name in deadline["raw_waits"][raw_waits_before:]
        if owner is deadline["stream"]
    ]
    # One assertion, since the first failing one ends the run: its message shows both.
    assert (reports, raw_waits) == ([], []), (
        f"loop reports: {reports!r}; the client's entries into anyio's raw-socket waits: "
        f"{raw_waits!r}"
    )
    assert handler is socket_waits._record_report, (
        f"the call replaced the recorder's loop exception handler with {handler!r}"
    )


async def _helper_time_out_with_the_reply_ready(deadline: _Deadline) -> bytes:
    """Time out a status call in the loop turn its whole reply becomes readable: none is left."""
    raw_waits_before = len(deadline["raw_waits"])
    call = asyncio.create_task(deadline["client"].status())
    try:
        await anyio.wait_all_tasks_blocked()
        request = _helper_read_request(deadline["peer"])
        reply = _helper_status_reply(request["id"], "late")
        ready = functools.partial(_helper_write, deadline["peer"], reply)
        await _helper_time_out_when_ready(deadline, call, ready, raw_waits_before)
    finally:
        await asyncio.gather(call, return_exceptions=True)
    return b""


async def _helper_time_out_in_silence(deadline: _Deadline) -> bytes:
    """Time out a status call by the real timer while the peer is silent; return its late reply."""
    with pytest.raises(TimeoutError):
        await deadline["client"].status()
    request = _helper_read_request(deadline["peer"])
    return _helper_status_reply(request["id"], "late")


async def _helper_time_out_after_half_a_reply(deadline: _Deadline) -> bytes:
    """Time out a status call by the real timer after it read half its reply; return the rest."""
    call = asyncio.create_task(deadline["client"].status())
    try:
        await anyio.wait_all_tasks_blocked()
        request = _helper_read_request(deadline["peer"])
        reply = _helper_status_reply(request["id"], "late")
        half = len(reply) // 2
        _helper_write(deadline["peer"], reply[:half])
        with pytest.raises(TimeoutError):
            await call
    finally:
        await asyncio.gather(call, return_exceptions=True)
    received = [e["data"] for e in deadline["waits"].endings if e["op"] == "receive"]
    assert received == [reply[:half], None], (
        f"the call must read half its reply, then wait until its deadline: {received!r}"
    )
    return reply[half:]


@pytest.mark.anyio
@pytest.mark.parametrize("writes", [pytest.param(1, id="ordinary"), pytest.param(2, id="split")])
async def test_reply_before_deadline_returns_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writes: int
) -> None:
    with anyio.fail_after(10):
        async with _helper_deadline_client(tmp_path / "answered.sock", monkeypatch) as deadline:
            call = asyncio.create_task(deadline["client"].status())
            try:
                await anyio.wait_all_tasks_blocked()
                request = _helper_read_request(deadline["peer"])
                reply = _helper_status_reply(request["id"], "answered")
                parts = [
                    reply[len(reply) * i // writes : len(reply) * (i + 1) // writes]
                    for i in range(writes)
                ]
                for part in parts:
                    _helper_write(deadline["peer"], part)
                    await anyio.sleep(0.05)
                status = await call
            finally:
                await asyncio.gather(call, return_exceptions=True)
        deadline["waits"].assert_clean()
    assert status["running"] == ["answered"], f"the call returned another result: {status!r}"
    received = [e["data"] for e in deadline["waits"].endings if e["op"] == "receive"]
    assert received == parts, (
        f"each write must reach the call in a receive of its own: {received!r}"
    )


@pytest.mark.anyio
async def test_silent_peer_preserves_call_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rpc_client_impl._RPC_TIMEOUT == 30.0, "a call's deadline must stay 30 s"
    monkeypatch.setattr(rpc_client_impl, "_RPC_TIMEOUT", 0.2)
    elapsed = math.inf
    # A bound outside pytest.raises: a call with no deadline ends here and fails on its elapsed time.
    with anyio.move_on_after(10):
        async with _helper_deadline_client(tmp_path / "silent.sock", monkeypatch) as deadline:
            started = time.monotonic()
            with pytest.raises(TimeoutError):
                await deadline["client"].status()
            elapsed = time.monotonic() - started
            assert _helper_read_request(deadline["peer"])["method"] == "status"
            with pytest.raises(BlockingIOError):
                deadline["peer"].recv(1)  # the connection is open: no EOF, no data
            assert deadline["waits"].reports == [], deadline["waits"].reports
    assert 0.2 <= elapsed < 1.0, (
        f"the call ended {elapsed:.3f} s after it began (inf: not within the test's 10 s bound)"
    )


@pytest.mark.anyio
async def test_reply_ready_at_call_deadline_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The expiry is queued ahead of the reply's readiness callback: the order agronholm/anyio#1481
    # names. In CPython's natural order the reply is read first and nothing is reported
    # (witnesses-md v3, receive-natural).
    monkeypatch.setattr(rpc_client_impl, "_RPC_TIMEOUT", 5.0)
    with anyio.fail_after(10):
        async with _helper_deadline_client(tmp_path / "ready.sock", monkeypatch) as deadline:
            await _helper_time_out_with_the_reply_ready(deadline)


@pytest.mark.anyio
async def test_send_ready_at_call_deadline_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The expiry is queued ahead of the writability callback: the order agronholm/anyio#1481 names.
    # In CPython's natural order a loop turn runs readiness callbacks before due timers, so the wait
    # ends before the deadline and nothing is reported (witnesses-md v3 shows that order for a
    # reply, receive-natural).
    monkeypatch.setattr(rpc_client_impl, "_RPC_TIMEOUT", 5.0)
    with anyio.fail_after(10):
        async with _helper_deadline_client(tmp_path / "send.sock", monkeypatch) as deadline:
            raw_waits_before = len(deadline["raw_waits"])
            call = asyncio.create_task(
                deadline["client"].diff_output("x" * (8 * 1024 * 1024), None, None)
            )
            try:
                await anyio.wait_all_tasks_blocked()
                assert not call.done(), "the request must block its send on the full socket"
                ready = functools.partial(_helper_drain, deadline["peer"])
                await _helper_time_out_when_ready(deadline, call, ready, raw_waits_before)
            finally:
                await asyncio.gather(call, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("time_out", "first_timeout_s"),
    [
        pytest.param(_helper_time_out_in_silence, 0.2, id="after-silence"),
        pytest.param(_helper_time_out_with_the_reply_ready, 5.0, id="after-ready-at-deadline"),
        pytest.param(_helper_time_out_after_half_a_reply, 0.5, id="after-half-a-reply"),
    ],
)
async def test_reply_timeout_keeps_connection_and_skips_late_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    time_out: Callable[[_Deadline], Awaitable[bytes]],
    first_timeout_s: float,
) -> None:
    caplog.set_level(logging.WARNING, logger=rpc_client_impl.__name__)
    monkeypatch.setattr(rpc_client_impl, "_RPC_TIMEOUT", first_timeout_s)
    with anyio.fail_after(10):
        async with _helper_deadline_client(tmp_path / "late.sock", monkeypatch) as deadline:
            rest_of_late_reply = await time_out(deadline)
            monkeypatch.setattr(rpc_client_impl, "_RPC_TIMEOUT", 5.0)
            call = asyncio.create_task(deadline["client"].status())
            try:
                await anyio.wait_all_tasks_blocked()
                request = _helper_read_request(deadline["peer"])
                new_reply = _helper_status_reply(request["id"], "new")
                _helper_write(deadline["peer"], rest_of_late_reply + new_reply)
                status = await call
            finally:
                await asyncio.gather(call, return_exceptions=True)
    assert status["running"] == ["new"], f"the call returned another request's result: {status!r}"
    skipped = [m for name, _, m in caplog.record_tuples if name == rpc_client_impl.__name__]
    assert skipped == ["Unexpected response ID 1 (expected 2), skipping"], skipped
