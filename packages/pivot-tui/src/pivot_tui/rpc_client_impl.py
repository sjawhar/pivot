"""RPC client implementing PivotClient protocol over Unix socket."""

# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownParameterType=false
# pyright: reportMissingImports=false
# pyright: reportImplicitRelativeImport=false
# pyright: reportUnknownArgumentType=false
# pyright: reportAny=false
# pyright: reportUnnecessaryCast=false

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Literal, cast

import anyio

from pivot.types import ArtifactIdentity, ChangeType, DepChange, OutputChange, StageExplanation
from pivot_tui import unix_socket
from pivot_tui.client import (
    CommitResult,
    EngineStatus,
    EventBatch,
    StageInfoResult,
    StagesResult,
    VersionedEvent,
)

if TYPE_CHECKING:
    from pathlib import Path

    from anyio.abc import SocketStream

    from pivot.types import CodeChange, ParamChange

__all__ = [
    "RpcError",
    "RpcProtocolError",
    "RpcPivotClient",
    "decode_output_summary",
    "decode_stage_explanation",
]

_logger = logging.getLogger(__name__)

_RPC_TIMEOUT = 30.0
_DISCONNECT_LOCK_WAIT_S = 0.2
_MAX_BUFFER = 1_048_576  # 1MB, matching server's max message size


class RpcError(Exception):
    """Raised when the server returns a JSON-RPC error response."""

    code: int
    message: str

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"RPC error {code}: {message}")


class RpcProtocolError(RpcError):
    """Raised when the server response has unexpected types or structure."""

    def __init__(self, expected: str, got: str) -> None:
        super().__init__(-1, f"Protocol error: expected {expected}, got {got}")


class RpcPivotClient:
    """PivotClient implementation using JSON-RPC 2.0 over Unix socket.

    Maintains a persistent connection. Each method sends a request and
    waits for the corresponding response.
    """

    _conn: SocketStream | None
    _request_id: int
    _buffer: bytes
    _call_lock: anyio.Lock | None

    def __init__(self) -> None:
        self._conn = None
        self._request_id = 0
        self._buffer = b""
        self._call_lock = None

    async def connect(self, socket_path: Path) -> None:
        """Connect to the engine's Unix socket."""
        if self._conn is not None:
            await self.disconnect()
        self._buffer = b""
        self._call_lock = anyio.Lock()
        self._conn = await unix_socket.connect_unix(socket_path)

    def end_calls(self) -> None:
        """End socket waits by queued replies or EOF without cancelling or closing them."""
        if self._conn is not None:
            unix_socket.end_waits(self._conn)

    async def disconnect(self) -> None:
        """End calls, wait briefly for the call lock, then close even during cancellation."""
        with anyio.CancelScope(shield=True):
            try:
                self.end_calls()
                if self._call_lock is not None:
                    with anyio.move_on_after(_DISCONNECT_LOCK_WAIT_S):
                        async with self._call_lock:
                            pass
            finally:
                try:
                    if self._conn is not None:
                        await unix_socket.aclose(self._conn)
                finally:
                    self._conn = None
                    self._buffer = b""
                    self._call_lock = None

    async def run(self, stages: list[str] | None = None, *, force: bool = False) -> bool:
        result = await self._call("run", {"stages": stages, "force": force})
        return result == "accepted"

    async def cancel(self) -> bool:
        result = await self._call("cancel")
        return result == "accepted"

    async def commit(self) -> CommitResult:
        r = _as_dict(await self._call("commit"))
        return CommitResult(
            committed=_as_str_list(r["committed"]),
            failed=_as_str_list(r["failed"]),
        )

    async def status(self) -> EngineStatus:
        r = _as_dict(await self._call("status"))
        state = r["state"]
        if state not in ("idle", "active"):
            raise RpcProtocolError("'idle' or 'active'", repr(state))
        return EngineStatus(
            state=state,  # type: ignore[typeddict-item] - narrowed by check above
            running=_as_str_list(r["running"]),
            pending=_as_str_list(r["pending"]),
        )

    async def stages(self) -> StagesResult:
        r = _as_dict(await self._call("stages"))
        return StagesResult(
            stages=_as_str_list(r["stages"]), templates=_as_templates(r["templates"])
        )

    async def stage_info(self, stage: str) -> StageInfoResult:
        r = _as_dict(await self._call("stage_info", {"stage": stage}))
        name = r["name"]
        if not isinstance(name, str):
            raise RpcProtocolError("str", type(name).__name__)
        return StageInfoResult(
            name=name,
            deps=_as_identity_list(r["deps"]),
            outs=_as_identity_list(r["outs"]),
        )

    async def explain(self, stage: str) -> StageExplanation:
        return decode_stage_explanation(await self._call("explain", {"stage": stage}))

    async def events_since(self, version: int) -> EventBatch:
        r = _as_dict(await self._call("events_since", {"version": version}))
        raw_events = r["events"]
        if not isinstance(raw_events, list):
            raise RpcProtocolError("list", type(raw_events).__name__)
        events = list[VersionedEvent]()
        for raw in raw_events:
            e = _as_dict(raw)
            v = e["version"]
            if not isinstance(v, int):
                raise RpcProtocolError("int", type(v).__name__)
            event_data = e["event"]
            if not isinstance(event_data, dict):
                raise RpcProtocolError("dict", type(event_data).__name__)
            events.append(VersionedEvent(version=v, event=dict(event_data)))
        ver = r["version"]
        if not isinstance(ver, int):
            raise RpcProtocolError("int", type(ver).__name__)
        return EventBatch(version=ver, events=events)

    async def set_on_error(self, mode: Literal["fail", "keep_going"]) -> bool:
        result = await self._call("set_on_error", {"mode": mode})
        return bool(result)

    async def diff_output(
        self,
        path: str,
        old_hash: str | None,
        new_hash: str | None,
        *,
        max_rows: int = 50,
    ) -> dict[str, object]:
        result = await self._call(
            "diff_output",
            {"path": path, "old_hash": old_hash, "new_hash": new_hash, "max_rows": max_rows},
        )
        return _as_dict(result)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _call(
        self,
        method: str,
        params: dict[str, object] | None = None,
    ) -> object:
        """Send a JSON-RPC request and return the result, or raise RpcError."""
        if self._conn is None:
            raise RuntimeError("Not connected — call connect() first")
        if self._call_lock is None:
            raise RuntimeError("Not connected — call connect() first")

        async with self._call_lock:
            self._request_id += 1
            request_id = self._request_id
            request: dict[str, object] = {
                "jsonrpc": "2.0",
                "method": method,
                "id": request_id,
            }
            if params is not None:
                request["params"] = params

            payload = json.dumps(request).encode() + b"\n"

            with anyio.fail_after(_RPC_TIMEOUT):
                await unix_socket.send(self._conn, payload)
                # Read responses until we find one matching our request ID
                while True:
                    response = await self._read_response()
                    resp_id = response.get("id")
                    if resp_id == request_id:
                        break
                    _logger.warning(
                        "Unexpected response ID %s (expected %s), skipping", resp_id, request_id
                    )

        if "error" in response:
            err = _as_dict(response["error"])
            code = err.get("code")
            message = err.get("message")
            if not isinstance(code, int):
                raise RpcProtocolError("int", type(code).__name__)
            if not isinstance(message, str):
                raise RpcProtocolError("str", type(message).__name__)
            raise RpcError(code, message)

        return response.get("result")

    async def _read_response(self) -> dict[str, object]:
        """Read a single newline-delimited JSON response from the connection."""
        if self._conn is None:
            raise RuntimeError("Not connected")
        while b"\n" not in self._buffer:
            if len(self._buffer) >= _MAX_BUFFER:
                raise RpcProtocolError("message under 1MB", f"{len(self._buffer)} bytes in buffer")
            max_to_receive = _MAX_BUFFER - len(self._buffer)
            chunk: bytes = await unix_socket.receive(self._conn, max_to_receive)
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        try:
            parsed = json.loads(line.decode())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RpcProtocolError("valid UTF-8 JSON", repr(line[:100])) from exc
        if not isinstance(parsed, dict):
            raise RpcProtocolError("JSON object", type(parsed).__name__)
        return cast("dict[str, object]", parsed)


def _as_dict(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise RpcProtocolError("dict", type(value).__name__)
    return cast("dict[str, object]", value)


def _as_str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        raise RpcProtocolError("list", type(value).__name__)
    items = list[str]()
    for item in value:
        if not isinstance(item, str):
            raise RpcProtocolError("list[str]", type(item).__name__)
        items.append(item)
    return items


def _as_templates(value: object) -> dict[str, list[str]]:
    """Decode the ``stages`` answer's ``templates``: each template's instance names."""
    return {name: _as_str_list(instances) for name, instances in _as_dict(value).items()}


def _as_identity(value: object) -> ArtifactIdentity:
    """Decode the ``{producer, key}`` wire form of an ArtifactIdentity."""
    d = _as_dict(value)
    producer = d.get("producer")
    if not isinstance(producer, str):
        raise RpcProtocolError("str (producer)", type(producer).__name__)
    key = d.get("key")
    if key is not None and not isinstance(key, str):
        raise RpcProtocolError("str | None (key)", type(key).__name__)
    return ArtifactIdentity(producer, key)


def _as_identity_list(value: object) -> list[ArtifactIdentity]:
    if not isinstance(value, list):
        raise RpcProtocolError("list", type(value).__name__)
    return [_as_identity(item) for item in cast("list[object]", value)]


def _as_optional_str(value: object, field: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise RpcProtocolError(f"str | None ({field})", type(value).__name__)
    return value


def _as_dep_changes(value: list[object]) -> list[DepChange]:
    changes = list[DepChange]()
    for item in value:
        d = _as_dict(item)
        change_type = d["change_type"]
        if not isinstance(change_type, str):
            raise RpcProtocolError("str (change_type)", type(change_type).__name__)
        changes.append(
            DepChange(
                identity=_as_identity(d["identity"]),
                old_hash=_as_optional_str(d["old_hash"], "old_hash"),
                new_hash=_as_optional_str(d["new_hash"], "new_hash"),
                change_type=ChangeType(change_type),
            )
        )
    return changes


def _as_output_type(value: object) -> Literal["out", "metric", "plot"]:
    match value:
        case "out":
            return "out"
        case "metric":
            return "metric"
        case "plot":
            return "plot"
        case _:
            raise RpcProtocolError("'out', 'metric' or 'plot' (output_type)", repr(value))


def decode_output_summary(value: object) -> list[OutputChange]:
    """Decode a ``stage_completed`` event's ``output_summary``, rebuilding artifact identities."""
    if not isinstance(value, list):
        raise RpcProtocolError("list", type(value).__name__)
    changes = list[OutputChange]()
    for item in cast("list[object]", value):
        d = _as_dict(item)
        change_type = _as_optional_str(d["change_type"], "change_type")
        changes.append(
            OutputChange(
                identity=_as_identity(d["identity"]),
                old_hash=_as_optional_str(d["old_hash"], "old_hash"),
                new_hash=_as_optional_str(d["new_hash"], "new_hash"),
                change_type=None if change_type is None else ChangeType(change_type),
                output_type=_as_output_type(d["output_type"]),
            )
        )
    return changes


def decode_stage_explanation(value: object) -> StageExplanation:
    """Decode a StageExplanation received over JSON-RPC, rebuilding artifact identities."""
    r = _as_dict(value)
    stage_name = r["stage_name"]
    will_run = r["will_run"]
    is_forced = r["is_forced"]
    reason = r["reason"]
    code_changes = r["code_changes"]
    param_changes = r["param_changes"]
    dep_changes = r["dep_changes"]
    if not isinstance(stage_name, str):
        raise RpcProtocolError("str", type(stage_name).__name__)
    if not isinstance(will_run, bool):
        raise RpcProtocolError("bool", type(will_run).__name__)
    if not isinstance(is_forced, bool):
        raise RpcProtocolError("bool", type(is_forced).__name__)
    if not isinstance(reason, str):
        raise RpcProtocolError("str", type(reason).__name__)
    if not isinstance(code_changes, list):
        raise RpcProtocolError("list", type(code_changes).__name__)
    if not isinstance(param_changes, list):
        raise RpcProtocolError("list", type(param_changes).__name__)
    if not isinstance(dep_changes, list):
        raise RpcProtocolError("list", type(dep_changes).__name__)
    return StageExplanation(
        stage_name=stage_name,
        will_run=will_run,
        is_forced=is_forced,
        reason=reason,
        code_changes=cast("list[CodeChange]", code_changes),
        param_changes=cast("list[ParamChange]", param_changes),
        dep_changes=_as_dep_changes(dep_changes),
        upstream_stale=_as_str_list(r["upstream_stale"]),
    )
