from __future__ import annotations

# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownParameterType=false
# pyright: reportAny=false
# pyright: reportUnusedCallResult=false
import asyncio
import contextlib
import json
import math
import os
import socket
import time
from typing import TYPE_CHECKING, BinaryIO, Literal, TypedDict, cast

import anyio  # type: ignore[reportMissingImports] - runtime dependency
import anyio.abc

from pivot_tui import unix_socket

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Iterator

    from anyio.abc import SocketListener, SocketStream, TaskGroup

_MAX_MESSAGE_SIZE = 1024 * 1024
_MAX_VERSION = 2**63 - 1
_STOP_BACKSTOP_S = 2.0

type JsonRpcId = str | int | None


class JsonRpcErrorDetail(TypedDict):
    code: int
    message: str


class JsonRpcSuccessResponse(TypedDict):
    jsonrpc: Literal["2.0"]
    result: object
    id: JsonRpcId


class JsonRpcErrorResponse(TypedDict):
    jsonrpc: Literal["2.0"]
    error: JsonRpcErrorDetail
    id: JsonRpcId


type JsonRpcResponse = JsonRpcSuccessResponse | JsonRpcErrorResponse


class EventsResult(TypedDict):
    version: int
    events: list[VersionedEvent]


class VersionedEvent(TypedDict):
    version: int
    event: dict[str, object]


class _HeldReply(TypedDict):
    connection: SocketStream
    payload: bytes
    released: anyio.Event


class FakeRpcServer:
    """Configurable JSON-RPC replies, arrival tracking, and readiness-driven socket teardown."""

    _socket_path: pathlib.Path | None
    _listener: SocketListener | None
    _task_group: TaskGroup | None
    _committed: list[str]
    _failed: list[str]
    _stages: list[str]
    _templates: dict[str, list[str]]
    _status_state: Literal["idle", "active"]
    _running: list[str]
    _pending: list[str]
    _events: list[VersionedEvent]
    _event_version: int
    _explanations: dict[str, dict[str, object]]
    _stage_infos: dict[str, dict[str, object]]
    _error_for_method: dict[str, tuple[int, str]]
    _delay_for_method: dict[str, float]
    _on_error_mode: str
    _run_requests: list[dict[str, object]]
    _diff_results: dict[str, dict[str, object]]

    _task: asyncio.Task[None] | None
    _connections: set[SocketStream]
    _socket_scopes: set[anyio.CancelScope]
    _wake: anyio.Event | None
    _arrived: anyio.Event | None
    _stopping: bool
    _deadline: float
    _held_methods: set[str]
    _held: list[_HeldReply]
    _request_times: dict[str, list[float]]

    def __init__(self) -> None:
        self._stages = list[str]()
        self._templates = dict[str, list[str]]()
        self._status_state = "idle"
        self._running = list[str]()
        self._pending = list[str]()
        self._events = list[VersionedEvent]()
        self._event_version = 0
        self._explanations = dict[str, dict[str, object]]()
        self._stage_infos = dict[str, dict[str, object]]()
        self._error_for_method = dict[str, tuple[int, str]]()
        self._delay_for_method = dict[str, float]()
        self._committed = list[str]()
        self._failed = list[str]()
        self._on_error_mode = "fail"
        self._run_requests = list[dict[str, object]]()
        self._diff_results = dict[str, dict[str, object]]()
        self._socket_path = None
        self._listener = None
        self._task_group = None
        self._task = None
        self._connections = set[anyio.abc.SocketStream]()
        self._socket_scopes = set[anyio.CancelScope]()
        self._wake = None
        self._arrived = None
        self._stopping = False
        self._deadline = math.inf
        self._held_methods = set[str]()
        self._held = list[_HeldReply]()
        self._request_times = dict[str, list[float]]()

    def set_stages(self, stages: list[str]) -> None:
        self._stages = list(stages)

    def set_templates(self, templates: dict[str, list[str]]) -> None:
        """Answer ``stages`` with these templates, each mapped to its instances."""
        self._templates = {name: list(instances) for name, instances in templates.items()}

    def set_status(
        self,
        state: Literal["idle", "active"],
        running: list[str] | None = None,
        pending: list[str] | None = None,
    ) -> None:
        self._status_state = state
        self._running = list(running) if running is not None else list[str]()
        self._pending = list(pending) if pending is not None else list[str]()

    def inject_event(self, event: dict[str, object]) -> None:
        self._event_version += 1
        if self._event_version > _MAX_VERSION:
            self._event_version = 1
        self._events.append(VersionedEvent(version=self._event_version, event=dict(event)))

    def set_explanation(self, stage: str, explanation: dict[str, object]) -> None:
        self._explanations[stage] = dict(explanation)

    def set_stage_info(
        self, stage: str, deps: list[dict[str, object]], outs: list[dict[str, object]]
    ) -> None:
        self._stage_infos[stage] = {"name": stage, "deps": list(deps), "outs": list(outs)}

    def set_commit_result(self, committed: list[str], failed: list[str] | None = None) -> None:
        self._committed = list(committed)
        self._failed = list(failed) if failed is not None else list[str]()

    def set_diff_result(self, path: str, result: dict[str, object]) -> None:
        self._diff_results[path] = dict(result)

    def inject_error(self, method: str, code: int, message: str) -> None:
        self._error_for_method[method] = (code, message)

    def clear_error(self, method: str) -> None:
        _ = self._error_for_method.pop(method, None)

    def delay_reply(self, method: str, seconds: float) -> None:
        """Hold every reply to ``method`` for ``seconds``, like an engine still starting."""
        self._delay_for_method[method] = seconds

    def hold_reply(self, method: str) -> None:
        """Hold replies to this method until release_held writes them in its caller's turn."""
        self._held_methods.add(method)

    def release_held(self) -> int:
        """Write all held replies now; require each nonblocking socket to fit its reply."""
        count = 0
        for held in self._held.copy():
            raw = held["connection"].extra(anyio.abc.SocketAttribute.raw_socket)
            payload = held["payload"]
            written = raw.send(payload)
            if written != len(payload):
                raise RuntimeError(
                    f"Held reply did not fit: wrote {written} of {len(payload)} bytes"
                )
            count += 1
            self._held.remove(held)
            held["released"].set()
        return count

    async def wait_for_request(self, method: str, count: int = 1) -> None:
        """Return once count requests of this method have arrived, not when their replies go out."""
        while len(self._request_times.get(method, ())) < count:
            arrived = self._arrived
            if arrived is None:
                raise RuntimeError("Server not started")
            await arrived.wait()

    def request_times(self, method: str) -> list[float]:
        """Return monotonic arrival times for this method, in arrival order."""
        return list(self._request_times.get(method, ()))

    def close_connections(self) -> None:
        """End each connected client's reads by an end of stream, without closing under a wait."""
        for conn in self._connections:
            unix_socket.end_waits(conn)

    async def start(self, socket_path: pathlib.Path) -> None:
        if self._task is not None:
            raise RuntimeError("Server already started")
        with anyio.CancelScope(shield=True):
            async with contextlib.AsyncExitStack() as startup:
                # Unlike a dup of the listener, this reserves a separate file-table entry too.
                reserve = startup.enter_context(
                    open(os.devnull, "rb")  # noqa: SIM115 - startup closes failure; _serve owns success
                )
                with contextlib.suppress(OSError):
                    if socket_path.exists():
                        socket_path.unlink()
                listener = await startup.enter_async_context(
                    await unix_socket.create_unix_listener(socket_path)
                )
                bound = socket_path.lstat()
                self._socket_path = socket_path
                startup.callback(self._withdraw_socket, bound)
                self._listener = listener
                self._stopping = False
                self._deadline = math.inf
                self._wake = anyio.Event()
                self._arrived = anyio.Event()
                # Keep the server's cancel scope out of the caller's task and client task groups.
                self._task = asyncio.create_task(self._serve(listener, self._wake, reserve, bound))
                # _serve now owns the listener, pathname and reserve.
                _ = startup.pop_all()

    async def stop(self) -> None:
        task = self._task
        if task is None:
            return
        self._stopping = True
        self._deadline = anyio.current_time() + _STOP_BACKSTOP_S
        for scope in self._socket_scopes:
            scope.deadline = self._deadline
        self.close_connections()
        if self._wake is not None:
            self._wake.set()
        if self._task_group is not None:
            self._task_group.cancel_scope.cancel()
        try:
            with anyio.CancelScope(shield=True):
                await asyncio.wait({task})
                task.result()
        finally:
            self._task = None
            self._task_group = None
            self._listener = None
            self._socket_path = None

    async def __aenter__(self) -> FakeRpcServer:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.stop()

    @contextlib.contextmanager
    def _socket_scope(self) -> Iterator[anyio.CancelScope]:
        with anyio.CancelScope(shield=True, deadline=self._deadline) as scope:
            self._socket_scopes.add(scope)
            try:
                yield scope
            finally:
                self._socket_scopes.remove(scope)

    async def _serve(
        self,
        listener: SocketListener,
        wake: anyio.Event,
        reserve: BinaryIO,
        bound: os.stat_result,
    ) -> None:
        with reserve:
            async with listener:
                try:
                    async with anyio.create_task_group() as tg:
                        self._task_group = tg
                        while not self._stopping:
                            conn: SocketStream | None = None
                            with self._socket_scope():
                                if await unix_socket.wait_for_connection(listener, wake):
                                    conn = await listener.accept()
                            if conn is None:
                                return
                            self._connections.add(conn)
                            if self._stopping:
                                unix_socket.end_waits(conn)
                            tg.start_soon(self._handle_connection, conn)
                finally:
                    # Withdraw before draining so another process cannot refill the queue.
                    self._withdraw_socket(bound)
                    reserve.close()
                    raw = listener.extra(anyio.abc.SocketAttribute.raw_socket)
                    while True:
                        try:
                            queued, _ = raw.accept()
                        except BlockingIOError:
                            break
                        with queued:
                            queued.shutdown(socket.SHUT_RDWR)
                            with contextlib.suppress(OSError):
                                while queued.recv(65536):
                                    pass

    def _withdraw_socket(self, bound: os.stat_result) -> None:
        path = self._socket_path
        if path is not None:
            with contextlib.suppress(FileNotFoundError):
                current = path.lstat()
                if (current.st_dev, current.st_ino) == (bound.st_dev, bound.st_ino):
                    path.unlink()

    async def _handle_connection(self, conn: SocketStream) -> None:
        try:
            await self._process_requests(conn)
        except Exception:
            return
        finally:
            unix_socket.end_waits(conn)
            raw = conn.extra(anyio.abc.SocketAttribute.raw_socket)
            # A close with unread requests would turn the client's EOF into a reset.
            with contextlib.suppress(OSError):
                while raw.recv(65536):
                    pass
            await conn.aclose()
            self._connections.discard(conn)

    async def _receive(self, conn: SocketStream, max_bytes: int) -> bytes:
        if self._stopping:
            return b""
        chunk = b""
        with self._socket_scope():
            chunk = await conn.receive(max_bytes)
        return chunk

    async def _send(self, conn: SocketStream, payload: bytes) -> None:
        if not self._stopping:
            with self._socket_scope():
                await conn.send(payload)

    async def _hold(self, conn: SocketStream, payload: bytes) -> None:
        held = _HeldReply(connection=conn, payload=payload, released=anyio.Event())
        self._held.append(held)
        try:
            await held["released"].wait()
        finally:
            self._held = [item for item in self._held if item is not held]

    async def _process_requests(self, conn: SocketStream) -> None:
        buffer: bytes = b""
        while True:
            if len(buffer) >= _MAX_MESSAGE_SIZE:
                error_response = {
                    "jsonrpc": "2.0",
                    "error": {"code": -32600, "message": "Request too large"},
                    "id": None,
                }
                await self._send(conn, json.dumps(error_response).encode() + b"\n")
                return

            max_to_receive = _MAX_MESSAGE_SIZE - len(buffer)
            chunk = await self._receive(conn, max_to_receive)
            if not chunk:
                break
            buffer += chunk

            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    request: object = json.loads(line.decode())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    error_response = {
                        "jsonrpc": "2.0",
                        "error": {"code": -32700, "message": "Parse error"},
                        "id": None,
                    }
                    await self._send(conn, json.dumps(error_response).encode() + b"\n")
                    continue

                method, response = await self._handle_request(request)
                if response is not None:
                    payload = json.dumps(response).encode() + b"\n"
                    if method in self._held_methods:
                        await self._hold(conn, payload)
                    else:
                        await self._send(conn, payload)

    async def _handle_request(self, request: object) -> tuple[str, JsonRpcResponse | None]:
        validated = self._validate_request(request)
        if validated is None:
            return "", self._json_rpc_error(-32600, "Invalid Request", None, force=True)

        method, params, request_id = validated
        self._request_times.setdefault(method, []).append(time.monotonic())
        arrived = self._arrived
        self._arrived = anyio.Event()
        if arrived is not None:
            arrived.set()

        if method in self._delay_for_method:
            await anyio.sleep(self._delay_for_method[method])
        return method, self._answer(method, params, request_id)

    def _answer(
        self, method: str, params: dict[str, object], request_id: JsonRpcId
    ) -> JsonRpcResponse | None:
        injected = self._error_for_method.get(method)
        if injected is not None:
            code, message = injected
            return self._json_rpc_error(code, message, request_id)

        match method:
            case "run":
                stages = params.get("stages")
                force = params.get("force", False)
                self._run_requests.append({"stages": stages, "force": force})
                return self._json_rpc_response("accepted", request_id)
            case "cancel":
                return self._json_rpc_response("accepted", request_id)
            case "commit":
                return self._json_rpc_response(
                    {"committed": list(self._committed), "failed": list(self._failed)},
                    request_id,
                )
            case "status":
                return self._json_rpc_response(
                    {
                        "state": self._status_state,
                        "running": list(self._running),
                        "pending": list(self._pending),
                    },
                    request_id,
                )
            case "stages":
                return self._json_rpc_response(
                    {
                        "stages": list(self._stages),
                        "templates": {
                            name: list(instances) for name, instances in self._templates.items()
                        },
                    },
                    request_id,
                )
            case "stage_info":
                stage = params.get("stage")
                if not isinstance(stage, str):
                    return self._json_rpc_error(
                        -32602, "Invalid params: stage must be string", request_id
                    )
                info = self._stage_infos.get(stage)
                if info is None:
                    return self._json_rpc_error(
                        -32602, f"Invalid params: Unknown stage: {stage}", request_id
                    )
                return self._json_rpc_response(dict(info), request_id)
            case "explain":
                stage = params.get("stage")
                if not isinstance(stage, str):
                    return self._json_rpc_error(
                        -32602, "Invalid params: stage must be string", request_id
                    )
                explanation = self._explanations.get(stage)
                if explanation is None:
                    return self._json_rpc_error(
                        -32602, f"Invalid params: Unknown stage: {stage}", request_id
                    )
                return self._json_rpc_response(dict(explanation), request_id)
            case "events_since":
                version = params.get("version", 0)
                if isinstance(version, bool) or not isinstance(version, int):
                    return self._json_rpc_error(
                        -32602,
                        f"Invalid params: version must be integer between 0 and {_MAX_VERSION}",
                        request_id,
                    )
                if version < 0 or version > _MAX_VERSION:
                    return self._json_rpc_error(
                        -32602,
                        f"Invalid params: version must be integer between 0 and {_MAX_VERSION}",
                        request_id,
                    )
                result = self._events_since(version)
                return self._json_rpc_response(result, request_id)
            case "set_on_error":
                mode = params.get("mode")
                if not isinstance(mode, str):
                    return self._json_rpc_error(
                        -32602, "Invalid params: mode must be string", request_id
                    )
                if mode not in ("fail", "keep_going"):
                    return self._json_rpc_error(
                        -32602, f"Invalid on_error mode: {mode}", request_id
                    )
                self._on_error_mode = mode
                return self._json_rpc_response(True, request_id)
            case "diff_output":
                path = params.get("path")
                if not isinstance(path, str):
                    return self._json_rpc_error(
                        -32602, "Invalid params: path must be string", request_id
                    )
                result = self._diff_results.get(path)
                if result is None:
                    return self._json_rpc_error(
                        -32602, f"Invalid params: No diff result for: {path}", request_id
                    )
                return self._json_rpc_response(dict(result), request_id)
            case _:
                return self._json_rpc_error(-32601, "Method not found", request_id)

    def _events_since(self, since_version: int) -> EventsResult:
        if since_version > self._event_version:
            events = list(self._events)
        else:
            events = [event for event in self._events if event["version"] > since_version]
        return {"version": self._event_version, "events": events}

    @staticmethod
    def _validate_request(
        raw: object,
    ) -> tuple[str, dict[str, object], JsonRpcId] | None:
        if not isinstance(raw, dict):
            return None
        raw_map = cast("dict[str, object]", raw)
        if raw_map.get("jsonrpc") != "2.0":
            return None
        method = raw_map.get("method")
        if not isinstance(method, str):
            return None
        params = raw_map.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None
        request_id = raw_map.get("id")
        if request_id is None or isinstance(request_id, str | int):
            return method, dict(params), request_id
        return None

    @staticmethod
    def _json_rpc_response(result: object, request_id: JsonRpcId) -> JsonRpcSuccessResponse | None:
        if request_id is None:
            return None
        return {"jsonrpc": "2.0", "result": result, "id": request_id}

    @staticmethod
    def _json_rpc_error(
        code: int, message: str, request_id: JsonRpcId, *, force: bool = False
    ) -> JsonRpcErrorResponse | None:
        if request_id is None and not force:
            return None
        return {
            "jsonrpc": "2.0",
            "error": {"code": code, "message": message},
            "id": request_id,
        }
