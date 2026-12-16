from __future__ import annotations

import contextlib
import fcntl
import itertools
import json
import logging
import os
import pathlib
import socket
import stat
import threading
from collections import deque
from typing import TYPE_CHECKING, Literal, NoReturn, TypedDict, cast

import anyio
import anyio.abc
import anyio.lowlevel
from pydantic import BaseModel, ValidationError, field_validator

from pivot import display, exceptions, project, types, unix_socket
from pivot.engine import rpc_wire, stage_queries
from pivot.engine.types import (
    CancelRequested,
    EngineState,
    OutputEvent,
    RunReply,
    RunRequested,
)
from pivot.types import DataDiffResult, OnError, StageExplanation

if TYPE_CHECKING:
    from collections.abc import Iterator

    from anyio.streams.memory import MemoryObjectSendStream

    from pivot.engine.engine import Engine
    from pivot.engine.types import InputEvent
    from pivot.registry import PipelineLike

__all__ = [
    "AgentRpcHandler",
    "AgentRpcSource",
    "CommitResult",
    "EventBuffer",
    "EventsResult",
    "SocketClaim",
    "VersionedEvent",
    "claim_socket",
]

_logger = logging.getLogger(__name__)


def _encode_wire(message: object) -> bytes:
    """Encode one JSON-RPC message as a newline-terminated line, as clients receive it
    (``rpc_wire.wire_text``)."""
    return rpc_wire.wire_text(message).encode() + b"\n"


# JSON-RPC 2.0: an id is a string, a number or null; a notification has no id member
type JsonRpcId = str | int | None


class JsonRpcErrorDetail(TypedDict):
    """JSON-RPC error object structure."""

    code: int
    message: str


class JsonRpcSuccessResponse(TypedDict):
    """JSON-RPC success response structure."""

    jsonrpc: Literal["2.0"]
    result: object
    id: JsonRpcId


class JsonRpcErrorResponse(TypedDict):
    """JSON-RPC error response structure."""

    jsonrpc: Literal["2.0"]
    error: JsonRpcErrorDetail
    id: JsonRpcId


type JsonRpcResponse = JsonRpcSuccessResponse | JsonRpcErrorResponse


class JsonRpcRequest(BaseModel):
    """JSON-RPC 2.0 request validation model."""

    jsonrpc: Literal["2.0"]
    method: str
    params: dict[str, object] = dict[str, object]()
    # Absent from a notification, which ``model_fields_set`` tells from an id of null
    id: str | int | None = None

    @field_validator("jsonrpc", mode="before")
    @classmethod
    def validate_jsonrpc(cls, v: object) -> Literal["2.0"]:
        """Validate jsonrpc version is exactly '2.0'."""
        if v != "2.0":
            raise ValueError("Only JSON-RPC 2.0 is supported (jsonrpc must be '2.0')")
        return "2.0"

    @field_validator("id", mode="before")
    @classmethod
    def validate_id(cls, v: object) -> str | int | None:
        """Validate id is string, int, or None: JSON ``true`` is no integer, though Python's
        ``bool`` is an ``int``, and a fraction is no integer either."""
        if v is None or (isinstance(v, str | int) and not isinstance(v, bool)):
            return v
        raise ValueError("id must be string, integer, or null")


class QueryStatusResult(TypedDict):
    """Result type for the 'status' query."""

    state: Literal["idle", "active"]
    running: list[str]
    pending: list[str]


class QueryStagesResult(TypedDict):
    """Result type for the 'stages' query.

    ``stages`` holds no template (``Pipeline.map``); ``templates`` maps each to the instances it
    expanded into, an empty list until it expands.
    """

    stages: list[str]
    templates: dict[str, list[str]]


class QueryStageInfoResult(TypedDict):
    """Result type for stage_info query."""

    name: str
    deps: list[types.ArtifactIdentityJson]
    outs: list[types.ArtifactIdentityJson]


class CommitResult(TypedDict):
    """Result type for the 'commit' query."""

    committed: list[str]
    failed: list[str]


VersionedEvent = rpc_wire.VersionedEvent
EventsResult = rpc_wire.EventsResult


type QueryResult = (
    QueryStatusResult
    | QueryStagesResult
    | EventsResult
    | StageExplanation
    | QueryStageInfoResult
    | CommitResult
    | DataDiffResult
)


def _validate_json_rpc_request(
    raw: object,
) -> tuple[str, dict[str, object], JsonRpcId, bool] | None:
    """Validate and extract fields from a JSON-RPC request.

    Returns (method, params, id, notification) tuple if valid, None if invalid. The request is a
    notification only when it has no ``id`` member; an ``id`` of null makes no notification.
    """
    if not isinstance(raw, dict):
        return None

    try:
        request = JsonRpcRequest.model_validate(raw)
    except ValidationError:
        return None
    return request.method, request.params, request.id, "id" not in request.model_fields_set


# Limits for security
_MAX_MESSAGE_SIZE = 1024 * 1024  # 1MB
# After an `accept` that fails (no file descriptor left: EMFILE, ENFILE), the server waits this
# many seconds and accepts again; later connections wait in the listener's backlog meanwhile,
# and the one whose accept failed can be reset, depending on the kernel
_ACCEPT_RETRY_S = 0.1


def _refuse_non_json_constant(name: str) -> NoReturn:
    """The request decoder's ``parse_constant``: Python's reader takes ``NaN``, ``Infinity`` and
    ``-Infinity`` as numbers, but JSON has no such value (RFC 8259, section 6), so a line that
    holds one anywhere is no JSON and gets a parse error."""
    raise ValueError(f"{name} is not JSON")


# Reads each request line; it keeps no state between calls, so one serves every connection
_REQUEST_DECODER = json.JSONDecoder(parse_constant=_refuse_non_json_constant)


# Custom error codes
_ERR_STAGE_NOT_FOUND = -32001
_ERR_PIPELINE_INVALID = -32003
_ERR_ENGINE_STARTING = -32004
_ERR_INTERNAL = -32603


def _json_rpc_response(result: object, request_id: JsonRpcId) -> JsonRpcSuccessResponse:
    """Build a JSON-RPC response, for a null ``request_id`` too; ``_handle_request`` drops the
    reply of a notification."""
    return JsonRpcSuccessResponse(jsonrpc="2.0", result=result, id=request_id)


def _events_room(request_id: JsonRpcId) -> int:
    """The bytes that an ``events_since`` reply line to ``request_id`` leaves for the digits of its
    ``version`` and for the held events in its list, the id written as ``rpc_wire.wire_text`` writes
    it (each character outside ASCII as ``\\uXXXX``)."""
    empty = _json_rpc_response(EventsResult(version=0, events=list[VersionedEvent]()), request_id)
    return rpc_wire.MAX_REPLY_SIZE - (len(_encode_wire(empty)) - len("0"))


# What `EventBuffer.events_since` fills by default: the room of a reply whose id is null
_DEFAULT_ROOM = _events_room(None)


def _json_rpc_error(code: int, message: str, request_id: JsonRpcId) -> JsonRpcErrorResponse:
    """Build a JSON-RPC error response, the URL user-info in its message hidden, for a null
    ``request_id`` too; ``_handle_request`` drops the reply of a notification."""
    return JsonRpcErrorResponse(
        jsonrpc="2.0",
        error=JsonRpcErrorDetail(code=code, message=display.redact_url_credentials(message)),
        id=request_id,
    )


def _pipeline_invalid(error: str, request_id: JsonRpcId) -> JsonRpcErrorResponse:
    """The refusal of a request while the pipeline is invalid, as the server's own check and the
    engine (a ``run`` with ``return_run_id: true``) answer it."""
    return _json_rpc_error(
        _ERR_PIPELINE_INVALID, f"Pipeline invalid - waiting for fix: {error}", request_id
    )


def _unknown_stages(stages: list[str]) -> str:
    """The message of error -32001 for a ``run`` of ``stages`` the pipeline does not have, as the
    server's own check and the engine (a ``run`` with ``return_run_id: true`` whose every stage a
    reload removed before the engine took it) answer it."""
    return f"Unknown stages: {', '.join(stages)}"


def _shown_event(event: OutputEvent) -> OutputEvent:
    """``event`` as a client polls it: each reason and error text with its URL user-info hidden
    (``display.redact_url_credentials``), in a copy: the other sinks get the same event and keep
    it as it is. A stage's own output line (``log_line``) is kept as the stage printed it, as the
    console prints it."""
    shown: OutputEvent
    match event["type"]:
        case "stage_completed":
            shown = {**event, "reason": display.redact_url_credentials(event["reason"])}
            if "display_reason" in event:
                shown["display_reason"] = display.redact_url_credentials(event["display_reason"])
        case "pipeline_reloaded":
            error = event["error"]
            shown = {
                **event,
                "error": None if error is None else display.redact_url_credentials(error),
            }
        case "engine_diagnostic":
            shown = {
                **event,
                "message": display.redact_url_credentials(event["message"]),
                "detail": display.redact_url_credentials(event["detail"]),
            }
        case "sink_state_changed":
            shown = {**event, "reason": display.redact_url_credentials(event["reason"])}
        case "stage_started" if "explanation" in event and event["explanation"] is not None:
            explanation = event["explanation"]
            reason = display.redact_url_credentials(explanation["reason"])
            shown = {**event, "explanation": {**explanation, "reason": reason}}
        case _:
            shown = event
    return shown


def _validate_stages_param(raw: object) -> list[str] | None | str:
    """Validate 'stages' parameter for run command.

    Returns:
        list[str]: Valid stages list
        None: stages was None (meaning all stages)
        str: Error message if validation failed
    """
    if raw is None:
        return None
    if not isinstance(raw, list):
        return "stages must be list of strings"
    # Cast to list[object] for type-safe iteration, then validate each item
    for item in cast("list[object]", raw):
        if not isinstance(item, str):
            return "stages must be list of strings"
    # After validation, we know all items are strings
    return cast("list[str]", raw)


# =============================================================================
# The socket path: a new server takes it only under the path's lock, where no server answers
# =============================================================================


def _shown_path(path: pathlib.Path) -> str:
    """``path`` as a refusal names it: relative to the project root when inside it, else
    absolute."""
    absolute = path.absolute()
    with contextlib.suppress(exceptions.ProjectNotInitializedError, ValueError):
        return str(absolute.relative_to(project.get_project_root()))
    return str(absolute)


def _reason(error: OSError) -> str:
    """The words of ``error``, without its number."""
    return error.strerror or str(error)


def _listening_refusal(path: pathlib.Path) -> exceptions.PivotError:
    """The refusal of a new server while a server answers on its socket ``path``."""
    shown = _shown_path(path)
    return exceptions.PivotError(
        f"A server already listens on {shown}. Stop it, or remove {shown} if no server runs."
    )


def _lock_path(path: pathlib.Path) -> pathlib.Path:
    """The lock file of the socket at ``path``: ``<socket dir>/locks/<socket name>.lock``, so
    ``<state dir>/locks/agent.sock.lock`` for every command that serves."""
    return path.parent / "locks" / f"{path.name}.lock"


def _lock_refusal(lock: pathlib.Path, path: pathlib.Path, reason: str) -> exceptions.PivotError:
    """The refusal of a new server that cannot make or take the lock ``lock`` of its socket
    ``path``."""
    return exceptions.PivotError(
        f"Cannot lock {_shown_path(lock)} for {_shown_path(path)}: {reason}."
    )


# Each open of a lock file neither waits (the open of a FIFO waits for a writer) nor follows a
# link: test_the_lock_file_opens_without_waiting_or_following holds both
_LOCK_OPEN = os.O_NOFOLLOW | os.O_NONBLOCK


def _open_lock(lock: pathlib.Path) -> int:
    """Open the lock file ``lock``, made if missing. One this user may not write is opened
    read-only, which a local ``flock`` locks all the same (as ``storage.cache`` opens its lock
    files). Where that open fails too, the first error is raised: with no lock file in a
    ``locks/`` this user may not write, it names the lack of access, not the missing file."""
    try:
        return os.open(lock, os.O_RDWR | os.O_CREAT | _LOCK_OPEN, 0o644)
    except PermissionError as error:
        try:
            return os.open(lock, os.O_RDONLY | _LOCK_OPEN)
        except OSError:
            raise error from None


def _take_lock(path: pathlib.Path) -> int:
    """Take the lock of the socket ``path`` for a new open file description and return its
    descriptor. Raise the live-server refusal while another description holds the lock, and the
    ``Cannot lock`` refusal where the lock cannot be made or taken; a refusal leaves no
    descriptor open."""
    lock = _lock_path(path)
    try:
        # locks/ alone, not its parents: the state directory is ensure_state_dir's to make
        lock.parent.mkdir(exist_ok=True)
        descriptor = _open_lock(lock)
    except OSError as error:
        raise _lock_refusal(lock, path, _reason(error)) from error
    try:
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise _lock_refusal(lock, path, "Not a regular file")
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise _listening_refusal(path) from None
        except OSError as error:
            raise _lock_refusal(lock, path, _reason(error)) from error
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


class SocketClaim:
    """A server's hold of its socket path: an exclusive ``flock`` on the path's lock file
    (``<socket dir>/locks/<socket name>.lock``), which ``claim_socket`` takes.

    The server that serves the path holds it from its claim until its listener closes, its
    start fails, or its process dies, when the kernel releases it. Pivot never deletes the lock
    file. The claim's holder must end the hold: release the claim (as a context manager, it is
    released when its block ends), or hand it to the ``AgentRpcSource`` that serves on the path
    (``claim=``), which takes it over (``adopt``) and releases it once its listener has closed.
    A claim kept and never released holds the lock until its process ends, and the source's own
    claim of the path then refuses.
    """

    _path: pathlib.Path
    _descriptor: int | None
    # A release and a hand-over (adopt) from two threads must not both take the descriptor
    _guard: threading.Lock

    def __init__(self, path: pathlib.Path, descriptor: int) -> None:
        """``descriptor`` holds the lock of the socket ``path`` (``_take_lock``)."""
        self._path = path
        self._descriptor = descriptor
        self._guard = threading.Lock()

    def __enter__(self) -> SocketClaim:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.release()

    def adopt(self) -> SocketClaim:
        """Take the hold over, as ``contextlib.ExitStack.pop_all`` takes callbacks over: return a
        new claim of the same path that holds the lock, and leave this one released, so that its
        holder's release does nothing. A claim already released raises ``RuntimeError``, so that
        no source serves without the lock."""
        with self._guard:
            if self._descriptor is None:
                raise RuntimeError(
                    f"The claim of {_shown_path(self._path)} was released, so no source may serve"
                    + " on it."
                )
            descriptor, self._descriptor = self._descriptor, None
        return SocketClaim(self._path, descriptor)

    def release(self) -> None:
        """Release the lock. A later release, from any thread, does nothing."""
        with self._guard:
            descriptor, self._descriptor = self._descriptor, None
        if descriptor is None:
            return
        failure: OSError | None = None
        try:
            # LOCK_UN releases the open file description's lock also where a child forked
            # without exec shares the description, which a close alone would leave locked
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError as error:
            failure = error
        try:
            os.close(descriptor)
        except OSError as error:
            failure = failure or error
        if failure is not None:
            # Logged, not raised, as cleanup_listener's failures are: the outcome in progress
            # (a start's error, a cancellation) stands
            _logger.warning(
                "Could not release %s, the lock of %s: %s",
                _lock_path(self._path),
                self._path,
                failure,
            )


def claim_socket(path: pathlib.Path) -> SocketClaim:
    """Claim the socket path ``path`` for a new server and return the claim, held; raise a
    ``PivotError`` naming ``path`` to refuse.

    It takes the path's lock first (``SocketClaim``), before it probes or removes anything.
    While another server holds the lock, from its claim until its listener closes, its start
    fails or its process dies, it refuses with the live-server message whatever the path holds,
    and leaves the path as it stands. Where the lock cannot be made or taken (for example, the
    socket's directory is missing or not writable, the lock path is no regular file, or the
    filesystem's ``flock`` fails), it refuses with ``Cannot lock``, also before the probe. Holding
    the lock, it decides as ``_check_path`` says, and a refusal there releases the lock.

    The caller must end the hold: release the claim (use it as a context manager), or hand it to
    the ``AgentRpcSource`` that serves on ``path`` (``claim=``). A claim kept and never released
    holds the lock until its process ends, and the source's own claim of ``path`` then refuses.
    """
    claim = SocketClaim(path, _take_lock(path))
    try:
        _check_path(path)
    except BaseException:
        claim.release()
        raise
    return claim


def _check_path(path: pathlib.Path) -> None:
    """Return when a new server that holds the lock of its socket ``path`` may bind there; raise
    a ``PivotError`` naming ``path`` to refuse.

    It probes ``path`` with an owned nonblocking socket, then decides from the outcome and
    ``lstat``, and never removes a path a server answers on. A connect that opens, or would
    block because the listener's backlog is full, is a server's: refused immediately. With
    nothing at ``path``, the caller may bind. A directory, a socket that refuses the connect for
    lack of access, a failed removal and any other ``OSError`` are refused. A socket that refuses
    the connection (stale: no other server holds the lock, unless a listener that takes no lock,
    such as a server of an older release, owns it), a regular file, a FIFO or a link is removed.
    """
    try:
        with (
            unix_socket._address(path) as address,  # pyright: ignore[reportPrivateUsage] - reuse the listener's long-path address
            socket.socket(socket.AF_UNIX) as probe,
        ):
            probe.setblocking(False)
            probe.connect(address)
    except BlockingIOError:
        # test_full_backlog_stops_the_new_server_without_a_socket_wait checks that a real
        # listen(0) with one queued client returns EAGAIN here, without a pending connect.
        raise _listening_refusal(path) from None
    except (FileNotFoundError, ConnectionRefusedError, PermissionError) as error:
        refused = error
    except OSError as error:
        shown = _shown_path(path)
        raise exceptions.PivotError(f"Cannot connect to {shown}: {_reason(error)}.") from error
    else:
        raise _listening_refusal(path)

    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    except OSError as error:
        shown = _shown_path(path)
        raise exceptions.PivotError(f"Cannot read {shown}: {_reason(error)}.") from error
    if stat.S_ISDIR(mode):
        shown = _shown_path(path)
        raise exceptions.PivotError(
            f"A directory stands at {shown}, where the server makes its socket. Remove it, then"
            + " start the server again."
        )
    if stat.S_ISSOCK(mode):
        if isinstance(refused, PermissionError):
            shown = _shown_path(path)
            raise exceptions.PivotError(
                f"Cannot connect to {shown}: {_reason(refused)}. A server may listen on it: stop"
                + f" it, or remove {shown} if no server runs."
            ) from refused
        if not isinstance(refused, ConnectionRefusedError):
            # The connect found nothing, and a socket stands there now: a server just bound it
            raise _listening_refusal(path)

    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError as error:
        shown = _shown_path(path)
        raise exceptions.PivotError(
            f"Cannot remove {shown}, where no server listens: {_reason(error)}."
        ) from error


class AgentRpcHandler:
    """Handles JSON-RPC queries that need engine/inspector access."""

    _engine: Engine
    _event_buffer: EventBuffer | None

    def __init__(
        self,
        *,
        engine: Engine,
        event_buffer: EventBuffer | None = None,
    ) -> None:
        self._engine = engine
        self._event_buffer = event_buffer

    @property
    def starting(self) -> bool:
        """Whether the engine is still taking its startup fingerprint snapshot."""
        return self._engine.is_starting

    @property
    def reloading(self) -> bool:
        """Whether the engine is reloading edited pipeline code."""
        return self._engine.is_reloading

    @property
    def pipeline_error(self) -> str | None:
        """Why the engine's pipeline cannot run, or None when it can."""
        return self._engine.pipeline_error

    def validate_stages(self, stages: list[str] | None) -> str | None:
        """Validate stage names exist. Returns error message or None if valid.

        A template (``Pipeline.map``) and an instance of one are names a run takes
        (``stage_queries.unknown_run_stages``).
        """
        if stages is None:
            return None
        pipeline = self._engine._pipeline  # pyright: ignore[reportPrivateUsage]
        if pipeline is None:
            return "No pipeline loaded"
        unknown = stage_queries.unknown_run_stages(pipeline, stages)
        if unknown:
            return _unknown_stages(unknown)
        return None

    def run_request(self, stages: list[str] | None, *, force: bool) -> RunRequested:
        """The request an RPC ``run`` makes: the engine session's run options. It leaves its
        error mode to the session, so the engine gives it the mode ``set_on_error`` last set
        when it takes the request (``Engine.session_request``)."""
        return self._engine.session_request(stages, force=force, reason="agent")

    def set_on_error(self, mode: OnError) -> None:
        """Set the engine session's error mode, which each run that starts from now on takes, the
        requests that wait to run and the RPC runs still in the engine's input stream included
        (``Engine.set_on_error``)."""
        self._engine.set_on_error(mode)

    def events_since(self, version: object, *, room: int = _DEFAULT_ROOM) -> EventsResult:
        """The events after ``version``, an integer between 0 and ``rpc_wire.MAX_VERSION``, that
        one reply holds in ``room``: the bytes its line leaves for its version and its events
        (``_events_room``; by default, those of a reply whose id is null). See
        ``EventBuffer.events_since``."""
        if self._event_buffer is None:
            raise ValueError("Event buffer not configured")
        # Note: isinstance(True, int) is True in Python, so check bool explicitly
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError(f"version must be integer between 0 and {rpc_wire.MAX_VERSION}")
        if version < 0 or version > rpc_wire.MAX_VERSION:
            raise ValueError(f"version must be integer between 0 and {rpc_wire.MAX_VERSION}")
        return self._event_buffer.events_since(version, room=room)

    def _stage_param(self, params: dict[str, object]) -> tuple[str, PipelineLike]:
        """The stage param and the engine's pipeline, both validated."""
        stage = params.get("stage")
        if not isinstance(stage, str):
            raise ValueError("stage must be string")
        pipeline = self._engine._pipeline  # pyright: ignore[reportPrivateUsage]
        if pipeline is None:
            raise ValueError("No pipeline loaded")
        return stage, pipeline

    async def handle_query(
        self, method: str, params: dict[str, object] | None = None
    ) -> QueryResult:
        """Handle a query request and return the result."""
        if params is None:
            params = {}

        match method:
            case "events_since":
                return self.events_since(params.get("version", 0))
            case "status":
                running, pending = self._engine.active_stages()
                return QueryStatusResult(
                    state="idle" if self._engine.state == EngineState.IDLE else "active",
                    running=running,
                    pending=pending,
                )
            case "stages":
                pipeline = self._engine._pipeline  # pyright: ignore[reportPrivateUsage]
                if pipeline is None:
                    return QueryStagesResult(stages=list[str](), templates=dict[str, list[str]]())
                return QueryStagesResult(
                    stages=pipeline.list_stages(),
                    templates={
                        name: pipeline.instances_of(name) for name in pipeline.list_templates()
                    },
                )
            case "explain":
                # Explain fingerprints the stage; the startup snapshot or a reload must finish
                # first, and it explains the pipeline loaded once they have.
                await self._engine.wait_for_fingerprints()
                stage, pipeline = self._stage_param(params)
                explanation = await stage_queries.explain(self._engine, pipeline, stage)
                return {
                    **explanation,
                    "reason": display.redact_url_credentials(explanation["reason"]),
                }
            case "commit":
                # Commit fingerprints every stage, so it never runs alongside the startup
                # snapshot or a reload. Over the socket it is refused while either runs instead.
                # A run's settles can fingerprint the same registry entries on their threads
                # meanwhile, so it holds the lock they hold (``Engine.fingerprinting``) around
                # each fingerprint, and no longer: a settle never waits on its hashing.
                await self._engine.wait_for_fingerprints()
                pipeline = self._engine._pipeline  # pyright: ignore[reportPrivateUsage]
                if pipeline is None:
                    raise ValueError("No pipeline loaded")
                fingerprinting = self._engine.fingerprinting

                def _do_commit() -> CommitResult:
                    from pivot.executor import commit as commit_mod

                    committed, failed = commit_mod.commit_stages(
                        pipeline, fingerprinting=fingerprinting
                    )
                    return CommitResult(committed=committed, failed=failed)

                # Its thread reads the registry, so no run start or expansion changes it meanwhile
                async with self._engine.reading_registry():
                    return await anyio.to_thread.run_sync(_do_commit)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType] - anyio stub issue
            case "stage_info":
                stage, pipeline = self._stage_param(params)
                reg_info = stage_queries.stage_info(self._engine, pipeline, stage)
                return QueryStageInfoResult(
                    name=stage,
                    deps=[
                        types.identity_to_json(dep.identity) for dep in reg_info["deps"].values()
                    ],
                    outs=[types.identity_to_json(out.identity) for out in reg_info["outs"]],
                )
            case "diff_output":
                path = params.get("path")
                old_hash = params.get("old_hash")
                new_hash = params.get("new_hash")
                if not isinstance(path, str):
                    raise ValueError("path must be string")
                if old_hash is not None and not isinstance(old_hash, str):
                    raise ValueError("old_hash must be string or null")
                if new_hash is not None and not isinstance(new_hash, str):
                    raise ValueError("new_hash must be string or null")
                if not old_hash and not new_hash:
                    raise ValueError("old_hash or new_hash must be given")

                max_rows = params.get("max_rows", 50)
                if not isinstance(max_rows, int) or isinstance(max_rows, bool):
                    max_rows = 50

                # Capture validated locals for closure
                _path = path
                _old_hash = old_hash
                _new_hash = new_hash
                _max_rows = max_rows

                def _compute_diff() -> DataDiffResult:
                    from pivot.show import data as data_mod

                    old_path_file = None
                    new_path_file = None
                    try:
                        if _old_hash:
                            old_path_file = data_mod.restore_data_from_cache(_path, _old_hash)
                        if _new_hash:
                            new_path_file = data_mod.restore_data_from_cache(_path, _new_hash)
                        if not _old_hash:
                            change_type = types.ChangeType.ADDED
                        elif not _new_hash:
                            change_type = types.ChangeType.REMOVED
                        else:
                            change_type = types.ChangeType.MODIFIED
                        try:
                            return data_mod.diff_data_files(
                                old_path_file,
                                new_path_file,
                                _path,
                                data_format=data_mod.detect_format(pathlib.Path(_path)),
                                change_type=change_type,
                                max_rows=_max_rows,
                            )
                        except data_mod.DataError as e:
                            raise ValueError(str(e)) from e
                    finally:
                        if old_path_file:
                            old_path_file.unlink(missing_ok=True)
                        if new_path_file:
                            new_path_file.unlink(missing_ok=True)

                return await anyio.to_thread.run_sync(_compute_diff)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType] - anyio stub issue
            case _:
                raise ValueError(f"Unknown query method: {method}")


class AgentRpcSource:
    """Async source that receives commands from agents via Unix socket.

    Implements JSON-RPC 2.0 over Unix socket. Commands (run, cancel) become
    input events. Queries are handled directly and return responses.
    """

    _socket_path: pathlib.Path
    _claim: SocketClaim | None
    _handler: AgentRpcHandler | None
    _ready: threading.Event | None
    _ending: bool
    _open: set[anyio.abc.SocketStream]
    _socket_scopes: set[anyio.CancelScope]
    _wake: anyio.Event

    def __init__(
        self,
        *,
        socket_path: pathlib.Path,
        handler: AgentRpcHandler | None = None,
        ready: threading.Event | None = None,
        claim: SocketClaim | None = None,
    ) -> None:
        """``ready`` is set once the socket is listening, so clients can connect. ``claim`` is the
        claim of ``socket_path`` that the command's check took (``claim_socket``), which ``run``
        takes over (``SocketClaim.adopt``); without one, ``run`` claims the path itself. A
        ``run`` takes the run options of the handler's engine session
        (``AgentRpcHandler.run_request``); without a handler, the default options."""
        self._socket_path = socket_path
        self._claim = claim
        self._handler = handler
        self._ready = ready
        self._ending = False
        self._open = set[anyio.abc.SocketStream]()
        self._socket_scopes = set[anyio.CancelScope]()
        self._wake = anyio.Event()

    async def run(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        """Listen for agent connections and process requests.

        It holds the lock of the socket path from its start until its listener has closed, also
        when its start fails, it is cancelled or it raises. A claim it was handed it takes over
        (``SocketClaim.adopt``); without one, it takes the path's lock itself; either way it
        checks the path under that hold, so that it refuses a listener that took the path after
        the command's check of a handed claim. Refuses to start, with a ``PivotError``, where the
        claim refuses: for example, while another server holds the path's lock or a server
        answers on the socket path; and with a ``RuntimeError`` where the claim it was handed was
        already released. An ``accept`` that fails (EMFILE, ENFILE) does not stop it: anyio's
        listener raises the ``OSError`` as a ``BrokenResourceError`` caused by it, and the source
        accepts again ``_ACCEPT_RETRY_S`` later; a ``ClosedResourceError`` (the listener closed)
        still ends it. The first failure of a run of them logs a warning that names the
        ``OSError``, and the others, until an ``accept`` succeeds, log at debug level, so a lack
        of file descriptors does not log ten lines a second.

        A cancel starts the end task, which shuts down the open connections and wakes the
        listener. Each socket wait is shielded and registered with a 2-second backstop, so it
        normally ends by readiness, not cancellation. Request handling remains cancellable;
        the ``commit``, ``diff_output`` and ``explain`` worker threads are still awaited.
        """
        claim = (
            self._claim.adopt()
            if self._claim is not None
            else SocketClaim(self._socket_path, _take_lock(self._socket_path))
        )
        try:
            # The command's check of a handed claim came earlier: a listener may have taken the
            # path since
            _check_path(self._socket_path)
            # The probe cannot yield; honour a pending stop before entering the shielded bind.
            await anyio.lowlevel.checkpoint()
            await self._serve(send)
        finally:
            # Once the listener has closed: until then the path is this server's
            claim.release()

    async def _serve(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        """Bind the listener and serve until the source ends, under the claim ``run`` holds."""
        # A separate file reserves descriptor capacity for serial backlog accepts. Another
        # allocation can take the freed slot, so cleanup also handles residual accept errors.
        with open(os.devnull, "rb") as reserve:
            listener = await self._listen()
            self._ending = False
            self._wake = anyio.Event()
            async with listener:
                bound = self._socket_path.lstat()
                cleaned = False
                try:
                    self._socket_path.chmod(0o600)  # Owner-only access
                    if self._ready is not None:
                        self._ready.set()
                    async with anyio.create_task_group() as tg:
                        tg.start_soon(self._end_on_cancel)
                        failing = False
                        try:
                            while True:
                                conn: anyio.abc.SocketStream | None = None
                                try:
                                    with self._socket_wait() as waiting:
                                        if waiting and await unix_socket.wait_for_connection(
                                            listener, self._wake
                                        ):
                                            conn = await listener.accept()
                                except anyio.BrokenResourceError as err:
                                    # Both anyio backends wrap an accept's OSError in this error.
                                    _logger.log(
                                        logging.DEBUG if failing else logging.WARNING,
                                        "Could not accept an agent connection: %s",
                                        err.__cause__,
                                    )
                                    failing = True
                                    await anyio.sleep(_ACCEPT_RETRY_S)
                                    continue
                                if conn is None:
                                    break
                                failing = False
                                self._open.add(conn)
                                if self._ending:
                                    await self._close_connection(conn)
                                else:
                                    tg.start_soon(self._handle_connection, conn, send)
                        finally:
                            unix_socket.cleanup_listener(
                                listener, self._socket_path, bound, reserve
                            )
                            cleaned = True
                finally:
                    if not cleaned:
                        unix_socket.cleanup_listener(listener, self._socket_path, bound, reserve)

    async def _end_on_cancel(self) -> None:
        try:
            await anyio.sleep_forever()
        finally:
            deadline = anyio.current_time() + 2.0
            self._ending = True
            for scope in self._socket_scopes:
                scope.deadline = deadline
            for conn in self._open:
                unix_socket.end_waits(conn)
            self._wake.set()

    @contextlib.contextmanager
    def _socket_wait(self) -> Iterator[bool]:
        """Enter a registered shield only while the source is still accepting socket waits."""
        if self._ending:
            yield False
            return
        # No checkpoint separates the ending check from entry and registration.
        with anyio.CancelScope(shield=True) as scope:
            self._socket_scopes.add(scope)
            try:
                yield True
            finally:
                self._socket_scopes.remove(scope)

    @staticmethod
    def _drain_socket(raw: socket.socket) -> None:
        # Closing with unread requests would turn the client's EOF into a reset. The socket
        # has been shut down, so its non-blocking recv reaches EOF after any queued bytes.
        with contextlib.suppress(OSError):
            while raw.recv(65536):
                pass

    async def _close_connection(self, conn: anyio.abc.SocketStream) -> None:
        try:
            unix_socket.end_waits(conn)
            self._drain_socket(conn.extra(anyio.abc.SocketAttribute.raw_socket))
            await conn.aclose()
        finally:
            self._open.discard(conn)

    async def _listen(self) -> anyio.abc.SocketListener:  # pyright: ignore[reportReturnType] - CancelScope.__exit__ is typed -> bool but never swallows an exception it did not raise
        """Bind the listener; a cancellation waits until the bind has finished.

        anyio binds in a worker thread that it abandons on cancellation, so a cancel landing
        mid-bind would return before the socket exists while the thread goes on to create it,
        and the caller's cleanup would run too early to remove it.
        """
        with anyio.CancelScope(shield=True):
            return await unix_socket.create_unix_listener(self._socket_path)

    async def _handle_connection(
        self,
        conn: anyio.abc.SocketStream,
        send: MemoryObjectSendStream[InputEvent],
    ) -> None:
        """Handle a single agent connection until its client closes it, a message breaks the
        framing, or the server stops. A silent client keeps it: no deadline applies. A request
        whose handling fails gets an error reply, and the connection stays open
        (``_handle_request``)."""
        try:
            await self._process_requests(conn, send)
        except Exception:
            # A fault outside the handling of a request, where no reply can be built, ends
            # this connection alone; the other connections and the server go on
            _logger.exception("Error handling agent connection")
        finally:
            await self._close_connection(conn)

    async def _send_response(self, conn: anyio.abc.SocketStream, response: bytes) -> bool:
        """Send one response, treating a client-side close as a normal disconnect."""
        try:
            with self._socket_wait() as waiting:
                if waiting:
                    await conn.send(response)
                    return True
        except anyio.BrokenResourceError:
            _logger.debug("Agent client disconnected")
        return False

    async def _process_requests(
        self,
        conn: anyio.abc.SocketStream,
        send: MemoryObjectSendStream[InputEvent],
    ) -> None:
        """Process JSON-RPC requests from a connection."""
        buffer = b""

        while True:
            # Check buffer size BEFORE receiving more data to prevent unbounded growth
            if len(buffer) >= _MAX_MESSAGE_SIZE:
                error_response = {
                    "jsonrpc": "2.0",
                    "error": {"code": -32600, "message": "Request too large"},
                    "id": None,
                }
                await self._send_response(conn, _encode_wire(error_response))
                return

            # Limit receive size to prevent single-chunk overflow
            max_to_receive = _MAX_MESSAGE_SIZE - len(buffer)

            try:
                chunk = b""
                with self._socket_wait() as waiting:
                    if not waiting:
                        return
                    chunk = await conn.receive(max_to_receive)
            except (anyio.EndOfStream, anyio.BrokenResourceError, anyio.ClosedResourceError):
                # End of file, or a reset when the client closed with a reply unread: either way
                # the client is gone
                _logger.debug("Agent client disconnected")
                return
            if not chunk:
                return

            buffer += chunk

            # Process complete lines
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if not line.strip():
                    continue

                method_for_error: str | None = None
                try:
                    request = _REQUEST_DECODER.decode(line.decode())
                except (ValueError, RecursionError):
                    # Any line the JSON reader cannot read: not JSON or not UTF-8 (a ValueError
                    # each, ``NaN``, ``Infinity`` and ``-Infinity`` included), nested deeper than
                    # its recursion limit, or an integer of more than 4,300 digits
                    response = _json_rpc_error(-32700, "Parse error", None)
                else:
                    if isinstance(request, dict):
                        raw_method = cast("dict[object, object]", request).get("method")
                        if isinstance(raw_method, str):
                            method_for_error = raw_method
                    response = await self._handle_request(request, send)

                if response is not None:
                    try:
                        wire_bytes = _encode_wire(response)
                    except rpc_wire.WireNestingError:
                        label = (
                            f"RPC '{method_for_error}' reply" if method_for_error else "RPC reply"
                        )
                        fallback = _json_rpc_error(
                            _ERR_INTERNAL,
                            f"{label} is nested too deep to encode",
                            response["id"],
                        )
                        wire_bytes = _encode_wire(fallback)
                    if not await self._send_response(conn, wire_bytes):
                        return

    async def _handle_request(
        self,
        request: object,
        send: MemoryObjectSendStream[InputEvent],
    ) -> JsonRpcResponse | None:
        """Handle a single JSON-RPC request.

        Returns its reply, or None for a notification: a Request object with no ``id`` member,
        whose reply is dropped here, at the one end of every path. A request whose ``id`` is null
        gets its reply. A value that is no valid Request object gets -32600 with ``"id": null``.
        An exception that no path of ``_answer`` answers (a query that fails, an engine input
        stream that is closed) is logged, and the request gets -32603 "Internal error".
        """
        validated = _validate_json_rpc_request(request)
        if validated is None:
            return _json_rpc_error(-32600, "Invalid Request", None)
        method, params, request_id, notification = validated
        try:
            response = await self._answer(
                method, params, request_id, send, notification=notification
            )
        except Exception:
            _logger.exception("Internal error answering %.200r", method)
            response = _json_rpc_error(_ERR_INTERNAL, "Internal error", request_id)
        return None if notification else response

    async def _answer(
        self,
        method: str,
        params: dict[str, object],
        request_id: JsonRpcId,
        send: MemoryObjectSendStream[InputEvent],
        *,
        notification: bool,
    ) -> JsonRpcResponse:
        """The reply to a valid request, which ``_handle_request`` drops for a notification."""
        # Commands become input events
        if method == "run":
            return await self._answer_run(params, request_id, send, notification=notification)

        if method == "cancel":
            await send.send(CancelRequested(type="cancel_requested"))
            return _json_rpc_response("accepted", request_id)

        if method == "set_on_error":
            mode = params.get("mode")
            if not isinstance(mode, str):
                return _json_rpc_error(-32602, "Invalid params: mode must be string", request_id)
            try:
                on_error = OnError(mode)
            except ValueError:
                valid_modes = ", ".join(m.value for m in OnError)
                return _json_rpc_error(
                    -32602, f"Invalid params: mode must be one of: {valid_modes}", request_id
                )
            if self._handler is not None:
                self._handler.set_on_error(on_error)
            return _json_rpc_response(True, request_id)

        # Commit records the workspace as the pipeline's current state, so it is refused when
        # that state is not trustworthy, exactly like run
        if method == "commit":
            refusal = self._refuse_while_not_ready(request_id)
            if refusal is not None:
                return refusal

        # Queries handled by handler (if available)
        if self._handler is not None:
            try:
                if method == "events_since":
                    room = _events_room(request_id)
                    if room < rpc_wire.STAND_IN_ROOM:
                        # A reply that repeats this id could not hold one event, so a client
                        # polling with it would never move its version
                        return _json_rpc_error(-32600, "Request id too long", None)
                    version = params.get("version", 0)
                    result: QueryResult = self._handler.events_since(version, room=room)
                else:
                    result = await self._handler.handle_query(method, params)
                return _json_rpc_response(result, request_id)
            except ValueError as e:
                # Distinguish "unknown method" from "invalid params" by checking message
                msg = str(e)
                if "Unknown query method" in msg:
                    return _json_rpc_error(-32601, "Method not found", request_id)
                # Invalid params or other handler errors
                return _json_rpc_error(-32602, f"Invalid params: {msg}", request_id)
            except exceptions.PivotError as e:
                # A Pivot error (a stage that fails to fingerprint, a failed commit) gets a reply
                # carrying its message instead of a dropped connection
                return _json_rpc_error(_ERR_INTERNAL, e.format_user_message(), request_id)

        # Unknown method, no handler
        return _json_rpc_error(-32601, "Method not found", request_id)

    async def _answer_run(
        self,
        params: dict[str, object],
        request_id: JsonRpcId,
        send: MemoryObjectSendStream[InputEvent],
        *,
        notification: bool,
    ) -> JsonRpcResponse:
        """The reply to ``run``: ``"accepted"``, sent before the engine reads the request; with
        ``return_run_id: true``, the id of the run the engine starts or joins for it, -32003 when
        the engine refuses it for an invalid pipeline, or -32001 when a reload removed each of
        its stages after this check, before the engine took it. A notification has no one to name
        a run to, so the server never waits for the engine on one."""
        stages = _validate_stages_param(params.get("stages"))
        if isinstance(stages, str):
            return _json_rpc_error(-32602, f"Invalid params: {stages}", request_id)

        force = params.get("force", False)
        if not isinstance(force, bool):
            return _json_rpc_error(-32602, "Invalid params: force must be boolean", request_id)

        return_run_id = params.get("return_run_id", False)
        if not isinstance(return_run_id, bool):
            return _json_rpc_error(
                -32602, "Invalid params: return_run_id must be boolean", request_id
            )

        refusal = self._refuse_while_not_ready(request_id)
        if refusal is not None:
            return refusal

        # Validate stage names exist (if handler available)
        if self._handler is not None and stages is not None:
            validation_error = self._handler.validate_stages(stages)
            if validation_error:
                return _json_rpc_error(_ERR_STAGE_NOT_FOUND, validation_error, request_id)

        event = (
            self._handler.run_request(stages, force=force)
            if self._handler is not None
            else RunRequested(
                type="run_requested",
                stages=stages,
                force=force,
                reason="agent",
                single_stage=False,
                parallel=True,
                max_workers=None,
                resource_capacity={},
                no_commit=False,
                on_error=OnError.FAIL,
                cache_dir=None,
                allow_uncached_incremental=False,
                checkout_missing=False,
                remote_run_cache=None,
                push=None,
                run_id=None,
                reply=None,
            )
        )
        if not return_run_id or notification:
            await send.send(event)
            return _json_rpc_response("accepted", request_id)

        # The engine sends its one answer on this stream when it takes the request, and the
        # stream holds it, so the engine never waits on this connection. The next line of this
        # connection is read only after the reply.
        answer_send, answer_receive = anyio.create_memory_object_stream[RunReply](1)
        event["reply"] = answer_send
        with answer_send, answer_receive:
            await send.send(event)
            answer = await answer_receive.receive()
        if answer["removed_stages"] is not None:
            return _json_rpc_error(
                _ERR_STAGE_NOT_FOUND, _unknown_stages(answer["removed_stages"]), request_id
            )
        if answer["error"] is not None:
            return _pipeline_invalid(answer["error"], request_id)
        return _json_rpc_response({"run_id": answer["run_id"]}, request_id)

    def _refuse_while_not_ready(self, request_id: JsonRpcId) -> JsonRpcErrorResponse | None:
        """Refuse at once while stages are fingerprinted, or while the pipeline is invalid.

        Never holds the reply for the startup snapshot or a reload; returns None when the
        request may proceed.
        """
        if self._handler is None:
            return None
        if self._handler.starting:
            return _json_rpc_error(
                _ERR_ENGINE_STARTING,
                "Engine is starting: fingerprinting stages; try again when it is ready",
                request_id,
            )
        if self._handler.reloading:
            return _json_rpc_error(
                _ERR_ENGINE_STARTING,
                "Engine is reloading: fingerprinting edited stages; try again when it is ready",
                request_id,
            )
        if self._handler.pipeline_error is not None:
            return _pipeline_invalid(self._handler.pipeline_error, request_id)
        return None


class EventBuffer:
    """Ring buffer for event polling via events_since.

    Thread-safe: uses threading.Lock since buffer is accessed from both
    sync (events_since) and async (handle) contexts.
    """

    _max_events: int
    _events: deque[tuple[int, OutputEvent]]
    _version: int
    _lock: threading.Lock

    def __init__(self, max_events: int = 1000) -> None:
        self._max_events = max_events
        self._events = deque[tuple[int, OutputEvent]](maxlen=max_events)
        self._version = 0
        self._lock = threading.Lock()

    def handle_sync(self, event: OutputEvent) -> None:
        """Store event with version number (sync, thread-safe).

        The version wraps from ``rpc_wire.MAX_VERSION`` to 1 to prevent overflow;
        ``events_since`` pages forward across the wrap.
        """
        stored = _shown_event(event)
        with self._lock:
            self._version += 1
            # Wrap version to prevent overflow
            if self._version > rpc_wire.MAX_VERSION:
                self._version = 1
            self._events.append((self._version, stored))

    async def handle(self, event: OutputEvent) -> None:
        """Async wrapper for sink interface compatibility."""
        self.handle_sync(event)

    def events_since(self, since_version: int, *, room: int = _DEFAULT_ROOM) -> EventsResult:
        """Return the oldest events after the given version that one reply holds whole, each as
        a client receives it: each ArtifactIdentity in its ``{producer, key}`` object form.

        ``room`` is the bytes the reply line leaves for its version and its events
        (``_events_room``; by default, those of a reply whose id is null), at least
        ``rpc_wire.STAND_IN_ROOM``, which ``AgentRpcSource`` checks. The reply holds at least one
        event when one waits: an event that alone does not fit goes alone, its string values
        cut, or an ``engine_diagnostic`` in its place (``rpc_wire.held_events``). The buffer
        keeps each event whole. The reply's version is the last held event's, or the buffer's
        when it holds none, so a client that polls again from it gets the rest.

        The events after ``since_version`` are those after the kept event of that version, in
        the buffer's order, so a client pages forward across a version wrap. A version that no
        kept event has gets the oldest kept events.
        """
        with self._lock:
            version = self._version
            after = next(
                (
                    index + 1
                    for index, (held_version, _) in enumerate(self._events)
                    if held_version == since_version
                ),
                0,
            )
            waiting = list(itertools.islice(self._events, after, None))
        held = rpc_wire.held_events(waiting, room)
        return EventsResult(version=held[-1]["version"] if held else version, events=held)

    async def close(self) -> None:
        """No cleanup needed for EventBuffer."""
