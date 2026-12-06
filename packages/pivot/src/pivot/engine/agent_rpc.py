from __future__ import annotations

import contextlib
import enum
import functools
import itertools
import json
import logging
import pathlib
import stat
import threading
from collections import deque
from typing import TYPE_CHECKING, Literal, NamedTuple, NoReturn, TypedDict, cast

import anyio
from pydantic import BaseModel, ValidationError, field_validator

from pivot import display, exceptions, project, types, unix_socket
from pivot.engine import stage_queries
from pivot.engine.types import (
    CancelRequested,
    EngineDiagnostic,
    EngineState,
    OutputEvent,
    RunReply,
    RunRequested,
)
from pivot.types import DataDiffResult, OnError, StageExplanation

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from anyio.abc import SocketListener, SocketStream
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
    "VersionedEvent",
    "claim_socket",
]

_logger = logging.getLogger(__name__)

_MAX_VERSION = 2**63 - 1


def _json_default(obj: object) -> object:
    """Encode enums by value, and a diff result's numpy and pandas values as `--json` does."""
    if isinstance(obj, enum.Enum):
        return obj.value
    from pivot.show import data as data_mod

    return data_mod.json_default(obj)


def _identity_json(ref: types.ArtifactRef) -> types.ArtifactIdentityJson:
    return types.identity_to_json(ref.identity)


def _to_wire(value: object) -> object:
    """Return ``value`` with every ArtifactIdentity in its ``{producer, key}`` object form.

    ArtifactIdentity is a NamedTuple, which ``json.dumps`` would write as an array without
    consulting ``default``, so identities are converted before encoding.
    """
    if isinstance(value, types.ArtifactIdentity):
        return types.identity_to_json(value)
    if isinstance(value, dict):
        mapping = cast("dict[str, object]", value)
        return {key: _to_wire(item) for key, item in mapping.items()}
    if isinstance(value, (list, tuple)):
        items = cast("list[object] | tuple[object, ...]", value)
        return [_to_wire(item) for item in items]
    return value


def _wire_text(value: object) -> str:
    """``value``'s JSON text as a client receives it, without the newline, each ArtifactIdentity
    in its object form (``_to_wire``). The text is ASCII: ``display.to_json`` writes each
    character outside ASCII as ``\\uXXXX``, so its length is its byte length."""
    return display.to_json(_to_wire(value), default=_json_default)


def _encode_wire(message: object) -> bytes:
    """Encode one JSON-RPC message as a newline-terminated line, as clients receive it."""
    return _wire_text(message).encode() + b"\n"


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


class VersionedEvent(TypedDict):
    """Event with version number."""

    version: int
    event: OutputEvent


class EventsResult(TypedDict):
    """Result of events_since query."""

    version: int
    events: list[VersionedEvent]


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
# events_since: each reply line holds at most 1 MiB
# =============================================================================

# pivot-tui reads a reply line only when its newline comes within its first 1 MiB
# (`RpcPivotClient._read_response`), so an `events_since` reply line, its newline included, holds
# at most this many bytes as `_encode_wire` writes it
_MAX_REPLY_SIZE = 1024 * 1024
# A reply cuts a string value of an event that alone does not fit to its first this many characters
_CUT_FLOOR = 1024
# The keys of an event whose values a reply never cuts
_KEPT_WHOLE = frozenset({"type", "run_id"})
# The bytes of a held event (`VersionedEvent`) beside the digits of its version and its event's text
_HELD_EVENT_FRAME = len(display.to_json({"version": 0, "event": 0})) - len("00")
# The bytes between two held events in a reply's list
_HELD_EVENT_SEPARATOR = len(display.to_json([0, 0])) - len(display.to_json([0])) - len("0")


class _LongText(NamedTuple):
    """A string value of an event that a cut can shorten, in the copy of the event a reply holds."""

    value: str
    # The bytes of its JSON text
    size: int
    # Puts a text in its place
    replace: Callable[[str], None]


def _text_size(value: object) -> int:
    """The bytes of ``value``'s JSON text as ``_encode_wire`` writes it, without the newline
    (``_wire_text``)."""
    return len(_wire_text(value))


def _held_size(version: int, text_size: int) -> int:
    """The bytes of a held event of ``version`` whose event's JSON text is ``text_size`` bytes."""
    return _HELD_EVENT_FRAME + len(str(version)) + text_size


def _events_room(request_id: JsonRpcId) -> int:
    """The bytes that an ``events_since`` reply line to ``request_id`` leaves for the digits of its
    ``version`` and for the held events in its list, the id written as ``_encode_wire`` writes it
    (each character outside ASCII as ``\\uXXXX``)."""
    empty = JsonRpcSuccessResponse(
        jsonrpc="2.0", result=EventsResult(version=0, events=list[VersionedEvent]()), id=request_id
    )
    return _MAX_REPLY_SIZE - (len(_encode_wire(empty)) - len("0"))


def _stand_in(
    event_type: str, size: int, *, seq: int | None, run_id: str | None
) -> EngineDiagnostic:
    """The ``engine_diagnostic`` that a reply holds in place of an event of ``event_type`` whose
    JSON text of ``size`` bytes does not fit in one reply, even cut. It keeps the event's ``seq``
    and ``run_id``."""
    stand_in = EngineDiagnostic(
        type="engine_diagnostic",
        message=f"Event {event_type} of {size} bytes left out of this reply",
        detail=f"The event did not fit in one events_since reply of at most {_MAX_REPLY_SIZE} bytes.",
    )
    if seq is not None:
        stand_in["seq"] = seq
    if run_id is not None:
        stand_in["run_id"] = run_id
    return stand_in


# The longest `type` of a member of `OutputEvent`, which the largest stand-in names
_LONGEST_EVENT_TYPE = "engine_state_changed"
# The characters of a run id as `run_history.generate_run_id` makes it: YYYYMMDD_HHMMSS_<8 hex>
_RUN_ID_LENGTH = 24


def _stand_in_room() -> int:
    """The room (``_events_room``) that a reply needs for the largest stand-in (``_stand_in``) at
    the largest version: the one for the longest event type of ``OutputEvent``, a size of the
    largest 64-bit count, the largest seq, and a run id of ``_RUN_ID_LENGTH`` characters. A
    reply to a request id that leaves this room holds at least one event."""
    largest = _stand_in(_LONGEST_EVENT_TYPE, 2**64 - 1, seq=2**63 - 1, run_id="0" * _RUN_ID_LENGTH)
    return len(str(_MAX_VERSION)) + _held_size(_MAX_VERSION, _text_size(largest))


# What `EventBuffer.events_since` fills by default: the room of a reply whose id is null
_DEFAULT_ROOM = _events_room(None)
# A request id that leaves an `events_since` reply less room than this is refused
_STAND_IN_ROOM = _stand_in_room()


def _add_long_texts(value: object, found: list[_LongText], kept: Collection[str] = ()) -> None:
    """Add to ``found`` each string value inside ``value``, through its objects and lists, of
    more than ``_CUT_FLOOR`` characters, which a cut can shorten; none of ``value``'s own keys in
    ``kept``."""
    if isinstance(value, dict):
        mapping = cast("dict[str, object]", value)
        for key, item in mapping.items():
            if key not in kept:
                _add_long_text(item, found, functools.partial(mapping.__setitem__, key))
    elif isinstance(value, list):
        items = cast("list[object]", value)
        for index, item in enumerate(items):
            _add_long_text(item, found, functools.partial(items.__setitem__, index))


def _add_long_text(item: object, found: list[_LongText], replace: Callable[[str], None]) -> None:
    """Add ``item``, a value inside an event that ``replace`` puts a text in place of, to
    ``found`` when it is a string a cut can shorten (``_add_long_texts``); else each such string
    inside it."""
    if isinstance(item, str) and len(item) > _CUT_FLOOR:
        found.append(_LongText(item, _text_size(item), replace))
    else:
        _add_long_texts(item, found)


def _fitted_event(event: OutputEvent, text_size: int, room: int) -> OutputEvent:
    """``event``, whose JSON text of ``text_size`` bytes is over ``room``, as one reply holds it
    alone: its string values cut, the longest first, until its text fits in ``room``. A cut keeps
    a value's first ``_CUT_FLOOR`` characters and ends with ``… [<n> characters cut]``, and is
    made only when it shortens the value. An event still over ``room`` gives its place to an
    ``engine_diagnostic`` (``_stand_in``). The cuts go to a copy: ``event`` stays whole for the
    buffer and the other sinks."""
    wire = _to_wire(event)
    texts = list[_LongText]()
    _add_long_texts(wire, texts, _KEPT_WHOLE)
    size = text_size
    for text in sorted(texts, key=lambda text: text.size, reverse=True):
        if size <= room:
            break
        cut = f"{text.value[:_CUT_FLOOR]}… [{len(text.value) - _CUT_FLOOR} characters cut]"
        cut_size = _text_size(cut)
        if cut_size < text.size:
            text.replace(cut)
            size -= text.size - cut_size
    if size <= room:
        return cast("OutputEvent", wire)
    return _stand_in(event["type"], text_size, seq=event.get("seq"), run_id=event.get("run_id"))


def _held_events(waiting: list[tuple[int, OutputEvent]], room: int) -> list[VersionedEvent]:
    """The oldest of the ``waiting`` events, each with its version, that one ``events_since``
    reply holds whole in ``room`` (``_events_room``) beside the version of the last one held;
    when the oldest alone does not fit, that one alone, cut or replaced (``_fitted_event``).
    Each event is encoded once, and the reply's size is their sum."""
    held = list[VersionedEvent]()
    used = 0
    for version, event in waiting:
        digits = len(str(version))
        text_size = _text_size(event)
        size = (_HELD_EVENT_SEPARATOR if held else 0) + _held_size(version, text_size)
        # The reply's version is the last held event's, so its digits take room too
        if used + size + digits <= room:
            held.append(VersionedEvent(version=version, event=event))
            used += size
            continue
        if not held:
            event_room = room - digits - _held_size(version, 0)
            fitted = _fitted_event(event, text_size, event_room)
            held.append(VersionedEvent(version=version, event=fitted))
        break
    return held


# =============================================================================
# The socket path: a new server takes it only where no server answers
# =============================================================================

# How long a new server waits for its connect to the socket path, in seconds: a listener with
# room in its backlog takes a connect at once
_CLAIM_TIMEOUT = 1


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


async def claim_socket(path: pathlib.Path) -> None:
    """Return when a new server may bind its socket at ``path``; raise a ``PivotError`` naming
    ``path`` to refuse.

    It connects to ``path`` first, for at most ``_CLAIM_TIMEOUT`` seconds, then decides from the
    outcome and ``lstat``, and never removes a path a server answers on. A connect that opens, or
    that does not finish in time, is a server's: refused. With nothing at ``path``, the caller
    may bind. A directory, a socket that refuses the connect for lack of access, a failed removal
    and any other ``OSError`` are refused. A socket that refuses the connection (stale), a
    regular file, a FIFO or a link is removed. Two servers that start in the same instant can
    both find no server; the later bind takes the path.
    """
    try:
        with anyio.fail_after(_CLAIM_TIMEOUT):
            stream = await unix_socket.connect_unix(path)
    except TimeoutError:
        raise _listening_refusal(path) from None
    except (FileNotFoundError, ConnectionRefusedError, PermissionError) as error:
        refused = error
    except OSError as error:
        shown = _shown_path(path)
        raise exceptions.PivotError(f"Cannot connect to {shown}: {_reason(error)}.") from error
    else:
        await stream.aclose()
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
        """The events after ``version``, an integer between 0 and ``_MAX_VERSION``, that one reply
        holds in ``room``: the bytes its line leaves for its version and its events
        (``_events_room``; by default, those of a reply whose id is null). See
        ``EventBuffer.events_since``."""
        if self._event_buffer is None:
            raise ValueError("Event buffer not configured")
        # Note: isinstance(True, int) is True in Python, so check bool explicitly
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError(f"version must be integer between 0 and {_MAX_VERSION}")
        if version < 0 or version > _MAX_VERSION:
            raise ValueError(f"version must be integer between 0 and {_MAX_VERSION}")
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
                await self._engine.wait_for_fingerprints()
                pipeline = self._engine._pipeline  # pyright: ignore[reportPrivateUsage]
                if pipeline is None:
                    raise ValueError("No pipeline loaded")

                def _do_commit() -> CommitResult:
                    from pivot.executor import commit as commit_mod

                    committed, failed = commit_mod.commit_stages(pipeline)
                    return CommitResult(committed=committed, failed=failed)

                # Its thread reads the registry, so no run start or expansion changes it meanwhile
                async with self._engine.reading_registry():
                    return await anyio.to_thread.run_sync(_do_commit)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType] - anyio stub issue
            case "stage_info":
                stage, pipeline = self._stage_param(params)
                reg_info = stage_queries.stage_info(self._engine, pipeline, stage)
                return QueryStageInfoResult(
                    name=stage,
                    deps=[_identity_json(dep) for dep in reg_info["deps"].values()],
                    outs=[_identity_json(out) for out in reg_info["outs"]],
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
    _handler: AgentRpcHandler | None
    _ready: threading.Event | None

    def __init__(
        self,
        *,
        socket_path: pathlib.Path,
        handler: AgentRpcHandler | None = None,
        ready: threading.Event | None = None,
    ) -> None:
        """``ready`` is set once the socket is listening, so clients can connect. A ``run`` takes
        the run options of the handler's engine session (``AgentRpcHandler.run_request``);
        without a handler, the default options."""
        self._socket_path = socket_path
        self._handler = handler
        self._ready = ready

    async def run(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        """Listen for agent connections and process requests.

        Refuses to start, with a ``PivotError``, while a server answers on the socket path
        (``claim_socket``). An ``accept`` that fails (EMFILE, ENFILE) does not stop it: anyio's
        listener raises the ``OSError`` as a ``BrokenResourceError`` caused by it, and the source
        accepts again ``_ACCEPT_RETRY_S`` later; a ``ClosedResourceError`` (the listener closed)
        still ends it. The first failure of a run of them logs a warning that names the
        ``OSError``, and the others, until an ``accept`` succeeds, log at debug level, so a lack
        of file descriptors does not log ten lines a second.
        """
        await claim_socket(self._socket_path)

        listener = await self._listen()
        async with listener:
            bound = self._socket_path.lstat()
            try:
                self._socket_path.chmod(0o600)  # Owner-only access
                if self._ready is not None:
                    self._ready.set()
                async with anyio.create_task_group() as tg:
                    failing = False
                    while True:
                        try:
                            conn = await listener.accept()
                        except anyio.BrokenResourceError as err:
                            # The listener comes from anyio.create_unix_listener (``_listen``):
                            # both backends raise an accept's OSError as this error, from it
                            _logger.log(
                                logging.DEBUG if failing else logging.WARNING,
                                "Could not accept an agent connection: %s",
                                err.__cause__,
                            )
                            failing = True
                            await anyio.sleep(_ACCEPT_RETRY_S)
                            continue
                        failing = False
                        tg.start_soon(self._handle_connection, conn, send)
            finally:
                # A newer serve can take this pathname while this source still accepts clients.
                # Unlink only the socket this source bound; lstat avoids following a replacement
                # link. The check runs while the listener is open: the bound socket keeps its
                # inode, so a replacement cannot be given the same inode number.
                with contextlib.suppress(FileNotFoundError):
                    current = self._socket_path.lstat()
                    if (current.st_dev, current.st_ino) == (bound.st_dev, bound.st_ino):
                        self._socket_path.unlink()

    async def _listen(self) -> SocketListener:  # pyright: ignore[reportReturnType] - CancelScope.__exit__ is typed -> bool but never swallows an exception it did not raise
        """Bind the listener; a cancellation waits until the bind has finished.

        anyio binds in a worker thread that it abandons on cancellation, so a cancel landing
        mid-bind would return before the socket exists while the thread goes on to create it,
        and the caller's cleanup would run too early to remove it.
        """
        with anyio.CancelScope(shield=True):
            return await unix_socket.create_unix_listener(self._socket_path)

    async def _handle_connection(
        self,
        conn: SocketStream,
        send: MemoryObjectSendStream[InputEvent],
    ) -> None:
        """Handle a single agent connection until its client closes it, a message breaks the
        framing, or the server stops. A silent client keeps it: no deadline applies. A request
        whose handling fails gets an error reply, and the connection stays open
        (``_handle_request``)."""
        async with conn:
            try:
                await self._process_requests(conn, send)
            except Exception:
                # A fault outside the handling of a request, where no reply can be built, ends
                # this connection alone; the other connections and the server go on
                _logger.exception("Error handling agent connection")

    async def _send_response(self, conn: SocketStream, response: bytes) -> bool:
        """Send one response, treating a client-side close as a normal disconnect."""
        try:
            await conn.send(response)
        except anyio.BrokenResourceError:
            _logger.debug("Agent client disconnected")
            return False
        return True

    async def _process_requests(
        self,
        conn: SocketStream,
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

                try:
                    request = _REQUEST_DECODER.decode(line.decode())
                except (ValueError, RecursionError):
                    # Any line the JSON reader cannot read: not JSON or not UTF-8 (a ValueError
                    # each, ``NaN``, ``Infinity`` and ``-Infinity`` included), nested deeper than
                    # its recursion limit, or an integer of more than 4,300 digits
                    response = _json_rpc_error(-32700, "Parse error", None)
                else:
                    response = await self._handle_request(request, send)

                if response is not None and not await self._send_response(
                    conn, _encode_wire(response)
                ):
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
                    if room < _STAND_IN_ROOM:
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

        The version wraps from _MAX_VERSION to 1 to prevent overflow; ``events_since`` pages
        forward across the wrap.
        """
        stored = _shown_event(event)
        with self._lock:
            self._version += 1
            # Wrap version to prevent overflow
            if self._version > _MAX_VERSION:
                self._version = 1
            self._events.append((self._version, stored))

    async def handle(self, event: OutputEvent) -> None:
        """Async wrapper for sink interface compatibility."""
        self.handle_sync(event)

    def events_since(self, since_version: int, *, room: int = _DEFAULT_ROOM) -> EventsResult:
        """Return the oldest events after the given version that one reply holds whole.

        ``room`` is the bytes the reply line leaves for its version and its events
        (``_events_room``; by default, those of a reply whose id is null), at least
        ``_STAND_IN_ROOM``, which ``AgentRpcSource`` checks. The reply holds at least one event
        when one waits: an event that alone does not fit goes alone, its string values cut, or
        an ``engine_diagnostic`` in its place (``_held_events``). The buffer keeps each event
        whole. The reply's version is the last held event's, or the buffer's when it holds none,
        so a client that polls again from it gets the rest.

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
        held = _held_events(waiting, room)
        return EventsResult(version=held[-1]["version"] if held else version, events=held)

    async def close(self) -> None:
        """No cleanup needed for EventBuffer."""
