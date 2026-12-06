from __future__ import annotations

import enum
import functools
from typing import TYPE_CHECKING, NamedTuple, TypedDict, cast

from pivot import display, types
from pivot.engine.types import EngineDiagnostic, OutputEvent

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

__all__ = [
    "DEFAULT_ROOM",
    "MAX_VERSION",
    "STAND_IN_ROOM",
    "EventsResult",
    "VersionedEvent",
    "WireEvent",
    "events_room",
    "held_events",
    "identity_json",
    "wire_text",
]

# The largest version of a held event: `agent_rpc.EventBuffer` numbers its events from 1 again
# after it, and a client polls from a version of at most it
MAX_VERSION = 2**63 - 1

# An event as a client receives it in an `events_since` reply: each ArtifactIdentity in its
# `{producer, key}` object form (`_wire_event`), cut when it alone does not fit (`_fitted_event`)
type WireEvent = dict[str, object]


class VersionedEvent(TypedDict):
    """Event with version number."""

    version: int
    event: WireEvent


class EventsResult(TypedDict):
    """Result of events_since query."""

    version: int
    events: list[VersionedEvent]


def _json_default(obj: object) -> object:
    """Encode enums by value, and a diff result's numpy and pandas values as `--json` does."""
    if isinstance(obj, enum.Enum):
        return obj.value
    from pivot.show import data as data_mod

    return data_mod.json_default(obj)


def identity_json(ref: types.ArtifactRef) -> types.ArtifactIdentityJson:
    """``ref``'s identity in its ``{producer, key}`` object form."""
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


def _wire_event(event: OutputEvent) -> WireEvent:
    """``event`` as a client receives it (``_to_wire``), in a copy whose every object and list is
    new, so a cut in it leaves ``event`` whole."""
    return {key: _to_wire(item) for key, item in event.items()}


def wire_text(value: object) -> str:
    """``value``'s JSON text as a client receives it, without the newline, each ArtifactIdentity
    in its object form (``_to_wire``). The text is ASCII: ``display.to_json`` writes each
    character outside ASCII as ``\\uXXXX``, so its length is its byte length."""
    return display.to_json(_to_wire(value), default=_json_default)


# =============================================================================
# events_since: each reply line holds at most 1 MiB
# =============================================================================

# pivot-tui reads a reply line only when its newline comes within its first 1 MiB
# (`RpcPivotClient._read_response`), so an `events_since` reply line, its newline included, holds
# at most this many bytes as `agent_rpc._encode_wire` writes it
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


def _text_size(wire: object) -> int:
    """The bytes of the JSON text of ``wire``, a value already in its wire form (``_to_wire``),
    as ``wire_text`` writes it."""
    return len(display.to_json(wire, default=_json_default))


def _held_size(version: int, text_size: int) -> int:
    """The bytes of a held event of ``version`` whose event's JSON text is ``text_size`` bytes."""
    return _HELD_EVENT_FRAME + len(str(version)) + text_size


def events_room(request_id: str | int | None) -> int:
    """The bytes that an ``events_since`` reply line to ``request_id`` leaves for the digits of its
    ``version`` and for the held events in its list, the id written as ``wire_text`` writes it
    (each character outside ASCII as ``\\uXXXX``)."""
    # The reply is a JSON-RPC 2.0 success response (`agent_rpc._json_rpc_response`), sent as one
    # line that ends with a newline (`agent_rpc._encode_wire`)
    empty = {
        "jsonrpc": "2.0",
        "result": EventsResult(version=0, events=list[VersionedEvent]()),
        "id": request_id,
    }
    return _MAX_REPLY_SIZE - (len(wire_text(empty)) + len("\n") - len("0"))


def _stand_in(event_type: str, size: int, *, seq: int | None, run_id: str | None) -> WireEvent:
    """The ``engine_diagnostic``, as a client receives it, that a reply holds in place of an event
    of ``event_type`` whose JSON text of ``size`` bytes does not fit in one reply, even cut. It
    keeps the event's ``seq`` and ``run_id``."""
    stand_in = EngineDiagnostic(
        type="engine_diagnostic",
        message=f"Event {event_type} of {size} bytes left out of this reply",
        detail=f"The event did not fit in one events_since reply of at most {_MAX_REPLY_SIZE} bytes.",
    )
    if seq is not None:
        stand_in["seq"] = seq
    if run_id is not None:
        stand_in["run_id"] = run_id
    return _wire_event(stand_in)


# The longest `type` of a member of `OutputEvent`, which the largest stand-in names
_LONGEST_EVENT_TYPE = "engine_state_changed"
# The characters of a run id as `run_history.generate_run_id` makes it: YYYYMMDD_HHMMSS_<8 hex>
_RUN_ID_LENGTH = 24


def _stand_in_room() -> int:
    """The room (``events_room``) that a reply needs for the largest stand-in (``_stand_in``) at
    the largest version: the one for the longest event type of ``OutputEvent``, a size of the
    largest 64-bit count, the largest seq, and a run id of ``_RUN_ID_LENGTH`` characters. A
    reply to a request id that leaves this room holds at least one event."""
    largest = _stand_in(_LONGEST_EVENT_TYPE, 2**64 - 1, seq=2**63 - 1, run_id="0" * _RUN_ID_LENGTH)
    return len(str(MAX_VERSION)) + _held_size(MAX_VERSION, _text_size(largest))


# What `agent_rpc.EventBuffer.events_since` fills by default: the room of a reply whose id is null
DEFAULT_ROOM = events_room(None)
# A request id that leaves an `events_since` reply less room than this is refused
STAND_IN_ROOM = _stand_in_room()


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


def _fitted_event(event: OutputEvent, wire: WireEvent, text_size: int, room: int) -> WireEvent:
    """``wire``, ``event`` as a client receives it (``_wire_event``), whose JSON text of
    ``text_size`` bytes is over ``room``, as one reply holds it alone: its string values cut in
    place, the longest first, until its text fits in ``room``. A cut keeps a value's first
    ``_CUT_FLOOR`` characters and ends with ``… [<n> characters cut]``, and is made only when it
    shortens the value. An event still over ``room`` gives its place to an ``engine_diagnostic``
    (``_stand_in``). ``wire`` is a copy: ``event`` stays whole for the buffer and the other
    sinks."""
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
        return wire
    return _stand_in(event["type"], text_size, seq=event.get("seq"), run_id=event.get("run_id"))


def held_events(waiting: list[tuple[int, OutputEvent]], room: int) -> list[VersionedEvent]:
    """The oldest of the ``waiting`` events, each with its version and as a client receives it
    (``_wire_event``), that one ``events_since`` reply holds whole in ``room`` (``events_room``)
    beside the version of the last one held; when the oldest alone does not fit, that one alone,
    cut or replaced (``_fitted_event``). Each event is converted and encoded once, and the reply's
    size is their sum."""
    held = list[VersionedEvent]()
    used = 0
    for version, event in waiting:
        digits = len(str(version))
        wire = _wire_event(event)
        text_size = _text_size(wire)
        size = (_HELD_EVENT_SEPARATOR if held else 0) + _held_size(version, text_size)
        # The reply's version is the last held event's, so its digits take room too
        if used + size + digits <= room:
            held.append(VersionedEvent(version=version, event=wire))
            used += size
            continue
        if not held:
            event_room = room - digits - _held_size(version, 0)
            fitted = _fitted_event(event, wire, text_size, event_room)
            held.append(VersionedEvent(version=version, event=fitted))
        break
    return held
