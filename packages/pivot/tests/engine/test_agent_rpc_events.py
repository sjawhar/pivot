from __future__ import annotations

import copy
import io
import json
import pathlib
import re
import typing
from typing import TYPE_CHECKING, cast

import anyio
import pytest
import rich.console

from pivot import run_history, types
from pivot.engine import agent_rpc, rpc_wire, sinks
from pivot.engine.agent_rpc import AgentRpcHandler, AgentRpcSource, EventBuffer
from pivot.engine.engine import Engine
from pivot.engine.types import (
    EngineDiagnostic,
    EngineState,
    EngineStateChanged,
    InputEvent,
    InstancesRemoved,
    LogLine,
    OutputChangeSummary,
    OutputEvent,
    PipelineReloaded,
    SinkState,
    SinkStateChanged,
    StageCompleted,
    StageExecutionState,
    StagesExpanded,
    StageStarted,
    StageStateChanged,
)
from pivot.types import ChangeType, CodeChange, StageExplanation, StageStatus

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet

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
_UNBOUND_SOCKET = pathlib.Path("agent.sock")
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
    version = rpc_wire.MAX_VERSION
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
    """A poll from the buffer's version gets no event, at that version."""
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

    replies = [await _helper_poll(source, since) for since in (rpc_wire.MAX_VERSION, first)]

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


# A version wrap inside the buffer: with `rpc_wire.MAX_VERSION` at 1,500 and 1,700 events
# stored, the buffer keeps the newest 1,000, at versions 701 to 1,500 and then 1 to 200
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
    monkeypatch.setattr(rpc_wire, "MAX_VERSION", _WRAP_MAX_VERSION)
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

    assert rpc_wire._LONGEST_EVENT_TYPE in names, f"{rpc_wire._LONGEST_EVENT_TYPE} is no type"
    assert len(rpc_wire._LONGEST_EVENT_TYPE) == max(len(name) for name in names), (
        f"a type is longer than {rpc_wire._LONGEST_EVENT_TYPE}: {sorted(names, key=len)[-1]}"
    )
    run_id = run_history.generate_run_id()
    assert len(run_id) == rpc_wire._RUN_ID_LENGTH, (
        f"the run id {run_id} is not {rpc_wire._RUN_ID_LENGTH} characters"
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
