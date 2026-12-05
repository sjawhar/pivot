"""The console sinks print a stage's or a user's text in time linear in its length.

Rich's default highlighter takes time in the square of a run of word characters, so one long word
in a failed stage's reason or in its output took minutes to print: that text prints with no
highlighter. Rich's markup escape and markup parse take time in the square of a run of
backslashes, and its line wrap in the square of a run of whitespace that does not end the line:
``display.escape_markup``, which every such text passes before it prints, escapes in linear time
and puts linear forms of Rich's two patterns in their place. Every line keeps the colours its
markup sets, and Pivot's own lines keep the highlighter.

These tests print each text whole but in two cases. Rich drops the whitespace that runs past the
console's width where it wraps a line, so a streamed line of 200,000 spaces before a letter cannot
print whole. And a line that ends with a run of backslashes prints as at 0.12.8: the closing tag
after a failed stage's output line halves a run of two backslashes, and after a run of three
prints one backslash and then itself.

Each test runs on both console sinks, on a console 80 columns wide with Rich's colours and its
default highlighter on, as the CLI makes it (``cli/_run_common.py``).
"""

from __future__ import annotations

import re
import time
import traceback
from io import StringIO

import pytest
from rich.console import Console

from pivot.engine import sinks
from pivot.engine.types import (
    EngineDiagnostic,
    InstancesRemoved,
    LogLine,
    OutputEvent,
    StageCompleted,
    StagesExpanded,
    StageStarted,
)
from pivot.types import CompletionType, StageStatus

type _SinkType = type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink]

_SINK_TYPES = [
    pytest.param(sinks.StaticConsoleSink, id="static"),
    pytest.param(sinks.LiveConsoleSink, id="live"),
]

# One word of 200,000 characters: the 0.12.8 console took minutes to print it.
_LONG = "a" * 200_000
# A run of 200,000 backslashes and one of 200,000 spaces, each before a letter: Rich's markup
# parse took time in the square of the first, its line wrap in the square of the second.
_BACKSLASHES = "\\" * 200_000 + "x"
_SPACES = " " * 200_000 + "x"
_LONG_TEXTS = [pytest.param(_LONG, id="word"), pytest.param(_BACKSLASHES, id="backslashes")]
# The streamed-line test takes _LONG_TEXTS alone: Rich drops the whitespace where it wraps a
# streamed line of spaces, so that line cannot print whole.
#
# A failed stage's output line of spaces and a streamed line of spaces print in linear time with
# Rich's own line-end pattern too: Rich cuts a line into pieces where it wraps it and searches for
# the line end in one piece at a time, and no piece of these two holds a run of spaces wider than
# the console that does not end the piece. Those cases hold the one-second bound but pass with
# Rich's pattern; the reason case, printed with ``soft_wrap=True`` and so not cut, and
# ``test_rich_finds_the_end_of_a_line_after_a_long_run_of_spaces_in_linear_time`` fail with it.
_WHOLE_TEXTS = [*_LONG_TEXTS, pytest.param(_SPACES, id="spaces")]
_SECONDS = 1.0
# A number, a path and a URL: each is a word the default highlighter colours.
_SHORT = "step 3 of /data/x.csv at https://example.com/y"
_STAGE = "demo/s1"
# The report's indent under a stage line, in a run of 1 to 9 stages.
_INDENT = " " * 10
# The user-info of the URLs a reason or a diagnostic names, which the console hides.
_SECRET = "SECRET123"
_TOKEN = "TOKEN456"

_SGR = re.compile(r"\x1b\[[0-9;]*m")


def _helper_reason(message: str) -> str:
    """A failed stage's reason as the worker writes it: the traceback of the stage's exception."""
    try:
        raise RuntimeError(message)
    except RuntimeError:
        return traceback.format_exc()


def _helper_started() -> StageStarted:
    return StageStarted(type="stage_started", seq=0, stage=_STAGE, index=1, total=1, run_id="run-1")


def _helper_completed(status: CompletionType, reason: str) -> StageCompleted:
    return StageCompleted(
        type="stage_completed",
        seq=2,
        stage=_STAGE,
        status=status,
        reason=reason,
        duration_ms=1200.0,
        index=1,
        total=1,
        run_id="run-1",
        input_hash=None,
    )


def _helper_log_line(line: str, *, is_stderr: bool = False) -> LogLine:
    return LogLine(type="log_line", seq=1, stage=_STAGE, line=line, is_stderr=is_stderr)


def _helper_failed(reason: str, *output: str) -> list[OutputEvent]:
    """A stage that printed ``output`` and then failed with ``reason``."""
    return [
        _helper_started(),
        *(_helper_log_line(line) for line in output),
        _helper_completed(StageStatus.FAILED, reason),
    ]


def _helper_ran(*output: str) -> list[OutputEvent]:
    """A stage that printed ``output`` and ran."""
    return [
        _helper_started(),
        *(_helper_log_line(line) for line in output),
        _helper_completed(StageStatus.RAN, ""),
    ]


def _helper_streamed(line: str, *, is_stderr: bool) -> list[OutputEvent]:
    """A running stage's line under ``--show-output``."""
    return [_helper_started(), _helper_log_line(line, is_stderr=is_stderr)]


def _helper_diagnostic(message: str, detail: str) -> list[OutputEvent]:
    return [EngineDiagnostic(type="engine_diagnostic", seq=0, message=message, detail=detail)]


async def _helper_print(
    sink_type: _SinkType, events: list[OutputEvent], *, show_output: bool = False
) -> tuple[str, float]:
    """What the sink prints for ``events`` and the run's report, and the seconds that took."""
    output = StringIO()
    console = Console(
        file=output, force_terminal=False, color_system="standard", no_color=False, width=80
    )
    sink = sink_type(console=console, show_output=show_output)
    start = time.perf_counter()
    try:
        for event in events:
            await sink.handle(event)
    finally:
        await sink.close()
    return output.getvalue(), time.perf_counter() - start


def _helper_plain(printed: str) -> str:
    """``printed`` with no colour and no line break: a folded line joined again."""
    return _SGR.sub("", printed).replace("\n", "")


# =============================================================================
# A stage's or a user's text: in under a second, in Pivot's colours alone
# =============================================================================


@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_short_reason_keeps_its_text_and_colours_and_gets_no_others(
    sink_type: _SinkType,
) -> None:
    """Each line of the traceback prints whole in the reason's dim red, and its line number,
    paths and URL get no colour of their own."""
    reason = _helper_reason(_SHORT)

    printed, _ = await _helper_print(sink_type, _helper_failed(reason))

    lines = printed.split("\n")
    for line in reason.splitlines():
        expected = f"{_INDENT}\x1b[2;31m{line}\x1b[0m"
        assert expected in lines, f"{expected!r} not printed whole in dim red alone: {printed!r}"


@pytest.mark.parametrize("message", _WHOLE_TEXTS)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_long_reason_prints_whole_in_under_a_second(
    sink_type: _SinkType, message: str
) -> None:
    printed, seconds = await _helper_print(sink_type, _helper_failed(_helper_reason(message)))

    assert f"RuntimeError: {message}" in _helper_plain(printed), "the reason prints whole"
    assert seconds < _SECONDS, f"the report took {seconds:.2f} s"


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(
            _helper_failed(_helper_reason(f"cannot reach https://user:{_SECRET}@host/x")),
            [f"{_INDENT}\x1b[2;31mRuntimeError: cannot reach https://***@host/x\x1b[0m"],
            id="reason",
        ),
        pytest.param(
            _helper_diagnostic(
                f"cannot reach https://user:{_SECRET}@host/x", f"via https://{_TOKEN}@host/r.git"
            ),
            [
                "\x1b[1;33m⚠ Engine diagnostic:\x1b[0m cannot reach https://***@host/x",
                "  \x1b[2mvia https://***@host/r.git\x1b[0m",
            ],
            id="diagnostic",
        ),
    ],
)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_reason_or_diagnostic_hides_url_credentials(
    sink_type: _SinkType, events: list[OutputEvent], expected: list[str]
) -> None:
    printed, _ = await _helper_print(sink_type, events)

    lines = printed.split("\n")
    for line in expected:
        assert line in lines, printed
    assert _SECRET not in printed, printed
    assert _TOKEN not in printed, printed


@pytest.mark.parametrize("line", _LONG_TEXTS)
@pytest.mark.parametrize(
    "is_stderr", [pytest.param(False, id="stdout"), pytest.param(True, id="stderr")]
)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_long_streamed_line_prints_whole_in_under_a_second(
    sink_type: _SinkType, is_stderr: bool, line: str
) -> None:
    printed, seconds = await _helper_print(
        sink_type, _helper_streamed(line, is_stderr=is_stderr), show_output=True
    )

    assert f"[{_STAGE}] {line}" in _helper_plain(printed), "the line prints whole"
    assert seconds < _SECONDS, f"the line took {seconds:.2f} s"


@pytest.mark.parametrize(
    "is_stderr", [pytest.param(False, id="stdout"), pytest.param(True, id="stderr")]
)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_long_streamed_run_of_spaces_prints_in_under_a_second(
    sink_type: _SinkType, is_stderr: bool
) -> None:
    """Rich wraps the line at its spaces and drops the whitespace where it wraps the line, so the
    line cannot print whole: its stage prints, then its last character, in under a second."""
    printed, seconds = await _helper_print(
        sink_type, _helper_streamed(_SPACES, is_stderr=is_stderr), show_output=True
    )

    plain = _helper_plain(printed)
    assert plain.startswith(f"[{_STAGE}]"), f"the line starts with its stage: {plain[:100]!r}"
    assert plain.endswith("x"), f"the line ends with its last character: {plain[-100:]!r}"
    assert seconds < _SECONDS, f"the line took {seconds:.2f} s"


@pytest.mark.parametrize("line", _WHOLE_TEXTS)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_failed_stages_long_output_line_prints_whole_in_under_a_second(
    sink_type: _SinkType, line: str
) -> None:
    events = _helper_failed(_helper_reason("boom"), line)

    printed, seconds = await _helper_print(sink_type, events)

    assert f"{_INDENT}{line}" in _helper_plain(printed), "the output line prints whole"
    assert seconds < _SECONDS, f"the report took {seconds:.2f} s"


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(_helper_ran(f"WARNING: {_LONG}"), f"WARNING: {_LONG}", id="warning"),
        pytest.param(
            _helper_diagnostic(_LONG, ""), f"Engine diagnostic: {_LONG}", id="diagnostic-message"
        ),
        pytest.param(_helper_diagnostic("slow", _LONG), f"  {_LONG}", id="diagnostic-detail"),
    ],
)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_long_warning_or_diagnostic_prints_whole_in_under_a_second(
    sink_type: _SinkType, events: list[OutputEvent], expected: str
) -> None:
    printed, seconds = await _helper_print(sink_type, events)

    assert expected in _helper_plain(printed), "the line prints whole"
    assert seconds < _SECONDS, f"printing took {seconds:.2f} s"


@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_pivots_own_lines_keep_the_highlighter(sink_type: _SinkType) -> None:
    """The stage lines, the expansion line, the removal line and the count of warnings left out
    print as in 0.12.8, the highlighter's colours of their numbers included."""
    events: list[OutputEvent] = [
        StagesExpanded(
            type="stages_expanded",
            template="demo/cut",
            stages=["demo/cut@1", "demo/cut@2"],
            removed=["demo/cut@0"],
        ),
        InstancesRemoved(type="instances_removed", stage="demo/old", removed=["demo/old@1"]),
        StageStarted(type="stage_started", seq=0, stage="demo/s1", index=1, total=4, run_id="r"),
        # One distinct warning more than the report shows
        *(_helper_log_line(f"WARNING: check {n}") for n in range(51)),
    ]
    statuses: list[CompletionType] = [
        StageStatus.RAN,
        StageStatus.CACHED,
        StageStatus.BLOCKED,
        StageStatus.BLOCKED,
    ]
    for index, status in enumerate(statuses, start=1):
        events.append(
            StageCompleted(
                type="stage_completed",
                seq=index,
                stage=f"demo/s{index}",
                status=status,
                reason="",
                duration_ms=1200.0,
                index=index,
                total=4,
                run_id="r",
                input_hash=None,
            )
        )

    printed, _ = await _helper_print(sink_type, events)

    lines = printed.split("\n")
    expected = [
        "demo/cut: expanded into \x1b[1;36m2\x1b[0m stages; removed demo/cut@\x1b[1;36m0\x1b[0m, "
        + "whose key left the plan",
        "demo/old: no longer mapped; removed demo/old@\x1b[1;36m1\x1b[0m",
        "  \x1b[1m[\x1b[0m\x1b[1;36m1\x1b[0m/\x1b[1;36m4\x1b[0m\x1b[1m]\x1b[0m \x1b[32m✓\x1b[0m "
        + "\x1b[1mdemo/s1\x1b[0m \x1b[32mdone\x1b[0m \x1b[1;36m1.\x1b[0m2s",
        "\x1b[2m  \x1b[0m\x1b[1;2m[\x1b[0m\x1b[1;2;36m2\x1b[0m\x1b[2m/\x1b[0m\x1b[1;2;36m4\x1b[0m"
        + "\x1b[1;2m]\x1b[0m\x1b[2m \x1b[0m\x1b[2;33m○\x1b[0m\x1b[2m demo/s2 \x1b[0m"
        + "\x1b[2;33mcached\x1b[0m",
        "\x1b[2m  \x1b[0m\x1b[1;2m[\x1b[0m\x1b[1;2;36m3\x1b[0m\x1b[2m–\x1b[0m\x1b[1;2;36m4\x1b[0m"
        + "\x1b[2m/\x1b[0m\x1b[1;2;36m4\x1b[0m\x1b[1;2m]\x1b[0m\x1b[2m ○ \x1b[0m\x1b[1;2;36m2\x1b[0m"
        + "\x1b[2m blocked\x1b[0m",
        f"{_INDENT}\x1b[33m… \x1b[0m\x1b[1;33m1\x1b[0m\x1b[33m more warnings \x1b[0m"
        + "\x1b[1;33m(\x1b[0m\x1b[33mrun with --show-output\x1b[0m\x1b[1;33m)\x1b[0m",
    ]
    for line in expected:
        assert line in lines, f"{line!r} not printed as in 0.12.8: {printed!r}"


# =============================================================================
# The colours of Pivot's markup around a stage's text
# =============================================================================


@pytest.mark.parametrize(
    ("events", "show_output", "expected"),
    [
        pytest.param(
            _helper_failed(_helper_reason("boom"), _SHORT),
            False,
            [f"{_INDENT}\x1b[2m{_SHORT}\x1b[0m"],
            id="failed-stage-output",
        ),
        pytest.param(
            _helper_ran(f"WARNING: {_SHORT}"),
            False,
            [f"{_INDENT}\x1b[33mWARNING: {_SHORT}\x1b[0m"],
            id="warning",
        ),
        pytest.param(
            _helper_streamed(_SHORT, is_stderr=False),
            True,
            [f"\x1b[2m[{_STAGE}] {_SHORT}\x1b[0m"],
            id="streamed-stdout",
        ),
        pytest.param(
            _helper_streamed(_SHORT, is_stderr=True),
            True,
            [f"\x1b[2;31m[{_STAGE}] {_SHORT}\x1b[0m"],
            id="streamed-stderr",
        ),
        pytest.param(
            _helper_diagnostic(_SHORT, _SHORT),
            False,
            [f"\x1b[1;33m⚠ Engine diagnostic:\x1b[0m {_SHORT}", f"  \x1b[2m{_SHORT}\x1b[0m"],
            id="diagnostic",
        ),
    ],
)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_stage_line_keeps_pivots_colours_and_gets_no_others(
    sink_type: _SinkType, events: list[OutputEvent], show_output: bool, expected: list[str]
) -> None:
    printed, _ = await _helper_print(sink_type, events, show_output=show_output)

    lines = printed.split("\n")
    for line in expected:
        assert line in lines, f"{line!r} not printed in Pivot's colours alone: {printed!r}"


# =============================================================================
# A line that ends with a run of backslashes: the text 0.12.8 printed
# =============================================================================


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # 0.12.8's text, printed with Rich's own escape: the closing tag after the line halves a
        # trailing run of 2 backslashes, and after a run of 3 prints one backslash and the tag
        pytest.param("x\\", "x\\", id="one-backslash"),
        pytest.param("x\\\\", "x\\", id="two-backslashes"),
        pytest.param("x\\\\\\", "x\\[/dim]", id="three-backslashes"),
    ],
)
@pytest.mark.parametrize("sink_type", _SINK_TYPES)
async def test_a_failed_stages_output_line_that_ends_with_backslashes_prints_as_in_0_12_8(
    sink_type: _SinkType, line: str, expected: str
) -> None:
    printed, _ = await _helper_print(sink_type, _helper_failed(_helper_reason("boom"), line))

    shown = [_helper_plain(row) for row in printed.split("\n")]
    assert f"{_INDENT}{expected}" in shown, f"{expected!r} not printed as in 0.12.8: {printed!r}"
