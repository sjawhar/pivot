"""The stage log writes a long stage line in linear time.

Rich's default highlighter takes time in the square of a run of word characters, so one long word
in a stage's output stopped the TUI for minutes; the log writes with no highlighter. Its log-level
pattern took time in the square of a long run of spaces; its timestamp run is possessive. Rich's
markup escape and markup parse take time in the square of a run of backslashes, and its line wrap
in the square of a run of whitespace that does not end the line: ``display.escape_markup``, which
every stage line passes before the log writes it, escapes in linear time and puts linear forms of
Rich's two patterns in their place. The search highlight, the log-level colours and the
timestamps come from the log's own markup and stay. A stdout line that ends with a run of
backslashes shows as at 0.12.8.

Each test runs ``StageLogPanel`` in a headless Textual app, through the calls the app makes: a
line that arrives (``add_log``), a stage the person selects (``set_stage``) and a search
(``apply_search``).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, override

import pytest
import textual.app

from pivot_tui.types import LogEntry, StageInfo
from pivot_tui.widgets.logs import StageLogPanel

if TYPE_CHECKING:
    from textual.pilot import Pilot

# One word of 200,000 characters, a run of 200,000 spaces with no log level and a run of 200,000
# backslashes: the 0.12.8 log took minutes to write the first and about twenty minutes to write
# the second, and Rich's markup escape and parse took time in the square of the third.
_LONG = "a" * 200_000
_SPACES = " " * 200_000 + "x"
_BACKSLASHES = "\\" * 200_000 + "x"
# The halves of a searched line. A run of spaces or backslashes ends with a letter: Rich cuts the
# whitespace that ends a line past the log's width, and a run that does not end the line is the
# one whose search took Rich time in the square of its length.
_LONG_RUNS = [
    pytest.param("a" * 100_000, id="word"),
    pytest.param(" " * 100_000 + "x", id="spaces"),
    pytest.param("\\" * 100_000 + "x", id="backslashes"),
]
_SECONDS = 1.0
_TIMESTAMP = 1_700_000_000.0
# The timestamp the log shows before a line, in local time.
_STAMP = time.strftime("[%H:%M:%S]", time.localtime(_TIMESTAMP))


class _LogApp(textual.app.App[None]):
    """A headless app that holds the stage log alone."""

    @override
    def compose(self) -> textual.app.ComposeResult:
        yield StageLogPanel()


def _helper_segments(panel: StageLogPanel, text: str) -> list[tuple[str, str]] | None:
    """The text and style of each segment of the line the log shows as ``text``, or None."""
    for strip in panel.lines:
        if strip.text == text:
            return [(segment.text, str(segment.style)) for segment in strip]
    return None


async def _helper_seconds_until_shown(pilot: Pilot[None], panel: StageLogPanel, text: str) -> float:
    """Seconds from now until the log shows a line whose text is ``text``.

    A write that holds the event loop delays the next check until it ends, so the time counts it.
    """
    start = time.perf_counter()
    while _helper_segments(panel, text) is None and time.perf_counter() - start < 30:
        await pilot.pause(0.01)
    return time.perf_counter() - start


@pytest.mark.parametrize(
    ("line", "is_stderr", "expected"),
    [
        pytest.param(_LONG, False, [(_STAMP, "dim"), (f" {_LONG}", "none")], id="word-stdout"),
        pytest.param(
            _LONG, True, [(_STAMP, "dim"), (" ", "none"), (_LONG, "red")], id="word-stderr"
        ),
        pytest.param(_SPACES, False, [(_STAMP, "dim"), (f" {_SPACES}", "none")], id="spaces"),
        pytest.param(
            _BACKSLASHES,
            False,
            [(_STAMP, "dim"), (f" {_BACKSLASHES}", "none")],
            id="backslashes",
        ),
    ],
)
async def test_a_long_line_that_arrives_shows_whole_in_under_a_second(
    line: str, is_stderr: bool, expected: list[tuple[str, str]]
) -> None:
    """The line shows whole with its timestamp, and in red when the stage wrote it to stderr."""
    app = _LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(StageLogPanel)

        start = time.perf_counter()
        panel.add_log(line, is_stderr, _TIMESTAMP)
        await pilot.pause()
        seconds = time.perf_counter() - start

        shown = _helper_segments(panel, f"{_STAMP} {line}")
    assert shown == expected, "the line shows whole, in its stream's style"
    assert seconds < _SECONDS, f"the line took {seconds:.2f} s"


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(_LONG, id="word"),
        pytest.param(_SPACES, id="spaces"),
        pytest.param(_BACKSLASHES, id="backslashes"),
    ],
)
async def test_a_selected_stage_with_a_long_line_shows_in_under_a_second(line: str) -> None:
    stage = StageInfo("demo/s1", 1, 1)
    stage.logs.append(LogEntry(line, False, _TIMESTAMP))
    app = _LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(StageLogPanel)

        panel.set_stage(stage)
        seconds = await _helper_seconds_until_shown(pilot, panel, f"{_STAMP} {line}")

        shown = _helper_segments(panel, f"{_STAMP} {line}")
    assert shown == [(_STAMP, "dim"), (f" {line}", "none")], "the stage's line shows whole"
    assert seconds < _SECONDS, f"the stage's log took {seconds:.2f} s"


@pytest.mark.parametrize("half", _LONG_RUNS)
async def test_a_search_over_a_long_line_draws_in_under_a_second_and_keeps_its_highlight(
    half: str,
) -> None:
    long_line = f"{half}needle{half}"
    app = _LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(StageLogPanel)
        panel.add_log("x needle y", False, _TIMESTAMP)
        panel.add_log("no match here", False, _TIMESTAMP)
        panel.add_log(long_line, False, _TIMESTAMP)
        await pilot.pause()

        start = time.perf_counter()
        panel.apply_search("needle")
        await pilot.pause()
        seconds = time.perf_counter() - start

        current = _helper_segments(panel, f"{_STAMP} x needle y")
        other = _helper_segments(panel, f"{_STAMP} {long_line}")
        match_count = panel.match_count

    assert seconds < _SECONDS, f"the search took {seconds:.2f} s"
    assert match_count == "1/2", match_count
    assert current == [
        (_STAMP, "dim"),
        (" ", "none"),
        ("x ", "on dark_blue"),
        ("needle", "bold yellow on dark_blue"),
        (" y", "on dark_blue"),
    ], current
    expected = [(_STAMP, "dim"), (f" {half}", "none"), ("needle", "bold yellow"), (half, "none")]
    assert other == expected, "the long line shows whole, its match in the search highlight"


@pytest.mark.parametrize(
    ("line", "colour"),
    [
        pytest.param("ERROR: step 3 failed at /data/x.csv", "red", id="error-path"),
        pytest.param("WARNING: step 3 slow at /data/x.csv", "yellow", id="warning-path"),
        pytest.param("ERROR: x", "red", id="error"),
        pytest.param("[DEBUG] x", "dim", id="bracketed-debug"),
        pytest.param("2024-01-01 10:00:00 WARNING x", "yellow", id="timestamped-warning"),
    ],
)
async def test_a_short_line_keeps_its_timestamp_and_level_colour(line: str, colour: str) -> None:
    """The timestamp is dim and the line takes its level's colour, with no colour of its own on
    a number, a path or a timestamp in it."""
    app = _LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(StageLogPanel)

        panel.add_log(line, False, _TIMESTAMP)
        await pilot.pause()

        shown = _helper_segments(panel, f"{_STAMP} {line}")
    assert shown == [(_STAMP, "dim"), (" ", "none"), (line, colour)], shown


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # 0.12.8's text, shown with Rich's own escape: no tag follows a stdout line with no log
        # level, so the backslash the escape adds after a single trailing one shows, and a
        # longer run shows as it is
        pytest.param("x\\", "x\\\\", id="one-backslash"),
        pytest.param("x\\\\", "x\\\\", id="two-backslashes"),
        pytest.param("x\\\\\\", "x\\\\\\", id="three-backslashes"),
    ],
)
async def test_a_line_that_ends_with_backslashes_shows_as_in_0_12_8(
    line: str, expected: str
) -> None:
    app = _LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(StageLogPanel)

        panel.add_log(line, False, _TIMESTAMP)
        await pilot.pause()

        shown = [strip.text for strip in panel.lines]
    assert f"{_STAMP} {expected}" in shown, f"{expected!r} not shown as in 0.12.8: {shown!r}"
