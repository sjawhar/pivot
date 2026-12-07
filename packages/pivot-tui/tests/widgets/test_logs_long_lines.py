"""The stage log writes a long stage line in linear time.

Each long line shows whole in under a second, and the search highlight, the log-level colours and
the dim timestamp, which use the log's own styles, stay. The log writes literal ``Text`` with
no Rich highlighter, whose time grows with the square of a run of word characters, and its
log-level pattern reads a run of spaces once. ``pivot.rich_patterns`` keeps Rich's line wrap
linear.

Each test runs ``StageLogPanel`` in a headless Textual app, through the calls the app makes: a
line that arrives (``add_log``), a stage the person selects (``set_stage``) and a search
(``apply_search``).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

import pivot_tui_test_helpers
from pivot_tui.types import LogEntry, StageInfo
from pivot_tui.widgets import logs

if TYPE_CHECKING:
    from textual.pilot import Pilot

# One word of 200,000 characters, a run of 200,000 spaces with no log level and a run of 200,000
# backslashes: runs that the highlighter, a log-level pattern that gives characters back, and Rich's
# own markup parse read in time in their square.
_LONG = "a" * 200_000
_SPACES = " " * 200_000 + "x"
_BACKSLASHES = "\\" * 200_000 + "x"
# The halves of a searched line. A run of spaces or backslashes ends with a letter: Rich cuts the
# whitespace that ends a line past the log's width, and a run that does not end the line is the
# one Rich's own patterns read in time in its square.
_LONG_RUNS = [
    pytest.param("a" * 100_000, id="word"),
    pytest.param(" " * 100_000 + "x", id="spaces"),
    pytest.param("\\" * 100_000 + "x", id="backslashes"),
]
_SECONDS = 1.0


async def _helper_seconds_until_shown(
    pilot: Pilot[None], panel: logs.StageLogPanel, text: str
) -> float:
    """Seconds from now until the log shows a line whose text is ``text``.

    A write that holds the event loop delays the next check until it ends, so the time counts it.
    """
    with pivot_tui_test_helpers.collector_paused():
        start = time.perf_counter()
        while (
            pivot_tui_test_helpers.log_segments(panel, text) is None
            and time.perf_counter() - start < 30
        ):
            await pilot.pause(0.01)
        return time.perf_counter() - start


@pytest.mark.parametrize(
    ("line", "is_stderr", "expected"),
    [
        pytest.param(
            _LONG,
            False,
            [(pivot_tui_test_helpers.LOG_STAMP, "dim"), (f" {_LONG}", "none")],
            id="word-stdout",
        ),
        pytest.param(
            _LONG,
            True,
            [(pivot_tui_test_helpers.LOG_STAMP, "dim"), (" ", "none"), (_LONG, "red")],
            id="word-stderr",
        ),
        pytest.param(
            _SPACES,
            False,
            [(pivot_tui_test_helpers.LOG_STAMP, "dim"), (f" {_SPACES}", "none")],
            id="spaces",
        ),
        pytest.param(
            _BACKSLASHES,
            False,
            [(pivot_tui_test_helpers.LOG_STAMP, "dim"), (f" {_BACKSLASHES}", "none")],
            id="backslashes",
        ),
    ],
)
async def test_a_long_line_that_arrives_shows_whole_in_under_a_second(
    line: str, is_stderr: bool, expected: list[tuple[str, str]]
) -> None:
    """The line shows whole with its timestamp, and in red when the stage wrote it to stderr."""
    app = pivot_tui_test_helpers.LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(logs.StageLogPanel)

        with pivot_tui_test_helpers.collector_paused():
            start = time.perf_counter()
            panel.add_log(line, is_stderr, pivot_tui_test_helpers.LOG_TIMESTAMP)
            await pilot.pause()
            seconds = time.perf_counter() - start

        shown = pivot_tui_test_helpers.log_segments(
            panel, f"{pivot_tui_test_helpers.LOG_STAMP} {line}"
        )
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
    stage.logs.append(LogEntry(line, False, pivot_tui_test_helpers.LOG_TIMESTAMP))
    app = pivot_tui_test_helpers.LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(logs.StageLogPanel)

        panel.set_stage(stage)
        seconds = await _helper_seconds_until_shown(
            pilot, panel, f"{pivot_tui_test_helpers.LOG_STAMP} {line}"
        )

        shown = pivot_tui_test_helpers.log_segments(
            panel, f"{pivot_tui_test_helpers.LOG_STAMP} {line}"
        )
    assert shown == [(pivot_tui_test_helpers.LOG_STAMP, "dim"), (f" {line}", "none")], (
        "the stage's line shows whole"
    )
    assert seconds < _SECONDS, f"the stage's log took {seconds:.2f} s"


@pytest.mark.parametrize("half", _LONG_RUNS)
async def test_a_search_over_a_long_line_draws_in_under_a_second_and_keeps_its_highlight(
    half: str,
) -> None:
    long_line = f"{half}needle{half}"
    app = pivot_tui_test_helpers.LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(logs.StageLogPanel)
        panel.add_log("x needle y", False, pivot_tui_test_helpers.LOG_TIMESTAMP)
        panel.add_log("no match here", False, pivot_tui_test_helpers.LOG_TIMESTAMP)
        panel.add_log(long_line, False, pivot_tui_test_helpers.LOG_TIMESTAMP)
        await pilot.pause()

        with pivot_tui_test_helpers.collector_paused():
            start = time.perf_counter()
            panel.apply_search("needle")
            await pilot.pause()
            seconds = time.perf_counter() - start

        current = pivot_tui_test_helpers.log_segments(
            panel, f"{pivot_tui_test_helpers.LOG_STAMP} x needle y"
        )
        other = pivot_tui_test_helpers.log_segments(
            panel, f"{pivot_tui_test_helpers.LOG_STAMP} {long_line}"
        )
        match_count = panel.match_count

    assert seconds < _SECONDS, f"the search took {seconds:.2f} s"
    assert match_count == "1/2", match_count
    assert current == [
        (pivot_tui_test_helpers.LOG_STAMP, "dim"),
        (" ", "none"),
        ("x ", "on dark_blue"),
        ("needle", "bold yellow on dark_blue"),
        (" y", "on dark_blue"),
    ], current
    expected = [
        (pivot_tui_test_helpers.LOG_STAMP, "dim"),
        (f" {half}", "none"),
        ("needle", "bold yellow"),
        (half, "none"),
    ]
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
    app = pivot_tui_test_helpers.LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(logs.StageLogPanel)

        panel.add_log(line, False, pivot_tui_test_helpers.LOG_TIMESTAMP)
        await pilot.pause()

        shown = pivot_tui_test_helpers.log_segments(
            panel, f"{pivot_tui_test_helpers.LOG_STAMP} {line}"
        )
    assert shown == [(pivot_tui_test_helpers.LOG_STAMP, "dim"), (" ", "none"), (line, colour)], (
        shown
    )
