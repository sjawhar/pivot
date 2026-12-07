"""The stage log shows a stage's line and name as given, and the style after it applies.

Each character of the text shows, none added or dropped and none read as a tag or as an emoji
code, and the log's own styles stay: the dim timestamp, the line's level or stderr colour, and a
search's highlight. Each path that writes a line runs the rows of ``markup_rows`` at the places
where it puts the text: at the end of a line with no level (``out <text>``), before the closing
style of a line with a level (``WARNING: <text>``) or of a line on stderr (``err <text>``), and,
in a search, before, as, and after the match. The message of a stage with no log yet runs the
names of ``markup_rows.RICH_NAMES``.

Each test runs ``StageLogPanel`` in a headless Textual app, through the calls the app makes: a
line that arrives (``add_log``), a stage the person selects (``set_stage``), a search
(``apply_search``) and its next match (``next_match``), and reads back the segments of each line
the log shows, as ``test_logs_long_lines`` does.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import pytest

import markup_rows
import pivot_tui_test_helpers
from pivot_tui.types import LogEntry, StageInfo
from pivot_tui.widgets import logs

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from textual.pilot import Pilot


async def _helper_arrive(
    pilot: Pilot[None], panel: logs.StageLogPanel, *, line: str, is_stderr: bool
) -> None:
    """The log's stage writes ``line``."""
    panel.add_log(line, is_stderr, pivot_tui_test_helpers.LOG_TIMESTAMP)
    await pilot.pause()


async def _helper_select(
    pilot: Pilot[None], panel: logs.StageLogPanel, *, line: str, is_stderr: bool
) -> None:
    """The person selects a stage whose log holds ``line``."""
    stage = StageInfo("demo/s1", 1, 1)
    stage.logs.append(LogEntry(line, is_stderr, pivot_tui_test_helpers.LOG_TIMESTAMP))
    panel.set_stage(stage)
    await pilot.pause()


async def _helper_redraw(
    pilot: Pilot[None], panel: logs.StageLogPanel, *, line: str, is_stderr: bool
) -> None:
    """Redraw a stored line through the panel's search route, then clear the search."""
    panel.add_log(line, is_stderr, pivot_tui_test_helpers.LOG_TIMESTAMP)
    panel.apply_search("zzz")
    await pilot.pause()
    panel.apply_search("")
    await pilot.pause()


async def _helper_select_with_no_log(
    pilot: Pilot[None], panel: logs.StageLogPanel, *, name: str
) -> None:
    """The person selects the stage ``name``, which is ready to run and has no log yet."""
    panel.set_stage(StageInfo(name, 1, 1))
    await pilot.pause()


@dataclasses.dataclass(frozen=True)
class _Shape:
    """A shape of line a stage writes: its line for a text, whether it writes it to stderr, and
    the segments the log must show after the timestamp for a line that shows as ``line(shown)``."""

    line: Callable[[str], str]
    is_stderr: bool
    segments: Callable[[str], list[tuple[str, str]]]


# A line with no level, which the log shows in no colour: the text ends it
_PLAIN = _Shape(lambda text: f"out {text}", False, lambda shown: [(f" out {shown}", "none")])
# A line with a level, in the level's colour, which closes after the text
_LEVEL = _Shape(
    lambda text: f"WARNING: {text}",
    False,
    lambda shown: [(" ", "none"), (f"WARNING: {shown}", "yellow")],
)
# A line on stderr with no level, in red, which closes after the text
_STDERR = _Shape(
    lambda text: f"err {text}", True, lambda shown: [(" ", "none"), (f"err {shown}", "red")]
)


@dataclasses.dataclass(frozen=True)
class _Surface:
    """A path that writes a stage's line to the log, and the shape of line it writes at each
    place: it runs each row at the first of the row's places it has."""

    write: Callable[..., Awaitable[None]]
    shapes: dict[str, _Shape]


_SURFACES = {
    "arriving-stdout": _Surface(_helper_arrive, {"end": _PLAIN}),
    "arriving-level": _Surface(_helper_arrive, {"close": _LEVEL}),
    "arriving-stderr": _Surface(_helper_arrive, {"close": _STDERR}),
    "selected": _Surface(_helper_select, {"end": _PLAIN, "close": _STDERR}),
    "redrawn": _Surface(_helper_redraw, {"end": _PLAIN, "close": _LEVEL}),
}


def _helper_shapes(surface: _Surface, row: markup_rows.Row) -> list[_Shape]:
    """The shape of line ``surface`` writes ``row``'s text in, the one at the first of the row's
    places the surface has: none when it has none of them."""
    return [surface.shapes[place] for place in row.places if place in surface.shapes][:1]


_LINE_CASES = [
    *(
        pytest.param(
            functools.partial(_helper_select_with_no_log, name=name.text),
            f"No logs yet for {name.shown}",
            [(f"No logs yet for {name.shown}", "dim")],
            id=f"no-logs-yet-{name.row}",
        )
        for name in markup_rows.RICH_NAMES
    ),
    *(
        pytest.param(
            functools.partial(surface.write, line=shape.line(row.text), is_stderr=shape.is_stderr),
            f"{pivot_tui_test_helpers.LOG_STAMP} {shape.line(row.shown)}",
            [(pivot_tui_test_helpers.LOG_STAMP, "dim"), *shape.segments(row.shown)],
            id=f"{surface_id}-{row.row}",
        )
        for surface_id, surface in _SURFACES.items()
        for row in markup_rows.ROWS
        for shape in _helper_shapes(surface, row)
    ),
]


@pytest.mark.parametrize(("write", "shown", "expected"), _LINE_CASES)
async def test_the_log_shows_a_line_as_given(
    write: Callable[[Pilot[None], logs.StageLogPanel], Awaitable[None]],
    shown: str,
    expected: list[tuple[str, str]],
) -> None:
    """The log shows a line whose text is ``shown``, in the segments and styles it must show."""
    app = pivot_tui_test_helpers.LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(logs.StageLogPanel)

        await write(pilot, panel)

        segments = pivot_tui_test_helpers.log_segments(panel, shown)
    assert segments == expected, "the text and the styles after it, as the log shows them"


@dataclasses.dataclass(frozen=True)
class _View:
    """A searched line as the log shows it at one step of the search.

    ``step`` is 0 once the search is made, when the first line that matches is the current match,
    and 1 after the next match. ``words`` are the stage's words before the searched part:
    ``out`` on the line the stage writes to stdout, ``err`` on the one it writes to stderr.
    ``style`` is the style the log shows the line's text in, and ``match`` the match's style.
    """

    step: int
    words: str
    style: str
    match: str


# The two lines a search case writes, each at the two steps
_VIEWS = {
    "current-stdout": _View(0, "out", "on dark_blue", "bold yellow on dark_blue"),
    "other-stderr": _View(0, "err", "red", "bold yellow"),
    "current-stderr": _View(1, "err", "red on yellow", "bold yellow on yellow"),
    "other-stdout": _View(1, "out", "none", "bold yellow"),
}


@dataclasses.dataclass(frozen=True)
class _Piece:
    """The part of a searched line that is the text: the searched part of the line for a text,
    the search, the parts the log shows for a text that shows as the given one (each with
    whether it is the match), and the place of the text in each view."""

    searched: Callable[[str], str]
    query: Callable[[str], str]
    parts: Callable[[str], list[tuple[str, bool]]]
    places: dict[str, str]


_PIECES = {
    # The text right before the match, which the search highlight opens after
    "before": _Piece(
        lambda text: f"{text}def",
        lambda text: "def",
        lambda shown: [(shown, False), ("def", True)],
        dict.fromkeys(_VIEWS, "open"),
    ),
    # The text is the match, whose highlight closes right after it
    "match": _Piece(
        lambda text: f"{text} end",
        lambda text: text,
        lambda shown: [(shown, True), (" end", False)],
        dict.fromkeys(_VIEWS, "close"),
    ),
    # The text after the last match: the line's own style closes after it, and nothing follows it
    # on a line with no style of its own
    "after": _Piece(
        lambda text: f"def{text}",
        lambda text: "def",
        lambda shown: [("def", True), (shown, False)],
        {**dict.fromkeys(_VIEWS, "close"), "other-stdout": "end"},
    ),
}


def _helper_views(piece: _Piece, row: markup_rows.Row) -> list[_View]:
    """The views of ``piece`` in which ``row``'s text stands at one of the row's places."""
    return [view for view_id, view in _VIEWS.items() if piece.places[view_id] in row.places]


def _helper_view(piece: _Piece, view: _View, shown: str) -> tuple[str, list[tuple[str, str]]]:
    """The text of the line ``view`` shows for a text that shows as ``shown``, and the segments the
    log must show for it."""
    parts = [(f"{view.words} ", False), *piece.parts(shown)]
    return (
        f"{pivot_tui_test_helpers.LOG_STAMP} {view.words} {piece.searched(shown)}",
        [
            (pivot_tui_test_helpers.LOG_STAMP, "dim"),
            *markup_rows.merged(
                [(" ", "none")]
                + [(text, view.match if is_match else view.style) for text, is_match in parts]
            ),
        ],
    )


# Each row at each piece where it has a place, and whose text is a search: an empty search is no
# search, so the empty text is no match
_SEARCH_CASES = [
    pytest.param(
        [(f"out {piece.searched(row.text)}", False), (f"err {piece.searched(row.text)}", True)],
        piece.query(row.text),
        [
            [
                _helper_view(piece, view, row.shown)
                for view in _helper_views(piece, row)
                if view.step == step
            ]
            for step in (0, 1)
        ],
        id=f"{piece_id}-{row.row}",
    )
    for piece_id, piece in _PIECES.items()
    for row in markup_rows.ROWS
    if _helper_views(piece, row) and piece.query(row.text)
]


@pytest.mark.parametrize(("lines", "query", "steps"), _SEARCH_CASES)
async def test_a_search_shows_a_line_as_given(
    lines: list[tuple[str, bool]],
    query: str,
    steps: list[list[tuple[str, list[tuple[str, str]]]]],
) -> None:
    """A search shows each matching line with its text as given, the match highlighted, and the
    current match on its background, at the search and at the next match; the write raises
    nothing."""
    app = pivot_tui_test_helpers.LogApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        panel = app.query_one(logs.StageLogPanel)
        for line, is_stderr in lines:
            panel.add_log(line, is_stderr, pivot_tui_test_helpers.LOG_TIMESTAMP)
        await pilot.pause()

        panel.apply_search(query)
        await pilot.pause()
        searched = [pivot_tui_test_helpers.log_segments(panel, text) for text, _ in steps[0]]
        panel.next_match()
        await pilot.pause()
        moved = [pivot_tui_test_helpers.log_segments(panel, text) for text, _ in steps[1]]

    assert [searched, moved] == [[segments for _, segments in step] for step in steps], (
        "each line's text and styles at the search, then at the next match"
    )
