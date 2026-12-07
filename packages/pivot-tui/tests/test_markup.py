r"""``pivot_tui.markup.content`` shows each value as given in Pivot's own Textual markup.

Each row of ``markup_rows`` runs at each of its places, in a template of Pivot's markup that holds
the value as the variable ``$v``, and each test reads back the text and styles Textual draws for
the content. Each character of the value shows, none added or dropped and none read as a tag or
as a template variable, in the value's style, and Pivot's own parts after it show in theirs.
"""

from __future__ import annotations

import dataclasses
import time

import hypothesis
import pytest
import textual.content
import textual.style
from hypothesis import strategies as st

import markup_rows
import pivot_tui_test_helpers
from pivot import display
from pivot_tui import markup

_SETTINGS = hypothesis.settings(max_examples=500, deadline=None, derandomize=True, database=None)
_SECONDS = 1.0


@dataclasses.dataclass(frozen=True)
class _Place:
    """A place a value stands in Pivot's own Textual markup, and what Textual draws there.

    ``template`` holds the value as the variable ``$v``. Textual draws the runs of ``before``,
    then the value in ``style``, then the runs of ``after``.
    """

    template: str
    before: tuple[tuple[str, str], ...]
    style: str
    after: tuple[tuple[str, str], ...]


_PLACES = {
    # Nothing after the value
    "end": _Place("[bold]Commit[/bold] $v", (("Commit", "bold"), (" ", "")), "", ()),
    # The value's style closes right after it
    "close": _Place("[dim]$v[/dim] ok", (), "dim", ((" ok", ""),)),
    # A styled text starts right after the value
    "open": _Place(
        "before $v[bold yellow]def[/]", (("before ", ""),), "", (("def", "bold yellow"),)
    ),
    # The value is inside the line's style, with Pivot's words on both sides
    "inside": _Place(
        "[yellow]before [bold]$v[/bold] after[/yellow]",
        (("before ", "yellow"),),
        "bold yellow",
        ((" after", "yellow"),),
    ),
}


def _helper_runs(content: textual.content.Content) -> list[tuple[str, textual.style.Style]]:
    """The text Textual draws for ``content``, as runs of text in one style each."""
    return markup_rows.merged(content.render(end=""))


def _helper_expected(shown: str, place: _Place) -> list[tuple[str, textual.style.Style]]:
    """The runs Textual must draw for a value that shows as ``shown`` at ``place``."""
    return markup_rows.merged(
        (text, textual.style.Style.parse(style))
        for text, style in [*place.before, (shown, place.style), *place.after]
    )


@pytest.mark.parametrize(
    ("text", "shown", "place"),
    [
        pytest.param(row.text, row.shown, _PLACES[place], id=f"{row.row}-{place}")
        for row in markup_rows.ROWS
        for place in row.places
    ],
)
def test_content_shows_each_row_as_given(text: str, shown: str, place: _Place) -> None:
    """Each character of the value shows, none added or dropped and none read as a tag or a
    variable, in the value's style, and Pivot's own parts after it show in theirs."""
    content = markup.content(place.template, v=text)

    assert _helper_runs(content) == _helper_expected(shown, place), (
        "the value and the styles after it, as Textual draws them"
    )


@_SETTINGS
@hypothesis.given(text=st.text(st.characters(exclude_characters="\\[")))
def test_content_shows_as_the_escaped_markup_on_every_other_text(text: str) -> None:
    """A text with no backslash and no ``[`` holds no escape and no tag, and shows as its escaped
    markup string shows: the same characters in the same styles."""
    escaped = textual.content.Content.from_markup(f"[dim]{display.escape_markup(text)}[/dim]")

    assert _helper_runs(markup.content("[dim]$v[/dim]", v=text)) == _helper_runs(escaped), (
        f"{text!r} shows otherwise than its escaped markup string"
    )


def test_content_shows_200000_backslashes_in_under_a_second() -> None:
    """200,000 backslashes before a closing style show whole, and the style after them applies."""
    place = _PLACES["close"]

    with pivot_tui_test_helpers.collector_paused():
        start = time.perf_counter()
        runs = _helper_runs(markup.content(place.template, v=markup_rows.BACKSLASHES))
        seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"the content took {seconds:.2f} s"
    assert runs == _helper_expected(markup_rows.BACKSLASHES, place), (
        "the backslashes show whole, and the style after them applies"
    )
