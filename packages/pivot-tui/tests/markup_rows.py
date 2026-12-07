r"""The texts pivot-tui's markup tests run, and the text each reader must show for each.

A row is a text a stage, a user, a server or a data file can give, the text the TUI must show
for it, and the places it stands at: ``end`` (nothing after it), ``close`` (a style closes right
after it), ``open`` (a styled text starts right after it) and ``inside`` (it is inside a style,
with Pivot's words on both sides). Each character of the text shows, none added or dropped and
none read as a tag or as an emoji code. "As given" is the text after ``display.escape_control``,
which shows each control character as ``\xNN`` text, so rows 19, 20 and 27 show theirs that way,
except that a notification keeps a line break (``Row.notified``).

Rows 22 to 25 are limits of single surfaces: each surface test takes its own.
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

EACH = ("end", "close", "open", "inside")
BACKSLASHES = "\\" * 200_000


@dataclasses.dataclass(frozen=True)
class Row:
    """A text, the text the TUI must show for it, and the places it stands at."""

    row: str
    text: str
    shown: str
    places: tuple[str, ...]
    # The text a notification shows, where it is not ``shown``: a notification keeps each line
    # break of a server's text
    kept_lines: str | None = None

    @property
    def notified(self) -> str:
        """The text a notification must show for the row."""
        return self.shown if self.kept_lines is None else self.kept_lines


# A row runs at each place, or at the places it names. Row 13 is the text before a search match
# ``def``, which the open place's styled text stands for.
ROWS = [
    Row("1", "", "", EACH),
    Row("2", "x", "x", EACH),
    Row("3", "x\\", "x\\", ("end",)),
    Row("4", "x\\", "x\\", ("close",)),
    Row("5", "x\\\\", "x\\\\", ("end",)),
    Row("6", "x\\\\", "x\\\\", ("close",)),
    Row("7", "x\\\\\\", "x\\\\\\", ("close",)),
    Row("8", "a\\b", "a\\b", EACH),
    Row("9", "[bold]x", "[bold]x", EACH),
    Row("10", "\\[bold]", "\\[bold]", EACH),
    Row("11", BACKSLASHES, BACKSLASHES, ("close",)),
    Row("12", "x\\", "x\\", ("open",)),
    Row("13", "abc\\\\\\", "abc\\\\\\", ("open",)),
    Row("14", "a[A]b", "a[A]b", EACH),
    Row("15", "[ERROR] boom", "[ERROR] boom", EACH),
    Row("16", "x[a", "x[a", ("close",)),
    Row("17", "a\\[b", "a\\[b", EACH),
    Row("18", ":smile: ok", ":smile: ok", EACH),
    Row("19", "a\tb", "a\\x09b", EACH),
    Row("20", "a\x1b[31mb", "a\\x1b[31mb", ("close",)),
    Row("21", "a[/]b", "a[/]b", EACH),
    Row("26", "$v ${v} $$", "$v ${v} $$", EACH),
    Row("27", "a\nb", "a\\x0ab", EACH, kept_lines="a\nb"),
]
BY_NUMBER = {row.row: row for row in ROWS}

# The rows that run where the text ends what its reader shows, as in a window title, a
# notification and a data-diff cell: each row at the end, and rows 11, 16 and 20, which run
# there as well as before a closing style
AT_THE_END = [row for row in ROWS if "end" in row.places or row.row in {"11", "16", "20"}]

# A stage, template or instance name holds only letters, digits and ``_ @ . / -``
NAME = Row("name", "demo/a-b_c@x.y", "demo/a-b_c@x.y", EACH)
# The names a Rich place runs: the empty name, ``x``, a real name, and two texts no name can hold,
# which Rich's markup reads as an escape and as an emoji code
RICH_NAMES = [BY_NUMBER["1"], BY_NUMBER["2"], NAME, BY_NUMBER["17"], BY_NUMBER["18"]]
# The names a Textual place runs: the first three, and a text no name can hold, which Textual's
# markup reads as a tag
TEXTUAL_NAMES = [BY_NUMBER["1"], BY_NUMBER["2"], NAME, BY_NUMBER["14"]]


@dataclasses.dataclass(frozen=True)
class Limit:
    """A text at a limit of one surface, and the text the surface must show for it, after the
    surface's own cut or pad."""

    case: str
    text: str
    shown: str


# Row 22: a history reason that ends with a backslash after the history screen cuts it to its
# first 20 characters: 19 characters, 20, and 21 whose 20th is the backslash
HISTORY_REASONS = [
    Limit("22-19", "r" * 18 + "\\", "r" * 18 + "\\"),
    Limit("22-20", "r" * 19 + "\\", "r" * 19 + "\\"),
    Limit("22-21", "r" * 19 + "\\z", "r" * 19 + "\\"),
]
# Row 23: an input-diff key that ends with a backslash, of 24, 25 and 26 characters, which the
# panel pads to 25 characters before the row's hash or value text
INPUT_DIFF_KEYS = [
    Limit("23-24", "k" * 23 + "\\", "k" * 23 + "\\ "),
    Limit("23-25", "k" * 24 + "\\", "k" * 24 + "\\"),
    Limit("23-26", "k" * 25 + "\\", "k" * 25 + "\\"),
]
# Row 24: a value that is absent, which a diff panel shows in words of its own: the old value of
# an added parameter and a hash that is None show ``NONE_SHOWN``, the new value of a deleted
# parameter ``DELETED_SHOWN``
NONE_SHOWN = "(none)"
DELETED_SHOWN = "(deleted)"
# Row 25: a server's error text that is empty: the notification shows its own words and nothing
# after them
EMPTY_SERVER_TEXT = Limit("25", "", "")


def merged[S](runs: Iterable[tuple[str, S]]) -> list[tuple[str, S]]:
    """``runs`` of text and style with each empty run left out and adjacent runs of one style
    joined, so two drawings of the same characters in the same styles read the same however
    they cut their runs."""
    shown = [run for run in runs if run[0]]
    return [
        ("".join(text for text, _ in group), style)
        for style, group in itertools.groupby(shown, key=lambda run: run[1])
    ]
