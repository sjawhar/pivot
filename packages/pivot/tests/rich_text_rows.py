from __future__ import annotations

import dataclasses
import io
import itertools
import re
from typing import TYPE_CHECKING

import rich.console

if TYPE_CHECKING:
    from collections.abc import Iterable

EACH = ("end", "close", "open", "inside")
BACKSLASHES = "\\" * 200_000

# The SGR parameters before a styled run; "0" ends the style.
_SGR = re.compile(r"\x1b\[([0-9;]*)m")


@dataclasses.dataclass(frozen=True)
class Row:
    """A text, the text the console must show for it, and the places it stands at."""

    row: str
    text: str
    shown: str
    places: tuple[str, ...]


# Row 13 precedes a search match. Rows 19, 20 and 27 show controls as visible escapes.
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
    Row("27", "a\nb", "a\\x0ab", EACH),
]


def merged(runs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Drop empty runs and join adjacent runs of the same style."""
    shown = [run for run in runs if run[0]]
    return [
        ("".join(text for text, _ in group), style)
        for style, group in itertools.groupby(shown, key=lambda run: run[1])
    ]


def runs(printed: str) -> list[tuple[str, str]]:
    """Decode printed SGR runs with every line break removed, so folded and separate lines read
    as one sequence, and join adjacent runs of the same style."""
    pieces = _SGR.split(printed.replace("\n", ""))
    styles = ["", *("" if parameters == "0" else parameters for parameters in pieces[1::2])]
    return merged(zip(pieces[0::2], styles, strict=True))


def printed(renderable: rich.console.RenderableType) -> str:
    """Render with an 80-column console, Rich colours and no highlighter."""
    output = io.StringIO()
    console = rich.console.Console(
        file=output, force_terminal=False, color_system="standard", no_color=False, width=80
    )
    console.print(renderable, highlight=False)
    return output.getvalue()
