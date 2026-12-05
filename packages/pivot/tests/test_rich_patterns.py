"""Pivot's markup escape, and the patterns of Rich it replaces, take time linear in a text's length.

Rich's markup escape, its markup parse and its line wrap each search with a pattern whose time
grows with the square of a long run of backslashes or of whitespace. ``display.escape_markup``
escapes with a linear pattern of its own and puts ``pivot.rich_patterns``' linear forms in Rich's
place. Each linear form must find exactly what Rich's pattern finds, on lines built from the
pieces that decide a match, and a run of 200,000 characters must take under a second.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import hypothesis
import pytest
import rich.markup
import rich.text
from hypothesis import strategies as st

from pivot import display, rich_patterns

if TYPE_CHECKING:
    from collections.abc import Callable

_SECONDS = 1.0

# rich 14.2.0's patterns, compiled as Rich compiles them: the references the linear forms match
_RICH_TAGS = re.compile(rich_patterns.RICH_TAGS, rich_patterns.RICH_TAGS_FLAGS)
_RICH_TRAILING_WHITESPACE = re.compile(
    rich_patterns.RICH_TRAILING_WHITESPACE, rich_patterns.RICH_TRAILING_WHITESPACE_FLAGS
)

# The pieces that start, end or escape a tag, or start, continue or end a run of whitespace, and
# now and then any character at all
_PIECES = st.sampled_from(
    [
        "[",
        "]",
        " ",
        "\t",
        "\n",
        "\x0b",
        "\x1c",
        "\x85",
        "\xa0",
        "\u2003",
        "\u3000",
        "[bold]",
        "[/]",
        "[/dim red]",
        "[link=x]",
        "[@click]",
        "[#ff0000]",
        "[B]",
        "[a",
        "a",
        "z",
        "7",
        "=",
        "#",
        "/",
        "@",
    ]
)
_LINES = st.lists(
    _PIECES | st.text(alphabet="\\", min_size=1, max_size=6) | st.characters(), max_size=24
).map("".join)
_SETTINGS = hypothesis.settings(max_examples=500, deadline=None, derandomize=True, database=None)
# Lines each differential test reads before the generated ones: runs of backslashes that end the
# line or escape a tag, and whitespace that ends the line or does not
_EXAMPLES = [
    "",
    "\\",
    "\\\\",
    "\\\\\\",
    "x\\",
    "\\[bold]",
    "\\\\[bold]x\\\\\\[/dim red] \\",
    "[@click]\\\\\\[link=x]",
    " \t\xa0",
    "a \n",
    "a \x0b\u3000x ",
]


def _helper_matches(
    pattern: re.Pattern[str], line: str
) -> list[tuple[tuple[int, int], tuple[str | None, ...]]]:
    """The span and the groups of each match of ``pattern`` in ``line``."""
    return [(match.span(), match.groups()) for match in pattern.finditer(line)]


def _helper_span(pattern: re.Pattern[str], line: str) -> tuple[int, int] | None:
    """The span of the first match of ``pattern`` in ``line``, or None."""
    match = pattern.search(line)
    return None if match is None else match.span()


def _helper_with_examples[T: Callable[..., None]](test: T) -> T:
    """``test`` run on each line of ``_EXAMPLES``, then on the generated lines."""
    for line in reversed(_EXAMPLES):
        test = hypothesis.example(line=line)(test)
    return test


# =============================================================================
# The linear forms find what Rich's patterns find
# =============================================================================


@_SETTINGS
@hypothesis.given(line=_LINES)
@_helper_with_examples
def test_the_linear_tag_pattern_finds_each_match_richs_finds(line: str) -> None:
    """Each tag and the run of backslashes before it, with the same span and groups."""
    assert _helper_matches(rich_patterns.LINEAR_TAGS, line) == _helper_matches(_RICH_TAGS, line), (
        f"the tags of {line!r} differ from Rich's"
    )


@_SETTINGS
@hypothesis.given(line=_LINES)
@_helper_with_examples
def test_the_linear_whitespace_pattern_finds_the_line_end_richs_finds(line: str) -> None:
    """The same span of the whitespace that ends the line, or no match where Rich finds none."""
    assert _helper_span(rich_patterns.LINEAR_TRAILING_WHITESPACE, line) == _helper_span(
        _RICH_TRAILING_WHITESPACE, line
    ), f"the whitespace that ends {line!r} differs from Rich's"


@_SETTINGS
@hypothesis.given(line=_LINES)
@_helper_with_examples
def test_escape_markup_gives_richs_escape(line: str) -> None:
    """Controls escaped, then markup escaped to the text ``rich.markup.escape`` gives."""
    assert display.escape_markup(line) == rich.markup.escape(display.escape_control(line)), (
        f"the escape of {line!r} differs from Rich's"
    )


# =============================================================================
# Rich searches with the linear forms
# =============================================================================


def test_importing_the_module_replaces_both_patterns_of_rich() -> None:
    """Rich's tag pattern and its line-end pattern are the linear forms once the module is in.

    It fails when a Rich release changes either pattern from rich 14.2.0's: the module then keeps
    Rich's own, and the replacement must be read again against the new pattern.
    """
    assert rich.markup.RE_TAGS is rich_patterns.LINEAR_TAGS, (
        f"Rich's tag pattern is {rich.markup.RE_TAGS.pattern!r}"
    )
    assert rich.text._re_whitespace is rich_patterns.LINEAR_TRAILING_WHITESPACE, (
        f"Rich's line-end pattern is {rich.text._re_whitespace.pattern!r}"
    )


def test_the_first_escape_puts_the_linear_forms_in_rich() -> None:
    """A fresh interpreter that only calls ``display.escape_markup`` searches with the linear
    forms: every stage text Pivot hands to Rich passes there first."""
    probe = (
        "import rich.markup, rich.text; from pivot import display; display.escape_markup('x'); "
        "print(rich.markup.RE_TAGS.pattern); print(rich.text._re_whitespace.pattern)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    expected = [rich_patterns.LINEAR_TAGS.pattern, rich_patterns.LINEAR_TRAILING_WHITESPACE.pattern]
    assert result.stdout.splitlines() == expected, f"Rich searches with: {result.stdout!r}"


def test_importing_display_does_not_import_rich() -> None:
    """``path_policy`` and every worker import ``pivot.display`` and need no Rich, so the module
    that replaces Rich's patterns is imported at the first escape, not with ``pivot.display``."""
    probe = "import sys, pivot.display; print(sorted({m.split('.')[0] for m in sys.modules} & {'rich'}))"
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]", f"pivot.display pulled in rich: {result.stdout}"


# =============================================================================
# A run of 200,000 characters takes under a second
# =============================================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("\\" * 200_000, "\\" * 200_000, id="backslashes"),
        pytest.param(
            "\\" * 200_000 + "[a]", "\\" * 400_000 + "\\[a]", id="backslashes-before-a-tag"
        ),
        pytest.param("[a" * 100_000, "[a" * 100_000, id="open-brackets"),
    ],
)
def test_escape_markup_time_is_linear(text: str, expected: str) -> None:
    start = time.perf_counter()
    escaped = display.escape_markup(text)
    seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"the escape took {seconds:.2f} s"
    assert escaped == expected, "the escape is Rich's"


def test_rich_parses_an_escaped_run_of_backslashes_in_linear_time() -> None:
    text = "\\" * 200_000 + "x"
    markup = f"[dim]{display.escape_markup(text)}[/dim]"

    start = time.perf_counter()
    parsed = rich.markup.render(markup)
    seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"the parse took {seconds:.2f} s"
    assert parsed.plain == text, "the text prints whole"


def test_rich_finds_the_end_of_a_line_after_a_long_run_of_spaces_in_linear_time() -> None:
    line = rich.text.Text(" " * 200_000 + "x")

    start = time.perf_counter()
    line.rstrip_end(80)
    seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"the line end took {seconds:.2f} s"
    assert line.plain == " " * 200_000 + "x", "no whitespace ends the line, so none is cut"
