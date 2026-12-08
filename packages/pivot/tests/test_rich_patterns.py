"""The linear patterns and the retained markup escape of ``pivot.rich_patterns``.

Each linear form finds exactly what Rich's pattern finds, on lines built from the pieces that
decide a match, and ``display.escape_markup`` gives Rich's escape. Rich searches with the linear
forms once the module is imported; ``display.rich_text`` and ``display.escape_markup`` import it.
A Rich with another tag pattern escapes with its own escape; pivot admits no Rich whose own
escape differs from Pivot's; and a run of 200,000 characters takes under a second.
"""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import hypothesis
import pytest
import rich.markup
import rich.text
from hypothesis import strategies as st
from packaging import requirements

from pivot import display, rich_patterns
from tests import helpers

if TYPE_CHECKING:
    import re
    from collections.abc import Callable

_SECONDS = 1.0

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
    assert _helper_matches(rich_patterns.LINEAR_TAGS, line) == _helper_matches(
        rich_patterns.RICH_TAGS, line
    ), f"the tags of {line!r} differ from Rich's"


@_SETTINGS
@hypothesis.given(line=_LINES)
@_helper_with_examples
def test_the_linear_whitespace_pattern_finds_the_line_end_richs_finds(line: str) -> None:
    """Each match of the whitespace that ends the line, with the same span, or none where Rich
    finds none."""
    assert _helper_matches(rich_patterns.LINEAR_TRAILING_WHITESPACE, line) == _helper_matches(
        rich_patterns.RICH_TRAILING_WHITESPACE, line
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


# =============================================================================
# A Rich with another tag pattern escapes with its own escape
# =============================================================================


def test_a_rich_with_another_tag_pattern_escapes_with_its_own_escape() -> None:
    r"""A Rich release whose tag pattern is not rich 14.2.0's escapes with Rich's own escape.

    Before Pivot is imported, the probe gives Rich a tag pattern that also reads capital letters
    and an escape that marks its text; Rich keeps that pattern, and a text with an ESC before a
    tag comes back marked, its ESC written as ``\x1b``: controls are still escaped.
    """
    pattern = r"((\\*)\[([A-Za-z#/@][^[]*?)])"
    text = "a\x1b[b]"
    probe = (
        "import re, rich.markup; "
        f"rich.markup.RE_TAGS = re.compile({pattern!r}, re.VERBOSE); "
        "rich.markup.escape = lambda text: 'rich:' + text; "
        "from pivot import display; "
        f"print(display.escape_markup({text!r})); print(rich.markup.RE_TAGS.pattern)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == [r"rich:a\x1b[b]", pattern], (
        f"the escape, then Rich's tag pattern: {result.stdout!r}"
    )


# =============================================================================
# Every Rich that pivot admits escapes as Pivot's escape does
# =============================================================================


# Each rich release that holds rich 14.2.0's tag pattern and whose escape adds no backslash after a
# single trailing backslash, the rule ``rich.markup.escape`` has from rich 13.5.0 on
_RICH_WITHOUT_THE_TRAILING_RULE = [
    "13.0.0",
    "13.0.1",
    "13.1.0",
    "13.2.0",
    "13.3.0",
    "13.3.1",
    "13.3.2",
    "13.3.3",
    "13.3.4",
    "13.3.5",
    "13.4.0",
    "13.4.1",
    "13.4.2",
]


def test_pivot_admits_no_rich_whose_escape_lacks_the_rule_for_a_trailing_backslash() -> None:
    r"""Each release from rich 13.0.0 to 13.4.2 holds rich 14.2.0's tag pattern, so Pivot puts
    its linear form in that release's place and escapes with its own escape, which adds a
    backslash after a single trailing backslash as rich 13.5.0 and later do. The release's own
    ``rich.markup.escape`` does not: the text C:\path\ escapes to C:\path\\ in Pivot and stays
    C:\path\ in that release, so a stage line would print another text than 0.12.8 printed with
    it. The requirement on rich that pivot publishes admits none of these releases."""
    rich_requirements = [
        requirement
        for requirement in map(requirements.Requirement, importlib.metadata.requires("pivot") or [])
        if requirement.name == "rich" and requirement.marker is None
    ]
    assert rich_requirements, "pivot publishes no requirement on rich"
    admitted = [
        f"{requirement} admits rich {release}"
        for requirement in rich_requirements
        for release in _RICH_WITHOUT_THE_TRAILING_RULE
        if requirement.specifier.contains(release)
    ]
    assert not admitted, admitted


# =============================================================================
# A run of 200,000 characters takes under a second
# =============================================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("\\" * 200_000, "\\" * 200_000, id="backslashes"),
        pytest.param(
            "\\" * 200_000 + "[a", "\\" * 200_000 + "[a", id="backslashes-before-an-unclosed-tag"
        ),
    ],
)
def test_escape_markup_time_is_linear(text: str, expected: str) -> None:
    with helpers.collector_paused():
        start = time.perf_counter()
        escaped = display.escape_markup(text)
        seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"the escape took {seconds:.2f} s"
    assert escaped == expected, "the escape is Rich's"


def test_rich_parses_an_escaped_run_of_backslashes_in_linear_time() -> None:
    text = "\\" * 200_000 + "x"
    markup = f"[dim]{display.escape_markup(text)}[/dim]"

    with helpers.collector_paused():
        start = time.perf_counter()
        parsed = rich.markup.render(markup)
        seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"the parse took {seconds:.2f} s"
    assert parsed.plain == text, "the text prints whole"


def test_rich_finds_the_end_of_a_line_after_a_long_run_of_spaces_in_linear_time() -> None:
    line = rich.text.Text(" " * 200_000 + "x")

    with helpers.collector_paused():
        start = time.perf_counter()
        line.rstrip_end(80)
        seconds = time.perf_counter() - start

    assert seconds < _SECONDS, f"the line end took {seconds:.2f} s"
    assert line.plain == " " * 200_000 + "x", "no whitespace ends the line, so none is cut"
