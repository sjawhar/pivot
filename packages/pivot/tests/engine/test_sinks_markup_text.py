r"""Each console path prints a stage's or a user's text as given, and the style after it applies.

Each character of the text prints, none added or dropped and none read as a tag or as an emoji
code, in the style of its line, and Pivot's own words after it print in theirs. Each path runs
the rows of ``rich_text_rows`` at the place where it puts its text: before its line's style
closes, or at the end of the line. The expansion and removal lines name stages, templates and
instances: they run the empty name, ``x``, a name that holds each of ``_ @ . / -``, and two
texts no name can hold, ``a\[b`` and ``:smile: ok``. Both lines keep Rich's highlighter, which
prints a bracket in bold.

Each case runs on both console sinks, driven by ``console_test_helpers``, and reads back
what the console printed: its text and the SGR parameters of each run.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from pivot.engine.types import InstancesRemoved, OutputEvent, StagesExpanded
from tests import rich_text_rows
from tests.engine import console_test_helpers

if TYPE_CHECKING:
    from collections.abc import Callable

# The counter of a stage's line in the report of a run of one stage, in the highlighter's colours
_COUNTER = [("  ", ""), ("[", "1"), ("1", "1;36"), ("/", ""), ("1", "1;36"), ("]", "1"), (" ", "")]
# The line of a stage that failed and of one that ran, above what the report shows of the stage
_FAILED_LINE = [
    *_COUNTER,
    ("✗", "1;31"),
    (" ", ""),
    (console_test_helpers.STAGE, "1"),
    (" ", ""),
    ("FAILED", "1;31"),
]
_RAN_LINE = [
    *_COUNTER,
    ("✓", "32"),
    (" ", ""),
    (console_test_helpers.STAGE, "1"),
    (" ", ""),
    ("done", "32"),
    (" ", ""),
    ("1.", "1;36"),
    ("2s", ""),
]


@dataclasses.dataclass(frozen=True)
class _Surface:
    """A console path that prints a stage's text: the place it puts the text, the events that
    make it print a text, whether the run streams the stage's output, and the runs the console
    must print for a text that shows as the given one."""

    place: str
    events: Callable[[str], list[OutputEvent]]
    show_output: bool
    printed: Callable[[str], list[tuple[str, str]]]


_SURFACES = {
    # A reason of one line: the text of an exception, with no traceback
    "reason": _Surface(
        "close",
        lambda text: console_test_helpers.failed(f"RuntimeError: {text}"),
        False,
        lambda shown: [
            *_FAILED_LINE,
            (console_test_helpers.INDENT, ""),
            (f"RuntimeError: {shown}", "2;31"),
        ],
    ),
    "stdout": _Surface(
        "close",
        lambda text: console_test_helpers.streamed(text, is_stderr=False),
        True,
        lambda shown: [(f"[{console_test_helpers.STAGE}] {shown}", "2")],
    ),
    "stderr": _Surface(
        "close",
        lambda text: console_test_helpers.streamed(text, is_stderr=True),
        True,
        lambda shown: [(f"[{console_test_helpers.STAGE}] {shown}", "2;31")],
    ),
    "diagnostic-message": _Surface(
        "end",
        lambda text: console_test_helpers.diagnostic(text, ""),
        False,
        lambda shown: [("⚠ Engine diagnostic:", "1;33"), (f" {shown}", "")],
    ),
    # The console leaves out an empty detail, so the text follows words of the detail's own
    "diagnostic-detail": _Surface(
        "close",
        lambda text: console_test_helpers.diagnostic("slow", f"via {text}"),
        False,
        lambda shown: [
            ("⚠ Engine diagnostic:", "1;33"),
            (" slow", ""),
            ("  ", ""),
            (f"via {shown}", "2"),
        ],
    ),
    "failed-output": _Surface(
        "close",
        lambda text: console_test_helpers.failed("RuntimeError: boom", text),
        False,
        lambda shown: [
            *_FAILED_LINE,
            (console_test_helpers.INDENT, ""),
            (shown, "2"),
            (console_test_helpers.INDENT, ""),
            ("RuntimeError: boom", "2;31"),
        ],
    ),
    "warning": _Surface(
        "close",
        lambda text: console_test_helpers.ran(f"WARNING: {text}"),
        False,
        lambda shown: [*_RAN_LINE, (console_test_helpers.INDENT, ""), (f"WARNING: {shown}", "33")],
    ),
}


@dataclasses.dataclass(frozen=True)
class _Name:
    """A stage, template or instance name, and the runs the console prints it in: those of Rich's
    highlighter, which the expansion and removal lines keep."""

    row: str
    name: str
    printed: tuple[tuple[str, str], ...]


_NAMES = [
    _Name("1", "", ()),
    _Name("2", "x", (("x", ""),)),
    _Name("name", "demo/a-b_c@x.y", (("demo/a-b_c@x.y", ""),)),
    _Name("17", "a\\[b", (("a\\", ""), ("[", "1"), ("b", ""))),
    _Name("18", ":smile: ok", ((":smile: ok", ""),)),
]


def _helper_expanded(name: str) -> list[OutputEvent]:
    """The template ``name`` expanded into two instances, and its instance ``name`` removed."""
    return [
        StagesExpanded(
            type="stages_expanded",
            template=name,
            stages=[f"{name}@1", f"{name}@2"],
            removed=[name],
        )
    ]


def _helper_removed(name: str) -> list[OutputEvent]:
    """The stage ``name`` no longer mapped, and its instance ``name`` removed."""
    return [InstancesRemoved(type="instances_removed", stage=name, removed=[name])]


_CASES = [
    *(
        pytest.param(
            surface.events(row.text),
            surface.show_output,
            surface.printed(row.shown),
            id=f"{surface_id}-{row.row}",
        )
        for surface_id, surface in _SURFACES.items()
        for row in rich_text_rows.ROWS
        if surface.place in row.places and (surface_id, row.row) != ("reason", "27")
    ),
    # The console prints each line of a reason on a line of its own (``_format_error_detail``
    # cuts the reason at each line break), so a reason's line break shows as two lines
    pytest.param(
        console_test_helpers.failed("RuntimeError: a\nb"),
        False,
        [
            *_FAILED_LINE,
            (console_test_helpers.INDENT, ""),
            ("RuntimeError: a", "2;31"),
            (console_test_helpers.INDENT, ""),
            ("b", "2;31"),
        ],
        id="reason-27",
    ),
    *(
        pytest.param(
            _helper_expanded(name.name),
            False,
            [
                *name.printed,
                (": expanded into ", ""),
                ("2", "1;36"),
                (" stages; removed ", ""),
                *name.printed,
                (", whose key left the plan", ""),
            ],
            id=f"expansion-{name.row}",
        )
        for name in _NAMES
    ),
    *(
        pytest.param(
            _helper_removed(name.name),
            False,
            [*name.printed, (": no longer mapped; removed ", ""), *name.printed],
            id=f"removal-{name.row}",
        )
        for name in _NAMES
    ),
]


@pytest.mark.parametrize("sink_type", console_test_helpers.SINK_TYPES)
@pytest.mark.parametrize(("events", "show_output", "expected"), _CASES)
async def test_console_shows_a_stage_text_as_given(
    sink_type: console_test_helpers.SinkType,
    events: list[OutputEvent],
    show_output: bool,
    expected: list[tuple[str, str]],
) -> None:
    """The console prints the text as given in its line's style, and the style after it applies."""
    printed, _ = await console_test_helpers.printed(sink_type, events, show_output=show_output)

    assert rich_text_rows.runs(printed) == rich_text_rows.merged(expected), (
        "the text and the styles after it, as the console printed them"
    )
