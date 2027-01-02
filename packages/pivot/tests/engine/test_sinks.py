"""Tests for event sinks."""

from __future__ import annotations

import contextlib
import logging
import sys
import time
from io import StringIO
from typing import TYPE_CHECKING, TextIO, cast, override

import anyio
import pytest
import rich.file_proxy
import rich.live
import rich.text
from rich.console import Console

if TYPE_CHECKING:
    from collections.abc import Iterator

from pivot import types
from pivot.engine import engine as engine_mod
from pivot.engine import sinks
from pivot.engine.types import (
    EngineDiagnostic,
    EngineState,
    EngineStateChanged,
    InstancesRemoved,
    LogLine,
    OutputEvent,
    SinkState,
    StageCompleted,
    StageExecutionState,
    StagesExpanded,
    StageStarted,
    StageStateChanged,
)
from pivot.types import DisplayCategory, StageStatus
from tests import helpers


def _helper_render_markup(text: str | rich.text.Text) -> str:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    console.print(text)
    return output.getvalue()


def _helper_render_renderable(renderable: object) -> str:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    console.print(renderable)
    return output.getvalue()


def _helper_engine_state(state: EngineState) -> EngineStateChanged:
    return EngineStateChanged(type="engine_state_changed", seq=0, state=state)


def _helper_started(stage: str, *, index: int, total: int, run_id: str) -> StageStarted:
    return StageStarted(
        type="stage_started", seq=0, stage=stage, index=index, total=total, run_id=run_id
    )


def _helper_completed(stage: str, *, index: int, total: int, run_id: str) -> StageCompleted:
    return StageCompleted(
        type="stage_completed",
        seq=index,
        stage=stage,
        status=StageStatus.RAN,
        reason="",
        duration_ms=100.0,
        index=index,
        total=total,
        run_id=run_id,
        input_hash=None,
    )


# =============================================================================
# Formatting Helper Tests
# =============================================================================


def test_format_stage_line_ran_includes_duration() -> None:
    line = sinks._format_stage_line(
        index=1,
        total=12,
        stage="train",
        category=DisplayCategory.SUCCESS,
        duration_ms=3400.0,
        name_width=10,
    )
    rendered = _helper_render_markup(line)
    assert "[ 1/12]" in rendered, "Should include right-aligned progress counter"
    assert "✓" in rendered, "Should include checkmark for RAN"
    assert "train" in rendered, "Should include stage name"
    assert "done" in rendered, "Should include done status word"
    assert "3.4s" in rendered, "Should include formatted duration"


def test_format_stage_line_skipped_omits_duration() -> None:
    line = sinks._format_stage_line(
        index=2,
        total=12,
        stage="skip_stage",
        category=DisplayCategory.CACHED,
        duration_ms=1200.0,
        name_width=12,
    )
    rendered = _helper_render_markup(line)
    assert "○" in rendered, "Should include skip symbol"
    assert "cached" in rendered, "Should include cached status word"
    assert "1.2s" not in rendered, "Cached stages should not include duration"


def test_format_stage_line_failed_uses_failed_status() -> None:
    line = sinks._format_stage_line(
        index=3,
        total=12,
        stage="fail_stage",
        category=DisplayCategory.FAILED,
        duration_ms=1000.0,
        name_width=12,
    )
    rendered = _helper_render_markup(line)
    assert "✗" in rendered, "Should include failure symbol"
    assert "FAILED" in rendered, "Should include FAILED status word"
    assert "1.0s" not in rendered, "Failed stages should not include duration"


def test_format_stage_line_truncates_long_names() -> None:
    line = sinks._format_stage_line(
        index=1,
        total=1,
        stage="very_long_stage_name",
        category=DisplayCategory.SUCCESS,
        duration_ms=100.0,
        name_width=8,
    )
    rendered = _helper_render_markup(line)
    assert "very_lo…" in rendered, "Should truncate long names with ellipsis"
    assert "very_long_stage_name" not in rendered, "Should not include full long name"


def test_format_skip_group_line_includes_range_and_count() -> None:
    line = sinks._format_skip_group_line(
        start_index=1,
        end_index=3,
        total=9,
        count=3,
        category=DisplayCategory.CACHED,
    )
    rendered = _helper_render_markup(line)
    assert "1–3/9" in rendered, "Should include collapsed range"
    assert "3 cached" in rendered, "Should include count with category label"
    assert "○" in rendered, "Should include skip symbol"


def test_format_error_detail_indents_each_line() -> None:
    details = sinks._format_error_detail("Line 1\nLine 2", total=12)
    assert len(details) == 2, "Should return one line per input line"
    rendered = [_helper_render_markup(line) for line in details]
    leading_spaces = [len(line) - len(line.lstrip(" ")) for line in rendered]
    assert leading_spaces[0] >= 2, "Error detail lines should be indented"
    assert leading_spaces[0] == leading_spaces[1], "Indentation should be consistent"
    assert "Line 1" in rendered[0], "First error line should be present"
    assert "Line 2" in rendered[1], "Second error line should be present"


@pytest.mark.parametrize(
    ("stages", "expected"),
    [
        pytest.param(["demo/cut@a"], "demo/cut: expanded into 1 stage", id="one"),
        pytest.param(
            ["demo/cut@a", "demo/cut@b", "demo/cut@c"],
            "demo/cut: expanded into 3 stages",
            id="many",
        ),
        pytest.param([], "demo/cut: expanded into 0 stages", id="empty-directory"),
    ],
)
def test_format_expansion_line_counts_the_instances(stages: list[str], expected: str) -> None:
    line = sinks._format_expansion_line(
        StagesExpanded(type="stages_expanded", template="demo/cut", stages=stages)
    )
    assert line == expected, "The expansion line should count each instance"


def test_format_expansion_line_keeps_markup_in_the_name_literal() -> None:
    line = sinks._format_expansion_line(
        StagesExpanded(type="stages_expanded", template="demo/[bold]cut", stages=["x"])
    )
    assert line == "demo/[bold]cut: expanded into 1 stage", "The name should stay literal"


@pytest.mark.parametrize(
    ("removed", "expected"),
    [
        pytest.param(
            ["demo/cut@b"],
            "demo/cut: expanded into 1 stage; removed demo/cut@b, whose key left the plan",
            id="one",
        ),
        pytest.param(
            ["demo/cut@b", "demo/cut@d"],
            "demo/cut: expanded into 1 stage; removed demo/cut@b, demo/cut@d, whose keys left "
            + "the plan",
            id="many",
        ),
    ],
)
def test_format_expansion_line_names_the_instances_it_removed(
    removed: list[str], expected: str
) -> None:
    line = sinks._format_expansion_line(
        StagesExpanded(
            type="stages_expanded", template="demo/cut", stages=["demo/cut@a"], removed=removed
        )
    )
    assert line == expected, "The expansion line should name each removed instance"


def test_format_removal_line_names_the_old_instances_and_keeps_markup_literal() -> None:
    line = sinks._format_removal_line(
        InstancesRemoved(
            type="instances_removed",
            stage="demo/[bold]count",
            removed=["demo/[bold]count@a", "demo/[bold]count@b"],
        )
    )
    assert line == (
        "demo/[bold]count: no longer mapped; removed demo/[bold]count@a, demo/[bold]count@b"
    ), "The removal line should keep each name literal"


# =============================================================================
# StaticConsoleSink Tests
# =============================================================================


async def test_static_sink_prints_ran_stage_line() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    event = StageCompleted(
        type="stage_completed",
        seq=0,
        stage="train",
        status=StageStatus.RAN,
        reason="",
        duration_ms=1200.0,
        index=1,
        total=1,
        run_id="test-run",
        input_hash=None,
    )
    await sink.handle(event)
    await sink.close()

    result = output.getvalue()
    assert "1/1" in result, "Should include progress counter"
    assert "train" in result, "Should include stage name"
    assert "done" in result, "Should include done status"
    assert "1.2s" in result, "Should include duration"


async def test_static_sink_shows_single_cached_stage_with_name() -> None:
    """A single cached stage between runs shows its name (not collapsed)."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    events = [
        StageCompleted(
            type="stage_completed",
            seq=0,
            stage="ran_first",
            status=StageStatus.RAN,
            reason="",
            duration_ms=100.0,
            index=1,
            total=3,
            run_id="test-run",
            input_hash=None,
        ),
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="cached_middle",
            status=StageStatus.CACHED,
            reason="up-to-date",
            duration_ms=10.0,
            index=2,
            total=3,
            run_id="test-run",
            input_hash=None,
        ),
        StageCompleted(
            type="stage_completed",
            seq=2,
            stage="ran_last",
            status=StageStatus.RAN,
            reason="",
            duration_ms=200.0,
            index=3,
            total=3,
            run_id="test-run",
            input_hash=None,
        ),
    ]
    for event in events:
        await sink.handle(event)
    await sink.close()

    result = output.getvalue()
    assert "cached_middle" in result, "Single cached stage should show its name"
    assert "cached" in result, "Should show cached status"


async def test_static_sink_collapses_consecutive_cached_stages() -> None:
    """Two or more consecutive cached stages collapse into a single line."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    for idx in range(3):
        event = StageCompleted(
            type="stage_completed",
            seq=idx,
            stage=f"skip_{idx}",
            status=StageStatus.CACHED,
            reason="up-to-date",
            duration_ms=10.0,
            index=idx + 1,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
        await sink.handle(event)
    await sink.close()

    result = output.getvalue()
    assert "3 cached" in result, "Should collapse with count and category"
    assert "skip_0" not in result, "Individual names should not appear"
    assert "skip_1" not in result, "Individual names should not appear"
    assert "skip_2" not in result, "Individual names should not appear"


async def test_static_sink_splits_groups_by_category() -> None:
    """Consecutive skips of different categories form separate collapsed lines."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    # 3 cached then 2 blocked
    for idx in range(3):
        await sink.handle(
            StageCompleted(
                type="stage_completed",
                seq=idx,
                stage=f"cached_{idx}",
                status=StageStatus.CACHED,
                reason="up-to-date",
                duration_ms=10.0,
                index=idx + 1,
                total=5,
                run_id="test-run",
                input_hash=None,
            )
        )
    for idx in range(2):
        await sink.handle(
            StageCompleted(
                type="stage_completed",
                seq=3 + idx,
                stage=f"blocked_{idx}",
                status=StageStatus.BLOCKED,
                reason="upstream failed",
                duration_ms=0.0,
                index=4 + idx,
                total=5,
                run_id="test-run",
                input_hash=None,
            )
        )
    await sink.close()

    result = output.getvalue()
    assert "3 cached" in result, "Cached group should collapse separately"
    assert "2 blocked" in result, "Blocked group should collapse separately"


async def test_static_sink_alternating_categories_no_collapse() -> None:
    """Alternating skip categories (cached, blocked, cached) stay individual — no group of 2+."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=0,
            stage="stage_0",
            status=StageStatus.CACHED,
            reason="",
            duration_ms=10.0,
            index=1,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="stage_1",
            status=StageStatus.BLOCKED,
            reason="",
            duration_ms=10.0,
            index=2,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=2,
            stage="stage_2",
            status=StageStatus.CACHED,
            reason="",
            duration_ms=10.0,
            index=3,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    result = output.getvalue()
    assert "stage_0" in result, "Each alternating skip should show its name"
    assert "stage_1" in result, "Each alternating skip should show its name"
    assert "stage_2" in result, "Each alternating skip should show its name"


async def test_static_sink_success_interrupts_cached_groups() -> None:
    """A success stage between cached runs produces two separate groups/singles."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    events = [
        StageCompleted(
            type="stage_completed",
            seq=0,
            stage="cached_a",
            status=StageStatus.CACHED,
            reason="",
            duration_ms=10.0,
            index=1,
            total=4,
            run_id="test-run",
            input_hash=None,
        ),
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="cached_b",
            status=StageStatus.CACHED,
            reason="",
            duration_ms=10.0,
            index=2,
            total=4,
            run_id="test-run",
            input_hash=None,
        ),
        StageCompleted(
            type="stage_completed",
            seq=2,
            stage="ran_middle",
            status=StageStatus.RAN,
            reason="",
            duration_ms=500.0,
            index=3,
            total=4,
            run_id="test-run",
            input_hash=None,
        ),
        StageCompleted(
            type="stage_completed",
            seq=3,
            stage="cached_c",
            status=StageStatus.CACHED,
            reason="",
            duration_ms=10.0,
            index=4,
            total=4,
            run_id="test-run",
            input_hash=None,
        ),
    ]
    for event in events:
        await sink.handle(event)
    await sink.close()

    result = output.getvalue()
    assert "2 cached" in result, "First pair should collapse"
    assert "ran_middle" in result, "Success stage should show normally"
    assert "cached_c" in result, "Trailing single cached should show its name"
    assert "cached_a" not in result, "Collapsed pair should not show individual names"
    assert "cached_b" not in result, "Collapsed pair should not show individual names"


async def test_static_sink_ignores_waiting_on_lock_state_changes() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    event = StageStateChanged(
        type="stage_state_changed",
        seq=0,
        stage="train",
        state=StageExecutionState.WAITING_ON_LOCK,
        previous_state=StageExecutionState.PREPARING,
        run_id="test-run",
    )
    await sink.handle(event)
    await sink.close()

    assert output.getvalue() == "", "Should not print state changes"


async def test_static_sink_prints_failed_with_error_details() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    event = StageCompleted(
        type="stage_completed",
        seq=0,
        stage="train",
        status=StageStatus.FAILED,
        reason="first line\nsecond line",
        duration_ms=100.0,
        index=1,
        total=1,
        run_id="test-run",
        input_hash=None,
    )
    await sink.handle(event)
    await sink.close()

    result = output.getvalue()
    assert "FAILED" in result, "Should include FAILED status"
    assert "first line" in result, "Should include first error detail"
    assert "second line" in result, "Should include second error detail"


async def test_static_sink_ignores_stage_started() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    event = StageStarted(
        type="stage_started",
        seq=0,
        stage="train",
        index=1,
        total=2,
        run_id="test-run",
    )
    await sink.handle(event)
    await sink.close()

    assert output.getvalue() == "", "Should not print stage_started events"


@pytest.mark.parametrize("sink_type", [sinks.StaticConsoleSink, sinks.LiveConsoleSink])
async def test_sink_names_what_is_excused_once_after_the_stages_of_its_run(
    sink_type: type[sinks.StaticConsoleSink | sinks.LiveConsoleSink],
) -> None:
    """Cached stages share one line, which has no room for it."""
    output = StringIO()
    sink = sink_type(console=Console(file=output, force_terminal=False, no_color=True, width=40))
    long = "BUILD_ID changed; excused in the settings: only [names] the build"
    for index, status in enumerate((StageStatus.CACHED, StageStatus.CACHED, StageStatus.RAN), 1):
        event = _helper_completed(f"p/{index}", index=index, total=4, run_id="run")
        await sink.handle({**event, "status": status, "excused": [long]})
    await sink.handle(_helper_completed("p/4", index=4, total=4, run_id="run"))
    await sink.handle(_helper_engine_state(EngineState.IDLE))
    *_, last, told = output.getvalue().splitlines()
    assert "p/4" in last
    assert told == f"  {long} (3 stages)"

    await sink.handle(_helper_completed("p/1", index=1, total=1, run_id="next"))
    await sink.close()
    assert output.getvalue().count("excused") == 1, "each run names its own"


async def test_static_sink_sorts_completions_by_index() -> None:
    """Completions are printed sorted by index on close(), not arrival order."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    # Send in reverse index order
    for idx, name in [(3, "third"), (1, "first"), (2, "second")]:
        await sink.handle(
            StageCompleted(
                type="stage_completed",
                seq=idx - 1,
                stage=name,
                status=StageStatus.RAN,
                reason="",
                duration_ms=100.0,
                index=idx,
                total=3,
                run_id="test-run",
                input_hash=None,
            )
        )
    await sink.close()

    result = output.getvalue()
    assert result.index("first") < result.index("second") < result.index("third"), (
        "Completions should be sorted by index"
    )


async def test_static_sink_prints_log_lines_when_show_output_enabled() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console, show_output=True)

    event = LogLine(
        type="log_line",
        seq=0,
        stage="train",
        line="Processing batch 1...",
        is_stderr=False,
    )
    await sink.handle(event)

    result = output.getvalue()
    assert "train" in result, "Should include stage name"
    assert "Processing batch" in result, "Should include log line text"


async def test_static_sink_stderr_log_line() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console, show_output=True)

    event = LogLine(
        type="log_line",
        seq=0,
        stage="train",
        line="Warning: GPU not available",
        is_stderr=True,
    )
    await sink.handle(event)

    result = output.getvalue()
    assert "train" in result, "Should include stage name"
    assert "Warning: GPU not available" in result, "Should include stderr text"


async def test_static_sink_escapes_rich_markup_in_log_lines() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console, show_output=True)

    event = LogLine(
        type="log_line",
        seq=0,
        stage="train",
        line="[bold red]FAKE ERROR[/bold red] - this should display literally",
        is_stderr=False,
    )
    await sink.handle(event)

    result = output.getvalue()
    assert "train" in result, "Should include stage name"
    assert "FAKE ERROR" in result, "Should include escaped log content"
    assert "this should display literally" in result, "Should include full log line"
    assert "[bold red]" in result or "\\[bold red]" in result, (
        "Should render markup tags as literal text"
    )


async def test_static_sink_ignores_log_lines_when_show_output_disabled() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console, show_output=False)

    event = LogLine(
        type="log_line",
        seq=0,
        stage="train",
        line="Processing batch 1...",
        is_stderr=False,
    )
    await sink.handle(event)

    assert output.getvalue() == "", "Should ignore log lines when show_output=False"


@pytest.mark.parametrize("sink_type", [sinks.StaticConsoleSink, sinks.LiveConsoleSink])
async def test_sink_reports_worker_warnings_of_a_stage_that_ran(
    sink_type: type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink],
) -> None:
    """Warnings a stage logged reach the report; its other output stays hidden."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=200)
    sink = sink_type(console=console, show_output=False)

    for line in ("progress 50%", "WARNING: Stage 'train' wrote its YAML output lossily"):
        await sink.handle(LogLine(type="log_line", seq=0, stage="train", line=line, is_stderr=True))
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="train",
            status=StageStatus.RAN,
            reason="",
            duration_ms=100.0,
            index=1,
            total=1,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    result = output.getvalue()
    assert "WARNING: Stage 'train' wrote its YAML output lossily" in result
    assert result.index("train") < result.index("WARNING:"), "warning prints under its stage"
    assert "progress 50%" not in result


async def test_sink_does_not_repeat_streamed_warnings() -> None:
    """With --show-output the warning already streamed; the report does not print it twice."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=200)
    sink = sinks.StaticConsoleSink(console=console, show_output=True)

    await sink.handle(
        LogLine(type="log_line", seq=0, stage="train", line="WARNING: lossy", is_stderr=True)
    )
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="train",
            status=StageStatus.RAN,
            reason="",
            duration_ms=100.0,
            index=1,
            total=1,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    assert output.getvalue().count("WARNING: lossy") == 1


@pytest.mark.parametrize("sink_type", [sinks.StaticConsoleSink, sinks.LiveConsoleSink])
async def test_sink_always_reports_lossy_output_warnings_after_many_stage_warnings(
    sink_type: type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink],
) -> None:
    """Pivot's own output-write warning is never lost behind the stage's warnings."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=400)
    sink = sink_type(console=console, show_output=False)

    for i in range(60):
        await sink.handle(
            LogLine(
                type="log_line",
                seq=i,
                stage="noisy",
                line=f"WARNING: skipping malformed row {i}",
                is_stderr=True,
            )
        )
    lossy = (
        f"WARNING: Stage 'noisy' wrote its DataFrameJSONL output {types.LOSSY_OUTPUT_PHRASE}: "
        + "DataFrameJSONL cannot write column 'price'"
    )
    await sink.handle(LogLine(type="log_line", seq=60, stage="noisy", line=lossy, is_stderr=True))
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=61,
            stage="noisy",
            status=StageStatus.RAN,
            reason="",
            duration_ms=100.0,
            index=1,
            total=1,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    result = output.getvalue()
    assert lossy in result
    assert "WARNING: skipping malformed row 49" in result
    assert "WARNING: skipping malformed row 50" not in result
    assert "… 10 more warnings (run with --show-output)" in result
    assert result.index("skipping malformed row 49") < result.index("… 10 more warnings")
    assert result.index(lossy) < result.index("skipping malformed row 0"), "lossy prints first"


@pytest.mark.parametrize("sink_type", [sinks.StaticConsoleSink, sinks.LiveConsoleSink])
async def test_sink_collapses_repeated_stage_warnings_with_a_count(
    sink_type: type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink],
) -> None:
    """matplotlib logs the same findfont line hundreds of times; the report prints it once."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=400)
    sink = sink_type(console=console, show_output=False)

    repeated = "WARNING: findfont: Font family 'Montserrat' not found."
    for i in range(300):
        await sink.handle(
            LogLine(type="log_line", seq=i, stage="plot", line=repeated, is_stderr=True)
        )
    lossy = (
        f"WARNING: Stage 'plot' wrote its YAML output {types.LOSSY_OUTPUT_PHRASE}: "
        + "YAML output must contain plain data; got DataFrame at root."
    )
    await sink.handle(LogLine(type="log_line", seq=300, stage="plot", line=lossy, is_stderr=True))
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=301,
            stage="plot",
            status=StageStatus.RAN,
            reason="",
            duration_ms=100.0,
            index=1,
            total=1,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    warning_lines = [line.strip() for line in output.getvalue().splitlines() if "WARNING:" in line]
    assert warning_lines == [lossy, f"{repeated} (×300)"]
    assert "more warnings" not in output.getvalue()


async def test_static_sink_log_lines_stream_before_completions() -> None:
    """Log lines print in real-time, completions print on close."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console, show_output=True)

    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=0,
            stage="skip_stage",
            status=StageStatus.CACHED,
            reason="cached",
            duration_ms=10.0,
            index=1,
            total=2,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.handle(
        LogLine(
            type="log_line",
            seq=1,
            stage="log_stage",
            line="hello",
            is_stderr=False,
        )
    )

    # Before close: only log lines should be printed (completions are buffered)
    before_close = output.getvalue()
    assert "log_stage" in before_close, "Log lines should stream immediately"
    assert "skip_stage" not in before_close, "Completions should be buffered until close"

    await sink.close()

    # After close: completions appear
    result = output.getvalue()
    assert "skip_stage" in result, "Completions should appear after close"


async def test_static_sink_prints_engine_diagnostics() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)

    event = EngineDiagnostic(
        type="engine_diagnostic",
        seq=0,
        message="Scheduler delay",
        detail="Loop blocked",
    )
    await sink.handle(event)

    result = output.getvalue()
    assert "Engine diagnostic" in result, "Should include diagnostic prefix"
    assert "Scheduler delay" in result, "Should include diagnostic message"
    assert "Loop blocked" in result, "Should include diagnostic detail"


async def test_static_sink_reports_each_watch_run_separately() -> None:
    """Piped watch output prints each run's report when that run ends, not all at exit."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.StaticConsoleSink(console=console)
    reports = list[str]()

    for run_id in ("run-1", "run-2"):
        await sink.handle(_helper_engine_state(EngineState.ACTIVE))
        await sink.handle(_helper_started("demo/a", index=1, total=1, run_id=run_id))
        await sink.handle(_helper_completed("demo/a", index=1, total=1, run_id=run_id))
        await sink.handle(_helper_engine_state(EngineState.IDLE))
        reports.append(output.getvalue())
    await sink.close()

    assert reports[0].count("demo/a") == 1, "first run's report prints when it ends"
    assert reports[1].count("demo/a") == 2, "second run prints its own report"
    assert output.getvalue() == reports[1], "close prints nothing already reported"


@pytest.mark.parametrize("sink_type", [sinks.StaticConsoleSink, sinks.LiveConsoleSink])
async def test_console_prints_nothing_for_a_run_of_no_stage(
    sink_type: type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink],
) -> None:
    """A run that ends before any stage starts (its queued request emptied by a reload) sends
    ``active`` then ``idle`` with its run id and no stage event between: the console prints
    nothing for it."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=200)
    sink = sink_type(console=console)

    for seq, state in enumerate((EngineState.ACTIVE, EngineState.IDLE), start=1):
        await sink.handle(
            EngineStateChanged(type="engine_state_changed", seq=seq, run_id="run-1", state=state)
        )
    await sink.close()

    assert output.getvalue() == "", f"the console printed {output.getvalue()!r}"


@pytest.mark.parametrize("sink_type", [sinks.StaticConsoleSink, sinks.LiveConsoleSink])
async def test_sink_prints_one_line_when_a_template_expands(
    sink_type: type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink],
) -> None:
    """The expansion prints when it happens, as one line; each instance prints in the run's report,
    and consecutive cached instances still collapse into one line."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=200)
    sink = sink_type(console=console)
    instances = ["demo/cut@a", "demo/cut@b", "demo/cut@c"]

    await sink.handle(_helper_engine_state(EngineState.ACTIVE))
    await sink.handle(
        StagesExpanded(
            type="stages_expanded", seq=3, run_id="run-1", template="demo/cut", stages=instances
        )
    )
    at_expansion = output.getvalue()
    for index, stage in enumerate(instances, start=2):
        await sink.handle(
            StageCompleted(
                type="stage_completed",
                seq=3 + index,
                stage=stage,
                status=StageStatus.CACHED,
                reason="unchanged",
                duration_ms=0.0,
                index=index,
                total=4,
                run_id="run-1",
                input_hash=None,
            )
        )
    await sink.handle(_helper_engine_state(EngineState.IDLE))
    report = output.getvalue().removeprefix(at_expansion)

    assert at_expansion.strip() == "demo/cut: expanded into 3 stages", at_expansion
    assert "demo/cut: expanded" not in report, "the expansion is not printed twice"
    assert "[2–4/4] ○ 3 cached" in report, report


@pytest.mark.parametrize("sink_type", [sinks.StaticConsoleSink, sinks.LiveConsoleSink])
async def test_sink_prints_a_failed_template_where_it_failed(
    sink_type: type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink],
) -> None:
    """A template (``Pipeline.map``) counts in no total, so its completion carries index 0. A
    template that fails once its producer has run prints after the producer's line, and before
    the line of a stage that finished after it."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=200)
    sink = sink_type(console=console)
    failed = StageCompleted(
        type="stage_completed",
        seq=2,
        stage="demo/cut",
        status=StageStatus.FAILED,
        reason="Unknown stage(s): demo/cut@zzz",
        duration_ms=0.0,
        index=0,
        total=2,
        run_id="run-1",
        input_hash=None,
    )

    await sink.handle(_helper_engine_state(EngineState.ACTIVE))
    await sink.handle(_helper_completed("demo/plan", index=1, total=2, run_id="run-1"))
    await sink.handle(failed)
    await sink.handle(_helper_completed("demo/static", index=2, total=2, run_id="run-1"))
    await sink.handle(_helper_engine_state(EngineState.IDLE))
    report = output.getvalue()

    assert report.index("demo/plan") < report.index("demo/cut") < report.index("demo/static"), (
        report
    )


async def test_static_sink_counts_a_blocked_template_in_a_group_of_blocked_stages() -> None:
    """A template blocked after a blocked stage collapses into one line with it, its index 0
    starting the range as a template's always has."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True, width=200)
    sink = sinks.StaticConsoleSink(console=console)

    await sink.handle(_helper_engine_state(EngineState.ACTIVE))
    for stage, index in (("demo/static", 3), ("demo/cut", 0)):
        await sink.handle(
            StageCompleted(
                type="stage_completed",
                seq=index,
                stage=stage,
                status=StageStatus.BLOCKED,
                reason="upstream 'demo/config' failed",
                duration_ms=0.0,
                index=index,
                total=3,
                run_id="run-1",
                input_hash=None,
            )
        )
    await sink.handle(_helper_engine_state(EngineState.IDLE))

    assert "[0–3/3] ○ 2 blocked" in output.getvalue(), output.getvalue()


# =============================================================================
# LiveConsoleSink Tests
# =============================================================================


async def test_live_sink_prints_completion_to_scrollback() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)

    await sink.handle(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=1,
            total=1,
            run_id="test-run",
        )
    )
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="train",
            status=StageStatus.RAN,
            reason="",
            duration_ms=1200.0,
            index=1,
            total=1,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    result = output.getvalue()
    assert "train" in result, "Should include stage name"
    assert "done" in result, "Should include completion status"


async def test_live_sink_tracks_running_stages() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)

    start = time.monotonic()
    await sink.handle(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=1,
            total=1,
            run_id="test-run",
        )
    )

    assert "train" in sink._running, "Should track running stage"  # type: ignore[reportPrivateUsage] - testing internal state
    assert sink._running["train"] >= start, "Start time should be recorded"  # type: ignore[reportPrivateUsage] - testing internal state
    assert isinstance(sink._live, rich.live.Live), "Should start Rich Live renderer"  # type: ignore[reportPrivateUsage] - testing internal state

    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="train",
            status=StageStatus.RAN,
            reason="",
            duration_ms=50.0,
            index=1,
            total=1,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    assert "train" not in sink._running, "Should remove stage after completion"  # type: ignore[reportPrivateUsage] - testing internal state


async def test_live_sink_ignores_waiting_on_lock() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)

    event = StageStateChanged(
        type="stage_state_changed",
        seq=0,
        stage="train",
        state=StageExecutionState.WAITING_ON_LOCK,
        previous_state=StageExecutionState.PREPARING,
        run_id="test-run",
    )
    await sink.handle(event)
    await sink.close()

    assert output.getvalue() == "", "Should ignore waiting-on-lock events"


async def test_live_sink_collapses_many_skips_in_scrollback() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)

    for idx in range(21):
        await sink.handle(
            StageCompleted(
                type="stage_completed",
                seq=idx,
                stage=f"skip_{idx}",
                status=StageStatus.CACHED,
                reason="cached",
                duration_ms=10.0,
                index=idx,
                total=21,
                run_id="test-run",
                input_hash=None,
            )
        )
    await sink.close()

    result = output.getvalue()
    assert "21 cached" in result, "Should collapse consecutive cached stages with category label"


async def test_live_sink_prints_all_statuses_on_close() -> None:
    """LiveConsoleSink prints ran, skipped, failed completions on close."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)

    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=0,
            stage="ran_stage",
            status=StageStatus.RAN,
            reason="",
            duration_ms=1000.0,
            index=1,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=1,
            stage="skipped_stage",
            status=StageStatus.CACHED,
            reason="cached",
            duration_ms=2000.0,
            index=2,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=2,
            stage="failed_stage",
            status=StageStatus.FAILED,
            reason="boom",
            duration_ms=500.0,
            index=3,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
    )
    await sink.close()

    result = output.getvalue()
    assert "ran_stage" in result and "done" in result, "Should include ran stage"
    assert "skipped_stage" in result and "cached" in result, (
        "Should include skipped stage with cached status"
    )
    assert "failed_stage" in result and "FAILED" in result, "Should include failed stage"


async def test_live_sink_show_output_prints_log_lines() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console, show_output=True)

    event = LogLine(
        type="log_line",
        seq=0,
        stage="train",
        line="Processing batch 1...",
        is_stderr=False,
    )
    await sink.handle(event)
    await sink.close()

    result = output.getvalue()
    assert "train" in result, "Should include stage name"
    assert "Processing batch" in result, "Should include log line text"


async def test_live_sink_hides_log_lines_by_default() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console, show_output=False)

    event = LogLine(
        type="log_line",
        seq=0,
        stage="train",
        line="Processing batch 1...",
        is_stderr=False,
    )
    await sink.handle(event)
    await sink.close()

    assert output.getvalue() == "", "Should ignore log lines when show_output=False"


async def test_live_sink_live_renderable_shows_running_stages() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)

    await sink.handle(
        StageStarted(
            type="stage_started",
            seq=0,
            stage="train",
            index=1,
            total=1,
            run_id="test-run",
        )
    )

    rendered = _helper_render_renderable(
        sink._build_live_group()  # type: ignore[reportPrivateUsage] - testing live renderable
    )
    await sink.close()

    assert "train" in rendered, "Live renderable should include running stage"


async def test_live_sink_live_renderable_shows_progress() -> None:
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)

    await sink.handle(
        StageCompleted(
            type="stage_completed",
            seq=0,
            stage="train",
            status=StageStatus.RAN,
            reason="",
            duration_ms=1000.0,
            index=1,
            total=3,
            run_id="test-run",
            input_hash=None,
        )
    )

    rendered = _helper_render_renderable(
        sink._build_live_group()  # type: ignore[reportPrivateUsage] - testing live renderable
    )
    await sink.close()

    assert "1/3" in rendered, "Live renderable should include progress counts"


async def test_live_sink_reports_each_watch_run_separately() -> None:
    """Each watch run shows its own progress and prints its own report when it ends."""
    output = StringIO()
    console = Console(file=output, force_terminal=False, no_color=True)
    sink = sinks.LiveConsoleSink(console=console)
    reports = list[str]()
    rendered = ""

    for run_id in ("run-1", "run-2"):
        await sink.handle(_helper_engine_state(EngineState.ACTIVE))
        for index, stage in enumerate(("demo/a", "demo/b"), start=1):
            await sink.handle(_helper_started(stage, index=index, total=2, run_id=run_id))
            await sink.handle(_helper_completed(stage, index=index, total=2, run_id=run_id))
        rendered = _helper_render_renderable(
            sink._build_live_group()  # type: ignore[reportPrivateUsage] - testing live renderable
        )
        await sink.handle(_helper_engine_state(EngineState.IDLE))
        reports.append(output.getvalue())
    await sink.close()

    assert "2/2 (100%)" in rendered, "second run's progress counts only that run"
    assert "2 ran" in rendered, "second run's summary counts only that run"
    assert rendered.count("demo/a") == 1, "second run lists each stage once"
    assert reports[0].count("demo/a") == 1, "first run's report prints when it ends"
    assert reports[1].count("demo/a") == 2, "second run prints its own report"
    assert output.getvalue() == reports[1], "close prints nothing already reported"


class _TtyStringIO(StringIO):
    """In-memory stream that reports itself as a terminal."""

    @override
    def isatty(self) -> bool:
        return True


@contextlib.contextmanager
def _helper_cli_logging(monkeypatch: pytest.MonkeyPatch, stderr: StringIO) -> Iterator[None]:
    """Install the CLI's root logging handler with ``stderr`` as the process stderr."""
    from pivot import cli

    monkeypatch.setattr(sys, "stderr", stderr)
    with helpers.restored_cli_logging():
        cli._setup_logging(verbose=False, quiet=False)
        yield


async def test_live_sink_prints_log_records_through_live_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With stderr on the terminal, a log record during a run prints above the live area.

    Writing it straight to the terminal lets the next live redraw overwrite the line, so a
    deferred reload's 'Pipeline invalid' message vanished in watch mode.
    """
    output = StringIO()
    console = Console(file=output, force_terminal=True, no_color=True, width=100)
    sink = sinks.LiveConsoleSink(console=console)
    stderr = _TtyStringIO()
    with _helper_cli_logging(monkeypatch, stderr):
        (handler,) = logging.getLogger().handlers
        stream_handler = cast("logging.StreamHandler[TextIO]", handler)
        await sink.handle(_helper_engine_state(EngineState.ACTIVE))
        await sink.handle(_helper_started("demo/a", index=1, total=1, run_id="run-1"))
        assert isinstance(stream_handler.stream, rich.file_proxy.FileProxy), (
            "log records go through the live console while it is drawn"
        )
        logging.getLogger("pivot.engine.engine").error("Pipeline invalid - waiting for fix")
        await sink.handle(_helper_engine_state(EngineState.IDLE))
        assert stream_handler.stream is stderr, "log records go back to stderr when the run ends"
        await sink.close()

    assert "Pipeline invalid - waiting for fix" in output.getvalue()
    assert stderr.getvalue() == ""


async def test_live_sink_keeps_log_records_on_redirected_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With stderr redirected to a file (``2>watch.log``), every log record stays in that file."""
    output = StringIO()
    console = Console(file=output, force_terminal=True, no_color=True, width=100)
    sink = sinks.LiveConsoleSink(console=console)
    stderr = StringIO()
    with _helper_cli_logging(monkeypatch, stderr):
        await sink.handle(_helper_engine_state(EngineState.ACTIVE))
        await sink.handle(_helper_started("demo/a", index=1, total=1, run_id="run-1"))
        logging.getLogger("pivot.engine.engine").info("Code/config changed - reloading pipeline")
        await sink.handle(_helper_engine_state(EngineState.IDLE))
        await sink.close()

    assert "Code/config changed - reloading pipeline" in stderr.getvalue()
    assert "Code/config changed" not in output.getvalue()


# =============================================================================
# ResultCollectorSink Tests
# =============================================================================


async def test_result_collector_sink_collects_completed() -> None:
    """ResultCollectorSink collects stage_completed events."""
    sink = sinks.ResultCollectorSink()

    event = StageCompleted(
        type="stage_completed",
        seq=0,
        stage="train",
        status=StageStatus.RAN,
        reason="",
        duration_ms=1000,
        index=1,
        total=1,
        run_id="test-run",
        input_hash=None,
    )
    await sink.handle(event)

    results = await sink.get_results()
    assert "train" in results
    assert results["train"]["status"] == StageStatus.RAN

    await sink.close()


async def test_result_collector_sink_ignores_other_events() -> None:
    """ResultCollectorSink ignores non-completed events."""
    sink = sinks.ResultCollectorSink()

    event = StageStarted(
        type="stage_started",
        seq=0,
        stage="train",
        index=1,
        total=2,
        run_id="test-run",
    )
    await sink.handle(event)

    results = await sink.get_results()
    assert len(results) == 0


@pytest.mark.anyio
async def test_result_collector_sink_concurrent_access() -> None:
    """ResultCollectorSink protects shared state with lock under concurrent access."""
    sink = sinks.ResultCollectorSink()

    async def worker(stage_name: str) -> None:
        event = StageCompleted(
            type="stage_completed",
            seq=0,
            stage=stage_name,
            status=StageStatus.RAN,
            reason="test",
            duration_ms=100.0,
            index=1,
            total=1,
            run_id="test-run",
            input_hash=None,
        )
        for _ in range(50):
            await sink.handle(event)
            _ = await sink.get_results()

    # Run multiple concurrent tasks (like Engine dispatching to sinks)
    async with anyio.create_task_group() as tg:
        for i in range(5):
            tg.start_soon(worker, f"stage_{i}")

    results = await sink.get_results()
    assert len(results) == 5, "Should have results from all stages without data races"


@pytest.mark.anyio
async def test_result_collector_sink_prevents_lost_updates() -> None:
    """ResultCollectorSink doesn't lose updates during concurrent writes.

    This test verifies that the lock actually prevents race conditions by
    checking that the final result for each stage matches the last iteration.
    """
    sink = sinks.ResultCollectorSink()

    async def worker(stage_name: str) -> None:
        for i in range(100):
            event = StageCompleted(
                type="stage_completed",
                seq=i,
                stage=stage_name,
                status=StageStatus.RAN,
                reason=f"iteration_{i}",
                duration_ms=float(i),
                index=1,
                total=1,
                run_id="test-run",
                input_hash=None,
            )
            await sink.handle(event)

    # Run multiple concurrent tasks
    async with anyio.create_task_group() as tg:
        for i in range(5):
            tg.start_soon(worker, f"stage_{i}")

    results = await sink.get_results()
    assert len(results) == 5, "Should have results from all stages"

    # Verify final iteration was recorded for each stage (not lost to race)
    for i in range(5):
        stage_result = results[f"stage_{i}"]
        assert stage_result["reason"] == "iteration_99", (
            f"stage_{i} should have final iteration result, not intermediate"
        )
        assert stage_result["duration_ms"] == 99.0, (
            f"stage_{i} should have final duration, verifying no corruption"
        )


# =============================================================================
# Per-Sink Queue Dispatch Tests
# =============================================================================

_EVENTS = [
    StageStarted(
        type="stage_started",
        seq=i,
        stage=f"s{i}",
        index=i + 1,
        total=5,
        run_id="test-run",
    )
    for i in range(5)
]


class _SlowSink:
    """Sink that sleeps on each event to simulate a slow consumer."""

    def __init__(self) -> None:
        self.received: list[OutputEvent] = []

    async def handle(self, event: OutputEvent) -> None:
        await anyio.sleep(0.01)
        self.received.append(event)

    async def close(self) -> None:
        pass


class _FastCollectorSink:
    """Sink that records events immediately."""

    def __init__(self) -> None:
        self.received: list[OutputEvent] = []

    async def handle(self, event: OutputEvent) -> None:
        self.received.append(event)

    async def close(self) -> None:
        pass


async def test_slow_sink_does_not_block_fast_sink() -> None:
    """Fast sink receives all events while slow sink is still processing.

    With per-sink queues, each sink processes independently. The fast sink
    should finish well before the slow sink.
    """
    slow = _SlowSink()
    fast = _FastCollectorSink()

    async with engine_mod.Engine() as eng:
        eng.add_sink(fast)
        eng.add_sink(slow)

        async with anyio.create_task_group() as tg:
            tg.start_soon(eng._dispatch_outputs)

            # Send events through the engine's output channel
            for event in _EVENTS:
                await eng.emit(event)

            # Close output channel to signal end of stream
            assert eng._output_send is not None
            await eng._output_send.aclose()

    # Both sinks received all events
    assert len(fast.received) == 5, "Fast sink should receive all 5 events"
    assert len(slow.received) == 5, "Slow sink should receive all 5 events"


async def test_per_sink_ordering_preserved() -> None:
    """Events arrive at each sink in the order they were emitted."""
    slow = _SlowSink()
    fast = _FastCollectorSink()

    events = [
        StageCompleted(
            type="stage_completed",
            seq=i,
            stage=f"stage_{i}",
            status=StageStatus.RAN,
            reason="",
            duration_ms=float(i),
            index=i + 1,
            total=10,
            input_hash=None,
        )
        for i in range(10)
    ]

    async with engine_mod.Engine() as eng:
        eng.add_sink(fast)
        eng.add_sink(slow)

        async with anyio.create_task_group() as tg:
            tg.start_soon(eng._dispatch_outputs)

            for event in events:
                await eng.emit(event)

            assert eng._output_send is not None
            await eng._output_send.aclose()

    # Verify ordering for fast sink (all events are StageCompleted with "stage" key)
    fast_stages: list[str] = []
    for e in fast.received:
        if e["type"] == "stage_completed":
            assert isinstance(e, dict)
            fast_stages.append(e["stage"])  # type: ignore[typeddict-item] - narrowed by type check
    assert fast_stages == [f"stage_{i}" for i in range(10)], "Fast sink events out of order"

    # Verify ordering for slow sink
    slow_stages: list[str] = []
    for e in slow.received:
        if e["type"] == "stage_completed":
            assert isinstance(e, dict)
            slow_stages.append(e["stage"])  # type: ignore[typeddict-item] - narrowed by type check
    assert slow_stages == [f"stage_{i}" for i in range(10)], "Slow sink events out of order"


@pytest.mark.anyio
async def test_queue_full_disables_stalled_sink() -> None:
    """When a sink stops consuming and its queue fills, it is disabled."""

    class _StallingSink:
        """Sink that stops consuming after a few events."""

        def __init__(self, consume_count: int) -> None:
            self._consume_count: int = consume_count
            self.received: int = 0
            self._stall: anyio.Event = anyio.Event()

        async def handle(self, event: OutputEvent) -> None:
            self.received += 1
            if self.received >= self._consume_count:
                # Stop consuming — simulate a stuck sink
                await self._stall.wait()

        async def unstall(self) -> None:
            self._stall.set()

        async def close(self) -> None:
            self._stall.set()  # Ensure cleanup doesn't hang

    stalling = _StallingSink(consume_count=1)
    fast = _FastCollectorSink()

    sent_count = 0

    async with engine_mod.Engine() as eng:
        eng.add_sink(fast)
        eng.add_sink(stalling)

        async with anyio.create_task_group() as tg:
            tg.start_soon(eng._dispatch_outputs)

            # Send enough events to fill the stalling sink's 1024-item queue.
            # The stalling sink blocks on event 1, so the queue fills after 1025 more.
            for i in range(2000):
                await eng.emit(
                    StageStarted(
                        type="stage_started", seq=i, stage=f"s{i}", index=i + 1, total=2000
                    )
                )
                sent_count += 1

            # Unstall the sink so everything can drain
            await stalling.unstall()

            # Close output to let dispatch finish
            assert eng._output_send is not None
            await eng._output_send.aclose()

    # Fast sink receives events and sees the stalled sink disabled
    assert sent_count == 2000, "Expected to send all events without stalling"
    disabled_events = [
        event
        for event in fast.received
        if event["type"] == "sink_state_changed"
        and event["state"] == SinkState.DISABLED
        and event["sink_id"] == "_StallingSink"
    ]
    assert disabled_events, "Expected stalled sink to be disabled"


async def test_sink_error_does_not_stop_other_events() -> None:
    """A sink that raises on one event continues receiving subsequent events."""
    collector = _FastCollectorSink()

    class _ErrorOnceSink:
        """Sink that raises on the first event, then works normally."""

        def __init__(self) -> None:
            self.received: list[OutputEvent] = []
            self._first: bool = True

        async def handle(self, event: OutputEvent) -> None:
            if self._first:
                self._first = False
                raise ValueError("boom")
            self.received.append(event)

        async def close(self) -> None:
            pass

    error_sink = _ErrorOnceSink()

    async with engine_mod.Engine() as eng:
        eng.add_sink(collector)
        eng.add_sink(error_sink)

        async with anyio.create_task_group() as tg:
            tg.start_soon(eng._dispatch_outputs)

            for event in _EVENTS:
                await eng.emit(event)

            assert eng._output_send is not None
            await eng._output_send.aclose()

    # Collector got all events (unaffected by error sink)
    assert len(collector.received) == 5, "Collector should receive all events"
    # Error sink got events after the first (which raised)
    assert len(error_sink.received) == 4, "Error sink should receive events after the error"
