from __future__ import annotations

import io
import time

import pytest
import rich.console

from pivot.engine import sinks
from pivot.engine.types import (
    EngineDiagnostic,
    LogLine,
    OutputEvent,
    StageCompleted,
    StageStarted,
)
from pivot.types import CompletionType, StageStatus
from tests import helpers

type SinkType = type[sinks.StaticConsoleSink] | type[sinks.LiveConsoleSink]

SINK_TYPES = [
    pytest.param(sinks.StaticConsoleSink, id="static"),
    pytest.param(sinks.LiveConsoleSink, id="live"),
]
STAGE = "demo/s1"
# The report's indent under a stage line, in a run of 1 to 9 stages.
INDENT = " " * 10


def started() -> StageStarted:
    return StageStarted(type="stage_started", seq=0, stage=STAGE, index=1, total=1, run_id="run-1")


def completed(status: CompletionType, reason: str) -> StageCompleted:
    return StageCompleted(
        type="stage_completed",
        seq=2,
        stage=STAGE,
        status=status,
        reason=reason,
        duration_ms=1200.0,
        index=1,
        total=1,
        run_id="run-1",
        input_hash=None,
    )


def log_line(line: str, *, is_stderr: bool = False) -> LogLine:
    return LogLine(type="log_line", seq=1, stage=STAGE, line=line, is_stderr=is_stderr)


def failed(reason: str, *output: str) -> list[OutputEvent]:
    """A stage that printed ``output`` and then failed with ``reason``."""
    return [
        started(),
        *(log_line(line) for line in output),
        completed(StageStatus.FAILED, reason),
    ]


def ran(*output: str) -> list[OutputEvent]:
    """A stage that printed ``output`` and ran."""
    return [
        started(),
        *(log_line(line) for line in output),
        completed(StageStatus.RAN, ""),
    ]


def streamed(line: str, *, is_stderr: bool) -> list[OutputEvent]:
    """A running stage's line under ``--show-output``."""
    return [started(), log_line(line, is_stderr=is_stderr)]


def diagnostic(message: str, detail: str) -> list[OutputEvent]:
    return [EngineDiagnostic(type="engine_diagnostic", seq=0, message=message, detail=detail)]


async def printed(
    sink_type: SinkType, events: list[OutputEvent], *, show_output: bool = False
) -> tuple[str, float]:
    """What the sink prints for ``events`` and the run's report, and the seconds that took."""
    output = io.StringIO()
    console = rich.console.Console(
        file=output, force_terminal=False, color_system="standard", no_color=False, width=80
    )
    sink = sink_type(console=console, show_output=show_output)
    with helpers.collector_paused():
        start = time.perf_counter()
        try:
            for event in events:
                await sink.handle(event)
        finally:
            await sink.close()
        return output.getvalue(), time.perf_counter() - start
