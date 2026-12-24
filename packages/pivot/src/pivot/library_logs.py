"""The log records of the libraries Pivot calls while a run reads its remote's run-cache rows in
Pivot's own process (`kept_for_stage`). A stage that reads its row in a worker process gives
each record of WARNING or above as a line of its output, and none below WARNING; such a read
gives the same lines for its stage's output, and none of its library records reaches the CLI's
stderr, at any level and with `--verbose` too (`shown`). Pivot's own records still show."""

from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Iterator

# The lines of the stage's output that the block of `kept_for_stage` this context is in gives
_stage_lines: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "pivot_library_logs_stage_lines", default=None
)

# The line a stage's worker process makes of a log record for the stage's output
_LINE_FORMAT = "%(levelname)s: %(message)s"


class _ForTheStage(logging.Handler):
    """Add each record of a library at WARNING or above that the block of `kept_for_stage`
    giving `lines` logs to `lines`, as the line a stage's worker process makes of it."""

    def __init__(self, lines: list[str]) -> None:
        super().__init__(logging.WARNING)
        self.setFormatter(logging.Formatter(_LINE_FORMAT))
        self._lines: list[str] = lines

    @override
    def emit(self, record: logging.LogRecord) -> None:
        if _stage_lines.get() is self._lines and _of_a_library(record):
            self._lines.append(self.format(record))


@contextlib.contextmanager
def kept_for_stage() -> Iterator[list[str]]:
    """In this block, and the tasks and threads it hands its context to, keep each record of a
    library off every handler that filters with `shown`. Give the lines of those at WARNING or
    above, in the order they were logged, for the stage's output."""
    lines = list[str]()
    handler = _ForTheStage(lines)
    root = logging.getLogger()
    token = _stage_lines.set(lines)
    root.addHandler(handler)
    try:
        yield lines
    finally:
        root.removeHandler(handler)
        _stage_lines.reset(token)


def shown(record: logging.LogRecord) -> bool:
    """Whether a handler shows `record`: all but a library's record that a block of
    `kept_for_stage` logs."""
    return _stage_lines.get() is None or not _of_a_library(record)


def _of_a_library(record: logging.LogRecord) -> bool:
    return record.name.partition(".")[0] != "pivot"
