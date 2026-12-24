"""The log records of the libraries Pivot calls while a run reads its remote's run-cache rows in
Pivot's own process (`kept_for_stage`), taken as the root handler of a stage's worker process
took them where that read ran in the worker: each library record of WARNING or above that
reaches the root logger gives the stage's output the line that handler gave it, and none below
WARNING gives one. A record a logger's filter drops, or one that does not propagate to the root,
gives no line and is handled as Python handles it, since that handler never saw it either.

Of the library records of such a read that reach the root, none reaches a handler that filters
with `shown` (the CLI's stderr handler), at any level and with `--verbose` too, nor stderr
through `logging.lastResort` in a program that set up no logging; a handler of the program's own
that does not filter with `shown` still gets them. Pivot's own records, and every record logged
outside such a read, still show.

The lines are taken by one handler on the root logger (`_TAKEN`), which each read adds where the
root lacks it: a program that replaced the root's handlers leaves the next read's capture on."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import logging
import sys
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Iterator

# The lines of the stage's output that the block of `kept_for_stage` this context is in gives
_stage_lines: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "pivot_library_logs_stage_lines", default=None
)

# The line a stage's worker makes of a log record its code logs, for the stage's output
# (``executor.worker._queue_logging``); a settle read's library records give the same line
LINE_FORMAT = "%(levelname)s: %(message)s"
_FORMATTER = logging.Formatter(LINE_FORMAT)


@contextlib.contextmanager
def kept_for_stage() -> Iterator[list[str]]:
    """In this block, and the tasks and threads it hands its context to, keep each record of a
    library off every handler that filters with `shown`. Give the lines of those of WARNING or
    above that reach the root logger, in the order the root handles them, for the stage's
    output."""
    # Never removed: a removal while another thread's record is handled makes Python skip the
    # root's next handler for that record
    logging.getLogger().addHandler(_TAKEN)
    lines = list[str]()
    token = _stage_lines.set(lines)
    try:
        yield lines
    finally:
        _stage_lines.reset(token)


def shown(record: logging.LogRecord) -> bool:
    """Whether a handler shows `record`, which it handles in the context of the logging call: all
    but a library's record logged in a block of `kept_for_stage`."""
    return _stage_lines.get() is None or not _of_a_library(record)


class _Taking(logging.Handler):
    """The root logger's handler that gives a block of `kept_for_stage` the line of each library
    record of WARNING or above that reaches the root in it. A record whose message cannot be
    formatted gives no line, as a stage's worker's handler drops it
    (``executor.worker._QueueLoggingHandler``). Where it is the one handler on the way from a
    record's logger to the root, it does with each record `shown` keeps what
    `logging.Logger.callHandlers` does with a record no handler took (`_unhandled`)."""

    @override
    def emit(self, record: logging.LogRecord) -> None:
        lines = _stage_lines.get()
        if lines is not None and _of_a_library(record):
            if record.levelno >= logging.WARNING:
                # A copy: formatting fills the record's `exc_text`, which a later handler's own
                # formatter would then print in place of its own traceback
                with contextlib.suppress(Exception):
                    lines.append(_FORMATTER.format(copy.copy(record)))
            return
        if _alone(record):
            _unhandled(record)


_TAKEN = _Taking()


def _alone(record: logging.LogRecord) -> bool:
    """Whether `_TAKEN` is the one handler on the way from `record`'s logger to the root, walked
    as `logging.Logger.callHandlers` walks it."""
    logger: logging.Logger | None = logging.getLogger(record.name)
    while logger is not None:
        if any(handler is not _TAKEN for handler in logger.handlers):
            return False
        logger = logger.parent if logger.propagate else None
    return True


def _unhandled(record: logging.LogRecord) -> None:
    """What Python 3.13's `logging.Logger.callHandlers` does with `record` where it finds no
    handler: `logging.lastResort` as it stands now handles it."""
    resort = logging.lastResort
    if resort:
        if record.levelno >= resort.level:
            resort.handle(record)
    elif logging.raiseExceptions and not logging.Logger.manager.emittedNoHandlerWarning:
        sys.stderr.write(f'No handlers could be found for logger "{record.name}"\n')
        logging.Logger.manager.emittedNoHandlerWarning = True


def _of_a_library(record: logging.LogRecord) -> bool:
    # `logging.makeLogRecord` gives a record no logger's name: None
    return str(record.name).partition(".")[0] != "pivot"
