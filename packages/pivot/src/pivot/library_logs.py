"""The log records of the libraries Pivot calls while a run reads its remote's run-cache rows in
Pivot's own process (`kept_for_stage`). Each record of WARNING or above gives its stage's output
the line a stage's worker gives a record its code logs, and none below WARNING gives one; none
of them reaches the CLI's stderr, at any level and with `--verbose` too, nor stderr through
`logging.lastResort` in a program that set up no logging (`shown`). Pivot's own records, and
every record logged outside such a read, still show.

A read changes no handler: the records are taken as they are made, through a log record factory
installed once, around the factory the process had then. A record made by a factory that later
replaces it without calling it is not taken, and still shows."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# The lines of the stage's output that the block of `kept_for_stage` this context is in gives
_stage_lines: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "pivot_library_logs_stage_lines", default=None
)

# The line a stage's worker makes of a log record its code logs, for the stage's output
# (``executor.worker._queue_logging``); a settle read's library records give the same line
LINE_FORMAT = "%(levelname)s: %(message)s"
_FORMATTER = logging.Formatter(LINE_FORMAT)

# The attribute of a record that a block of `kept_for_stage` took
_KEPT = "_pivot_kept_for_stage"

_install_lock = threading.Lock()
_installed = False


@contextlib.contextmanager
def kept_for_stage() -> Iterator[list[str]]:
    """In this block, and the tasks and threads it hands its context to, keep each record of a
    library off every handler that filters with `shown`. Give the lines of those at WARNING or
    above, in the order they were made, for the stage's output."""
    _install()
    lines = list[str]()
    token = _stage_lines.set(lines)
    try:
        yield lines
    finally:
        _stage_lines.reset(token)


def shown(record: logging.LogRecord) -> bool:
    """Whether a handler shows `record`: all but a library's record that a block of
    `kept_for_stage` took."""
    return not getattr(record, _KEPT, False)


def _install() -> None:
    """Take each record made from now on (`_taking`), and filter `logging.lastResort` with
    `shown`, once in the process."""
    global _installed
    with _install_lock:
        if _installed:
            return
        logging.setLogRecordFactory(_taking(logging.getLogRecordFactory()))
        if logging.lastResort is not None:
            logging.lastResort.addFilter(shown)
        _installed = True


def _taking(made: Callable[..., logging.LogRecord]) -> Callable[..., logging.LogRecord]:
    """A log record factory that makes each record with `made` and, for a library's record made
    in a block of `kept_for_stage`, marks it taken and gives the block its line when it is at
    WARNING or above. A record whose message cannot be formatted gives no line and raises
    nothing into the library's logging call, as a stage's worker drops it."""

    def factory(*args: object, **kwargs: object) -> logging.LogRecord:
        record = made(*args, **kwargs)
        lines = _stage_lines.get()
        if lines is not None and _of_a_library(record):
            setattr(record, _KEPT, True)
            if record.levelno >= logging.WARNING:
                with contextlib.suppress(Exception):
                    lines.append(_FORMATTER.format(record))
        return record

    return factory


def _of_a_library(record: logging.LogRecord) -> bool:
    return record.name.partition(".")[0] != "pivot"
