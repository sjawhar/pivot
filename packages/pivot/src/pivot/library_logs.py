"""The log records of the libraries Pivot calls, held off the terminal while a run reads its
remote's run-cache rows in Pivot's own process (`held_back`). A run's stages run in worker
processes, which send no library record to stderr at any level, so in such a read no record of
a library reaches the CLI's stderr, at any level and with `--verbose` too. Pivot's own records
still show."""

from __future__ import annotations

import contextlib
import contextvars
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging
    from collections.abc import Iterator

_held: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "pivot_library_logs_held", default=False
)


@contextlib.contextmanager
def held_back() -> Iterator[None]:
    """In this block, and the tasks and threads it hands its context to, hold the records of
    libraries, at every level, off each handler that filters with `shown`."""
    token = _held.set(True)
    try:
        yield
    finally:
        _held.reset(token)


def shown(record: logging.LogRecord) -> bool:
    """Whether a handler shows `record`: all but a library's record that a block of `held_back`
    logs."""
    return not (_held.get() and record.name.partition(".")[0] != "pivot")
