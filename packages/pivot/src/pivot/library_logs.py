"""The log records of the libraries Pivot calls while a run reads its remote's run-cache rows in
Pivot's own process (`kept_for_stage`), each taken as a stage's worker process takes a record
its code logs: each library record of WARNING or above that reaches the root logger gives the
stage's output the line the worker's root handler gives such a record
(``executor.worker._QueueLoggingHandler``), and none below WARNING gives one. A record a logger's
filter drops, or one that does not propagate to the root, gives no line and is handled as Python
handles it, as it would be in the worker.

While the root holds `_TAKEN` (below), no library record of such a read that reaches the root
reaches a handler that filters with `shown` (the CLI's stderr handler), at any level and with
`--verbose` too, nor stderr through `logging.lastResort` in a program that set up no logging; a
handler of the program's own that does not filter with `shown` still gets them. Pivot's own
records, and every record logged outside such a read, still show.

The lines are taken by one handler on the root logger (`_TAKEN`). Each read, at its start, adds
it where the root lacks it, a program having taken it off included, and the last open read to
end takes it off again, keeping every handler the program added or put in place meanwhile; the
CLI's start, setup and put-back of the handlers (`cli._plain_logs`, `cli._setup_logging`) keep
it on the root's list exactly where a read is open then, in the place it stood in the list they
give the root, else after the rest (`set_handlers`). While a read is open, `logging.basicConfig`
without `force` configures nothing, since the root then holds a handler, and each record that
reaches `_TAKEN`, but a library record logged in a read, pays two walks: up the stack to the
logger whose `callHandlers` hands it on, the whole stack where none does (`_handing`), and from
that logger toward the root, as far as the first logger that holds another handler (`_alone`).
A record no other handler on that way takes is handled as Python 3.13's `Logger.callHandlers`
handles one no handler took (`_unhandled`), from the logger the record's name gives where no
`callHandlers` hands it on; a later Python's change there is not followed.

A program that puts in place root handlers without `_TAKEN` while a read is open, as
`logging.basicConfig(force=True)` does, keeps no line of the library records that read logs
until `_TAKEN` is back: they go to the handlers it put on the root; where it put none, nowhere
for a library whose loggers hold a handler of their own, as botocore's, boto3's and
s3transfer's hold a `NullHandler`, and to stderr through `logging.lastResort` at WARNING and
above for any other; none reaches the stage. The next read to open puts `_TAKEN` back, and so
does a CLI invocation in the process while the read is open. A program that saves the root's
handlers while a read is open and puts them back once it has ended brings `_TAKEN` back with no
read open, and it stays until the next read ends or a CLI invocation in the process starts or
sets up its logging, each of which takes it off where no read is open, so
`logging.basicConfig` without `force` configures nothing meanwhile."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import inspect
import logging
import operator
import sys
from typing import TYPE_CHECKING, cast, override

if TYPE_CHECKING:
    import threading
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
    read = object()
    try:
        _open_read(read)
        lines = list[str]()
        token = _stage_lines.set(lines)
        try:
            yield lines
        finally:
            _stage_lines.reset(token)
    finally:
        # The token goes first, here and not in `_end_read`: an interrupt can land as a call
        # begins, and one landing as `_end_read` began would leave the read open for good
        _TAKEN.reads.discard(read)
        _end_read()


def shown(record: logging.LogRecord) -> bool:
    """Whether a handler shows `record`, which it handles in the context of the logging call: all
    but a library's record logged in a block of `kept_for_stage`. A program that hands records to
    another thread to handle (`logging.handlers.QueueHandler`, `logging.handlers.MemoryHandler`)
    filters with it the handler that takes each record on the logging call's thread, as no mark
    on the record carries the decision: only a record factory could set one before every handler
    of the program's, and a program's own factory replaces it."""
    return _stage_lines.get() is None or not _of_a_library(record)


class _Taking(logging.Handler):
    """The root logger's handler that gives a block of `kept_for_stage` the line of each library
    record of WARNING or above that reaches the root in it. A record whose message cannot be
    formatted gives no line, as a stage's worker's handler drops it
    (``executor.worker._QueueLoggingHandler``). Where it is the one handler on the way from a
    record's logger to the root, it does with each record `shown` keeps what
    `logging.Logger.callHandlers` does with a record no handler took (`_unhandled`)."""

    def __init__(self) -> None:
        super().__init__()
        # The blocks of `kept_for_stage` open in the process, each by a token of its own, added
        # under `_LOGGING_LOCK` and discarded first as its block ends, so a block that raised as
        # it opened or ended leaves no read open. An interrupt landing just after that discard
        # can leave `_TAKEN` on the root with no read open, until the next read ends or a CLI
        # invocation starts (`cli._plain_logs` takes it off where no read is open).
        self.reads: set[object] = set()

    @override
    def emit(self, record: logging.LogRecord) -> None:
        lines = _stage_lines.get()
        if lines is not None and _of_a_library(record):
            if record.levelno >= logging.WARNING:
                # A copy with its traceback formatted afresh: a handler ahead of this one may have
                # filled the record's `exc_text` with its own formatter's text, and filling it here
                # would hand this formatter's text to the handlers after
                with contextlib.suppress(Exception):
                    copied = copy.copy(record)
                    if copied.exc_info:
                        copied.exc_text = None
                    lines.append(_FORMATTER.format(copied))
            return
        handing = _handing(record)
        if _alone(handing):
            _unhandled(record, handing)


_TAKEN = _Taking()

# The lock `logging.Logger.addHandler` and `logging.basicConfig` change a logger's handlers under
_LOGGING_LOCK = cast("threading.RLock", vars(logging)["_lock"])


def _open_read(read: object) -> None:
    """Count `read` open, and put `_TAKEN` on the root where it is not there."""
    root = logging.getLogger()
    with _LOGGING_LOCK:
        _TAKEN.reads.add(read)
        if _TAKEN not in root.handlers:
            # A new list, never `addHandler` or `removeHandler` on the old one: a logging call
            # walking the root's handlers on another thread keeps the list it walks, where a
            # change of that list in place makes it skip a handler or reach one twice
            root.handlers = [*root.handlers, _TAKEN]


def _end_read() -> None:
    """Where no read is open, take `_TAKEN` alone off the root, in a new list as `_open_read`
    puts it on."""
    root = logging.getLogger()
    with _LOGGING_LOCK:
        if not _TAKEN.reads and _TAKEN in root.handlers:
            root.handlers = [handler for handler in root.handlers if handler is not _TAKEN]


def set_handlers(
    logger: logging.Logger, handlers: list[logging.Handler], held: list[logging.Handler]
) -> None:
    """Make `held` `logger`'s handlers, under logging's module lock, changing no list in place,
    as `_open_read` changes none: a logging call on another thread may be walking any list
    `logger` has held, and a change in place makes it skip a handler or reach one twice.
    `handlers`, a list of `logger`'s handlers a caller kept or the one `logger` holds now, is
    `logger`'s list afterwards where it already holds `held`, the same handlers in the same order,
    so a caller's list object comes back where nothing changed; otherwise `logger` gets a new
    list. On the root, `_TAKEN` is on the list exactly where a read is open now, where `held` has
    it while one is, else after the rest: a list kept while a read was open and put back once
    none is would leave `_TAKEN` with no read to take it off, and one kept before a read opened,
    or put in place while it is open, would take it off that read."""
    with _LOGGING_LOCK:
        if logger is logging.root:
            if not _TAKEN.reads:
                held = [handler for handler in held if handler is not _TAKEN]
            elif not any(handler is _TAKEN for handler in held):
                held = [*held, _TAKEN]
        if len(handlers) == len(held) and all(map(operator.is_, handlers, held)):
            logger.handlers = handlers
        else:
            logger.handlers = [*held]


def _handing(record: logging.LogRecord) -> logging.Logger:
    """The logger whose `callHandlers` hands `record` to `_TAKEN`, where Python's walk starts: the
    nearest calling frame whose `record` is this record and whose `self` is a logger. This reads
    CPython 3.13's frames: its `logging.Logger.callHandlers(self, record)`, and the CLI's
    `cli._own_emit.call_handlers`, which stands in for it with the same parameters, hold the
    logger as `self` and the record as `record`. A dispatcher that names them otherwise is passed
    over for the frame that called it, as `Logger.handle(self, record)`, which gives the same
    logger. Where no frame is one, as for a handler a program calls itself, it is the logger
    `record`'s name gives (`_logger_of`). It runs under `_TAKEN`'s lock, so it takes no logging
    module lock: `logging.config.dictConfig` takes the module lock and then each handler's, and
    `logging.getLogger(name)` would take them in the other order."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            if frame.f_locals.get("record") is record:
                handing = frame.f_locals.get("self")
                if isinstance(handing, logging.Logger):
                    return handing
            frame = frame.f_back
    finally:
        # The frame refers to this call's own frame, which holds it
        del frame
    return _logger_of(record.name)


def _alone(logger: logging.Logger | None) -> bool:
    """Whether `_TAKEN` is the one handler on the way from `logger` to the root, walked as
    `logging.Logger.callHandlers` walks it."""
    while logger is not None:
        if any(handler is not _TAKEN for handler in logger.handlers):
            return False
        logger = logger.parent if logger.propagate else None
    return True


def _logger_of(name: object) -> logging.Logger:
    """The logger `name` names, else the nearest one above that name, which `logging.getLogger`
    would make that logger's parent, else the root, as for a record `logging.makeLogRecord` makes
    with no name. It makes no logger."""
    while isinstance(name, str) and name:
        found = logging.Logger.manager.loggerDict.get(name)
        if isinstance(found, logging.Logger):
            return found
        name = name.rpartition(".")[0]
    return logging.root


def _unhandled(record: logging.LogRecord, logger: logging.Logger) -> None:
    """What Python 3.13's `logging.Logger.callHandlers` does with `record`, handed to `logger`,
    where it finds no handler: `logging.lastResort` as it stands now handles it, or, where that
    is None, one warning that no handler could be found is written, `logger`'s name as Python
    writes it. The CLI's own `callHandlers` (`cli._own_emit.call_handlers`) escapes that name,
    but this runs only where `_TAKEN` is the one handler on the record's way, which no CLI
    invocation leaves, as its stderr handler stays on the root."""
    resort = logging.lastResort
    if resort:
        if record.levelno >= resort.level:
            resort.handle(record)
    elif logging.raiseExceptions and not logging.Logger.manager.emittedNoHandlerWarning:
        sys.stderr.write(f'No handlers could be found for logger "{logger.name}"\n')
        logging.Logger.manager.emittedNoHandlerWarning = True


def _of_a_library(record: logging.LogRecord) -> bool:
    # `logging.makeLogRecord` gives a record no logger's name: None
    return str(record.name).partition(".")[0] != "pivot"
