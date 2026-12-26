"""A settle read's block (`library_logs.kept_for_stage`) in a program's own process, beside the
handlers, record factories, last resorts and logging configuration the program sets up and
changes, in this process or a program of its own: the read keeps the line of each library
WARNING that reaches the root, no library record of it shows through a handler that filters
with `library_logs.shown`, and the reads' root handler comes off the root once no read is open."""

from __future__ import annotations

import contextvars
import io
import json
import logging
import logging.handlers
import queue
import sys
import threading
from typing import TYPE_CHECKING, override

import pytest

from pivot import library_logs
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable
    from types import TracebackType

    from tests.remote.conftest import ModuleLockHolder


class _Shown(logging.Handler):
    """A root handler that filters as the CLI's stderr handler does (`library_logs.shown`): the
    messages of the records it shows."""

    def __init__(self) -> None:
        super().__init__()
        self.addFilter(library_logs.shown)
        self.messages: list[str] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class _Ending(logging.Handler):
    """A root handler of the program's that, as it handles the record whose message is `message`,
    lets another read's block end (`leave`) and waits until it has (`left`). `other_left` is
    whether that wait ended by `left`, which the row asserts, as an assertion here would fail the
    logging call, not the row."""

    def __init__(self, message: str, leave: threading.Event, left: threading.Event) -> None:
        super().__init__()
        self._message: str = message
        self._leave: threading.Event = leave
        self._left: threading.Event = left
        self.other_left: bool | None = None

    @override
    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == self._message:
            self._leave.set()
            self.other_left = self._left.wait(10)


def _helper_read_held_open(
    opened: threading.Event,
    may_end: threading.Event,
    ended: threading.Event,
    waited: list[bool],
    kept: list[str],
) -> None:
    """A settle read that tells `opened` once its block is open and ends once `may_end` is set;
    whether its wait ended by `may_end` goes on `waited`, its lines on `kept`, then it tells
    `ended`. The row checks the wait, as an assertion here would fail only this thread."""
    with library_logs.kept_for_stage() as lines:
        opened.set()
        waited.append(may_end.wait(10))
    kept.extend(lines)
    ended.set()


def _helper_read_logging(kept: list[str], message: str) -> None:
    """A settle read whose library logs a WARNING of `message`; its lines go on `kept`."""
    with library_logs.kept_for_stage() as lines:
        logging.getLogger("library.reads").warning(message)
    kept.extend(lines)


def _helper_read_logging_when_let(
    opened: threading.Event,
    may_log: threading.Event,
    waited: list[bool],
    kept: list[str],
    message: str,
) -> None:
    """A settle read that tells `opened` once its block is open, and whose library logs a
    WARNING of `message` once `may_log` is set; whether its wait ended by `may_log` goes on
    `waited`, and its lines on `kept`. The row checks the wait outside this thread."""
    with library_logs.kept_for_stage() as lines:
        opened.set()
        waited.append(may_log.wait(10))
        logging.getLogger("library.reads").warning(message)
    kept.extend(lines)


def test_a_library_warning_of_a_settle_read_keeps_its_line_while_another_reads_block_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two settle reads at once. Read B's library WARNING is handled first by a handler of the
    program's on the root, ahead of the one the reads add there; while it runs, read A's block
    ends. B's warning still gives B its line, once, and A none, as the reads' handler stands
    while B's read is open; a handler that filters as the CLI's does shows neither read's
    library record."""
    root = logging.getLogger()
    a_in, a_leave, a_left = threading.Event(), threading.Event(), threading.Event()
    shown = _Shown()
    ending = _Ending("B: a library warning", a_leave, a_left)
    monkeypatch.setattr(root, "handlers", [shown, ending])
    caplog.set_level(logging.INFO)
    kept_a, kept_b = list[str](), list[str]()
    waited = list[bool]()
    a = threading.Thread(
        target=_helper_read_held_open, args=(a_in, a_leave, a_left, waited, kept_a), daemon=True
    )
    a.start()
    assert a_in.wait(10), "read A's block did not open"
    b = threading.Thread(
        target=_helper_read_logging, args=(kept_b, "B: a library warning"), daemon=True
    )
    b.start()
    b.join(10)
    a_leave.set()
    a.join(10)

    assert waited == [True], "read A ended before it was let go"
    assert ending.other_left, "read A's block did not end"
    assert not (a.is_alive() or b.is_alive()), "a read's thread did not end"
    assert (kept_a, kept_b) == ([], ["WARNING: B: a library warning"])
    assert shown.messages == []


def test_the_reads_handler_stands_on_the_root_until_the_last_open_read_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two settle reads overlap: B opens while A is open, and A ends first. B's library WARNING,
    logged after A ended, still gives B its line and does not show through a handler that
    filters as the CLI's does; once B ends too, the root holds the program's handlers alone."""
    root = logging.getLogger()
    shown = _Shown()
    monkeypatch.setattr(root, "handlers", [shown])
    caplog.set_level(logging.INFO)
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    kept = list[str]()
    waited_a, waited_b = list[bool](), list[bool]()
    a = threading.Thread(
        target=_helper_read_held_open, args=(a_in, b_in, a_out, waited_a, list[str]()), daemon=True
    )
    a.start()
    assert a_in.wait(10), "read A's block did not open"
    b = threading.Thread(
        target=_helper_read_logging_when_let,
        args=(b_in, a_out, waited_b, kept, "B: logged after A ended"),
        daemon=True,
    )
    b.start()
    b.join(10)
    a.join(10)

    assert (waited_a, waited_b) == ([True], [True]), (
        "read A ended before B opened, or B logged before A ended"
    )
    assert not (a.is_alive() or b.is_alive()), "a read's thread did not end"
    assert kept == ["WARNING: B: logged after A ended"], "B's line was lost once A ended"
    assert shown.messages == []
    assert root.handlers == [shown], "the reads' handler stayed on the root after both ended"


def _helper_adds(
    root: logging.Logger, before: list[logging.Handler], own: logging.Handler
) -> list[logging.Handler]:
    """The program adds `own` to the root's handlers, which were `before`: what it means the
    root to hold."""
    root.addHandler(own)
    return [*before, own]


def _helper_replaces(
    root: logging.Logger, _before: list[logging.Handler], own: logging.Handler
) -> list[logging.Handler]:
    """The program puts in place a list of the root's handlers that holds `own` alone: what it
    means the root to hold."""
    root.handlers = [own]
    return [own]


@pytest.mark.parametrize(
    "change",
    [pytest.param(_helper_adds, id="added"), pytest.param(_helper_replaces, id="replaced")],
)
def test_a_handler_the_program_puts_on_the_root_during_a_read_stays_after_it(
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[
        [logging.Logger, list[logging.Handler], logging.Handler], list[logging.Handler]
    ],
) -> None:
    """While a settle read is open, the program adds a handler to the root logger, or puts in
    place a list of the root's handlers of its own. Once the read ends, the root holds what the
    program meant it to, and nothing the read put there."""
    root = logging.getLogger()
    before: list[logging.Handler] = [_Shown()]
    monkeypatch.setattr(root, "handlers", list(before))
    own = logging.NullHandler()

    with library_logs.kept_for_stage():
        meant = change(root, before, own)

    assert root.handlers == meant


def test_a_read_opened_while_another_is_open_puts_back_the_handler_the_program_took_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """While a settle read is open, the program puts in place root handlers of its own without
    the one the read put there, and a second read opens before the first ends. The second read
    puts the reads' handler back: its library WARNING gives it its line and does not show
    through the program's handler, which filters as the CLI's does."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.INFO)
    shown = _Shown()

    with library_logs.kept_for_stage():
        root.handlers = [shown]
        with library_logs.kept_for_stage() as lines:
            logging.getLogger("library.reads").warning("logged in the second read")

    assert (lines, shown.messages) == (["WARNING: logged in the second read"], [])


def test_basic_config_after_a_read_ended_sets_up_the_programs_handler(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A program with no logging set up makes a settle read, then, once it has ended, calls
    `logging.basicConfig`, which sets up a handler only where the root holds none: the
    program's handler stands, and a library's INFO record logged then shows through it."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    written = io.StringIO()

    with library_logs.kept_for_stage():
        pass
    logging.basicConfig(level=logging.INFO, stream=written, format="%(name)s: %(message)s")
    logging.getLogger("library.reads").info("logged after the read")

    assert written.getvalue().splitlines() == ["library.reads: logged after the read"]


class _InterruptedOnce(list[logging.Handler]):
    """A list of the root's handlers whose first membership test raises `KeyboardInterrupt`, as a
    Ctrl-C would that lands once a read's start has counted the read open."""

    def __init__(self) -> None:
        super().__init__()
        self._raised: bool = False

    @override
    def __contains__(self, value: object) -> bool:
        if not self._raised:
            self._raised = True
            raise KeyboardInterrupt
        return super().__contains__(value)


def _helper_interrupted_as_it_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """A settle read's block whose start is interrupted once it counted the read open."""
    monkeypatch.setattr(logging.getLogger(), "handlers", _InterruptedOnce())
    with pytest.raises(KeyboardInterrupt), library_logs.kept_for_stage():
        pass


class _InterruptedCall:
    """`call`, but its first call raises `KeyboardInterrupt`, as a Ctrl-C landing as that call
    begins would."""

    def __init__(self, call: Callable[..., object]) -> None:
        self._call: Callable[..., object] = call
        self._raised: bool = False

    def __call__(self, *args: object, **kwargs: object) -> object:
        if not self._raised:
            self._raised = True
            raise KeyboardInterrupt
        return self._call(*args, **kwargs)


def _helper_interrupted_as_it_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """A settle read's block whose end is interrupted as it begins to take the reads' handler
    off the root, where it looks the root logger up."""
    with pytest.raises(KeyboardInterrupt), library_logs.kept_for_stage():
        monkeypatch.setattr(logging, "getLogger", _InterruptedCall(logging.getLogger))


def _helper_left_in_another_context(_monkeypatch: pytest.MonkeyPatch) -> None:
    """A settle read's block the program opens in a copy of its context and leaves in its own,
    where the block cannot put its context variable back."""
    block = library_logs.kept_for_stage()
    contextvars.copy_context().run(block.__enter__)
    with pytest.raises(ValueError, match="different Context"):
        block.__exit__(None, None, None)


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param(_helper_interrupted_as_it_opens, id="interrupted-as-it-opens"),
        pytest.param(_helper_interrupted_as_it_ends, id="interrupted-as-it-ends"),
        pytest.param(_helper_left_in_another_context, id="left-in-another-context"),
    ],
)
def test_a_read_that_raises_as_it_opens_or_ends_leaves_no_read_open(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing: Callable[[pytest.MonkeyPatch], None],
) -> None:
    """A program with no logging set up makes a settle read whose block raises as it opens,
    interrupted once it counted the read open, or as it ends, interrupted as its end begins or
    left in another context than the one it opened in; then a read that ends as usual. No read
    stays open: the root holds no handler of the reads', and `logging.basicConfig` sets up the
    program's handler."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    written = io.StringIO()

    failing(monkeypatch)
    with library_logs.kept_for_stage():
        pass
    logging.basicConfig(level=logging.INFO, stream=written, format="%(name)s: %(message)s")
    logging.getLogger("library.reads").info("logged after the reads")

    assert written.getvalue().splitlines() == ["library.reads: logged after the reads"]


def test_a_record_handled_on_another_thread_as_a_read_ends_reaches_each_root_handler(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """While a settle read is open, the program adds two handlers to the root, after the one the
    read put there. Another thread logs a record; while the first of the program's handlers
    handles it, the read ends and its handler comes off the root. The record still reaches the
    program's second handler, and the root then holds the program's two handlers."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.INFO)
    leave, left, opened = threading.Event(), threading.Event(), threading.Event()
    waited = list[bool]()
    ending = _Ending("X: logged as the read ends", leave, left)
    after = _Shown()

    reader = threading.Thread(
        target=_helper_read_held_open, args=(opened, leave, left, waited, list[str]()), daemon=True
    )
    reader.start()
    assert opened.wait(10), "the read's block did not open"
    root.addHandler(ending)
    root.addHandler(after)
    other = threading.Thread(
        target=logging.getLogger("library.other").warning,
        args=("X: logged as the read ends",),
        daemon=True,
    )
    other.start()
    other.join(10)
    reader.join(10)

    assert waited == [True], "the read ended before the record reached the ending handler"
    assert ending.other_left, "the read did not end"
    assert not (other.is_alive() or reader.is_alive()), "a thread did not end"
    assert after.messages == ["X: logged as the read ends"], "the record skipped a root handler"
    assert root.handlers == [ending, after]


def test_a_reads_start_and_end_wait_while_another_thread_holds_loggings_module_lock(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hold_the_module_lock: Callable[[], ModuleLockHolder],
    reaching_the_module_lock: Callable[[], threading.Event],
) -> None:
    """Another thread holds logging's module lock, as `logging.getLogger` does while it makes a
    logger. Once a settle read's start has begun to take that lock, its block has not opened, and
    it opens once the lock is let go; the lock held again, once the read's end has begun to take
    it, the read has not ended, and it ends once the lock is let go: the reads' handler goes on
    and off the root under the lock `logging.Logger.addHandler` and `logging.basicConfig` take."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    opened, may_end, ended = threading.Event(), threading.Event(), threading.Event()
    waited = list[bool]()
    at_the_start = hold_the_module_lock()
    start_reached = reaching_the_module_lock()
    reader = threading.Thread(
        target=_helper_read_held_open,
        args=(opened, may_end, ended, waited, list[str]()),
        daemon=True,
    )
    reader.start()
    start_reached_the_lock = start_reached.wait(10)
    opened_while_held = opened.is_set()
    at_the_start.release.set()
    at_the_start.thread.join(10)
    opened_once_let_go = opened.wait(10)
    at_the_end = hold_the_module_lock()
    end_reached = reaching_the_module_lock()
    may_end.set()
    end_reached_the_lock = end_reached.wait(10)
    ended_while_held = ended.is_set()
    at_the_end.release.set()
    at_the_end.thread.join(10)
    reader.join(10)

    assert not any(
        thread.is_alive() for thread in (at_the_start.thread, at_the_end.thread, reader)
    ), "a thread did not end"
    assert (opened_while_held, opened_once_let_go, ended_while_held, ended.is_set()) == (
        False,
        True,
        False,
        True,
    )
    assert (start_reached_the_lock, end_reached_the_lock) == (True, True), (
        "the read's start or end did not take logging's module lock"
    )
    assert waited == [True], "the read ended before the row let it go"
    assert (at_the_start.let_go, at_the_end.let_go) == (True, True), (
        "the row did not let logging's module lock go"
    )
    assert root.handlers == []


def _helper_pythons_last_resort(monkeypatch: pytest.MonkeyPatch, err: io.StringIO) -> None:
    """`logging.lastResort` as Python made it, writing to `sys.stderr`, which is `err`."""
    monkeypatch.setattr(sys, "stderr", err)


def _helper_programs_last_resort(monkeypatch: pytest.MonkeyPatch, err: io.StringIO) -> None:
    """A last resort of the program's own, of WARNING, writing to `err`, in place of Python's."""
    resort = logging.StreamHandler(err)
    resort.setLevel(logging.WARNING)
    monkeypatch.setattr(logging, "lastResort", resort)


def _helper_read_logging_own_then_library(
    inside: threading.Event, logged: threading.Event, waited: list[bool], kept: list[str]
) -> None:
    """A settle read that tells `inside` once its block is open and, once `logged` is set, logs
    a warning of Pivot's own and then one of a library; whether its wait ended by `logged` goes
    on `waited`, and its lines on `kept`."""
    with library_logs.kept_for_stage() as lines:
        inside.set()
        waited.append(logged.wait(10))
        logging.getLogger("pivot.remote.run_cache").warning("own, inside the block")
        logging.getLogger("library.reads").warning("library, inside the block")
    kept.extend(lines)


@pytest.mark.parametrize(
    "last_resort",
    [
        pytest.param(_helper_pythons_last_resort, id="pythons"),
        pytest.param(_helper_programs_last_resort, id="programs"),
    ],
)
def test_a_program_with_no_logging_set_up_prints_every_record_but_a_reads_library_lines(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    last_resort: Callable[[pytest.MonkeyPatch, io.StringIO], None],
) -> None:
    """A program that runs the engine in its own process and set up no logging (no root handler,
    root at WARNING): the last resort, Python's or one the program put in its place, prints
    Pivot's and a library's warnings logged with no read open, before a settle read's block and
    once it ended, and, while that block is open on another thread, the engine's warning for
    another stage, a library's warning logged on another thread, and Pivot's own warning inside
    the block, as `main` printed them; the library's warning inside the block it does not print,
    and the block keeps that warning's line. The library's loggers hold no handler (botocore's
    hold a `NullHandler`, so the last resort never takes their records)."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    err = io.StringIO()
    last_resort(monkeypatch, err)
    logging.getLogger("pivot.remote.run_cache").warning("own, before the block")
    logging.getLogger("library.reads").warning("library, before the block")
    inside, logged = threading.Event(), threading.Event()
    waited, kept = list[bool](), list[str]()
    reader = threading.Thread(
        target=_helper_read_logging_own_then_library,
        args=(inside, logged, waited, kept),
        daemon=True,
    )
    reader.start()
    assert inside.wait(10), "the read's block did not open"
    logging.getLogger("pivot.engine.engine").warning("p/other: remote run cache miss")
    other = threading.Thread(
        target=logging.getLogger("library.other").warning,
        args=("library, another thread",),
        daemon=True,
    )
    other.start()
    other.join(10)
    logged.set()
    reader.join(10)
    logging.getLogger("pivot.remote.run_cache").warning("own, after the block")
    logging.getLogger("library.reads").warning("library, after the block")

    assert waited == [True], "the other thread's records were not logged"
    assert not (other.is_alive() or reader.is_alive()), "a thread did not end"
    assert err.getvalue().splitlines() == [
        "own, before the block",
        "library, before the block",
        "p/other: remote run cache miss",
        "library, another thread",
        "own, inside the block",
        "own, after the block",
        "library, after the block",
    ]
    assert kept == ["WARNING: library, inside the block"]


def test_a_record_no_handler_takes_while_a_read_is_open_warns_once_as_python_does(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A program that set up no logging and set `logging.lastResort` to None: while a settle
    read is open, which puts its own handler on the root, two of Pivot's records, which no other
    handler takes, give stderr Python's one warning that no handler could be found for the
    first's logger, as with no read open; a library's record inside the read gives none, and
    its line is kept."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(logging, "lastResort", None)
    monkeypatch.setattr(logging, "raiseExceptions", True)
    monkeypatch.setattr(logging.Logger.manager, "emittedNoHandlerWarning", False)
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)

    with library_logs.kept_for_stage() as lines:
        logging.getLogger("library.reads").warning("library, inside the block")
        logging.getLogger("pivot.remote.run_cache").warning("own, inside the block")
        logging.getLogger("pivot.engine.engine").warning("own again, inside the block")

    assert err.getvalue().splitlines() == [
        'No handlers could be found for logger "pivot.remote.run_cache"'
    ]
    assert lines == ["WARNING: library, inside the block"]


def test_a_record_no_handler_takes_warns_with_the_name_of_the_logger_it_was_handed_to(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A program that set up no logging and set `logging.lastResort` to None hands a record named
    for one logger to another, outside a settle read that is open: stderr gets Python's warning
    that no handler could be found, naming the logger the record was handed to, as Python's
    `Logger.callHandlers` names it."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(logging, "lastResort", None)
    monkeypatch.setattr(logging, "raiseExceptions", True)
    monkeypatch.setattr(logging.Logger.manager, "emittedNoHandlerWarning", False)
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    handing = logging.getLogger("library.handing")
    monkeypatch.setattr(handing, "handlers", [])
    made = logging.makeLogRecord(
        {
            "name": "library.named_on_the_record",
            "msg": "handed on",
            "levelno": logging.WARNING,
            "levelname": "WARNING",
        }
    )

    with library_logs.kept_for_stage():
        contextvars.Context().run(handing.handle, made)

    assert err.getvalue().splitlines() == [
        'No handlers could be found for logger "library.handing"'
    ]


def test_a_program_that_hands_records_to_another_thread_filters_where_it_takes_them(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A program hands its records to another thread (`logging.handlers.QueueHandler` on the
    root, a `QueueListener` behind it) and filters with `library_logs.shown` the handler that
    takes each record on the logging call's thread, where the read's context is: the handler
    behind the listener gets Pivot's record logged inside a settle read and none of the read's
    library records, whose line the read keeps."""
    root = logging.getLogger()
    queued = queue.SimpleQueue[logging.LogRecord]()
    taking = logging.handlers.QueueHandler(queued)
    taking.addFilter(library_logs.shown)
    monkeypatch.setattr(root, "handlers", [taking])
    caplog.set_level(logging.INFO)
    behind = logging.handlers.BufferingHandler(capacity=100)
    listener = logging.handlers.QueueListener(queued, behind)

    listener.start()
    try:
        with library_logs.kept_for_stage() as lines:
            logging.getLogger("library.reads").warning("library, inside the block")
            logging.getLogger("pivot.remote.run_cache").warning("own, inside the block")
    finally:
        listener.stop()

    assert [record.getMessage() for record in behind.buffer] == ["own, inside the block"]
    assert lines == ["WARNING: library, inside the block"]


def _helper_filtered(monkeypatch: pytest.MonkeyPatch, logger: logging.Logger) -> None:
    """`logger` with a filter of the program's that passes only another logger's records, so it
    drops each of `logger`'s."""
    monkeypatch.setattr(logger, "filters", [logging.Filter(f"{logger.name}_elsewhere")])


def _helper_unpropagated(monkeypatch: pytest.MonkeyPatch, logger: logging.Logger) -> None:
    """`logger` passing no record on to its parents."""
    monkeypatch.setattr(logger, "propagate", False)


@pytest.mark.parametrize(
    ("never_at_the_root", "printed"),
    [
        pytest.param(_helper_filtered, [], id="filtered"),
        pytest.param(_helper_unpropagated, ["a library's warning"], id="unpropagated"),
    ],
)
def test_a_library_record_that_never_reaches_the_root_gives_its_stage_no_line(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    never_at_the_root: Callable[[pytest.MonkeyPatch, logging.Logger], None],
    printed: list[str],
) -> None:
    """Inside a settle read's block, a library logs a WARNING through a logger with no handler
    whose own filter drops it, or that passes no record to its parents. Neither reaches the
    root, whose handler in a stage's worker never saw such a record: the stage gets no line, a
    root handler that filters as the CLI's does shows nothing, and Python handles the record as
    it would outside the block, its last resort printing the one that does not propagate."""
    root = logging.getLogger()
    shown = _Shown()
    monkeypatch.setattr(root, "handlers", [shown])
    caplog.set_level(logging.INFO)
    err = io.StringIO()
    resort = logging.StreamHandler(err)
    resort.setLevel(logging.WARNING)
    monkeypatch.setattr(logging, "lastResort", resort)
    library = logging.getLogger("library.reads")
    monkeypatch.setattr(library, "handlers", [])
    never_at_the_root(monkeypatch, library)

    with library_logs.kept_for_stage() as lines:
        library.warning("a library's warning")

    assert (lines, shown.messages, err.getvalue().splitlines()) == ([], [], printed)


def test_a_record_a_program_makes_by_hand_inside_a_read_raises_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inside a settle read's block, a program makes a WARNING record with
    `logging.makeLogRecord`, which names no logger, and hands it to the root logger. Neither call
    raises; the record, which no Pivot logger made, gives the stage its line and does not show
    through a handler that filters as the CLI's does."""
    root = logging.getLogger()
    shown = _Shown()
    monkeypatch.setattr(root, "handlers", [shown])

    with library_logs.kept_for_stage() as lines:
        try:
            made = logging.makeLogRecord(
                {"msg": "made by hand", "levelno": logging.WARNING, "levelname": "WARNING"}
            )
            root.handle(made)
        except Exception as error:  # noqa: BLE001 - the row names what the program's calls raised
            ended = type(error).__name__
        else:
            ended = "returned"

    assert (ended, lines, shown.messages) == ("returned", ["WARNING: made by hand"], [])


@pytest.mark.parametrize(
    ("name", "handed_to", "root_held", "printed"),
    [
        pytest.param(
            "library.walked.unmade", "library.walked", [], [], id="unmade-to-its-nearest-above"
        ),
        pytest.param("library.walked.unmade", "", [], ["by hand"], id="unmade-to-the-root"),
        pytest.param(
            "library.walked.unmade", "library.other", [], ["by hand"], id="unmade-to-another"
        ),
        pytest.param("library.made.child", "", [], ["by hand"], id="made-to-the-root"),
        pytest.param(None, "", [], ["by hand"], id="no-name-to-the-root"),
        pytest.param(
            "unmade_library.other",
            "",
            [logging.NullHandler()],
            [],
            id="unmade-to-the-root-holding-a-handler",
        ),
    ],
)
def test_a_record_a_program_hands_a_logger_is_handled_as_python_handles_it_while_a_read_is_open(
    monkeypatch: pytest.MonkeyPatch,
    name: str | None,
    handed_to: str,
    root_held: list[logging.Handler],
    printed: list[str],
) -> None:
    """While a settle read is open, which puts its handler on the root, a program makes a
    library's WARNING record and hands it, outside the read, to a logger: the nearest logger
    above a name no logger has, the root, or a logger its name does not give. The loggers of
    `library.walked` and `library.made` hold a `NullHandler`, as botocore's does. The last resort
    prints the record exactly where Python's own handling, with no read open, does: where
    neither the logger it was handed to nor any above it holds a handler."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", root_held)
    err = io.StringIO()
    _helper_programs_last_resort(monkeypatch, err)
    for holding in ("library.walked", "library.made"):
        monkeypatch.setattr(logging.getLogger(holding), "handlers", [logging.NullHandler()])
    for bare in ("library.made.child", "library.other"):
        monkeypatch.setattr(logging.getLogger(bare), "handlers", [])
    made = logging.makeLogRecord(
        {"name": name, "msg": "by hand", "levelno": logging.WARNING, "levelname": "WARNING"}
    )

    with library_logs.kept_for_stage():
        contextvars.Context().run(logging.getLogger(handed_to).handle, made)

    assert err.getvalue().splitlines() == printed


@pytest.mark.parametrize(
    ("name", "holding", "printed"),
    [
        pytest.param(
            "library.holding.unmade", "library.holding", [], id="below-a-logger-holding-one"
        ),
        pytest.param("unmade_top.x", "", [], id="under-a-root-holding-one"),
        pytest.param("unmade_top.y", "library.elsewhere", ["by hand"], id="with-none-on-its-way"),
    ],
)
def test_a_record_handed_to_the_reads_handler_itself_is_walked_from_its_names_logger(
    monkeypatch: pytest.MonkeyPatch, name: str, holding: str, printed: list[str]
) -> None:
    """While a settle read is open, a program hands a library's WARNING record named by no
    logger straight to the reads' handler, outside the read, as a `QueueListener` given the
    root's handlers does, so no logger's `callHandlers` hands it on. Its way to the root starts
    at the nearest logger above its name, else the root: where a logger on that way holds a
    handler (a `NullHandler` here) the last resort does not print it, and where none does it
    prints it."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    err = io.StringIO()
    _helper_programs_last_resort(monkeypatch, err)
    monkeypatch.setattr(logging.getLogger(holding), "handlers", [logging.NullHandler()])
    made = logging.makeLogRecord(
        {"name": name, "msg": "by hand", "levelno": logging.WARNING, "levelname": "WARNING"}
    )

    with library_logs.kept_for_stage():
        contextvars.Context().run(library_logs._TAKEN.handle, made)

    assert err.getvalue().splitlines() == printed


class _OwnTraceback(logging.Formatter):
    """A formatter of the program's own that writes each traceback as one line of its own."""

    @override
    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None]
        | tuple[None, None, None],
    ) -> str:
        return "the program's own traceback"


def _helper_ahead(root: logging.Logger, own: logging.Handler) -> None:
    """The program puts in place a list of the root's handlers with `own` ahead of the rest."""
    root.handlers = [own, *root.handlers]


def _helper_behind(root: logging.Logger, own: logging.Handler) -> None:
    """The program adds `own` to the root's handlers, after the rest."""
    root.addHandler(own)


@pytest.mark.parametrize(
    "place",
    [pytest.param(_helper_ahead, id="ahead"), pytest.param(_helper_behind, id="behind")],
)
def test_a_reads_line_and_the_programs_handler_each_write_their_own_traceback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    place: Callable[[logging.Logger, logging.Handler], None],
) -> None:
    """Inside a settle read's block, the program puts a handler of its own on the root, ahead of
    the one the read put there or after it, and a library logs a WARNING with its error's
    traceback. The stage's line carries Python's traceback, and the program's handler writes the
    traceback its own formatter gives."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.INFO)
    written = io.StringIO()
    own = logging.StreamHandler(written)
    own.setFormatter(_OwnTraceback("%(message)s"))

    with library_logs.kept_for_stage() as lines:
        place(root, own)
        try:
            raise ValueError("the library's error")
        except ValueError:
            logging.getLogger("library.reads").warning("a library's warning", exc_info=True)

    assert written.getvalue().splitlines() == ["a library's warning", "the program's own traceback"]
    assert [(line.splitlines()[0], line.splitlines()[-1]) for line in lines] == [
        ("WARNING: a library's warning", "ValueError: the library's error")
    ], lines


# A program that sets up the CLI's stderr handler (`cli._setup_logging`) and makes two settle
# reads, each printing its lines as one JSON list on stdout, with `{between}` run between them;
# each read logs a library's WARNING and INFO and Pivot's own WARNING
_TWO_READS = """\
import json
import logging

from pivot import cli, library_logs

saved = logging.getLogRecordFactory()
cli._setup_logging(verbose=False, quiet=False)


def read(name):
    with library_logs.kept_for_stage() as lines:
        logging.getLogger("botocore.credentials").warning("%s: a library's warning", name)
        logging.getLogger("botocore.credentials").info("%s: a library's info", name)
        logging.getLogger("pivot.remote.run_cache").warning("%s: Pivot's own warning", name)
    print(json.dumps(lines))


read("first")
{between}
read("second")
"""


@pytest.mark.parametrize(
    "between",
    [
        pytest.param(
            "logging.setLogRecordFactory(lambda *a, **k: logging.LogRecord(*a, **k))",
            id="factory-replaced",
        ),
        pytest.param("logging.setLogRecordFactory(saved)", id="factory-put-back"),
        pytest.param("logging.getLogger().handlers.clear()", id="root-handlers-cleared"),
    ],
)
def test_what_a_program_changes_after_a_read_leaves_the_next_reads_capture_on(
    tmp_path: pathlib.Path, between: str
) -> None:
    """A program, in a process of its own, sets up the CLI's stderr handler and makes two settle
    reads; between them it sets a record factory that calls none it replaced, puts back the
    factory it saved before its first read, or takes every handler off the root logger. The
    second read keeps its library WARNING's line as the first does, and stderr shows Pivot's own
    warning of each read and no library line: the CLI's handler shows the first, and the
    second's where it still stands, else Python's last resort."""
    (tmp_path / "home").mkdir()
    program = _TWO_READS.replace("{between}", between)

    proc = helpers.run_cli(tmp_path, tmp_path / "home", sys.executable, "-c", program, timeout=60)

    assert proc.returncode == 0, proc.stderr
    assert [json.loads(line) for line in proc.stdout.splitlines()] == [
        ["WARNING: first: a library's warning"],
        ["WARNING: second: a library's warning"],
    ], proc.stdout
    assert proc.stderr.splitlines() == [
        "first: Pivot's own warning",
        "second: Pivot's own warning",
    ], proc.stderr


# A program that, while a settle read is open on its main thread, hands a library's WARNING record
# to the root's one handler, the reads', on a second thread, as a `QueueListener` given the root's
# handlers does, so that handler finds the record's logger from its name; and runs
# `logging.config.dictConfig` on a third. The record's name holds the call the first time the
# reads' handler reads it, so under that handler's lock, until `dictConfig`, which takes logging's
# module lock and then each handler's, holds the module lock. It prints whether both threads
# ended within 10 s, and ends at once either way, as threads stuck on logging's locks would hold
# up its exit
_CONFIGURED_AS_HANDLED = """\
import logging
import logging.config
import os
import threading
import time

from pivot import library_logs

armed, held, go_on = threading.Event(), threading.Event(), threading.Event()


class Name(str):
    def hold(self):
        if armed.is_set() and not held.is_set():
            held.set()
            go_on.wait(10)

    def __hash__(self):
        self.hold()
        return str.__hash__(self)

    def __bool__(self):
        self.hold()
        return True


with library_logs.kept_for_stage():
    armed.set()
    record = logging.makeLogRecord(
        {"name": Name("library.reads"), "msg": "a library warning", "levelno": logging.WARNING}
    )
    (reads_handler,) = logging.getLogger().handlers
    call = threading.Thread(target=reads_handler.handle, args=(record,), daemon=True)
    call.start()
    held.wait(10)
    config = {"version": 1, "disable_existing_loggers": False}
    configuring = threading.Thread(target=logging.config.dictConfig, args=(config,), daemon=True)
    configuring.start()
    waited = time.monotonic() + 10
    while time.monotonic() < waited and logging._lock.acquire(blocking=False):
        logging._lock.release()
        time.sleep(0.001)
    go_on.set()
    call.join(10)
    configuring.join(10)
    stuck = call.is_alive() or configuring.is_alive()
    print("still running after 10 s" if stuck else "both ended", flush=True)
    os._exit(0)
"""


def test_dict_config_while_another_threads_record_reaches_the_reads_handler_ends(
    tmp_path: pathlib.Path,
) -> None:
    """A program, in a process of its own, runs `logging.config.dictConfig` on one thread while
    a library record another thread hands the reads' root handler, outside the open read, is
    being handled by it: both end, and the last resort prints the record, as the program set up
    no handler of its own."""
    (tmp_path / "home").mkdir()

    proc = helpers.run_cli(
        tmp_path, tmp_path / "home", sys.executable, "-c", _CONFIGURED_AS_HANDLED, timeout=60
    )

    assert (proc.returncode, proc.stdout.splitlines()) == (0, ["both ended"]), proc.stderr
    assert proc.stderr.splitlines() == ["a library warning"], proc.stderr
