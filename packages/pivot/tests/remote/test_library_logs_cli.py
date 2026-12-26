"""A settle read's block (`library_logs.kept_for_stage`) while the program runs Pivot's CLI in
its own process: the CLI's start, setup and put-back of the handlers keep the reads' handler on
the root while a read is open, in its place, change no handler list a logging call on another
thread may be walking, and give back the program's lists."""

from __future__ import annotations

import functools
import io
import logging
import logging.handlers
import threading
import uuid
from typing import TYPE_CHECKING, override

import pytest

from pivot import cli, library_logs
from tests import conftest
from tests.remote import test_library_logs as in_process

if TYPE_CHECKING:
    import contextlib
    import pathlib
    from collections.abc import Callable

    import click.testing

    from tests.remote.conftest import ModuleLockHolder

# The CLI's own setup of its logging, which a row's stand-in for it calls first
_SETUP_LOGGING = cli._setup_logging
# A pipeline with no stage, so `pivot list` exits 0
_EMPTY_PIPELINE = """\
from pivot.compose import Pipeline

with Pipeline("test") as pipeline:
    pass
"""


class _SettingUpThenEnding:
    """The CLI's setup, optionally ending the read by setting `may_end`. The event `read_ended`
    signals that the read has ended. `ended_by_return` records the wait's result where `ends`
    is True, else the event's state when setup returns. The row checks it outside `CliRunner`,
    which would keep an assertion raised here from the row."""

    def __init__(
        self, may_end: threading.Event, read_ended: threading.Event, *, ends: bool
    ) -> None:
        self._may_end: threading.Event = may_end
        self._read_ended: threading.Event = read_ended
        self._ends: bool = ends
        self.ended_by_return: bool | None = None

    def __call__(self, verbose: bool, quiet: bool) -> None:
        _SETUP_LOGGING(verbose, quiet)
        if self._ends:
            self._may_end.set()
            self.ended_by_return = self._read_ended.wait(10)
        else:
            self.ended_by_return = self._read_ended.is_set()


def test_the_cli_run_in_process_leaves_no_reads_handler_once_the_embedders_read_ended(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
) -> None:
    """An embedder with no logging set up runs the CLI in its own process while a settle read of
    its own is open on another thread, and that read ends while the CLI runs, once the CLI has
    set up its logging. The CLI then puts back the root's handlers as it found them, and the
    root holds none: `logging.basicConfig` sets up the embedder's handler, and a library's INFO
    record logged then shows through it."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    opened, may_end, read_ended = threading.Event(), threading.Event(), threading.Event()
    waited = list[bool]()
    setting_up = _SettingUpThenEnding(may_end, read_ended, ends=True)
    monkeypatch.setattr(cli, "_setup_logging", setting_up)
    reader = threading.Thread(
        target=in_process._helper_read_held_open,
        args=(opened, may_end, read_ended, waited, list[str]()),
        daemon=True,
    )
    reader.start()
    assert opened.wait(10), "the embedder's read did not open"
    with conftest.isolated_pivot_dir(runner, tmp_path) as project:
        (project / "pipeline.py").write_text(_EMPTY_PIPELINE)
        result = runner.invoke(cli.cli, ["--quiet", "list"])
    reader.join(10)
    written = io.StringIO()
    logging.basicConfig(level=logging.INFO, stream=written, format="%(name)s: %(message)s")
    logging.getLogger("library.reads").info("logged after the CLI")

    assert waited == [True], "the embedder's read ended before it was let go"
    assert not reader.is_alive(), "the embedder's read did not end"
    assert result.exit_code == 0, result.output
    assert setting_up.ended_by_return, "the embedder's read did not end while the CLI ran"
    assert written.getvalue().splitlines() == ["library.reads: logged after the CLI"]


def _helper_setting_up_then_logging(verbose: bool, quiet: bool) -> None:
    """The CLI's setup of its logging, after which a library logs a WARNING."""
    _SETUP_LOGGING(verbose, quiet)
    logging.getLogger("library.reads").warning("logged once the CLI set up its logging")


def test_the_cli_run_in_process_inside_an_embedders_read_keeps_that_reads_lines(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
) -> None:
    """An embedder with no logging set up runs the CLI in its own process inside a settle read
    of its own, and a library logs a WARNING in that read once the CLI has set up its logging.
    The CLI's setup leaves the reads' handler on the root while the read is open: the read keeps
    the WARNING's line, and the CLI's stderr shows none of it."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(cli, "_setup_logging", _helper_setting_up_then_logging)

    with conftest.isolated_pivot_dir(runner, tmp_path), library_logs.kept_for_stage() as lines:
        result = runner.invoke(cli.cli, ["--quiet", "list"])

    assert lines == ["WARNING: logged once the CLI set up its logging"], (
        "the CLI's setup took the reads' handler off the root while the read was open"
    )
    assert "logged once the CLI set up" not in result.stderr, result.stderr


class _PausingOnce(logging.Filter):
    """A filter that, as the record whose message is `message` first passes it, lets the row act
    (`go`) and waits until it has (`done`). `let_go` is whether that wait ended by `done`, which
    the row asserts, as an assertion here would fail the logging call, not the row."""

    def __init__(self, message: str, go: threading.Event, done: threading.Event) -> None:
        super().__init__()
        self._message: str = message
        self._go: threading.Event = go
        self._done: threading.Event = done
        self.let_go: bool | None = None

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage() == self._message and not self._go.is_set():
            self._go.set()
            self.let_go = self._done.wait(10)
        return True


def _helper_paused_ahead(
    monkeypatch: pytest.MonkeyPatch, pausing: logging.Filter
) -> list[logging.Handler]:
    """Two root handlers of the program's, the second paused by `pausing`, ahead of the one a
    read puts there: what the root holds once the read has ended."""
    # `logging.NullHandler.handle` runs no filter, so the program's handlers buffer instead
    paused = logging.handlers.BufferingHandler(capacity=100)
    paused.addFilter(pausing)
    held: list[logging.Handler] = [logging.handlers.BufferingHandler(capacity=100), paused]
    monkeypatch.setattr(logging.getLogger(), "handlers", list(held))
    return held


def _helper_paused_in_the_reads_handler(
    monkeypatch: pytest.MonkeyPatch, pausing: logging.Filter
) -> list[logging.Handler]:
    """No root handler of the program's, and the reads' handler paused by `pausing`: what the
    root holds once the read has ended."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    monkeypatch.setattr(library_logs._TAKEN, "filters", [pausing])
    return []


def _helper_setting_up_then_letting_go(
    done: threading.Event, reader: threading.Thread, verbose: bool, quiet: bool
) -> None:
    """The CLI's setup of its logging, after which the paused record goes on (`done`) and its
    read, on `reader`, ends."""
    _SETUP_LOGGING(verbose, quiet)
    done.set()
    reader.join(10)


@pytest.mark.parametrize(
    "paused",
    [
        pytest.param(_helper_paused_ahead, id="list-shrinks"),
        pytest.param(_helper_paused_in_the_reads_handler, id="list-grows"),
    ],
)
def test_the_cli_setting_up_while_another_thread_handles_a_reads_record_gives_it_one_line(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
    paused: Callable[[pytest.MonkeyPatch, logging.Filter], list[logging.Handler]],
) -> None:
    """An embedder runs the CLI in its own process while its settle read, on another thread,
    logs a library WARNING. A root handler is handling that record, one of the program's ahead
    of the reads' handler or the reads' own, as the CLI sets up its logging, which shrinks or
    grows the root's list. The read keeps one line of the WARNING, as the CLI gives the root a
    new list and the record's walk keeps the list it walks. Once the CLI has ended, the read
    having ended in it, the root holds the program's handlers, the list the record walked is
    as it was, and the library's logger, which the CLI did not change, holds its own list again."""
    root = logging.getLogger()
    caplog.set_level(logging.WARNING)
    go, done = threading.Event(), threading.Event()
    pausing = _PausingOnce("X: logged as the CLI sets up", go, done)
    held = paused(monkeypatch, pausing)
    kept = list[str]()
    reader = threading.Thread(
        target=in_process._helper_read_logging,
        args=(kept, "X: logged as the CLI sets up"),
        daemon=True,
    )
    setting_up = functools.partial(_helper_setting_up_then_letting_go, done, reader)
    monkeypatch.setattr(cli, "_setup_logging", setting_up)
    reader.start()
    assert go.wait(10), "the read's record did not reach the paused handler"
    started_with = root.handlers
    walked = [*started_with]
    untouched = logging.getLogger("library.reads").handlers
    try:
        with conftest.isolated_pivot_dir(runner, tmp_path) as project:
            (project / "pipeline.py").write_text(_EMPTY_PIPELINE)
            result = runner.invoke(cli.cli, ["--quiet", "list"])
        released = done.is_set()
    finally:
        done.set()
        reader.join(10)

    assert result.exit_code == 0, result.output
    assert released, "the CLI setup did not release the read before cleanup"
    assert pausing.let_go, "the row did not let the record go on"
    assert not reader.is_alive(), "the read's thread did not end"
    assert kept == ["WARNING: X: logged as the CLI sets up"]
    assert (root.handlers, started_with) == (held, walked)
    assert logging.getLogger("library.reads").handlers is untouched


def _helper_reading_then_setting_up(
    reader: threading.Thread,
    go: threading.Event,
    done: threading.Event,
    paused: list[bool],
    verbose: bool,
    quiet: bool,
) -> None:
    """Start the read on `reader` inside the CLI, wait until its record is paused at a root
    handler (`go`), then the CLI's setup of its logging; the record then goes on (`done`) and the
    read ends."""
    reader.start()
    try:
        paused.append(go.wait(10))
        _SETUP_LOGGING(verbose, quiet)
    finally:
        done.set()
        reader.join(10)


@pytest.mark.parametrize(
    "paused",
    [
        pytest.param(_helper_paused_ahead, id="list-shrinks"),
        pytest.param(_helper_paused_in_the_reads_handler, id="list-grows"),
    ],
)
def test_a_read_opened_in_the_cli_keeps_one_line_of_a_record_walking_as_the_cli_sets_up(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
    paused: Callable[[pytest.MonkeyPatch, logging.Filter], list[logging.Handler]],
) -> None:
    """An embedder runs the CLI in its own process, and a settle read of its own opens on another
    thread once the CLI has started, so its record walks the list the read gave the root. A root
    handler is handling that record, one of the program's ahead of the reads' handler or the
    reads' own, as the CLI sets up its logging, which shrinks or grows the root's list. The read
    keeps one line of the WARNING, as the setup gives the root a new list and the record's walk
    keeps the list it walks; once the CLI has ended, the root holds the program's handlers."""
    root = logging.getLogger()
    caplog.set_level(logging.WARNING)
    go, done = threading.Event(), threading.Event()
    pausing = _PausingOnce("X: logged as the CLI sets up", go, done)
    held = paused(monkeypatch, pausing)
    kept = list[str]()
    reader = threading.Thread(
        target=in_process._helper_read_logging,
        args=(kept, "X: logged as the CLI sets up"),
        daemon=True,
    )
    started = list[bool]()
    setting_up = functools.partial(_helper_reading_then_setting_up, reader, go, done, started)
    monkeypatch.setattr(cli, "_setup_logging", setting_up)

    with conftest.isolated_pivot_dir(runner, tmp_path) as project:
        (project / "pipeline.py").write_text(_EMPTY_PIPELINE)
        result = runner.invoke(cli.cli, ["--quiet", "list"])

    assert result.exit_code == 0, result.output
    assert started == [True], "the reader did not pause before the CLI set up logging"
    assert (go.is_set(), pausing.let_go) == (True, True), (
        "the record did not pause, or was not let go on"
    )
    assert not reader.is_alive(), "the read's thread did not end"
    assert kept == ["WARNING: X: logged as the CLI sets up"]
    assert root.handlers == held


@pytest.mark.parametrize(
    "read_ends_in_the_cli",
    [pytest.param(False, id="read-open-throughout"), pytest.param(True, id="read-ends-in-the-cli")],
)
def test_a_record_walking_the_roots_list_as_the_cli_runs_reaches_each_handler_after_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
    read_ends_in_the_cli: bool,
) -> None:
    """An embedder's settle read is open on another thread, and the program adds two handlers to
    the root after the reads' handler. Another thread logs a WARNING whose walk of the root's list
    pauses in the first of them while the embedder runs the CLI in process; the read stays open or
    ends during the CLI. Once the CLI has ended, the record still reaches the program's second
    handler, as Python's walk of a list nobody changed in place gives it: the list it walked is as
    it was, and the root holds it again where the read stayed open, as there the CLI's put-back
    changes nothing, and a new list where the read ended."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    opened, may_end, read_ended = threading.Event(), threading.Event(), threading.Event()
    waited = list[bool]()
    reader = threading.Thread(
        target=in_process._helper_read_held_open,
        args=(opened, may_end, read_ended, waited, list[str]()),
        daemon=True,
    )
    reader.start()
    assert opened.wait(10), "the read's block did not open"
    go, done = threading.Event(), threading.Event()
    paused = logging.handlers.BufferingHandler(capacity=100)
    pausing = _PausingOnce("X: walked across the CLI", go, done)
    paused.addFilter(pausing)
    after = logging.handlers.BufferingHandler(capacity=100)
    root.addHandler(paused)
    root.addHandler(after)
    other = threading.Thread(
        target=logging.getLogger("library.other").warning,
        args=("X: walked across the CLI",),
        daemon=True,
    )
    other.start()
    assert go.wait(10), "the record did not reach the paused handler"
    walked = root.handlers
    walked_contents = [*walked]
    setting_up = _SettingUpThenEnding(may_end, read_ended, ends=read_ends_in_the_cli)
    monkeypatch.setattr(cli, "_setup_logging", setting_up)
    with conftest.isolated_pivot_dir(runner, tmp_path) as project:
        (project / "pipeline.py").write_text(_EMPTY_PIPELINE)
        result = runner.invoke(cli.cli, ["--quiet", "list"])
    after_the_cli = root.handlers
    done.set()
    other.join(10)
    may_end.set()
    reader.join(10)

    assert waited == [True], "the read ended before it was let go"
    assert pausing.let_go, "the row did not let the record go on"
    assert setting_up.ended_by_return is read_ends_in_the_cli, (
        "the read did not end, or ended, in the CLI"
    )
    assert result.exit_code == 0, result.output
    assert not (other.is_alive() or reader.is_alive()), "a thread did not end"
    assert [record.getMessage() for record in after.buffer] == ["X: walked across the CLI"]
    assert (after_the_cli is walked, walked) == (not read_ends_in_the_cli, walked_contents)


class _ThenEnding:
    """`call`, after which the settle read whose block is `block` ends, on this thread."""

    def __init__(
        self, call: Callable[[], None], block: contextlib.AbstractContextManager[object]
    ) -> None:
        self._call: Callable[[], None] = call
        self._block: contextlib.AbstractContextManager[object] = block

    def __call__(self) -> None:
        self._call()
        self._block.__exit__(None, None, None)


class _EndingAtTheLock:
    """Logging's module lock as `library_logs` takes it, but the first taking of it ends the
    settle read whose block is `block` first, as a read ending on another thread just then
    would."""

    def __init__(
        self,
        lock: contextlib.AbstractContextManager[object],
        block: contextlib.AbstractContextManager[object],
    ) -> None:
        self._lock: contextlib.AbstractContextManager[object] = lock
        self._block: contextlib.AbstractContextManager[object] | None = block

    def __enter__(self) -> object:
        block, self._block = self._block, None
        if block is not None:
            block.__exit__(None, None, None)
        return self._lock.__enter__()

    def __exit__(self, *raised: object) -> None:
        self._lock.__exit__(None, None, None)


def _helper_ends_as_the_cli_starts(
    monkeypatch: pytest.MonkeyPatch,
    block: contextlib.AbstractContextManager[object],
    let_go: Callable[[], None],
) -> list[logging.Handler]:
    """The CLI's start, the read ending between the CLI's keeping of the root's list and the new
    list it gives the root; `let_go` runs inside the invocation. No CLI handler stays."""
    monkeypatch.setattr(cli, "_install_log_hooks", _ThenEnding(cli._install_log_hooks, block))
    with cli._plain_logs():
        let_go()
    return []


def _helper_ends_as_the_cli_sets_up(
    monkeypatch: pytest.MonkeyPatch,
    block: contextlib.AbstractContextManager[object],
    let_go: Callable[[], None],
) -> list[logging.Handler]:
    """The CLI's setup of its logging, the read ending once the setup has read the root's list,
    as it takes logging's lock to change it; `let_go` runs after it. Return only the handlers
    setup added, so the row can test `basicConfig` without removing a stale read handler."""
    lock = _EndingAtTheLock(library_logs._LOGGING_LOCK, block)
    monkeypatch.setattr(library_logs, "_LOGGING_LOCK", lock)
    root = logging.getLogger()
    before = root.handlers.copy()
    cli._setup_logging(verbose=False, quiet=True)
    let_go()
    return [handler for handler in root.handlers if handler not in before]


def _helper_let_go(done: threading.Event, walker: threading.Thread) -> None:
    """Let the paused walk go on, and wait until it has ended."""
    done.set()
    walker.join(10)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_helper_ends_as_the_cli_starts, id="cli-starts"),
        pytest.param(_helper_ends_as_the_cli_sets_up, id="cli-sets-up"),
    ],
)
def test_a_read_ending_as_the_cli_changes_the_roots_list_leaves_a_walk_its_list(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    change: Callable[
        [pytest.MonkeyPatch, contextlib.AbstractContextManager[object], Callable[[], None]],
        list[logging.Handler],
    ],
) -> None:
    """A settle read is open, the root holding the program's handler, the reads' and then
    another of the program's, and another thread's record walks that list, paused at the reads'
    handler. The CLI starts, or sets up its logging, having read the root's list, and the read
    ends just before the CLI changes it. The CLI gives the root a new list: the list the walk
    holds is as it was, and the record reaches the program's handler after the reads'. Once the
    program's and CLI's handlers are removed, `logging.basicConfig` sets up a handler: the
    root kept no reads' handler after the read ended."""
    root = logging.getLogger()
    first = logging.handlers.BufferingHandler(capacity=100)
    last = logging.handlers.BufferingHandler(capacity=100)
    monkeypatch.setattr(root, "handlers", [first])
    caplog.set_level(logging.WARNING)
    go, done = threading.Event(), threading.Event()
    pausing = _PausingOnce("walked as the CLI changes it", go, done)
    monkeypatch.setattr(library_logs._TAKEN, "filters", [pausing])
    block = library_logs.kept_for_stage()
    block.__enter__()
    root.addHandler(last)
    walked = root.handlers
    walker = threading.Thread(
        target=logging.getLogger("app.walk").warning,
        args=("walked as the CLI changes it",),
        daemon=True,
    )
    walker.start()
    assert go.wait(10), "the record did not reach the reads' handler"

    cli_handlers = change(monkeypatch, block, functools.partial(_helper_let_go, done, walker))

    assert pausing.let_go, "the row did not let the record go on"
    assert not walker.is_alive(), "the walk did not end"
    assert [record.getMessage() for record in last.buffer] == ["walked as the CLI changes it"], (
        "the record skipped the program's handler after the reads'"
    )
    assert walked == [first, library_logs._TAKEN, last], "the list the walk holds changed"
    for handler in [first, last, *cli_handlers]:
        root.removeHandler(handler)
    written = io.StringIO()
    logging.basicConfig(level=logging.INFO, stream=written, format="%(name)s: %(message)s")
    logging.getLogger("library.reads").info("logged after the CLI changed the root")

    assert written.getvalue().splitlines() == [
        "library.reads: logged after the CLI changed the root"
    ], "the root kept a handler after the read ended"


class _Redacting(logging.Filter):
    """A program's filter that redacts the message of each record it passes."""

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = "REDACTED"
        record.args = None
        return True


def test_the_reads_handler_keeps_its_place_on_the_root_across_the_cli(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
) -> None:
    """A settle read is open on another thread, and the program adds a handler that redacts
    each record it handles to the root, after the reads' handler. The embedder runs the CLI in
    process. Afterwards the reads' handler is still ahead of the redacting one, so the read's next
    library WARNING gives its stage its own text."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [logging.handlers.BufferingHandler(capacity=100)])
    caplog.set_level(logging.WARNING)
    opened, may_log = threading.Event(), threading.Event()
    kept = list[str]()
    waited = list[bool]()
    reader = threading.Thread(
        target=in_process._helper_read_logging_when_let,
        args=(opened, may_log, waited, kept, "secret after the CLI"),
        daemon=True,
    )
    reader.start()
    assert opened.wait(10), "the read's block did not open"
    redacting = logging.handlers.BufferingHandler(capacity=100)
    redacting.addFilter(_Redacting())
    root.addHandler(redacting)
    with conftest.isolated_pivot_dir(runner, tmp_path) as project:
        (project / "pipeline.py").write_text(_EMPTY_PIPELINE)
        result = runner.invoke(cli.cli, ["--quiet", "list"])
    may_log.set()
    reader.join(10)

    assert waited == [True], "the read logged before the CLI ended"
    assert result.exit_code == 0, result.output
    assert not reader.is_alive(), "the read did not end"
    assert kept == ["WARNING: secret after the CLI"]


def _helper_invoking(
    set_up: threading.Event, may_end: threading.Event, ended: threading.Event
) -> None:
    """A CLI invocation in process that sets up its logging, tells `set_up`, ends once `may_end`
    is set, and then tells `ended`."""
    with cli._plain_logs():
        cli._setup_logging(verbose=False, quiet=True)
        set_up.set()
        may_end.wait(10)
    ended.set()


def test_the_clis_put_back_of_the_roots_handlers_waits_while_another_thread_holds_loggings_lock(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hold_the_module_lock: Callable[[], ModuleLockHolder],
    reaching_the_module_lock: Callable[[], threading.Event],
) -> None:
    """The CLI, in process on a thread of its own, has set up its logging and ends while another
    thread holds logging's module lock, as `logging.getLogger` does while it makes a logger. Once
    the put-back has begun to take that lock, the root still holds the CLI's list and the CLI has
    not ended; once the lock is let go, the root gets back the list it held: the put-back changes
    the root's list under the lock a read's start and end take."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    set_up, may_end, ended = threading.Event(), threading.Event(), threading.Event()
    invoking = threading.Thread(target=_helper_invoking, args=(set_up, may_end, ended), daemon=True)
    invoking.start()
    assert set_up.wait(10), "the CLI did not set up its logging"
    holder = hold_the_module_lock()
    reached = reaching_the_module_lock()
    may_end.set()
    reached_the_lock = reached.wait(10)
    held_while_held = [type(handler).__name__ for handler in root.handlers]
    ended_while_held = ended.is_set()
    holder.release.set()
    holder.thread.join(10)
    invoking.join(10)

    assert reached_the_lock, "the put-back did not take logging's module lock"
    assert holder.let_go, "the row did not let logging's module lock go"
    assert not (holder.thread.is_alive() or invoking.is_alive()), "a thread did not end"
    assert (ended_while_held, held_while_held) == (False, ["_StderrHandler"])
    assert root.handlers == []


def test_a_logger_first_made_in_the_cli_is_emptied_without_cutting_another_threads_record_short(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Inside a CLI invocation in process, a logger first made there gets two handlers, and
    another thread logs through it; while the first handler is handling that record, the CLI
    ends. The CLI empties that logger, which held no list when it began, with a new list: the
    record still reaches the second handler, and the logger then holds none."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    caplog.set_level(logging.WARNING)
    go, done = threading.Event(), threading.Event()
    first = logging.handlers.BufferingHandler(capacity=100)
    pausing = _PausingOnce("logged as the CLI ends", go, done)
    first.addFilter(pausing)
    second = logging.handlers.BufferingHandler(capacity=100)

    with cli._plain_logs():
        made = logging.getLogger(f"library.made_in_the_cli.{uuid.uuid4().hex}")
        made.addHandler(first)
        made.addHandler(second)
        other = threading.Thread(target=made.warning, args=("logged as the CLI ends",), daemon=True)
        other.start()
        assert go.wait(10), "the record did not reach the first handler"
    done.set()
    other.join(10)

    assert pausing.let_go, "the row did not let the record go on"
    assert not other.is_alive(), "the other thread did not end"
    assert ([record.getMessage() for record in second.buffer], made.handlers) == (
        ["logged as the CLI ends"],
        [],
    )


class _SettingUpThenAdding:
    """Set up the CLI's logging, then add `handler` to `logger` during the invocation. `added`
    records whether the hook ran, checked outside `CliRunner`."""

    def __init__(self, logger: logging.Logger, handler: logging.Handler) -> None:
        self._logger: logging.Logger = logger
        self._handler: logging.Handler = handler
        self.added: bool = False

    def __call__(self, verbose: bool, quiet: bool) -> None:
        _SETUP_LOGGING(verbose, quiet)
        self._logger.addHandler(self._handler)
        self.added = True


def test_a_handler_added_in_the_cli_leaves_a_walk_begun_before_it_its_list(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
) -> None:
    """A library's logger holds one handler, and another thread's record walking that logger's
    list is paused in it. Inside a CLI invocation in process, the program adds a second handler
    to that logger, which goes on the list the CLI gave the logger as it started: the walk, let
    go once the CLI has ended, does not reach it, and the logger holds its own list again, as it
    was."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    caplog.set_level(logging.WARNING)
    go, done = threading.Event(), threading.Event()
    first = logging.handlers.BufferingHandler(capacity=100)
    pausing = _PausingOnce("walked as a handler is added", go, done)
    first.addFilter(pausing)
    added = logging.handlers.BufferingHandler(capacity=100)
    library = logging.getLogger("library.kept_across_the_cli")
    monkeypatch.setattr(library, "handlers", [first])
    monkeypatch.setattr(library, "propagate", False)
    kept = library.handlers
    setting_up = _SettingUpThenAdding(library, added)
    monkeypatch.setattr(cli, "_setup_logging", setting_up)
    walker = threading.Thread(
        target=library.warning, args=("walked as a handler is added",), daemon=True
    )
    with conftest.isolated_pivot_dir(runner, tmp_path) as project:
        (project / "pipeline.py").write_text(_EMPTY_PIPELINE)
        walker.start()
        try:
            assert go.wait(10), "the record did not reach the library's handler"
            result = runner.invoke(cli.cli, ["--quiet", "list"])
        finally:
            done.set()
            walker.join(10)

    assert pausing.let_go, "the row did not let the record go on"
    assert not walker.is_alive(), "the walk did not end"
    assert result.exit_code == 0, result.output
    assert setting_up.added, "the CLI did not run its logging setup"
    assert ([record.getMessage() for record in added.buffer], library.handlers is kept, kept) == (
        [],
        True,
        [first],
    )


# A logger of Pivot's that holds no handler and passes no record on to its parents
_UNPROPAGATED = "pivot.unpropagated_in_the_cli"


def _helper_setting_up_then_handing_the_root_a_record(verbose: bool, quiet: bool) -> None:
    """The CLI's setup of its logging, after which a program hands the root logger a WARNING
    record named for `_UNPROPAGATED`."""
    _SETUP_LOGGING(verbose, quiet)
    made = logging.makeLogRecord(
        {
            "name": _UNPROPAGATED,
            "msg": "handed to the root in the CLI",
            "levelno": logging.WARNING,
            "levelname": "WARNING",
        }
    )
    logging.getLogger().handle(made)


def test_a_record_the_clis_dispatcher_hands_the_reads_handler_is_walked_from_where_it_was_handed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
) -> None:
    """An embedder runs the CLI in its own process inside a settle read of its own; once the CLI
    has set up its logging, a program hands the root a WARNING record named for a logger of
    Pivot's that holds no handler and passes nothing to its parents. The CLI's own dispatcher
    (`cli._own_emit.call_handlers`) hands it to the root's handlers: the CLI's stderr handler
    shows it once, and the last resort does not show it again, as the reads' handler walks from
    the root, where it was handed, not from the logger its name gives."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    caplog.set_level(logging.WARNING)
    unpropagated = logging.getLogger(_UNPROPAGATED)
    monkeypatch.setattr(unpropagated, "handlers", [])
    monkeypatch.setattr(unpropagated, "propagate", False)
    monkeypatch.setattr(cli, "_setup_logging", _helper_setting_up_then_handing_the_root_a_record)

    with conftest.isolated_pivot_dir(runner, tmp_path) as project:
        (project / "pipeline.py").write_text(_EMPTY_PIPELINE)
        with library_logs.kept_for_stage():
            result = runner.invoke(cli.cli, ["--quiet", "list"])

    assert result.exit_code == 0, result.output
    assert result.stderr.count("handed to the root in the CLI") == 1, result.stderr


class _InterruptedFirstCall:
    """`call`, but its first call raises `KeyboardInterrupt`, as a Ctrl-C landing as that call
    begins would."""

    def __init__(self, call: Callable[..., None]) -> None:
        self._call: Callable[..., None] = call
        self._raised: bool = False

    def __call__(self, *args: object, **kwargs: object) -> None:
        if not self._raised:
            self._raised = True
            raise KeyboardInterrupt
        self._call(*args, **kwargs)


def test_a_cli_start_interrupted_before_it_reaches_a_logger_leaves_that_logger_its_list(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The CLI's start in process is interrupted as it begins to give the loggers new lists,
    before it reached any. Each logger then holds the very list it held before the CLI, as the
    put-back has nothing to change there."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [logging.handlers.BufferingHandler(capacity=100)])
    caplog.set_level(logging.WARNING)
    library = logging.getLogger("library.not_reached")
    monkeypatch.setattr(library, "handlers", [logging.handlers.BufferingHandler(capacity=100)])
    kept = {logger: logger.handlers for logger in (root, library)}
    interrupted = _InterruptedFirstCall(library_logs.set_handlers)
    monkeypatch.setattr(library_logs, "set_handlers", interrupted)

    with pytest.raises(KeyboardInterrupt), cli._plain_logs():
        pass

    assert [logger.handlers is handlers for logger, handlers in kept.items()] == [True, True]
