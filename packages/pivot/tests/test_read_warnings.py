import logging
import os
import pathlib
import threading
from typing import override

import pytest

from pivot import read_warnings
from tests import helpers


def _helper_warnings(caplog: pytest.LogCaptureFixture, name: str) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == name and record.levelno == logging.WARNING
    ]


def test_a_warning_about_a_file_is_given_once_while_the_file_is_unchanged(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two reads of one unchanged file give its warning once; once the file changes on disk
    (another ``mtime_ns``), the next read gives it again."""
    logger = logging.getLogger("pivot.test_read_warnings.unchanged")
    path = tmp_path / "record"
    path.write_text("one")
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    caplog.set_level(logging.WARNING)

    for _ in range(2):
        read_warnings.warn_once(logger, path, read_warnings.mtime_ns(path), "record is stale")
    once = _helper_warnings(caplog, logger.name)
    path.write_text("two")
    os.utime(path, ns=(2_000_000_000, 2_000_000_000))
    for _ in range(2):
        read_warnings.warn_once(logger, path, read_warnings.mtime_ns(path), "record is stale")

    assert once == ["record is stale"]
    assert _helper_warnings(caplog, logger.name) == ["record is stale", "record is stale"]


def test_a_warning_its_logger_holds_back_is_given_by_the_next_read(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A read while the logger would not emit a warning (a command raised its level to hold
    warnings back) does not count it as given: the next read with warnings on gives it."""
    logger = logging.getLogger("pivot.test_read_warnings.held")
    path = tmp_path / "record"
    path.write_text("one")
    caplog.set_level(logging.ERROR, logger=logger.name)

    read_warnings.warn_once(logger, path, read_warnings.mtime_ns(path), "record is stale")
    held = _helper_warnings(caplog, logger.name)
    caplog.set_level(logging.WARNING, logger=logger.name)
    read_warnings.warn_once(logger, path, read_warnings.mtime_ns(path), "record is stale")

    assert held == []
    assert _helper_warnings(caplog, logger.name) == ["record is stale"]


def test_each_logger_and_message_about_one_file_is_given_once(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The key is the logger's name, the path, its ``mtime_ns`` and the message: another
    message about the same file, or the same message through another logger, is given too."""
    first = logging.getLogger("pivot.test_read_warnings.first")
    second = logging.getLogger("pivot.test_read_warnings.second")
    path = tmp_path / "record"
    path.write_text("one")
    caplog.set_level(logging.WARNING)
    stamp = read_warnings.mtime_ns(path)

    for logger, message in ((first, "a"), (first, "b"), (second, "a"), (first, "a")):
        read_warnings.warn_once(logger, path, stamp, message)

    assert _helper_warnings(caplog, first.name) == ["a", "b"]
    assert _helper_warnings(caplog, second.name) == ["a"]


def test_mtime_ns_of_a_file_that_cannot_be_read_is_minus_one(tmp_path: pathlib.Path) -> None:
    assert read_warnings.mtime_ns(tmp_path / "absent") == -1
    assert read_warnings.mtime_ns(tmp_path) == os.stat(tmp_path).st_mtime_ns


def test_only_the_latest_state_of_a_file_is_remembered(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A warning is remembered for the latest state of its file alone, so a process's memo
    grows with the files warned about, not with their edits: a file given back an earlier
    ``mtime_ns`` is warned about again."""
    logger = logging.getLogger("pivot.test_read_warnings.latest")
    path = tmp_path / "record"
    caplog.set_level(logging.WARNING)

    for stamp in (1, 2, 2, 1):
        read_warnings.warn_once(logger, path, stamp, "record is stale")

    assert _helper_warnings(caplog, logger.name) == ["record is stale"] * 3


def test_a_new_state_of_a_file_drops_the_warnings_of_its_other_states(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Each warning carries its file's state, and a warning about another state drops every
    one remembered for the earlier state, so edits that each change a message (an anchor moved
    to another line) leave one state's messages in the memo: the first message, given again
    after the file went back to its first state, is warned about again."""
    logger = logging.getLogger("pivot.test_read_warnings.dropped")
    path = tmp_path / "config.yaml"
    caplog.set_level(logging.WARNING)

    for stamp, message in (
        (1, "anchor at line 2"),
        (2, "anchor at line 3"),
        (1, "anchor at line 2"),
    ):
        read_warnings.warn_once(logger, path, stamp, message)

    assert _helper_warnings(caplog, logger.name) == [
        "anchor at line 2",
        "anchor at line 3",
        "anchor at line 2",
    ]


def test_a_check_that_finds_another_problem_or_none_gives_the_first_again(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A read that runs one check of an unchanged file and finds another problem than before
    (``check``), or none (``forget``), shows that problem gone: when it comes back, as a
    symbolic link moved back does, it is given again. Without a check, warnings about one
    file are independent and stay given."""
    logger = logging.getLogger("pivot.test_read_warnings.check")
    path = tmp_path / "record"
    caplog.set_level(logging.WARNING)

    for message in ("outside", "renamed", "outside", "outside"):
        read_warnings.warn_once(logger, path, 1, message, check="target")
    read_warnings.forget(logger, path, "target")
    read_warnings.warn_once(logger, path, 1, "outside", check="target")
    for message in ("old format", "old format"):
        read_warnings.warn_once(logger, path, 1, message)
    read_warnings.forget(logger, path, "target")
    read_warnings.warn_once(logger, path, 1, "old format")

    assert _helper_warnings(caplog, logger.name) == [
        "outside",
        "renamed",
        "outside",
        "outside",
        "old format",
    ]


def test_a_warning_held_back_is_neither_given_nor_counted_whatever_its_loggers_level(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Inside ``held_back`` no warning is given, even through a logger whose own level lets
    warnings through, and none counts as given: the first read after the block gives it."""
    logger = logging.getLogger("pivot.test_read_warnings.held_back.child")
    path = tmp_path / "record"
    caplog.set_level(logging.WARNING, logger=logger.name)

    with read_warnings.held_back():
        read_warnings.warn_once(logger, path, 1, "record is stale")
        held = _helper_warnings(caplog, logger.name)
    read_warnings.warn_once(logger, path, 1, "record is stale")

    assert held == []
    assert _helper_warnings(caplog, logger.name) == ["record is stale"]


def test_a_warnings_record_names_the_reader_that_gave_it(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger = logging.getLogger("pivot.test_read_warnings.caller")
    caplog.set_level(logging.WARNING, logger=logger.name)

    read_warnings.warn_once(logger, tmp_path / "record", 1, "record is stale")

    (record,) = [record for record in caplog.records if record.name == logger.name]
    assert (record.pathname, record.funcName) == (
        __file__,
        "test_a_warnings_record_names_the_reader_that_gave_it",
    )


def _helper_warn_through(logger: logging.Logger, message: str) -> None:
    logger.warning("%s", message)


def test_a_hold_in_context_drops_a_holdable_loggers_warnings_in_that_context_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Inside ``held_back_in_context`` a ``holdable_logger`` drops each record below ERROR it
    logs in the block's context, as a walk holds back the warnings of a stage it does not show,
    and gives an error; the same logger in another thread, as the run beside the walk, and a
    logger that is not holdable give theirs, and after the block the holdable one gives its own
    again."""
    held = read_warnings.holdable_logger("pivot.test_read_warnings.holdable")
    other = logging.getLogger("pivot.test_read_warnings.not_holdable")
    caplog.set_level(logging.WARNING)

    with read_warnings.held_back_in_context():
        held.warning("a warning of the walk")
        held.error("an error of the walk")
        other.warning("a warning of another logger")
        beside = threading.Thread(target=_helper_warn_through, args=(held, "the run's warning"))
        beside.start()
        beside.join()
    held.warning("after the walk")

    given = [
        record.getMessage() for record in caplog.records if record.name in (held.name, other.name)
    ]
    assert given == [
        "an error of the walk",
        "a warning of another logger",
        "the run's warning",
        "after the walk",
    ]


def _helper_hold_memo_lock(locked: threading.Event, release: threading.Event) -> None:
    with read_warnings._lock:
        locked.set()
        release.wait(10)


def _helper_hold_back(entered: threading.Event, release: threading.Event) -> None:
    with read_warnings.held_back():
        entered.set()
        release.wait(10)


class _HelperRecords(logging.Handler):
    """A handler that keeps each record it is given."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _helper_given_in_child(path: pathlib.Path) -> int:
    """In a fork child: how many records one ``warn_once`` about ``path`` gives."""
    logger = logging.getLogger("pivot.test_read_warnings.fork_child")
    logger.propagate = False
    logger.setLevel(logging.WARNING)
    handler = _HelperRecords()
    logger.addHandler(handler)
    read_warnings.warn_once(logger, path, 1, "record is stale")
    read_warnings.forget(logger, path)
    return len(handler.records)


def _helper_child_exit_code(pid: int) -> int:
    """The exit code of the fork child ``pid``, which fails the test if it runs past 15 s."""
    return os.waitstatus_to_exitcode(helpers.wait_for_child(pid, 15.0, "the fork child hung"))


# Run externally: a real fork may inherit a lock owned by another parent thread.
def test_a_fork_child_can_warn_after_the_parent_held_the_memo_lock(
    tmp_path: pathlib.Path,
) -> None:
    """A forked child replaces the inherited memo lock and warns without hanging."""
    locked, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_helper_hold_memo_lock, args=(locked, release))
    holder.start()
    pid = -1
    try:
        assert locked.wait(10), "the holder did not take the memo lock"
        pid = os.fork()
        if pid == 0:
            try:
                os._exit(0 if _helper_given_in_child(tmp_path / "record") == 1 else 2)
            except BaseException:
                os._exit(3)
    finally:
        release.set()
        holder.join(10)

    assert not holder.is_alive()
    assert pid > 0
    assert _helper_child_exit_code(pid) == 0


# Run externally: a real fork.
def test_a_fork_child_gives_the_warnings_another_thread_held_back(tmp_path: pathlib.Path) -> None:
    """A ``held_back`` block open in another thread of the parent does not live on in a fork
    child, where only the forking thread runs: the child gives the warning."""
    entered, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_helper_hold_back, args=(entered, release))
    holder.start()
    pid = -1
    try:
        assert entered.wait(10), "the holder did not enter held_back"
        pid = os.fork()
        if pid == 0:
            try:
                os._exit(0 if _helper_given_in_child(tmp_path / "record") == 1 else 2)
            except BaseException:
                os._exit(3)
    finally:
        release.set()
        holder.join(10)

    assert not holder.is_alive()
    assert pid > 0
    assert _helper_child_exit_code(pid) == 0


# Run externally: a real fork.
def test_a_fork_child_keeps_the_forking_threads_own_hold(tmp_path: pathlib.Path) -> None:
    """A child forked inside the forking thread's own ``held_back`` block is still inside it:
    it gives no warning there."""
    with read_warnings.held_back():
        pid = os.fork()
        if pid == 0:
            try:
                os._exit(0 if _helper_given_in_child(tmp_path / "record") == 0 else 2)
            except BaseException:
                os._exit(3)

    assert _helper_child_exit_code(pid) == 0
