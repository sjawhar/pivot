import logging
import os
import pathlib
import signal
import threading
import time

import pytest

from pivot import read_warnings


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


def _helper_hold_memo_lock(locked: threading.Event, release: threading.Event) -> None:
    with read_warnings._lock:
        locked.set()
        release.wait(10)


# Run externally: a real fork may inherit a lock owned by another parent thread.
def test_a_fork_child_can_warn_after_the_parent_held_the_memo_lock(
    tmp_path: pathlib.Path,
) -> None:
    """A forked child replaces the inherited memo lock and warns without hanging."""
    logger = logging.getLogger("pivot.test_read_warnings.fork")
    locked, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_helper_hold_memo_lock, args=(locked, release))
    holder.start()
    pid = -1
    try:
        assert locked.wait(10), "the holder did not take the memo lock"
        pid = os.fork()
        if pid == 0:
            try:
                read_warnings.warn_once(logger, tmp_path / "record", 1, "record is stale")
                read_warnings.forget(logger, tmp_path / "record")
                os._exit(0)
            except BaseException:
                os._exit(3)
    finally:
        release.set()
        holder.join(10)

    assert not holder.is_alive()
    assert pid > 0
    deadline = time.monotonic() + 15.0
    status = None
    while time.monotonic() < deadline:
        waited, raw = os.waitpid(pid, os.WNOHANG)
        if waited == pid:
            status = raw
            break
        time.sleep(0.02)
    if status is None:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        pytest.fail("the fork child hung on the inherited memo lock")
    assert os.waitstatus_to_exitcode(status) == 0
