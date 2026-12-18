import logging
import os
import pathlib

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
