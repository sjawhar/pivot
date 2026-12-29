from __future__ import annotations

import os
from typing import TYPE_CHECKING

from pivot.storage import cache, input_looks

if TYPE_CHECKING:
    import pathlib

    import pytest


def test_a_file_that_changed_between_two_looks_is_named(tmp_path: pathlib.Path) -> None:
    """Its hash can be of the bytes the first look saw."""
    file = tmp_path / "words.txt"
    file.write_text("old")
    looks = input_looks.InputLooks()
    _ = looks.stat(file)
    file.write_text("newer")
    _ = looks.stat(file)

    assert looks.changed().paths == [os.fspath(file)]


def test_a_link_that_named_another_file_between_two_looks_is_named(tmp_path: pathlib.Path) -> None:
    for name in ("old", "newer"):
        (tmp_path / name).write_text(name)
    link = tmp_path / "words.txt"
    link.symlink_to("old")
    looks = input_looks.InputLooks()
    _ = looks.stat(link)
    link.unlink()
    link.symlink_to("newer")
    _ = looks.stat(link)

    assert os.fspath(link) in looks.changed().paths


def test_the_wait_ends_when_the_clock_has_passed_the_newest_change(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change in the tick of the last one would leave the file its times."""
    looks = input_looks.InputLooks()
    for name in ("newest", "older"):
        (tmp_path / name).write_text(name)
        os.utime(tmp_path / name)
        _ = looks.stat(tmp_path / name)
    newest = max((tmp_path / name).stat().st_ctime_ns for name in ("newest", "older"))
    clock = iter([newest - 1, newest, newest + 1])
    monkeypatch.setattr(cache, "_file_clock_ns", lambda: next(clock))

    looks.outlast_changes()

    assert next(clock, None) is None, "it waited until the clock had passed the newest change"
