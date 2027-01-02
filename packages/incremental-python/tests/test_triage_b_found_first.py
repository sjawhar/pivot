"""What a stage found first in a file that it read and then changed is what it ran on: a write by
somebody else after the stage's look, and before the watch reads the file for it, is not."""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
from collections.abc import Callable, Iterator

import pytest

import incremental_watch as watch
from incremental_watch import _c_code, _hooks, _stage

type Finish = Callable[..., watch.Record]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    made = tmp_path / "project"
    made.mkdir()
    monkeypatch.chdir(made)
    return made


@pytest.fixture
def stage(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Finish]:
    """One stage in this process, as `test_watch_stage.py` has it, and its record."""
    monkeypatch.setattr(_stage, "_earlier", _stage.Seen())
    monkeypatch.setattr(_stage, "_ended", None if _stage._ended is None else ())
    monkeypatch.setattr(_stage, "_kept", _stage.Kept(_hooks.is_of_project))
    monkeypatch.setattr(_c_code, "_looked_at", {*sys.modules})
    monkeypatch.setattr(_c_code, "_owners", {})
    monkeypatch.setattr(_stage, "_started", {})
    watch.install(own=[root / "host"])

    def run(work: Callable[[], object]) -> watch.Record:
        watch.begin(str(root), str(root / ".scratch"), [], [], [])
        try:
            work()
        finally:
            watch.pause()
        return watch.finish_stage([])

    yield run
    watch.pause()


def test_triage_b_what_somebody_wrote_after_the_look_before_the_first_change_is_not_found_first(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage reads "1" and writes "2". Before its write the watch looks at the file, finds it as
    the stage read it, and then reads it for what the stage found. Somebody writes "9" between that
    look and that read. The stage never ran on "9"; a record that says it found "9" lets a host keep
    the stage whenever the file holds "9" again ("as the stage found it")."""
    held = root / "held.txt"
    held.write_text("1")
    fired: list[str] = []
    real = getattr(_stage, "_content_of", None)

    def content_of(path: str, *more: object) -> str | None:
        if os.path.basename(path) == "held.txt" and not fired:
            with _hooks.quiet():  # somebody else: nobody hears it
                held.write_text("9")
            fired.append(path)
        assert real is not None
        return real(path, *more)

    if real is not None:
        monkeypatch.setattr(_stage, "_content_of", content_of)

    def work() -> None:
        assert held.read_text() == "1"
        held.write_text("2")

    record = stage(work)
    assert held.read_text() == "2"
    assert "held.txt" in record["left"], record
    if "found_first" not in record:
        return  # before what a stage found first was kept: nothing to keep a stage by
    assert fired, "UNKNOWN: the hook in the watch's read for what the stage found never fired"
    found = record["found_first"].get("held.txt")
    assert found in (None, sha256(b"1")), (
        "WRONG KEEP: found_first of held.txt is the sha256 of '9', which somebody wrote after the stage's"
        f" look and which the stage never ran on (found {found}, '9' is {sha256(b'9')}); a host that keeps"
        " a stage where the file is as the stage left it or as it found it keeps it on '9'"
    )
