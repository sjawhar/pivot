"""Where nobody can look at a path as the stage ends, the record holds the last part of the way there
in its place. That part is looked at only then. A list that the stage made of a directory that could be
looked at while it ran is what it ran on, whatever that way is at its end."""

from __future__ import annotations

import os
import pathlib
import sys
import time
from collections.abc import Callable, Iterator

import pytest

import incremental_watch as watch
from incremental_watch import _c_code, _hooks, _stage

type Finish = Callable[..., watch.Record]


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


@pytest.mark.parametrize("where", ["the way itself", "a link behind an old link"])
def test_triage_b_a_list_that_the_stage_made_is_not_replaced_by_a_way_that_came_after_it(
    where: str, root: pathlib.Path, stage: Finish
) -> None:
    """The stage lists `l/sub`, which holds `x`. After that, and before the stage ends, somebody puts a
    link to itself on the way: at `l` itself, or at `m` where `l` is an old link to `m`. Nobody can
    look at `l/sub` then. The stage never ran on that link. A record that names only `l` in place of
    the list lets a host keep the stage for as long as `l` stays; where `l` is older than the stage,
    no look at `l` can tell that anything changed, so the host keeps the stage for good although it
    would find nothing in `l/sub` now."""
    real = "m" if where == "a link behind an old link" else "l"
    (root / real / "sub").mkdir(parents=True)
    (root / real / "sub/x").write_text("x")
    if real == "m":
        (root / "l").symlink_to("m")
        time.sleep(0.05)  # whoever sees the link knows that it is older than the stage

    def work() -> None:
        assert os.listdir("l/sub") == ["x"]
        with _hooks.quiet():  # somebody else: nobody hears it
            os.rename(real, f"{real}.old")
            os.symlink(real, real)

    record = stage(work)
    with pytest.raises(OSError):
        os.lstat(root / "l/sub")
    named = {*record.get("links", []), *record.get("dirs", []), *record.get("files", []), *record.get("got", {})}
    assert "l/sub" in record.get("dirs", []) or (real == "m" and named & {"m", "m/sub"}), (
        f"WRONG KEEP: {where}: the stage listed l/sub (it held x); somebody put a link to itself at {real} before"
        f" the stage ended; the record names {sorted(named)} in place of that list (dirs {record.get('dirs')},"
        f" links {record.get('links')}, got {record.get('got')}), so a host keeps the stage while that stays,"
        " which the stage never saw"
    )
