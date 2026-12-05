"""Which of a stage's two locks is current once a run has written one of them.

A stage with a lock in both `.pivot/stages` and the configured `stages` is ordered by the run
records of both state databases. A run that writes a stage's lock records, in the current
state-directory record, the state directory it wrote it in (`lock.record_lock_written`): the
lock there is then the current one for that stage, whatever the run records say, until the
record's entries are cleared (`lock.clear_locks_written`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pivot import project
from pivot import state_dir as state_dir_mod
from pivot.storage import lock
from tests import state_dir_project

if TYPE_CHECKING:
    import pathlib


@pytest.fixture(scope="module")
def upgraded_project(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A project whose `test/a` has a lock in `.pivot/stages` and a newer one in `s1/stages`, the
    `s1` one current by the run records. Built once: no test here writes to it."""
    _home, root = state_dir_project.upgraded(tmp_path_factory.mktemp("upgraded"), edit=("a",))
    return root


@pytest.fixture
def upgraded_root(upgraded_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """`upgraded_project`, which this process works in."""
    monkeypatch.chdir(upgraded_project)
    monkeypatch.setattr(project, "_project_root_cache", upgraded_project)
    return upgraded_project


@pytest.mark.parametrize(
    ("written", "current"),
    [
        pytest.param({"test/a": ".pivot"}, ".pivot", id="entry-names-pivot"),
        # The run records name `s1` too; the CLI row `drops-a-key` tells the entry from the records
        pytest.param({"test/a": "s1"}, "s1", id="entry-names-s1"),
        pytest.param({}, "s1", id="no-entry"),
        pytest.param({"test/b": ".pivot"}, "s1", id="entry-for-another-stage"),
    ],
)
def test_the_lock_a_run_wrote_is_current_for_its_stage(
    upgraded_root: pathlib.Path, written: dict[str, str], current: str
) -> None:
    """In a record holding an entry for `test/a`, the lock in the state directory the entry
    names is current; without one, the run records order the two locks, as an entry for
    another stage leaves them."""
    stages_dir = upgraded_root / "s1" / "stages"

    token = state_dir_mod.begin_invocation(report=False)
    try:
        for stage_name, state_dir in written.items():
            lock.record_lock_written(stage_name, upgraded_root / state_dir)
        resolved = lock.resolve_stage_lock_path(stages_dir, "test/a")
    finally:
        state_dir_mod.end_invocation(token)

    assert resolved == upgraded_root / current / "stages" / "test" / "a.lock"


def test_an_entry_overrides_a_kept_answer_until_the_entries_are_cleared(
    upgraded_root: pathlib.Path,
) -> None:
    """An answer the record kept before the entry existed is not reused once it does, and the
    order returns to the run records once the entries are cleared."""
    stages_dir = upgraded_root / "s1" / "stages"

    token = state_dir_mod.begin_invocation(report=False)
    try:
        before = lock.resolve_stage_lock_path(stages_dir, "test/a")
        lock.record_lock_written("test/a", upgraded_root / ".pivot")
        written = lock.resolve_stage_lock_path(stages_dir, "test/a")
        lock.clear_locks_written()
        cleared = lock.resolve_stage_lock_path(stages_dir, "test/a")
    finally:
        state_dir_mod.end_invocation(token)

    configured = stages_dir / "test" / "a.lock"
    pivot_lock = upgraded_root / ".pivot" / "stages" / "test" / "a.lock"
    assert (before, written, cleared) == (configured, pivot_lock, configured)


def test_an_entry_outside_a_record_is_not_kept(upgraded_root: pathlib.Path) -> None:
    """Outside any record there is nothing to record an entry in: the run records still order
    the two locks."""
    stages_dir = upgraded_root / "s1" / "stages"

    lock.record_lock_written("test/a", upgraded_root / ".pivot")

    assert lock.resolve_stage_lock_path(stages_dir, "test/a") == stages_dir / "test" / "a.lock"
