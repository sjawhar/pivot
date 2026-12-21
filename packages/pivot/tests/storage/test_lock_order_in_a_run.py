"""Which of a stage's two locks is current once a run has written one of them.

A stage with a lock in both `.pivot/stages` and the configured `stages` is ordered by the run
records of both state databases. A run that writes a stage's lock records, in the current
state-directory record, the state directory it wrote it in (`lock.record_lock_written`): the
lock there is then the current one for that stage, whatever the run records say, until the
record's entries are cleared (`lock.clear_locks_written`).
"""

from __future__ import annotations

import contextlib
import logging
import shutil
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import project
from pivot import state_dir as state_dir_mod
from pivot.storage import listing, lock, workspace
from pivot.types import ArtifactIdentity
from tests import state_dir_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Generator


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
        resolved = lock.resolve_stage_lock_path(
            stages_dir, "test/a", workspace.DISK, published=None
        )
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
        before = lock.resolve_stage_lock_path(stages_dir, "test/a", workspace.DISK, published=None)
        lock.record_lock_written("test/a", upgraded_root / ".pivot")
        written = lock.resolve_stage_lock_path(stages_dir, "test/a", workspace.DISK, published=None)
        lock.clear_locks_written()
        cleared = lock.resolve_stage_lock_path(stages_dir, "test/a", workspace.DISK, published=None)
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

    assert (
        lock.resolve_stage_lock_path(stages_dir, "test/a", workspace.DISK, published=None)
        == stages_dir / "test" / "a.lock"
    )


def _as_built(root: pathlib.Path) -> None:
    """Leave the project as `state_dir_project.upgraded` built it."""


def _without_the_pivot_lock(root: pathlib.Path) -> None:
    """Remove `test/a`'s lock in `.pivot/stages`, so its one lock is in `s1/stages`."""
    (root / ".pivot" / "stages" / "test" / "a.lock").unlink()


def _swap_the_locks(root: pathlib.Path) -> None:
    """Swap the bytes of `test/a`'s two locks: the `.pivot` one then records the output of the
    newest run, so the run records name it."""
    pivot_lock = root / ".pivot" / "stages" / "test" / "a.lock"
    configured_lock = root / "s1" / "stages" / "test" / "a.lock"
    pivot_bytes = pivot_lock.read_bytes()
    pivot_lock.write_bytes(configured_lock.read_bytes())
    configured_lock.write_bytes(pivot_bytes)


def _swap_the_locks_and_damage_the_configured_database(root: pathlib.Path) -> None:
    """`_swap_the_locks`, then `s1/state.lmdb/data.mdb` overwritten with bytes that are no LMDB
    database, so ordering the two locks raises."""
    _swap_the_locks(root)
    (root / "s1" / "state.lmdb" / "data.mdb").write_bytes(b"not an lmdb database\n" * 512)


def _record_written(root: pathlib.Path, written: dict[str, str]) -> None:
    """Record in the current record that the run under way wrote each stage's lock in the state
    directory ``written`` names for it (relative to ``root``)."""
    for stage_name, state_dir in written.items():
        lock.record_lock_written(stage_name, root / state_dir)


@pytest.mark.parametrize(
    ("arrange", "stages", "stage_name", "written", "expected"),
    [
        pytest.param(
            _without_the_pivot_lock,
            "s1/stages",
            "test/a",
            {},
            "s1/stages",
            id="one-lock-in-the-configured-directory",
        ),
        pytest.param(_as_built, "s1/stages", "test/b", {}, ".pivot/stages", id="one-lock-in-pivot"),
        pytest.param(
            _as_built, "s1/stages", "test/a", {}, "s1/stages", id="records-name-the-configured-lock"
        ),
        pytest.param(
            _swap_the_locks, "s1/stages", "test/a", {}, ".pivot/stages", id="records-name-pivot"
        ),
        pytest.param(
            _as_built,
            "s1/stages",
            "test/a",
            {"test/a": ".pivot"},
            ".pivot/stages",
            id="entry-names-pivot-over-the-records",
        ),
        pytest.param(
            _swap_the_locks,
            "s1/stages",
            "test/a",
            {"test/a": "s1"},
            "s1/stages",
            id="entry-names-the-configured-directory-over-the-records",
        ),
        pytest.param(_as_built, "s1/stages", "test/c", {}, "s1/stages", id="no-lock"),
        pytest.param(
            _swap_the_locks_and_damage_the_configured_database,
            "s1/stages",
            "test/a",
            {},
            "s1/stages",
            id="the-order-cannot-be-read",
        ),
        # `.pivot` is no fallback here, so its stages directory has no other one
        pytest.param(
            _as_built,
            ".pivot/stages",
            "test/a",
            {},
            ".pivot/stages",
            id="no-other-stages-directory",
        ),
    ],
)
def test_current_stages_dir_is_the_directory_a_read_of_the_lock_takes_and_says_nothing(
    upgraded_project: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    arrange: Callable[[pathlib.Path], None],
    stages: str,
    stage_name: str,
    written: dict[str, str],
    expected: str,
) -> None:
    """`lock.current_stages_dir` names the stages directory that holds the stage's current
    lock, the directory a `lock.StageLock` that reads the stage takes the stage's listings and
    restart proof from: a stage's one lock is current; of its two, the one the run under way
    wrote (`lock.record_lock_written`), else the one the run records name. With no lock, with
    an order that cannot be read, or with no other stages directory, it is the given one. It
    says nothing, in a record that reports: the read that takes the lock gives the notices."""
    shutil.copytree(upgraded_project, tmp_path / "project", symlinks=True)
    root = (tmp_path / "project").resolve()
    monkeypatch.setattr(project, "_project_root_cache", root)
    arrange(root)
    stages_dir = root / stages
    identity = ArtifactIdentity(stage_name, None)
    # Resolved outside any record, which reports nothing: the record that reports reads no config
    resolution = state_dir_mod.resolution_for(root)
    caplog.clear()

    token = state_dir_mod.begin_invocation(report=True, state_dirs={root: resolution})
    try:
        _record_written(root, written)
        current = lock.current_stages_dir(stages_dir, stage_name, workspace.DISK, published=None)
    finally:
        state_dir_mod.end_invocation(token)
    notices = [
        record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING
    ]

    token = state_dir_mod.begin_invocation(report=False, state_dirs={root: resolution})
    try:
        _record_written(root, written)
        stage_lock = lock.StageLock(stage_name, stages_dir)
        stage_lock.read(foresee=None)
    finally:
        state_dir_mod.end_invocation(token)

    assert (current, stage_lock.output_listing_path(identity), notices) == (
        root / expected,
        listing.output_listing_path(root / expected, identity),
        [],
    )


@contextlib.contextmanager
def _in_a_record() -> Generator[None]:
    """A state-directory record, which prefetches each stage's newest run-cache row."""
    token = state_dir_mod.begin_invocation(report=False)
    try:
        yield
    finally:
        state_dir_mod.end_invocation(token)


@pytest.mark.parametrize(
    "ordering",
    [
        pytest.param(_in_a_record, id="in-a-record"),
        pytest.param(contextlib.nullcontext, id="outside-a-record"),
    ],
)
def test_lock_ordering_tells_apart_outputs_that_differ_only_in_their_bit(
    upgraded_project: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    ordering: Callable[[], contextlib.AbstractContextManager[None]],
) -> None:
    """`test/a`'s two locks record its output with the same bytes, the `.pivot` one without its
    executable bit and the `s1` one with it. The newest run of `test/a` (in `s1`) filed a row
    whose output is not executable, so the `.pivot` lock is the one whose output identities,
    hash and bit, match the row: it is current, though the run records name `s1`, in a record
    and outside one."""
    shutil.copytree(upgraded_project, tmp_path / "project", symlinks=True)
    root = (tmp_path / "project").resolve()
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", root)
    configured_lock = root / "s1" / "stages" / "test" / "a.lock"
    pivot_lock = root / ".pivot" / "stages" / "test" / "a.lock"
    document = yaml.safe_load(configured_lock.read_text())
    (output,) = document["outs"]
    pivot_lock.write_text(yaml.safe_dump({**document, "outs": [{**output, "isexec": False}]}))
    configured_lock.write_text(yaml.safe_dump({**document, "outs": [{**output, "isexec": True}]}))

    with ordering():
        resolved = lock.resolve_stage_lock_path(
            root / "s1" / "stages", "test/a", workspace.DISK, published=None
        )

    assert resolved == pivot_lock
