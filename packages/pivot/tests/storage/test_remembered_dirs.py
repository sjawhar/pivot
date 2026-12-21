from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from pivot import config
from pivot import state_dir as state_dir_mod
from pivot.storage import artifact_lock, lock
from pivot.types import LockData

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path


@pytest.fixture
def run_record() -> Generator[None]:
    """A state-directory record whose run has started (``config.forget_made_dirs``), as the
    engine's run holds one: ``config.make_dirs`` remembers what it makes there."""
    token = state_dir_mod.begin_invocation(report=False)
    config.forget_made_dirs()
    try:
        yield
    finally:
        state_dir_mod.end_invocation(token)


def _helper_removed_by_another_process(path: Path) -> None:
    """Remove ``path`` and everything under it from another process, as a user's ``rm -rf``
    while the run goes on would: this one's remembered directories stay remembered."""
    subprocess.run(
        [sys.executable, "-c", "import shutil, sys; shutil.rmtree(sys.argv[1])", str(path)],
        check=True,
    )


def _helper_lock_data(code: str) -> LockData:
    return LockData(code_manifest={"self:s": code}, params={}, dep_hashes={}, output_hashes={})


def _helper_write_lock(state_dir: Path, stage: str) -> Path:
    """Write ``stage``'s lock in ``state_dir`` (``StageLock.write``, whose atomic write makes its
    directory with ``config.make_dirs``), and return the file."""
    stage_lock = lock.StageLock(stage, lock.get_stages_dir(state_dir))
    stage_lock.write(_helper_lock_data("now"))
    return stage_lock.path


def _helper_open_locks(state_dir: Path, stage: str) -> Path:
    """Take and let go the artifact lock of ``stage``'s output in ``state_dir``'s ``locks``
    (``LocalFlockLockService.acquire_many``, which makes that directory with
    ``config.make_dirs``), and return the lock file."""
    lock_dir = state_dir / "locks"
    key = f"{stage}@out"
    artifact_lock.LocalFlockLockService(lock_dir).acquire_many(
        [artifact_lock.LockRequest(key=key, mode=artifact_lock.LockMode.WRITE)]
    ).release()
    return artifact_lock.lock_path(lock_dir, key)


@pytest.mark.usefixtures("run_record")
@pytest.mark.parametrize(
    ("place", "directory"),
    [
        pytest.param(_helper_write_lock, ("stages", "p"), id="lock-write"),
        pytest.param(_helper_open_locks, ("locks",), id="lock-open"),
    ],
)
def test_a_directory_another_process_removes_mid_run_is_made_again_by_the_next_open(
    tmp_path: Path, place: Callable[[Path, str], Path], directory: tuple[str, ...]
) -> None:
    """The run made the directory of a stage's lock, or of the artifact locks, so it makes it
    no more; another process removes it mid-run. The next lock written there, and the next
    artifact lock opened there, find it gone, make it again (``config.again_in_made_dir``) and
    are made, as when the run made the directory before each open."""
    state_dir = tmp_path / ".pivot"
    first = place(state_dir, "p/first")
    removed = state_dir.joinpath(*directory)
    assert first.parent == removed, "the stage's files are in the directory the test removes"
    assert str(removed) in (state_dir_mod.recorded_made_dirs() or set()), "the run remembers it"

    _helper_removed_by_another_process(removed)
    second = place(state_dir, "p/second")

    assert second.parent == removed
    assert second.exists(), f"{second} is made in the directory made again"
    assert not first.exists(), "the removal took the earlier file"


def test_a_record_with_no_run_remembers_no_directory(tmp_path: Path) -> None:
    """A record whose run has not started (a worker's stage, a command that runs no stage)
    remembers nothing: ``config.make_dirs`` makes a directory another process removed again, as
    it always did."""
    token = state_dir_mod.begin_invocation(report=False)
    try:
        made = tmp_path / "made"
        config.make_dirs(made)
        _helper_removed_by_another_process(made)
        config.make_dirs(made)

        assert state_dir_mod.recorded_made_dirs() is None
        assert made.is_dir()
    finally:
        state_dir_mod.end_invocation(token)


@pytest.mark.usefixtures("run_record")
def test_an_open_in_a_directory_the_run_does_not_remember_fails_as_it_did(
    tmp_path: Path,
) -> None:
    """``config.again_in_made_dir`` tries again only where the run remembers the directory:
    elsewhere an open that finds its directory gone fails once, with its own error, as it did."""
    gone = tmp_path / "gone"

    with pytest.raises(FileNotFoundError) as raised:
        config.again_in_made_dir(gone, (gone / "file").read_bytes)

    assert raised.value.filename == str(gone / "file")
    assert not gone.exists(), "no directory is made where the run remembers none"


@pytest.mark.usefixtures("run_record")
def test_a_remembered_directory_a_file_replaced_ends_as_make_dirs_ends(tmp_path: Path) -> None:
    """Another process put a file where the run's remembered directory was: the open there
    fails with ``ENOTDIR``, and making the directory again raises what ``config.make_dirs``
    raises for a file in its place, as when it ran before the open."""
    made = tmp_path / "made"
    config.make_dirs(made)
    _helper_removed_by_another_process(made)
    made.write_text("a file\n")

    with pytest.raises(FileExistsError) as raised:
        config.again_in_made_dir(made, (made / "file").read_bytes)

    assert raised.value.filename == str(made)
