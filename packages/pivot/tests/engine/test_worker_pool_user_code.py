"""The pool's stamps of the user code its workers imported: what marks the workers stale before a
run, and what no file error may do while a stage completes or a run starts."""

from __future__ import annotations

import errno
import functools
import os
import zipfile
from typing import TYPE_CHECKING, Any

import pytest

from pivot.engine import worker_pool
from pivot.engine.worker_pool import WorkerPool
from pivot.executor import worker

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _helper_no_descriptors(*_args: object, **_kwargs: object) -> os.stat_result:
    """A stat that finds no file descriptor free."""
    raise OSError(errno.EMFILE, "Too many open files")


@pytest.mark.parametrize("stamp", [worker_pool._file_stamp, worker_pool._stamped_file])
def test_running_out_of_descriptors_is_no_unreadable_user_code_file(
    monkeypatch: pytest.MonkeyPatch, stamp: Callable[[str], object]
) -> None:
    """Running out of descriptors as a user-code file is stamped, or mapped to the file stamped
    for it, propagates rather than reading as an unreadable (changed) file."""
    monkeypatch.setattr(os, "stat", _helper_no_descriptors)
    with pytest.raises(OSError, match="Too many open files"):
        stamp(__file__)


def _helper_archive_member(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str]:
    """`lib.zip` under `tmp_path`, holding `mod.py` and `other.py`, and the file of `mod.py` as
    zipimport reports it, `<archive>/<member>`, which no stat reaches."""
    archive = tmp_path / "lib.zip"
    with zipfile.ZipFile(archive, "w") as written:
        written.writestr("mod.py", "VALUE = 1\n")
        written.writestr("other.py", "VALUE = 2\n")
    return archive, str(archive / "mod.py")


def _helper_stat_failing(
    archive: str,
    stat: Callable[..., os.stat_result],
    path: str | os.PathLike[str],
    *args: Any,
    **kwargs: Any,
) -> os.stat_result:
    """`stat` of `path`, but for `archive`, whose stat fails as a removed file's does: the archive
    gone between the stat of a member's path and the stat of the archive."""
    if os.fspath(path) == archive:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), archive)
    return stat(path, *args, **kwargs)


def _helper_ended(call: Callable[[], object]) -> object:
    """What `call` returned, or the type of the `OSError` it raised."""
    try:
        return call()
    except OSError as error:
        return type(error).__name__


def test_an_archive_removed_after_its_members_stat_stamps_the_member_as_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker reports a module zipimport loaded from `lib.zip`, and the archive is removed
    between the stat of the member's file and the stat of the archive as the next run maps and
    stamps what the workers imported: the member stands for itself, so the workers are stale,
    and its stamp reads it as unreadable, raising nothing."""
    archive, member = _helper_archive_member(tmp_path)
    monkeypatch.setattr(os, "stat", functools.partial(_helper_stat_failing, str(archive), os.stat))
    pool = WorkerPool()
    pool.record_user_code_files([member])
    stamped = pool._stamped_files()
    stale = _helper_ended(lambda: pool._has_stale_user_code(stamped))
    restamped = _helper_ended(lambda: pool._restamp_user_code_files(stamped))

    assert (stamped, stale, restamped) == ({member}, True, None)


def test_recording_a_workers_user_code_files_reads_no_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine records a stage's reported user-code files before it completes the stage, so
    the record reads no file: running out of descriptors as it would stat the module's file, or
    its archive, raises nothing there, and the next run's start finds the workers stale."""
    _, member = _helper_archive_member(tmp_path)
    pool = WorkerPool()
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", _helper_no_descriptors)
        recorded = _helper_ended(lambda: pool.record_user_code_files([member, __file__]))

    assert (recorded, pool._has_stale_user_code(pool._stamped_files())) == (None, True)


def test_a_newly_reported_module_of_an_archive_already_stamped_leaves_the_workers_current(
    tmp_path: pathlib.Path,
) -> None:
    """A worker reports a second module of an archive whose stamp was taken before it imported
    it: the stamp covers it, so the workers stay current until the archive changes."""
    archive, member = _helper_archive_member(tmp_path)
    pool = WorkerPool()
    pool.record_user_code_files([member])
    pool._restamp_user_code_files(pool._stamped_files())
    pool.record_user_code_files([str(archive / "other.py")])
    current = not pool._has_stale_user_code(pool._stamped_files())
    archive.write_bytes(archive.read_bytes() + b"\0")

    assert (current, pool._has_stale_user_code(pool._stamped_files())) == (True, True)


def test_an_archive_gone_as_the_pool_starts_marks_the_workers_stale_once_it_is_back(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pool's start stamps a module this process imported from `lib.zip` while the archive's
    stat fails just after the member's: the start raises nothing, so no stage fails, and once the
    archive's stat succeeds again the module maps to the archive, which no stamp covers, so the
    next run replaces the workers."""
    archive, member = _helper_archive_member(tmp_path)
    monkeypatch.setattr(worker, "user_code_files", lambda: [member])
    pool = WorkerPool()
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", functools.partial(_helper_stat_failing, str(archive), os.stat))
        started = _helper_ended(pool._stamp_coordinator_user_code)

    assert (started, pool._has_stale_user_code(pool._stamped_files())) == (None, True)


def _helper_no_directory(
    stats: list[str],
    stat: Callable[..., os.stat_result],
    path: str | os.PathLike[str],
    *args: Any,
    **kwargs: Any,
) -> os.stat_result:
    """Record `path` in `stats` and find no directory there, until the ninth path, which `stat`
    stats, so a walk that goes on past the root ends."""
    stats.append(os.fspath(path))
    if len(stats) > 8:
        return stat(path, *args, **kwargs)
    raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fspath(path))


def test_a_path_whose_every_ancestor_is_no_directory_stands_for_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where no ancestor of a user-code file up to the root is reached, the file stands for
    itself rather than the walk going on past the root."""
    stats = list[str]()
    monkeypatch.setattr(os, "stat", functools.partial(_helper_no_directory, stats, os.stat))

    assert (worker_pool._stamped_file("/a/b/c.py"), stats) == (
        "/a/b/c.py",
        ["/a/b/c.py", "/a/b", "/a", "/"],
    )


def test_an_archive_written_back_after_the_starts_mapping_and_gone_again_marks_the_workers_stale(
    tmp_path: pathlib.Path,
) -> None:
    """A start maps a module this process reported from `lib.zip` while the archive is absent, so
    the module stands for itself; the archive is written back before the start stamps what fresh
    workers may import, and is gone again by the next start. The fresh workers may hold the
    written-back archive's code, so the next start finds them stale."""
    archive, member = _helper_archive_member(tmp_path)
    data = archive.read_bytes()
    archive.unlink()
    pool = WorkerPool()
    pool.record_user_code_files([member])
    stamped = pool._stamped_files()
    archive.write_bytes(data)
    pool._restamp_user_code_files(stamped)
    archive.unlink()

    assert (stamped, pool._has_stale_user_code(pool._stamped_files())) == ({member}, True)
