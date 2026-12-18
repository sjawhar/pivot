from __future__ import annotations

import errno
import functools
import logging
import operator
import os
from typing import TYPE_CHECKING

import pytest

from pivot.storage import cache, listing, ownership, track
from pivot.types import HashInfo, is_dir_hash

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _helper_cleanup_case(
    root: pathlib.Path, kind: str
) -> tuple[
    pathlib.Path,
    HashInfo,
    listing.DirListing | None,
    pathlib.Path,
    pathlib.Path,
    Callable[[pathlib.Path], None],
]:
    """A COPY restore of a file (``kind`` single-file) or a directory to data/out, whose
    directory is sticky, with the token-named temporary of ``kind`` a killed restore would leave
    there (not yet written), and the backup check of a stage output at data/out."""
    source = root / "source"
    if kind == "single-file":
        source.write_text("cached bytes")
    else:
        source.mkdir()
        (source / "cached.txt").write_text("cached bytes")
    cache_dir = root / "cache" / "files"
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    members = listing.read(None, record, cache_dir) if is_dir_hash(record) else None
    path = root / "data" / "out"
    path.parent.mkdir()
    path.parent.chmod(0o1777)
    token = cache._restore_target_token(path)
    if kind == "single-file":
        orphan = cache.restore_staging_path(path)
    elif kind == "directory-staging":
        orphan = path.parent / f".pivot_restore_{token}.fresh"
    else:
        orphan = path.parent / f".pivot_backup_{token}.old"
    target = ownership.ForcedRestore(
        replacement=ownership.stage_output(path, "stage/out"), restored=record, claims=None
    )
    if members is not None:
        target["restored_members"] = members
    check = functools.partial(ownership.refuse_swap, root, target)
    return path, record, members, cache_dir, orphan, check


@pytest.mark.usefixtures("set_project_root")
@pytest.mark.parametrize(
    ("kind", "restored"),
    [
        pytest.param("single-file", "data/out", id="single-file"),
        pytest.param("directory-staging", "data/out/cached.txt", id="directory-staging"),
        pytest.param("checked-backup", "data/out/cached.txt", id="checked-backup"),
    ],
)
def test_restore_predicts_sticky_cleanup_before_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str, restored: str
) -> None:
    """In a sticky directory, a restore removes the temporary a killed restore left (after its
    lock, before its checkout); where neither this user nor the directory's owner owns that
    entry, the kernel refuses the removal with EPERM naming the entry, and the prediction names
    it so. Without root no test makes another user own an entry, so only the effective uid the
    prediction reads is another user's; the cleanup traversal, the backup's ownership check and
    the restore under the real owner stay real."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(tmp_path, kind)
    orphan.write_text("interrupted bytes")
    state_dir = tmp_path / ".pivot"
    modes = [cache.CheckoutMode.COPY]

    with monkeypatch.context() as other_user:
        other_user.setattr(os, "geteuid", functools.partial(operator.add, os.geteuid(), 1))
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            cache.ForeseenRestores({}, set(), state_dir),
            members=members,
            checkout_modes=modes,
            before_swap=check,
        )
    owner_problem = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, set(), state_dir),
        members=members,
        checkout_modes=modes,
        before_swap=check,
    )

    assert isinstance(problem, PermissionError), problem
    assert (problem.errno, problem.filename) == (errno.EPERM, str(orphan))
    assert orphan.read_text() == "interrupted bytes"
    assert not path.exists()
    assert not (state_dir / "locks").exists(), "prediction must not create the restore lock"
    assert owner_problem is None, owner_problem
    assert cache.restore_from_cache(
        path,
        record,
        cache_dir,
        checkout_modes=modes,
        state_dir=state_dir,
        members=members,
        before_swap=check,
    )
    assert not orphan.exists()
    assert (tmp_path / restored).read_text() == "cached bytes"


@pytest.mark.usefixtures("set_project_root")
def test_restore_checks_its_lock_before_sticky_cleanup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The restore takes its lock before it removes a killed restore's temporaries: where the
    lock's directory cannot be made, the restore fails there, and so does the prediction, not at
    the later cleanup's sticky refusal."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(
        tmp_path, "directory-staging"
    )
    orphan.write_text("interrupted bytes")
    state_dir = tmp_path / ".pivot"
    lock_dir = state_dir / "locks"
    lock_dir.write_text("not a directory")

    with monkeypatch.context() as other_user:
        other_user.setattr(os, "geteuid", functools.partial(operator.add, os.geteuid(), 1))
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            cache.ForeseenRestores({}, set(), state_dir),
            members=members,
            checkout_modes=[cache.CheckoutMode.COPY],
            before_swap=check,
        )
    with pytest.raises(FileExistsError) as met:
        cache.restore_from_cache(
            path,
            record,
            cache_dir,
            checkout_mode=cache.CheckoutMode.COPY,
            state_dir=state_dir,
            members=members,
            before_swap=check,
        )

    assert isinstance(problem, FileExistsError), problem
    assert (problem.errno, problem.filename) == (errno.EEXIST, str(lock_dir))
    assert str(problem) == str(met.value)
    assert orphan.read_text() == "interrupted bytes"
    assert not path.exists()


@pytest.mark.usefixtures("set_project_root")
def test_restore_keeps_user_backup_before_predicting_its_sticky_removal(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A killed restore left the file it renamed aside, and the output's path is now tracked
    (``out.pvt``): the backup's swap check refuses, so the restore keeps the backup with a
    warning and never tries to remove it. The prediction makes the same check first, so it
    foresees no sticky refusal of a removal the restore never makes."""
    path, record, members, cache_dir, backup, check = _helper_cleanup_case(
        tmp_path, "checked-backup"
    )
    backup.write_text("user bytes")
    sidecar = track.get_pvt_path(path)
    track.write_pvt_file(sidecar, track.PvtData(path="out", hash="0123456789abcdef", size=10))
    state_dir = tmp_path / ".pivot"
    modes = [cache.CheckoutMode.COPY]

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        with monkeypatch.context() as other_user:
            other_user.setattr(os, "geteuid", functools.partial(operator.add, os.geteuid(), 1))
            problem = cache.restore_problem(
                path,
                record,
                cache_dir,
                cache.ForeseenRestores({}, set(), state_dir),
                members=members,
                checkout_modes=modes,
                before_swap=check,
            )
        assert problem is None, problem
        assert not path.exists()
        assert backup.read_text() == "user bytes"
        predicted_warnings = [record.getMessage() for record in caplog.records]
        assert cache.restore_from_cache(
            path,
            record,
            cache_dir,
            checkout_modes=modes,
            state_dir=state_dir,
            members=members,
            before_swap=check,
        )

    assert backup.read_text() == "user bytes"
    assert sidecar.is_file()
    kept = [record.getMessage() for record in caplog.records]
    assert predicted_warnings == [], "only the run reports the backup it keeps"
    assert len(kept) == 1, kept
    assert kept[0].startswith(f"Keeping interrupted restore backup {backup}: "), kept
    assert "out.pvt" in kept[0], kept
    assert (path / "cached.txt").read_text() == "cached bytes"
