from __future__ import annotations

import errno
import functools
import logging
import os
import stat
import time
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions
from pivot.storage import cache, listing, ownership, restore_record, track, workspace
from pivot.types import HashInfo, is_dir_hash
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from pivot.types import FileHash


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
    members = (
        listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
        if is_dir_hash(record)
        else None
    )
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
        replacement=ownership.stage_output(path, "stage/out"),
        restored=record,
        claims=None,
        published=cache.Published(cache_dir),
        view=workspace.DISK,
    )
    if members is not None:
        target["restored_members"] = members
    check = functools.partial(ownership.refuse_swap, root, target)
    return path, record, members, cache_dir, orphan, check


def _helper_words(error: object) -> tuple[str, object, str] | None:
    """What a restore error says: its class, its number and the path it names."""
    if not isinstance(error, OSError):
        return None
    return type(error).__name__, error.errno, str(error.filename)


def _helper_restores(
    path: pathlib.Path,
    record: HashInfo,
    cache_dir: pathlib.Path,
    members: listing.DirListing | None,
    state_dir: pathlib.Path,
    check: Callable[[pathlib.Path], None],
) -> tuple[restore_record.Restored | OSError | exceptions.CacheError | bool, OSError | bool]:
    """The prediction of a COPY restore of ``record`` at ``path``, then the restore itself, or
    the ``OSError`` it raises."""
    modes = [cache.CheckoutMode.COPY]
    problem = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
        published=cache.Published(cache_dir),
        members=members,
        checkout_modes=modes,
        before_swap=check,
    )
    try:
        restored = cache.restore_from_cache(
            path,
            record,
            cache_dir,
            checkout_modes=modes,
            state_dir=state_dir,
            members=members,
            before_swap=check,
        )
    except OSError as error:
        return problem, error
    return problem, restored


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes a directory whatever its modes")
@pytest.mark.usefixtures("set_project_root")
@pytest.mark.parametrize(
    ("kind", "locked", "mode", "words"),
    [
        pytest.param(
            "directory-staging",
            ".",
            0o300,
            ("PermissionError", errno.EACCES, "."),
            id="staging-directory-unreadable",
        ),
        pytest.param(
            "directory-staging",
            "sub",
            0o000,
            ("PermissionError", errno.EACCES, "sub"),
            id="staging-directory-with-an-unreadable-directory",
        ),
        pytest.param(
            "checked-backup",
            "sub",
            0o600,
            ("OSError", errno.ENOTEMPTY, "sub"),
            id="backup-with-an-unsearchable-directory",
        ),
        pytest.param(
            "single-file",
            "sub",
            0o000,
            ("PermissionError", errno.EACCES, "sub"),
            id="file-staging-path-with-an-unreadable-directory",
        ),
    ],
)
def test_restore_foresees_the_removal_of_a_directory_a_killed_restore_left(
    tmp_path: pathlib.Path,
    kind: str,
    locked: str,
    mode: int,
    words: tuple[str, int, str],
) -> None:
    """A killed restore left a directory where the restore removes its temporaries: its staging
    directory, a backup its check lets go, or a directory at a file's staging path. The removal
    (``shutil.rmtree`` with ``_make_writable_and_retry``) cannot open a directory without its
    read bit (EACCES, never retried); where a directory lacks its search bit, no file in it can
    be unlinked, so the walk gives up on that directory and its rmdir fails (ENOTEMPTY). The
    restore fails there, and the prediction names the same error, path and words, read from the
    same kernel and the same uid."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(tmp_path, kind)
    (orphan / locked).mkdir(parents=True, exist_ok=True)
    (orphan / locked / "left.txt").write_text("left")
    (orphan / locked).chmod(mode)
    name, number, named = words

    problem, met = _helper_restores(path, record, cache_dir, members, tmp_path / ".pivot", check)

    assert isinstance(met, OSError), met
    assert _helper_words(problem) == _helper_words(met) == (name, number, str(orphan / named))
    assert str(problem) == str(met)
    assert not path.exists()


@pytest.mark.usefixtures("set_project_root")
def test_restore_removes_a_directory_a_killed_restore_left_where_it_can(
    tmp_path: pathlib.Path,
) -> None:
    """A killed restore's staging directory holds a directory this user may read, search and
    write: the removal takes it, the restore restores, and the prediction foresees nothing."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(
        tmp_path, "directory-staging"
    )
    (orphan / "sub").mkdir(parents=True)
    (orphan / "sub" / "left.txt").write_text("left")

    problem, met = _helper_restores(path, record, cache_dir, members, tmp_path / ".pivot", check)

    assert isinstance(problem, restore_record.Restored), problem
    assert met is True
    assert not orphan.exists()
    assert (path / "cached.txt").read_text() == "cached bytes"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory whatever its modes")
@pytest.mark.usefixtures("set_project_root")
def test_restore_keeps_a_directory_backup_its_check_refuses_without_foreseeing_its_removal(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A killed restore's backup holds a directory this user cannot read: the backup's check
    cannot prove it holds no user file, so the restore keeps it, with a warning, and restores.
    The prediction checks it first too, so it foresees no failure of a removal the restore
    never makes, where the removal would fail on that directory (EACCES)."""
    path, record, members, cache_dir, backup, check = _helper_cleanup_case(
        tmp_path, "checked-backup"
    )
    (backup / "locked").mkdir(parents=True)
    (backup / "locked").chmod(0)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.cache"):
        problem, met = _helper_restores(
            path, record, cache_dir, members, tmp_path / ".pivot", check
        )

    assert isinstance(problem, restore_record.Restored), problem
    assert met is True
    assert (backup / "locked").is_dir()
    assert f"Keeping interrupted restore backup {backup}: " in caplog.text
    assert (path / "cached.txt").read_text() == "cached bytes"


@pytest.mark.usefixtures("set_project_root")
def test_restore_foresees_a_backup_another_user_left_in_a_group_shared_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output's directory is shared by group (2775), and another member's restore renamed
    that member's output aside and could not remove it: the backup is that member's (0o755), so
    this user may not unlink its files. Its check finds no user file, but the walk gives up on it
    and its rmdir fails (ENOTEMPTY), naming the backup. Without root no test makes another user
    own an entry, so only what the prediction reads is another member's: the backup's owner
    (``os.stat``) and its write permission (``os.access``); the restore under the real owner
    removes the backup and restores."""
    path, record, members, cache_dir, backup, check = _helper_cleanup_case(
        tmp_path, "checked-backup"
    )
    path.parent.chmod(0o2775)
    backup.mkdir()
    (backup / "cached.txt").write_text("their bytes")
    state_dir = tmp_path / ".pivot"

    with monkeypatch.context() as other_user:
        helpers.owned_by_another_user(other_user, backup, 0o755)
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=[cache.CheckoutMode.COPY],
            before_swap=check,
        )
    _, met = _helper_restores(path, record, cache_dir, members, state_dir, check)

    assert _helper_words(problem) == ("OSError", errno.ENOTEMPTY, str(backup))
    assert met is True
    assert not backup.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its modes")
@pytest.mark.usefixtures("set_project_root")
def test_restore_writes_where_its_cleanup_made_its_own_directory_writable(
    tmp_path: pathlib.Path,
) -> None:
    """The output's directory is this user's, its owner write bit clear, the output is gone, and
    a killed restore's staging file is still there. The removal of that file sets the bit and
    tries again, so the restore can then stage the output there and restores; the prediction
    keeps that bit for the rest of the restore and foresees nothing."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(tmp_path, "single-file")
    orphan.write_text("interrupted bytes")
    path.parent.chmod(0o555)

    problem, met = _helper_restores(path, record, cache_dir, members, tmp_path / ".pivot", check)

    assert isinstance(problem, restore_record.Restored), problem
    assert met is True
    assert not orphan.exists()
    assert path.read_text() == "cached bytes"


def _helper_saved(root: pathlib.Path, name: str) -> str:
    """The hash of the object a COPY save of the file ``root/name``, holding its name, puts in
    the cache at ``root/cache/files``."""
    source = root / name
    source.write_text(name)
    source.chmod(0o644)
    cache_dir = root / "cache" / "files"
    return cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)["hash"]


def _helper_said(
    outcome: restore_record.Restored | OSError | exceptions.CacheError | bool | None,
) -> restore_record.Restored | tuple[str, object, object] | bool | None:
    """What a restore's outcome or its prediction says: for an ``OSError``, its class, its number
    and the path it names; for a refusal, its class and message; else the outcome itself."""
    if isinstance(outcome, OSError):
        return type(outcome).__name__, outcome.errno, str(outcome.filename)
    if isinstance(outcome, exceptions.CacheError):
        return type(outcome).__name__, str(outcome), None
    return outcome


def _helper_ran(
    restore: Callable[[], bool],
) -> restore_record.Restored | tuple[str, object, object] | bool | None:
    """What ``restore`` says (``_helper_said``): its return, else the error it raises."""
    try:
        return _helper_said(restore())
    except (OSError, exceptions.CacheError) as error:
        return _helper_said(error)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its modes")
@pytest.mark.usefixtures("set_project_root")
def test_a_cleanup_s_chmod_stays_for_a_later_restore_after_its_own_restore_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """``res`` is this user's, mode 0555, and no COPY is among the checkout modes. The restore of
    ``res/a.bin``, recorded executable over a cache object that is not, first removes the staging
    file a killed restore left beside it, which sets ``res``'s owner write bit, then refuses the
    link (``CacheModeCollisionError``). The run keeps that bit, so the restore of the absent
    ``res/c.txt`` after it stages there and restores. The prediction of both, each as a stage's
    (its preflight first) through one ``ForeseenRestores``, foresees the same."""
    cache_dir = tmp_path / "cache" / "files"
    res = tmp_path / "res"
    res.mkdir()
    restores: list[tuple[pathlib.Path, FileHash]] = [
        (res / "a.bin", {"hash": _helper_saved(tmp_path, "a.bin"), "isexec": True}),
        (res / "c.txt", {"hash": _helper_saved(tmp_path, "c.txt"), "isexec": False}),
    ]
    (res / "a.bin").write_text("edited")
    orphan = cache.restore_staging_path(res / "a.bin")
    orphan.write_text("interrupted bytes")
    res.chmod(0o555)
    modes = [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK]
    state_dir = tmp_path / ".pivot"
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)

    predicted = list[restore_record.Restored | tuple[str, object, object] | bool | None]()
    for path, record in restores:
        preflight = cache.restore_preflight_problem(
            path,
            record,
            cache_dir,
            foreseen,
            published=cache.Published(cache_dir),
            checkout_modes=modes,
        )
        if preflight is not None:
            predicted.append(_helper_said(preflight))
            continue
        predicted.append(
            _helper_said(
                cache.restore_problem(
                    path,
                    record,
                    cache_dir,
                    foreseen,
                    published=cache.Published(cache_dir),
                    checkout_modes=modes,
                )
            )
        )
    ran = [
        _helper_ran(
            functools.partial(
                cache.restore_from_cache,
                path,
                record,
                cache_dir,
                checkout_modes=modes,
                state_dir=state_dir,
            )
        )
        for path, record in restores
    ]

    refused, restored = ran
    assert predicted[0] == refused
    assert isinstance(predicted[1], restore_record.Restored), predicted[1]
    assert restored is True
    assert isinstance(refused, tuple)
    assert refused[0] == "CacheModeCollisionError"
    assert not orphan.exists()
    assert (res / "a.bin").read_text() == "edited"
    assert (res / "c.txt").read_text() == "c.txt"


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
    it so. Without root no test makes another user own an entry, so only the owners the
    prediction reads are another user's (``os.stat`` of the directory, ``os.lstat`` of the
    entry); the cleanup traversal, the backup's ownership check and the restore under the real
    owner stay real."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(tmp_path, kind)
    orphan.write_text("interrupted bytes")
    state_dir = tmp_path / ".pivot"
    modes = [cache.CheckoutMode.COPY]

    with monkeypatch.context() as other_user:
        helpers.stat_names_another_owner(other_user, path.parent, orphan)
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=modes,
            before_swap=check,
        )
    owner_problem = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
        published=cache.Published(cache_dir),
        members=members,
        checkout_modes=modes,
        before_swap=check,
    )

    assert isinstance(problem, PermissionError), problem
    assert (problem.errno, problem.filename) == (errno.EPERM, str(orphan))
    assert orphan.read_text() == "interrupted bytes"
    assert not path.exists()
    assert not (state_dir / "locks").exists(), "prediction must not create the restore lock"
    assert isinstance(owner_problem, restore_record.Restored), owner_problem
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
        helpers.stat_names_another_owner(other_user, path.parent, orphan)
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
            published=cache.Published(cache_dir),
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
            helpers.stat_names_another_owner(other_user, path.parent, backup)
            problem = cache.restore_problem(
                path,
                record,
                cache_dir,
                cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
                published=cache.Published(cache_dir),
                members=members,
                checkout_modes=modes,
                before_swap=check,
            )
        assert isinstance(problem, restore_record.Restored), problem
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


@pytest.mark.usefixtures("set_project_root")
def test_restore_reads_the_write_permission_the_kernel_grants_not_the_mode_bits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output's directory grants this user write and search, as ``os.access`` reads them (as
    an access control list entry would grant them), while its mode bits refuse that write: they
    name another owner, and neither the group's bits nor the others' give write (0o755). A killed
    restore's staging file is still there: the restore unlinks it and restores, and the
    prediction, the stage's preflight then the predictor, reads each permission as the restore's
    own checks read it (``state_dir.writable``) and foresees nothing. Without root no test makes
    another user own an entry, so only the owner the prediction reads is another user's."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(tmp_path, "single-file")
    orphan.write_text("interrupted bytes")
    path.parent.chmod(0o755)
    state_dir = tmp_path / ".pivot"
    modes = [cache.CheckoutMode.COPY]
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)

    with monkeypatch.context() as other_owner:
        helpers.stat_names_another_owner(other_owner, path.parent)
        preflight = cache.restore_preflight_problem(
            path,
            record,
            cache_dir,
            foreseen,
            published=cache.Published(cache_dir),
            checkout_modes=modes,
        )
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            foreseen,
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=modes,
            before_swap=check,
        )
    _, met = _helper_restores(path, record, cache_dir, members, state_dir, check)

    assert isinstance(problem, restore_record.Restored), problem
    assert (preflight, met) == (None, True)
    assert not orphan.exists()
    assert path.read_text() == "cached bytes"


@pytest.mark.usefixtures("set_project_root")
def test_restore_foresees_a_sticky_refusal_of_a_directory_another_user_left(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a sticky directory another user owns, another user's killed restore left its staging
    directory, holding a file, which grants this user no write: the removal cannot unlink that
    file, then the kernel refuses the removal of the directory (EPERM, named by it, before the
    directory's emptiness), and the prediction names that refusal so. Without root no test makes
    another user own an entry, so only what the prediction reads is another user's: the owners
    (``os.stat``, ``os.lstat``) and the staging directory's write (``os.access``); the restore
    under the real owner removes it and restores."""
    path, record, members, cache_dir, orphan, check = _helper_cleanup_case(
        tmp_path, "directory-staging"
    )
    orphan.mkdir()
    (orphan / "left.txt").write_text("left")
    state_dir = tmp_path / ".pivot"

    with monkeypatch.context() as other_user:
        helpers.owned_by_another_user(other_user, orphan, 0o755)
        helpers.stat_names_another_owner(other_user, path.parent, orphan)
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=[cache.CheckoutMode.COPY],
            before_swap=check,
        )
    _, met = _helper_restores(path, record, cache_dir, members, state_dir, check)

    assert _helper_words(problem) == ("PermissionError", errno.EPERM, str(orphan))
    assert met is True
    assert not orphan.exists()
    assert (path / "cached.txt").read_text() == "cached bytes"


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes a directory whatever its modes")
@pytest.mark.usefixtures("set_project_root")
def test_restore_foresees_no_chmod_of_a_symlinked_directory_the_removal_never_makes(
    tmp_path: pathlib.Path,
) -> None:
    """The output's directory, data, is a symlink to a directory this user owns at mode 0o555,
    and a killed directory restore left its staging directory there, holding one file. The
    removal's handler (``removal._make_writable_and_retry``) decides its chmod of the directory
    holding that staging directory on ``os.lstat``, so it never chmods data, a symlink: the
    staging directory's rmdir fails (EACCES), the restore fails there, and the directory stays
    0o555. The prediction reads the handler's own ``os.lstat``: it foresees the same error and
    no write bit."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "cached.txt").write_text("cached bytes")
    cache_dir = tmp_path / "cache" / "files"
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
    real = tmp_path / "real"
    real.mkdir()
    data = tmp_path / "data"
    data.symlink_to(real)
    path = data / "out"
    orphan = data / f".pivot_restore_{cache._restore_target_token(path)}.d1"
    orphan.mkdir()
    (orphan / "left.txt").write_text("left")
    state_dir = tmp_path / ".pivot"
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)
    modes = [cache.CheckoutMode.COPY]

    real.chmod(0o555)
    try:
        problem = cache.restore_problem(
            path,
            record,
            cache_dir,
            foreseen,
            published=cache.Published(cache_dir),
            members=members,
            checkout_modes=modes,
        )
        met = _helper_ran(
            functools.partial(
                cache.restore_from_cache,
                path,
                record,
                cache_dir,
                checkout_modes=modes,
                state_dir=state_dir,
                members=members,
            )
        )
        mode = stat.S_IMODE(real.stat().st_mode)
    finally:
        real.chmod(0o755)

    assert _helper_said(problem) == met == ("PermissionError", errno.EACCES, str(orphan))
    assert foreseen.workspace.bits() == set()
    assert mode == 0o555


def _helper_stage_restore(
    path: pathlib.Path,
    record: HashInfo,
    cache_dir: pathlib.Path,
    members: listing.DirListing | None,
    state_dir: pathlib.Path,
    modes: list[cache.CheckoutMode],
) -> restore_record.Restored | tuple[str, object, object] | bool | None:
    """What a stage's restore of ``record`` at ``path`` says (``_helper_said``), as
    ``store.WorkspaceStore.restore_from_cache`` makes it: its checks before the call
    (``cache.restore_preflight_problem``), whose error it raises, then ``cache.restore_from_cache``
    itself."""
    problem = cache.restore_preflight_problem(
        path, record, cache_dir, None, published=cache.Published(cache_dir), checkout_modes=modes
    )
    if problem is not None:
        return _helper_said(problem)
    return _helper_ran(
        functools.partial(
            cache.restore_from_cache,
            path,
            record,
            cache_dir,
            checkout_modes=modes,
            state_dir=state_dir,
            members=members,
        )
    )


def _helper_stage_prediction(
    path: pathlib.Path,
    record: HashInfo,
    cache_dir: pathlib.Path,
    members: listing.DirListing | None,
    foreseen: cache.ForeseenRestores,
    modes: list[cache.CheckoutMode],
) -> restore_record.Restored | tuple[str, object, object] | bool | None:
    """What the prediction of that restore says, as ``store.WorkspaceStore.restore_problem``
    makes it: the same checks, through ``foreseen``, then ``cache.restore_problem`` with the
    deletions and bits those checks foresaw the removal of stale temporaries making."""
    stale_cleanup = workspace.Effects.none()
    problem = cache.restore_preflight_problem(
        path,
        record,
        cache_dir,
        foreseen,
        published=cache.Published(cache_dir),
        checkout_modes=modes,
        stale_cleanup=stale_cleanup,
    )
    if problem is not None:
        return _helper_said(problem)
    restored = cache.restore_problem(
        path,
        record,
        cache_dir,
        foreseen,
        published=cache.Published(cache_dir),
        members=members,
        checkout_modes=modes,
        stale_cleanup=stale_cleanup,
    )
    return _helper_said(restored)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its modes")
@pytest.mark.usefixtures("set_project_root")
def test_a_stage_s_checks_foresee_no_chmod_of_a_symlinked_directory_for_a_stale_temporary(
    tmp_path: pathlib.Path,
) -> None:
    """The output's directory, data, is a symlink to a directory this user owns at mode 0o555,
    and holds a restore temporary older than an hour, a directory holding one file. A stage's
    restore checks, before it calls ``cache.restore_from_cache``, the bits that the removal of
    that temporary sets (``cache.restore_preflight_problem``): the removal's handler
    (``removal._make_writable_and_retry``) decides its chmod of the directory holding the
    temporary on ``os.lstat``, so it never chmods data, a symlink, and the restore cannot make
    its entry there. The stage's restore fails with that error, writing nothing, and the
    prediction, which reads the handler's own ``os.lstat``, foresees the same error and no write
    bit."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "cached.txt").write_text("cached bytes")
    cache_dir = tmp_path / "cache" / "files"
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
    real = tmp_path / "real"
    real.mkdir()
    data = tmp_path / "data"
    data.symlink_to(real)
    path = data / "out"
    stale = data / ".pivot_restore_stale.d1"
    stale.mkdir()
    (stale / "left.txt").write_text("left")
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot")
    modes = [cache.CheckoutMode.COPY]

    real.chmod(0o555)
    try:
        predicted = _helper_stage_prediction(path, record, cache_dir, members, foreseen, modes)
        ran = _helper_stage_restore(path, record, cache_dir, members, foreseen.state_dir, modes)
        mode = stat.S_IMODE(real.stat().st_mode)
    finally:
        real.chmod(0o755)

    assert predicted == ran == ("UnwritableDirectoryError", errno.EACCES, str(data))
    assert foreseen.workspace.bits() == set()
    assert mode == 0o555
    assert (stale / "left.txt").read_text() == "left"
    assert not path.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its modes")
@pytest.mark.usefixtures("set_project_root")
@pytest.mark.parametrize(
    ("restored", "landed"),
    [
        pytest.param("plots/P.png", "data/P.png", id="through-a-symlink"),
        pytest.param("data/sub/P.png", "data/sub/P.png", id="making-a-directory-in-it"),
        pytest.param(
            "plots/sub/P.png", "data/sub/P.png", id="making-a-directory-through-a-symlink"
        ),
    ],
)
def test_a_write_bit_an_earlier_restore_sets_holds_for_a_later_restore_into_that_directory(
    tmp_path: pathlib.Path, restored: str, landed: str
) -> None:
    """data is a directory this user owns at mode 0o555, holding a restore temporary older than an
    hour, an empty directory, and plots is a symlink to data. Stage S's restore of its directory
    output data/S first removes that temporary, which sets data's owner write bit; stage P's
    restore of its file output ``restored`` after it then writes in data: its entry, through
    plots, since ``os.access`` and ``os.chmod`` reach data through the link, and the directory
    sub it makes there first, where ``restored`` lies in one. The prediction of both, each as a
    stage's, through one ``ForeseenRestores``, keeps that bit by the directory it belongs to,
    whatever path reached it, and reads it where P's restore makes sub, so it foresees P's
    restore passing too."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "cached.txt").write_text("cached bytes")
    cache_dir = tmp_path / "cache" / "files"
    directory_record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(directory_record)
    file_record: FileHash = {"hash": _helper_saved(tmp_path, "P.png"), "isexec": False}
    data = tmp_path / "data"
    data.mkdir()
    plots = tmp_path / "plots"
    plots.symlink_to(data)
    stale = data / ".pivot_restore_stale.d1"
    stale.mkdir()
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    restores: list[tuple[pathlib.Path, HashInfo, listing.DirListing | None]] = [
        (
            data / "S",
            directory_record,
            listing.read(None, directory_record, cache_dir, view=workspace.DISK, published=None),
        ),
        (tmp_path / restored, file_record, None),
    ]
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot")
    modes = [cache.CheckoutMode.COPY]

    data.chmod(0o555)
    predicted = [
        _helper_stage_prediction(path, record, cache_dir, members, foreseen, modes)
        for path, record, members in restores
    ]
    ran = [
        _helper_stage_restore(path, record, cache_dir, members, foreseen.state_dir, modes)
        for path, record, members in restores
    ]

    assert all(isinstance(restored, restore_record.Restored) for restored in predicted), predicted
    assert ran == [True, True]
    assert foreseen.workspace.bits() == {data}
    assert stat.S_IMODE(data.stat().st_mode) == 0o755
    assert not stale.exists()
    assert (data / "S" / "cached.txt").read_text() == "cached bytes"
    assert (tmp_path / landed).read_text() == "P.png"
