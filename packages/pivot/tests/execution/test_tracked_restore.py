from __future__ import annotations

import contextlib
import errno
import fcntl
import functools
import logging
import os
import pathlib
import shutil
import stat
import tempfile
import time
from typing import TYPE_CHECKING

import pytest
import xxhash

from pivot import config, exceptions, project
from pivot import state_dir as state_dir_mod
from pivot.compose import Pipeline, stage
from pivot.config import io as config_io
from pivot.engine import start
from pivot.executor import core as executor_core
from pivot.executor import tracked_restore
from pivot.storage import cache, ownership, track, workspace
from pivot.types import OnError
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

    import click.testing


@pytest.fixture
def pipeline_dir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Set a real project root for CLI track plus direct executor calls."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".pivot").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(project, "get_project_root", lambda: tmp_path)
    return tmp_path


def _failed(path: pathlib.Path) -> ownership.MissingTracked:
    """``path`` left missing by a ``--checkout-missing`` restore that failed."""
    return ownership.MissingTracked(
        paths=[str(path)], failed=frozenset({str(path)}), checkout_attempted=True
    )


_NONE_MISSING = ownership.MissingTracked(paths=[], checkout_attempted=True)


def _predicted(
    root: pathlib.Path, *, tolerate_failed_restore: bool = True
) -> executor_core.MissingTrackedFiles:
    """The --checkout-missing pre-flight as each prediction of a run in leave-out mode makes it
    (``writes`` off), with ``tolerate_failed_restore`` as that run passes it."""
    return executor_core.verify_tracked_files(
        root,
        writes=False,
        checkout_missing=True,
        tolerate_missing=True,
        outputs={},
        tolerate_failed_restore=tolerate_failed_restore,
        links_refused=helpers.links_refused(root),
        published=cache.Published(config.locate_cache_dir() / "files"),
    )


def _restored(
    root: pathlib.Path, outputs: Mapping[pathlib.Path, str] | None = None
) -> ownership.MissingTracked:
    """The tracked files still missing after the --checkout-missing pre-flight of a run in
    leave-out mode, whose loaded stages write ``outputs`` (none by default)."""
    return executor_core.verify_tracked_files(
        root,
        writes=True,
        checkout_missing=True,
        tolerate_missing=True,
        outputs=outputs or {},
        links_refused=helpers.links_refused(root),
        published=cache.Published(config.locate_cache_dir() / "files"),
    ).missing


def _refused(root: pathlib.Path) -> executor_core.MissingTrackedFiles:
    """The --checkout-missing pre-flight of a run outside leave-out mode, which stops on a
    missing tracked file and on a restore that fails."""
    return executor_core.verify_tracked_files(
        root,
        writes=True,
        checkout_missing=True,
        links_refused=helpers.links_refused(root),
        published=cache.Published(config.locate_cache_dir() / "files"),
    )


def _helper_reverse_found(
    real: Callable[..., dict[str, track.PvtData]], *args: object, **kwargs: object
) -> dict[str, track.PvtData]:
    """``real``'s tracked files, listed in reverse sorted order."""
    return dict(sorted(real(*args, **kwargs).items(), reverse=True))


def _helper_found_in_reverse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the pre-flight find the tracked files in reverse sorted order, as a filesystem's
    directory order may list them: a test cannot choose that order."""
    for name in ("discover_pvt_files", "discover_pvt_files_and_update_memo"):
        monkeypatch.setattr(
            track, name, functools.partial(_helper_reverse_found, getattr(track, name))
        )


@contextlib.contextmanager
def _caught_warnings(caplog: pytest.LogCaptureFixture) -> Generator[list[str]]:
    """The message of each warning the pre-flight's modules (``executor.core`` and the restore's,
    ``executor.tracked_restore``) log in the block, filled in when the block ends. `pivot track`
    sets up the CLI's logging, which takes every handler off the root logger, caplog's among
    them, so the block puts caplog's back on for its length when it is not there."""
    root = logging.getLogger()
    added = caplog.handler not in root.handlers
    if added:
        root.addHandler(caplog.handler)
    caught = list[str]()
    try:
        with caplog.at_level(logging.WARNING):
            caplog.clear()
            yield caught
    finally:
        if added:
            root.removeHandler(caplog.handler)
    caught.extend(
        record.getMessage()
        for record in caplog.records
        if record.name in (executor_core.logger.name, tracked_restore.logger.name)
    )


def _tracked_images(
    runner: click.testing.CliRunner, root: pathlib.Path, *, cached_listing: bool
) -> tuple[pathlib.Path, track.PvtData, pathlib.Path]:
    """Track the directory ``root / "images"``, holding a.jpg, with the real ``pivot track`` and
    remove it from the workspace. Return its path, its .pvt record and the path of its listing's
    object in the cache, which is deleted unless ``cached_listing``."""
    images = root / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"image1")
    helpers.track_then_remove(runner, root, "images")
    record = track.read_pvt_file(track.get_pvt_path(images))
    assert record is not None
    listing_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])
    if not cached_listing:
        listing_object.unlink()
    return images, record, listing_object


@pytest.mark.parametrize("committed", ["stale", "empty"])
def test_a_lost_listing_leaves_its_directory_missing_in_leave_out_mode_and_stops_any_other_run(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    committed: str,
) -> None:
    """With checkout_missing, a missing tracked directory whose committed listing is stale or
    empty, and whose cache holds no copy of the listing to fall back on (a fresh clone), has lost
    its listing (``ListingUnavailableError``). The dry run's view and the leave-out restore
    (tolerate_missing) each leave it missing, as a failed restore, with the one warning `pivot
    checkout` gives for it; a restore outside leave-out mode still stops on it, a
    ``CorruptListingError`` as in 0.10.4."""
    images, record, _ = _tracked_images(runner, pipeline_dir, cached_listing=False)
    listing_file = pipeline_dir / "images.pvt.listing"
    listing_file.write_bytes(
        listing_file.read_bytes().replace(b"a.jpg", b"b.jpg") if committed == "stale" else b""
    )
    problem = (
        f"{listing_file}: its bytes hash to {xxhash.xxh64(listing_file.read_bytes()).hexdigest()}, "
        + f"not to the directory hash {record['hash']} its lock or .pvt records"
    )

    with _caught_warnings(caplog) as dry_run_warnings:
        found = _predicted(pipeline_dir)
    with _caught_warnings(caplog) as run_warnings:
        missing = _restored(pipeline_dir)
    with pytest.raises(exceptions.ListingUnavailableError) as exc_info:
        _refused(pipeline_dir)

    assert found == executor_core.MissingTrackedFiles(
        missing=_failed(images), restorable={}, effects=workspace.Effects.none()
    )
    assert missing == _failed(images)
    warning = f"Cannot restore {images}: {problem}. {exceptions.CorruptListingError.REMEDY}"
    assert dry_run_warnings == [warning]
    assert run_warnings == [warning]
    assert isinstance(exc_info.value, exceptions.CorruptListingError)
    assert str(exc_info.value) == problem
    assert not images.exists()


@pytest.mark.parametrize("corruption", ["listing_disagrees_with_its_pvt", "corrupt_cache_object"])
def test_any_other_corrupt_listing_stops_the_dry_run_as_it_stops_the_leave_out_restore(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    corruption: str,
) -> None:
    """A corrupt listing that is not unavailable still raises ``CorruptListingError``, not the
    ``ListingUnavailableError`` a leave-out restore tolerates, in the dry run's view and in the
    leave-out restore alike, with no warning: a committed listing that hashes to the .pvt's
    record but lists fewer files than the .pvt records, the cache holding no copy; and a stale
    committed listing beside a cache object at the record's hash whose bytes do not hash to
    it."""
    images, record, cache_object = _tracked_images(runner, pipeline_dir, cached_listing=False)
    pvt_path = track.get_pvt_path(images)
    listing_file = pipeline_dir / "images.pvt.listing"
    if corruption == "listing_disagrees_with_its_pvt":
        track.write_pvt_file(
            pvt_path, track.PvtData(path="images", hash=record["hash"], size=6, nfiles=2)
        )
        problem = (
            f"{listing_file}: lists 1 files of 6 bytes, but its lock or .pvt records 2 files of "
            + "6 bytes"
        )
    else:
        listing_file.write_bytes(listing_file.read_bytes().replace(b"a.jpg", b"b.jpg"))
        cache_object.write_bytes(b"junk\n")
        problem = (
            f"{cache_object}: its bytes hash to {xxhash.xxh64(b'junk\n').hexdigest()}, not to the "
            + f"directory hash {record['hash']} its lock or .pvt records"
        )

    with _caught_warnings(caplog) as warnings:
        with pytest.raises(exceptions.CorruptListingError) as dry_run_error:
            _predicted(pipeline_dir)
        with pytest.raises(exceptions.CorruptListingError) as run_error:
            _restored(pipeline_dir)

    assert not isinstance(dry_run_error.value, exceptions.ListingUnavailableError)
    assert not isinstance(run_error.value, exceptions.ListingUnavailableError)
    assert str(dry_run_error.value) == problem
    assert str(run_error.value) == problem
    assert warnings == []
    assert not images.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a cache object whatever its mode")
@pytest.mark.parametrize("committed", ["intact", "stale"])
@pytest.mark.parametrize("unreadable", ["object", "prefix_directory"])
def test_an_unreadable_cached_listing_leaves_its_directory_missing_in_leave_out_mode_only(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    committed: str,
    unreadable: str,
) -> None:
    """With checkout_missing, a missing tracked directory whose listing object in the cache this
    user cannot read, as its mode or its prefix directory's mode is 0o000, cannot be restored,
    whether its committed listing is intact (the read still checks the cache's copy for a
    collision) or stale. The dry run's view and the leave-out restore (tolerate_missing) each
    leave it missing, as a failed restore, with one warning naming the path and the error and no
    listing remedy. A restore outside leave-out mode still stops as in 0.10.4: on the
    ``ListingUnavailableError`` (a ``CorruptListingError``) that reading the object raises from
    the ``PermissionError``, or on the raw ``PermissionError`` of the prefix directory's lookup.
    Once the mode is back, the directory is restorable."""
    images, _, listing_object = _tracked_images(runner, pipeline_dir, cached_listing=True)
    if committed == "stale":
        listing_file = pipeline_dir / "images.pvt.listing"
        listing_file.write_bytes(listing_file.read_bytes().replace(b"a.jpg", b"b.jpg"))
    locked = listing_object if unreadable == "object" else listing_object.parent
    mode = stat.S_IMODE(locked.stat().st_mode)
    denied = f"[Errno 13] Permission denied: '{listing_object}'"
    problem = (
        f"{listing_object}: cannot be read ({os.strerror(errno.EACCES)})"
        if unreadable == "object"
        else denied
    )

    locked.chmod(0)
    try:
        with _caught_warnings(caplog) as dry_run_warnings:
            found = _predicted(pipeline_dir)
        with _caught_warnings(caplog) as run_warnings:
            missing = _restored(pipeline_dir)
        with pytest.raises((exceptions.ListingUnavailableError, PermissionError)) as exc_info:
            _refused(pipeline_dir)
    finally:
        locked.chmod(mode)
    readable = _predicted(pipeline_dir)

    assert found == executor_core.MissingTrackedFiles(
        missing=_failed(images), restorable={}, effects=workspace.Effects.none()
    )
    assert missing == _failed(images)
    assert dry_run_warnings == [f"Cannot restore {images}: {problem}"]
    assert run_warnings == dry_run_warnings
    if unreadable == "object":
        assert type(exc_info.value) is exceptions.ListingUnavailableError
        assert isinstance(exc_info.value.__cause__, PermissionError)
    else:
        assert type(exc_info.value) is PermissionError
    assert str(exc_info.value) == problem
    assert not images.exists()
    assert list(readable.restorable) == [str(images)]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
@pytest.mark.parametrize("beside_an_absent_file", [False, True], ids=["alone", "beside_absent"])
def test_a_failed_restore_over_an_output_is_named_as_failed_not_as_absent_from_the_cache(
    pipeline_dir: pathlib.Path, runner: click.testing.CliRunner, beside_an_absent_file: bool
) -> None:
    """With checkout_missing and tolerate_missing, a missing tracked file inside the directory
    output ``locked`` of stage test/locked, whose object the cache holds but whose restore fails
    (``locked`` is read-only), stops the run as an overlap. The error names it as a file whose
    restore failed, not one the local cache lacks, and suggests no pull; beside it, a tracked
    file with no object is still one the local cache lacks. The dry run's view finds the same
    failed restore, and its refusal gives the same text."""
    locked = pipeline_dir / "locked"
    locked.mkdir()
    cached = locked / "cached.csv"
    cached.write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, "locked/cached.csv")
    absent = locked / "absent.csv"
    if beside_an_absent_file:
        helpers.track_without_data(absent)
    outputs = {ownership.normalized(locked): "test/locked"}

    locked.chmod(0o555)
    try:
        found = _predicted(pipeline_dir)
        with pytest.raises(exceptions.TrackedFileMissingError) as exc_info:
            _restored(pipeline_dir, outputs)
    finally:
        locked.chmod(0o755)
    dry_run_refusal = ownership.tracked_output_refusal(
        found.missing, outputs, pipeline_dir, view=workspace.DISK
    )

    overlap = "it is inside output 'locked' of stage 'test/locked'"
    if beside_an_absent_file:
        listed = f"  - {absent}: {overlap}\n  - {cached}: {overlap}; its restore failed\n"
        reason = (
            "A 'Cannot restore' warning above names the cause of each restore that failed. "
            + "The other files are not in local cache."
        )
        suggestion = "Run 'pivot pull' to fetch from remote storage"
    else:
        listed = f"  - {cached}: {overlap}; its restore failed\n"
        reason = "Their restore failed: a 'Cannot restore' warning above names each cause."
        suggestion = "Fix what each 'Cannot restore' warning above names, then run again"
    assert found.missing.failed == frozenset({str(cached)})
    assert str(exc_info.value) == (
        f"The following tracked files are missing:\n{listed}\n{reason}\n{helpers.OVERLAP_STOPS}"
    )
    assert exc_info.value.get_suggestion() == suggestion
    assert dry_run_refusal is not None
    assert str(dry_run_refusal) == str(exc_info.value)
    assert not cached.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
@pytest.mark.parametrize("nested", [False, True], ids=["in_it", "below_a_missing_directory"])
def test_a_restore_that_cannot_write_leaves_its_path_missing_in_leave_out_mode_only(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    nested: bool,
) -> None:
    """With checkout_missing, a missing tracked file whose object the cache holds, and whose
    nearest existing directory above it, ``locked``, is read-only, cannot be restored, as a read
    tells (``cache.restore_problem``, as for a stage's output). The restore plans first
    (``tracked_restore.check_tracked``), so the dry run's view and the leave-out restore
    (tolerate_missing) both leave it missing with the same one warning, which names ``locked``,
    the directory this user cannot write in, not the file or the directory ``sub`` the restore
    would make there, which does not exist; neither tries the write, and outside leave-out mode
    both raise that error (EACCES). The nested case's .pvt names ``sub/cached.csv``, whose
    directory ``sub`` does not exist. Once ``locked`` is writable, the path is restorable and the
    restore brings it back."""
    locked = pipeline_dir / "locked"
    locked.mkdir()
    (locked / "cached.csv").write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, "locked/cached.csv")
    data_file = locked / "cached.csv"
    if nested:
        pvt_path = track.get_pvt_path(data_file)
        record = track.read_pvt_file(pvt_path)
        assert record is not None
        track.write_pvt_file(
            pvt_path, track.PvtData(path="sub/cached.csv", hash=record["hash"], size=record["size"])
        )
        data_file = locked / "sub" / "cached.csv"

    locked.chmod(0o555)
    try:
        with _caught_warnings(caplog) as dry_run_warnings:
            found = _predicted(pipeline_dir)
        with _caught_warnings(caplog) as run_warnings:
            missing = _restored(pipeline_dir)
        with pytest.raises(PermissionError) as predicted:
            _predicted(pipeline_dir, tolerate_failed_restore=False)
        with pytest.raises(PermissionError) as refused:
            _refused(pipeline_dir)
    finally:
        locked.chmod(0o755)
    writable = _predicted(pipeline_dir)

    assert found == executor_core.MissingTrackedFiles(
        missing=_failed(data_file), restorable={}, effects=workspace.Effects.none()
    )
    assert (predicted.value.errno, predicted.value.filename) == (errno.EACCES, str(locked))
    assert dry_run_warnings == [f"Cannot restore {data_file}: this user cannot write in {locked}"]
    assert missing == _failed(data_file)
    assert run_warnings == dry_run_warnings
    assert str(refused.value) == str(predicted.value)
    assert not data_file.exists()
    assert list(writable.restorable) == [str(data_file)]
    assert _restored(pipeline_dir) == _NONE_MISSING
    assert data_file.read_text() == "cached data"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
def test_a_tracked_restore_s_chmod_carries_to_the_tracked_restores_after_it(
    pipeline_dir: pathlib.Path, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``data`` is this user's, mode 0555. Tracked ``data/a.csv`` is missing with a symlink to
    nothing in its place, which its restore replaces, so the restore sets ``data``'s owner write
    bit and keeps it (``cache._checkout_from_cache``); tracked ``data/b.csv``, missing with
    nothing in its place, is restored after it, in sorted order, in the directory the first one
    made writable. The pre-flight's plan, which the run follows and each prediction reads,
    checks them in that order whatever order it finds them in, through one
    ``cache.ForeseenRestores``: it brings both back, as the run does, and gives ``data`` as a
    directory its restores make writable, which the restores after them start from."""
    data = pipeline_dir / "data"
    data.mkdir()
    for name in ("a.csv", "b.csv"):
        (data / name).write_text(name)
        helpers.track_then_remove(runner, pipeline_dir, f"data/{name}")
    (data / "a.csv").symlink_to(pipeline_dir / "nowhere")
    _helper_found_in_reverse(monkeypatch)
    data.chmod(0o555)
    try:
        found = _predicted(pipeline_dir)
        missing = _restored(pipeline_dir)
    finally:
        data.chmod(0o755)

    assert list(found.restorable) == [str(data / "a.csv"), str(data / "b.csv")]
    assert found.effects.writable == {data}
    assert found.missing == missing == _NONE_MISSING
    assert [(data / name).read_text() for name in ("a.csv", "b.csv")] == ["a.csv", "b.csv"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
def test_a_tracked_restore_s_chmod_reaches_no_tracked_restore_before_it(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``data`` is this user's, mode 0555. Tracked ``data/b.csv`` is missing with a symlink to
    nothing in its place, which its restore replaces, setting ``data``'s owner write bit; tracked
    ``data/a.csv`` is missing with nothing in its place. The run restores in sorted order, so
    ``a.csv``'s restore, before that bit is set, cannot write in ``data``, and ``b.csv`` comes
    back. The pre-flight's plan checks them in that order, though it finds ``b.csv`` first, and
    agrees: the run leaves ``a.csv`` missing with one warning, and each prediction does too."""
    data = pipeline_dir / "data"
    data.mkdir()
    for name in ("a.csv", "b.csv"):
        (data / name).write_text(name)
        helpers.track_then_remove(runner, pipeline_dir, f"data/{name}")
    (data / "b.csv").symlink_to(pipeline_dir / "nowhere")
    _helper_found_in_reverse(monkeypatch)
    data.chmod(0o555)
    try:
        with _caught_warnings(caplog) as predicted_warnings:
            found = _predicted(pipeline_dir)
        with _caught_warnings(caplog) as run_warnings:
            missing = _restored(pipeline_dir)
    finally:
        data.chmod(0o755)

    assert list(found.restorable) == [str(data / "b.csv")]
    assert found.missing == missing == _failed(data / "a.csv")
    assert (
        predicted_warnings
        == run_warnings
        == [f"Cannot restore {data / 'a.csv'}: this user cannot write in {data}"]
    )
    assert not os.path.lexists(data / "a.csv")
    assert (data / "b.csv").read_text() == "b.csv"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory whatever its mode")
def test_a_failed_tracked_restore_s_chmod_reaches_no_later_tracked_restore(
    pipeline_dir: pathlib.Path, runner: click.testing.CliRunner, caplog: pytest.LogCaptureFixture
) -> None:
    """``data`` is this user's, mode 0555. Tracked directory ``data/a`` is missing, and a killed
    restore of it left its staging directory at mode 0o000: the restore's removal of it would set
    ``data``'s owner write bit, then cannot open it and fails. Tracked file ``data/b.txt`` is
    missing with nothing in its place. The run attempts no restore its plan fails, so ``data``
    stays read-only and ``b.txt``'s restore cannot write there. The plan, which keeps a failed
    path's chmods from the restores after it, agrees, and so does each prediction."""
    data = pipeline_dir / "data"
    (data / "a").mkdir(parents=True)
    (data / "a" / "x.txt").write_text("x")
    helpers.track_then_remove(runner, pipeline_dir, "data/a")
    (data / "b.txt").write_text("b")
    helpers.track_then_remove(runner, pipeline_dir, "data/b.txt")
    orphan = data / f".pivot_restore_{cache._restore_target_token(data / 'a')}.d1"
    orphan.mkdir()
    orphan.chmod(0)
    data.chmod(0o555)
    try:
        with _caught_warnings(caplog) as predicted_warnings:
            found = _predicted(pipeline_dir)
        with _caught_warnings(caplog) as run_warnings:
            missing = _restored(pipeline_dir)
        mode = stat.S_IMODE(data.stat().st_mode)
    finally:
        data.chmod(0o755)
        orphan.chmod(0o755)

    both = [str(data / "a"), str(data / "b.txt")]
    assert (
        found.missing
        == missing
        == ownership.MissingTracked(paths=both, failed=frozenset(both), checkout_attempted=True)
    )
    assert (found.restorable, found.effects.writable) == ({}, set())
    assert (
        predicted_warnings
        == run_warnings
        == [
            f"Cannot restore {data / 'a'}: [Errno 13] Permission denied: {orphan!r}",
            f"Cannot restore {data / 'b.txt'}: this user cannot write in {data}",
        ]
    )
    assert mode == 0o555


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
def test_a_tracked_directory_restore_writes_where_its_stale_temporaries_removal_made_it_writable(
    pipeline_dir: pathlib.Path, runner: click.testing.CliRunner, caplog: pytest.LogCaptureFixture
) -> None:
    """``data`` is this user's, mode 0555, and holds a restore temporary older than an hour, an
    empty directory. Tracked directory ``data/images`` is missing. Its restore first removes that
    temporary, which sets ``data``'s owner write bit, then stages the directory there and restores
    it. The plan, which foresees that removal's chmods (``cache._stale_cleanup_foreseen``),
    agrees, and so does each prediction."""
    data = pipeline_dir / "data"
    images = data / "images"
    images.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"image1")
    helpers.track_then_remove(runner, pipeline_dir, "data/images")
    stale = data / ".pivot_restore_stale"
    stale.mkdir()
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    data.chmod(0o555)
    try:
        with _caught_warnings(caplog) as predicted_warnings:
            found = _predicted(pipeline_dir)
        with _caught_warnings(caplog) as run_warnings:
            missing = _restored(pipeline_dir)
    finally:
        data.chmod(0o755)

    assert list(found.restorable) == [str(images)]
    assert found.effects.writable == {data}
    assert missing == _NONE_MISSING
    assert predicted_warnings == run_warnings == []
    assert not stale.exists()
    assert (images / "a.jpg").read_bytes() == b"image1"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a cache object whatever its mode")
@pytest.mark.parametrize("kind", ["file", "directory"])
@pytest.mark.parametrize("unreadable", ["object", "prefix_directory"])
def test_a_restore_that_cannot_read_its_cache_object_leaves_its_path_missing_in_leave_out_mode_only(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    unreadable: str,
) -> None:
    """With checkout_missing, a missing tracked path whose cache object (a file's, or a member's
    of a directory) this user cannot read, as its mode or its prefix directory's mode is 0o000,
    cannot be restored. The dry run's view reads the object as the restore does (the lookup,
    then an open for reading) and leaves the path missing, with the warning the restore gives
    for the error; the leave-out restore (tolerate_missing) fails with PermissionError and leaves
    it missing, with one such warning; a restore outside leave-out mode still raises the error.
    Once the mode is back, the path is restorable and the restore brings it back."""
    cache_dir = pipeline_dir / ".pivot" / "cache" / "files"
    if kind == "file":
        data_path = pipeline_dir / "cached.csv"
        data_path.write_text("cached data")
    else:
        data_path = pipeline_dir / "images"
        data_path.mkdir()
        (data_path / "a.jpg").write_bytes(b"image1")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    record = track.read_pvt_file(track.get_pvt_path(data_path))
    assert record is not None
    object_hash = (
        record["hash"]
        if kind == "file"
        else track.tracked_members(
            data_path, record, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK
        )["files"][0]["hash"]
    )
    cache_object = cache.get_cache_path(cache_dir, object_hash)
    locked = cache_object if unreadable == "object" else cache_object.parent
    mode = stat.S_IMODE(locked.stat().st_mode)

    locked.chmod(0)
    try:
        with _caught_warnings(caplog) as dry_run_warnings:
            found = _predicted(pipeline_dir)
        with _caught_warnings(caplog) as run_warnings:
            missing = _restored(pipeline_dir)
        with pytest.raises(PermissionError):
            _refused(pipeline_dir)
    finally:
        locked.chmod(mode)
    readable = _predicted(pipeline_dir)

    assert found == executor_core.MissingTrackedFiles(
        missing=_failed(data_path), restorable={}, effects=workspace.Effects.none()
    )
    assert dry_run_warnings == [
        f"Cannot restore {data_path}: [Errno 13] Permission denied: '{cache_object}'"
    ]
    assert missing == _failed(data_path)
    assert len(run_warnings) == 1, run_warnings
    assert run_warnings[0].startswith(
        f"Cannot restore {data_path}: [Errno 13] Permission denied: "
    ), run_warnings
    assert not data_path.exists()
    assert list(readable.restorable) == [str(data_path)]
    assert _restored(pipeline_dir) == _NONE_MISSING
    assert data_path.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a cache object whatever its mode")
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_a_link_only_restore_refuses_an_unreadable_object_before_opening_it(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    kind: str,
) -> None:
    """A missing executable file, alone or in a directory, has a cache object at mode 0o000.
    With hardlink alone, the restore refuses its mode before it opens the unreadable object.
    The dry run raises the same refusal without a warning, and neither creates the path."""
    (pipeline_dir / ".pivot" / "config.yaml").write_text("cache:\n  checkout_mode: [hardlink]\n")
    if kind == "file":
        data_path = pipeline_dir / "cached.sh"
        script = data_path
    else:
        data_path = pipeline_dir / "tools"
        data_path.mkdir()
        script = data_path / "run.sh"
    script.write_text("#!/bin/sh\necho cached\n")
    script.chmod(0o755)
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    record = track.read_pvt_file(track.get_pvt_path(data_path))
    assert record is not None
    cache_dir = pipeline_dir / ".pivot" / "cache" / "files"
    object_hash = (
        record["hash"]
        if kind == "file"
        else track.tracked_members(
            data_path, record, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK
        )["files"][0]["hash"]
    )
    cache_object = cache.get_cache_path(cache_dir, object_hash)
    mode = stat.S_IMODE(cache_object.stat().st_mode)

    cache_object.chmod(0)
    try:
        with (
            _caught_warnings(caplog) as dry_run_warnings,
            pytest.raises(exceptions.CacheModeCollisionError) as dry_run_error,
        ):
            _predicted(pipeline_dir)
        assert not os.path.lexists(data_path)
        with (
            _caught_warnings(caplog) as run_warnings,
            pytest.raises(exceptions.CacheModeCollisionError) as run_error,
        ):
            _restored(pipeline_dir)
    finally:
        cache_object.chmod(mode)

    assert str(dry_run_error.value) == str(run_error.value)
    assert dry_run_warnings == []
    assert run_warnings == []
    assert not os.path.lexists(data_path)


_NAMED = {"socket": "a socket", "fifo": "a FIFO", "symlink_to_fifo": "a symlink to a FIFO"}


@pytest.mark.parametrize("kind", ["file", "directory"])
@pytest.mark.parametrize("occupant", list(_NAMED))
def test_an_entry_the_restore_does_not_replace_leaves_its_path_missing_in_leave_out_mode_only(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    occupant: str,
) -> None:
    """With checkout_missing, a missing tracked path whose objects the cache holds, at which a
    socket, a FIFO or a symlink to a FIFO stands (``track.present_kind`` counts the path
    missing), is not restored in leave-out mode: the restore neither replaces nor opens that
    entry. The dry run's view and the leave-out restore (tolerate_missing) each return at once
    and leave the path missing, as a failed restore, with one warning naming the path and what
    stands there; the entry stays. A restore outside leave-out mode replaces the entry and
    brings the path back, as in 0.10.4."""
    if kind == "file":
        data_path = pipeline_dir / "cached.csv"
        data_path.write_text("cached data")
    else:
        data_path = pipeline_dir / "images"
        data_path.mkdir()
        (data_path / "a.jpg").write_bytes(b"image1")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    helpers.occupy(data_path, occupant)
    entry = stat.S_IFMT(os.lstat(data_path).st_mode)

    with _caught_warnings(caplog) as dry_run_warnings:
        found = helpers.call_without_waiting(
            lambda: _predicted(pipeline_dir), lambda: helpers.free_fifo(data_path)
        )
    with _caught_warnings(caplog) as run_warnings:
        missing = helpers.call_without_waiting(
            lambda: _restored(pipeline_dir), lambda: helpers.free_fifo(data_path)
        )
    left = stat.S_IFMT(os.lstat(data_path).st_mode)
    restored = helpers.call_without_waiting(
        lambda: _refused(pipeline_dir).missing, lambda: helpers.free_fifo(data_path)
    )

    assert found == executor_core.MissingTrackedFiles(
        missing=_failed(data_path), restorable={}, effects=workspace.Effects.none()
    )
    assert missing == _failed(data_path)
    warning = (
        f"Cannot restore {data_path}: {_NAMED[occupant]} is in its place, "
        + "which the restore does not replace"
    )
    assert dry_run_warnings == [warning]
    assert run_warnings == [warning]
    assert left == entry, "the leave-out restore replaced the entry"
    assert restored == _NONE_MISSING
    restored_file = data_path if kind == "file" else data_path / "a.jpg"
    assert restored_file.read_bytes() == (b"cached data" if kind == "file" else b"image1")


@pytest.mark.parametrize("refused", ["the cache", "another cache"])
def test_a_predicted_restore_refuses_a_link_where_the_run_refuses_it(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    refused: str,
) -> None:
    """With no COPY among the checkout modes, the run's restore of a missing tracked file refuses
    its link only where the object's real path is in a cache whose links the registration refuses
    (``cache.link_refusal``), naming that object and the path. The prediction
    (``check_tracked``), given those caches, refuses in the same words where the run refuses, and
    restores where the run links: an object outside the refused cache."""
    (pipeline_dir / ".pivot" / "config.yaml").write_text("cache:\n  checkout_mode: [hardlink]\n")
    data_path = pipeline_dir / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    record = track.read_pvt_file(track.get_pvt_path(data_path))
    assert record is not None
    cache_root = pipeline_dir / ".pivot" / "cache"
    refused_root = cache_root if refused == "the cache" else pipeline_dir / "elsewhere"
    refused_root.mkdir(exist_ok=True)
    roots = cache.unregistered_roots(refused_root, (refused_root,))
    state_dir = pipeline_dir / ".pivot"

    def predicted() -> tracked_restore.Check:
        return tracked_restore.check_tracked(
            data_path,
            record,
            cache_root,
            [config.CheckoutMode.HARDLINK],
            foreseen=cache.ForeseenRestores(roots, workspace.Foreseen.empty(), state_dir),
            published=cache.Published(cache_root / "files"),
            project_root=pipeline_dir,
            tolerate_failed=False,
        )

    def ran() -> tracked_restore.Outcome:
        monkeypatch.setattr(cache, "_UNREGISTERED_ROOTS", dict(roots))
        return tracked_restore.restore_tracked(
            data_path,
            record,
            cache_root / "files",
            pipeline_dir,
            state_dir,
            [],
            tolerate_missing=False,
        )

    if refused == "the cache":
        with pytest.raises(exceptions.CacheError) as foreseen:
            predicted()
        with pytest.raises(exceptions.CacheError) as met:
            ran()
        assert str(foreseen.value) == str(met.value)
        assert str(met.value).startswith(f"Refusing to link {data_path} to "), met.value
    else:
        assert predicted().outcome is tracked_restore.Outcome.RESTORED
        assert ran() is tracked_restore.Outcome.RESTORED
        assert data_path.read_text() == "cached data"


@pytest.fixture
def other_device_cache(pipeline_dir: pathlib.Path) -> Generator[pathlib.Path]:
    """A cache directory on another device than the project, configured as the project's cache
    and removed afterwards; skips where this machine has none (``/dev/shm`` on the same device,
    or none to write)."""
    shm = pathlib.Path("/dev/shm")
    if not os.access(shm, os.W_OK) or os.stat(shm).st_dev == os.stat(pipeline_dir).st_dev:
        pytest.skip("no writable directory on another device than the project's")
    made = pathlib.Path(tempfile.mkdtemp(dir=shm))
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


@pytest.mark.parametrize("tolerate", [True, False], ids=["leave-out", "stops"])
def test_a_hardlink_only_restore_across_devices_fails_the_prediction_as_it_fails_the_run(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    other_device_cache: pathlib.Path,
    tolerate: bool,
) -> None:
    """The cache is on another device than the project and hard links are the only checkout
    mode: the --checkout-missing restore of a missing tracked file fails at its one mode with
    EXDEV (``cache._checkout_with_fallback``), naming the object and the path, and so does each
    prediction of it (``check_tracked`` asks ``cache.restore_problem``): in leave-out mode both
    leave the path missing with one warning naming that error; outside it both raise it."""
    config_path = pipeline_dir / ".pivot" / "config.yaml"
    config_path.write_text(f"cache:\n  dir: {other_device_cache}\n")
    data_path = pipeline_dir / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    config_path.write_text(f"cache:\n  dir: {other_device_cache}\n  checkout_mode: [hardlink]\n")
    config_io.clear_config_cache()

    if tolerate:
        with _caught_warnings(caplog) as dry_run_warnings:
            found = _predicted(pipeline_dir)
        with _caught_warnings(caplog) as run_warnings:
            missing = _restored(pipeline_dir)
        assert found.missing == missing == _failed(data_path)
        assert len(run_warnings) == 1, run_warnings
        assert dry_run_warnings == run_warnings
        assert "[Errno 18]" in run_warnings[0], run_warnings
    else:
        with pytest.raises(OSError) as foreseen:
            _predicted(pipeline_dir, tolerate_failed_restore=False)
        with pytest.raises(OSError) as met:
            _refused(pipeline_dir)
        assert met.value.errno == errno.EXDEV
        assert str(foreseen.value) == str(met.value)
    assert not os.path.lexists(data_path)


@pytest.mark.parametrize("fault", ["directory", "unopenable"])
def test_a_restore_whose_lock_file_cannot_be_opened_fails_the_prediction_as_it_fails_the_run(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    fault: str,
) -> None:
    """The --checkout-missing restore of a missing tracked file takes a lock file of its own in
    the state directory's ``locks`` (``cache.restore_lock``): where a directory stands at that
    file, or this user cannot open it, the restore fails there (EISDIR, EACCES), naming the
    file, and so does each prediction of it: in leave-out mode both leave the path missing with
    one warning naming that error; outside it both raise it."""
    if fault == "unopenable" and os.geteuid() == 0:
        pytest.skip("root opens a mode-000 file")
    data_path = pipeline_dir / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    lock_file = (
        pipeline_dir
        / ".pivot"
        / "locks"
        / f"{cache._RESTORE_LOCK_PREFIX}{cache._restore_target_token(data_path)}"
    )
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if fault == "directory":
        lock_file.mkdir()
    else:
        lock_file.write_text("")
        lock_file.chmod(0)

    with _caught_warnings(caplog) as dry_run_warnings:
        found = _predicted(pipeline_dir)
    with _caught_warnings(caplog) as run_warnings:
        missing = _restored(pipeline_dir)
    with pytest.raises(OSError) as foreseen:
        _predicted(pipeline_dir, tolerate_failed_restore=False)
    with pytest.raises(OSError) as met:
        _refused(pipeline_dir)

    assert found.missing == missing == _failed(data_path)
    assert len(run_warnings) == 1, run_warnings
    assert dry_run_warnings == run_warnings
    assert str(lock_file) in run_warnings[0], run_warnings
    assert str(foreseen.value) == str(met.value)
    assert not os.path.lexists(data_path)


def _refuse_restore_flock(
    refused: pathlib.Path, real: Callable[[int, int], None], fd: int, operation: int
) -> None:
    """Only the tracked file's restore lock sits on a filesystem that refuses flock."""
    if operation != fcntl.LOCK_UN and os.fstat(fd).st_ino == refused.stat().st_ino:
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
    real(fd, operation)


def test_a_tracked_restores_flock_refusal_fails_the_prediction_as_it_fails_the_run(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tracked file is restored once, making its restore lock, then goes missing again.
    That lock's filesystem alone refuses flock (ENOLCK): the run and its prediction leave the
    file missing with the same warning in leave-out mode, and raise the same refusal outside it."""
    data_path = pipeline_dir / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    assert _restored(pipeline_dir) == _NONE_MISSING
    data_path.unlink()
    lock_file = cache._get_lock_path(data_path, pipeline_dir / ".pivot")
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_refuse_restore_flock, lock_file, fcntl.flock)
    )

    with _caught_warnings(caplog) as dry_run_warnings:
        found = _predicted(pipeline_dir)
    with _caught_warnings(caplog) as run_warnings:
        missing = _restored(pipeline_dir)
    with pytest.raises(OSError) as foreseen:
        _predicted(pipeline_dir, tolerate_failed_restore=False)
    with pytest.raises(OSError) as met:
        _refused(pipeline_dir)

    assert found.missing == missing == _failed(data_path)
    warning = f"Cannot restore {data_path}: [Errno {errno.ENOLCK}] {os.strerror(errno.ENOLCK)}"
    assert dry_run_warnings == run_warnings == [warning]
    assert (type(foreseen.value), foreseen.value.errno, str(foreseen.value)) == (
        type(met.value),
        errno.ENOLCK,
        f"[Errno {errno.ENOLCK}] {os.strerror(errno.ENOLCK)}",
    )
    assert not os.path.lexists(data_path)


def test_an_invalid_tree_meets_the_restore_lock_before_its_missing_member(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The cache holds the missing tracked directory's whole tree, marked with another listing, a
    member's object is gone and a regular file stands where the restore makes its ``locks``
    directory. The restore starts from the tree, so it takes its lock before it finds the tree
    unusable and looks the member up: it fails at the lock (EEXIST), and its plan fails there
    too, in leave-out mode with the same one warning, outside it with the same error."""
    config_path = pipeline_dir / ".pivot" / "config.yaml"
    config_path.write_text("cache:\n  checkout_mode: [symlink, copy]\n")
    images, record, _ = _tracked_images(runner, pipeline_dir, cached_listing=True)
    state_dir = pipeline_dir / ".pivot"
    cache_dir = state_dir / "cache" / "files"
    members = track.tracked_members(
        images, record, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK
    )
    tree = cache.tree_path(cache_dir, record["hash"])
    tree.mkdir(parents=True)
    shutil.copyfile(cache.get_cache_path(cache_dir, members["files"][0]["hash"]), tree / "a.jpg")
    cache._tree_layout_marker(tree).write_bytes(b"a different canonical listing\n")
    cache.get_cache_path(cache_dir, members["files"][0]["hash"]).unlink()
    lock_dir = state_dir / "locks"
    lock_dir.write_text("not a directory")

    with _caught_warnings(caplog) as predicted_warnings:
        predicted = _predicted(pipeline_dir)
    with _caught_warnings(caplog) as direct_warnings:
        direct = tracked_restore.restore_tracked(
            images, record, cache_dir, pipeline_dir, state_dir, [], tolerate_missing=True
        )
    with pytest.raises(FileExistsError) as predicted_error:
        _predicted(pipeline_dir, tolerate_failed_restore=False)
    with pytest.raises(FileExistsError) as direct_error:
        tracked_restore.restore_tracked(
            images, record, cache_dir, pipeline_dir, state_dir, [], tolerate_missing=False
        )

    assert predicted.missing == _failed(images)
    assert direct is tracked_restore.Outcome.FAILED
    assert len(direct_warnings) == 1, direct_warnings
    assert predicted_warnings == direct_warnings
    assert str(lock_dir) in direct_warnings[0]
    assert predicted_error.value.errno == direct_error.value.errno == errno.EEXIST
    assert str(predicted_error.value) == str(direct_error.value)
    assert not os.path.lexists(images)


def test_a_missing_file_object_is_absent_before_the_restore_lock(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing tracked file's object is gone and a regular file stands where the restore makes
    its ``locks`` directory. The restore looks the object up before it makes anything, so the
    path is absent, with no warning, and its plan says so too, never reaching the lock."""
    data_path = pipeline_dir / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    record = track.read_pvt_file(track.get_pvt_path(data_path))
    assert record is not None
    state_dir = pipeline_dir / ".pivot"
    cache_dir = state_dir / "cache" / "files"
    cache.get_cache_path(cache_dir, record["hash"]).unlink()
    lock_dir = state_dir / "locks"
    lock_dir.write_text("not a directory")

    with _caught_warnings(caplog) as predicted_warnings:
        predicted = tracked_restore.check_tracked(
            data_path,
            record,
            state_dir / "cache",
            config.get_checkout_mode_order(),
            foreseen=cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
            published=cache.Published(cache_dir),
            project_root=pipeline_dir,
            tolerate_failed=False,
        )
    with _caught_warnings(caplog) as direct_warnings:
        direct = tracked_restore.restore_tracked(
            data_path, record, cache_dir, pipeline_dir, state_dir, [], tolerate_missing=False
        )

    assert predicted.outcome is direct is tracked_restore.Outcome.ABSENT
    assert predicted_warnings == direct_warnings == []
    assert lock_dir.read_text() == "not a directory"
    assert not os.path.lexists(data_path)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
def test_a_tree_link_a_read_only_directory_refuses_falls_back_to_an_absent_member(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The tracked directory data/images is missing, SYMLINK comes first, the cache holds its
    whole tree, complete and marked, a member's object is gone, and data is read-only. A
    tracked restore makes no stage's checks before it calls the cache's restore: it cannot make
    the tree's symlink in data, falls back to file by file and finds the member absent. Its plan
    follows that order: absent, with no warning, not a failure to write in data."""
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        "cache:\n  checkout_mode: [symlink, hardlink, copy]\n"
    )
    data = pipeline_dir / "data"
    images = data / "images"
    images.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"image1")
    helpers.track_then_remove(runner, pipeline_dir, "data/images")
    record = track.read_pvt_file(track.get_pvt_path(images))
    assert record is not None
    state_dir = pipeline_dir / ".pivot"
    cache_dir = state_dir / "cache" / "files"
    scratch = pipeline_dir / "scratch"
    scratch.mkdir()
    (scratch / "a.jpg").write_bytes(b"image1")
    stored = cache.save_to_cache(scratch, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert stored["hash"] == record["hash"]
    cache.remove_output(scratch)
    members = track.tracked_members(
        images, record, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK
    )
    cache.get_cache_path(cache_dir, members["files"][0]["hash"]).unlink()

    data.chmod(0o555)
    try:
        with _caught_warnings(caplog) as predicted_warnings:
            predicted = tracked_restore.check_tracked(
                images,
                record,
                state_dir / "cache",
                config.get_checkout_mode_order(),
                foreseen=cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
                published=cache.Published(cache_dir),
                project_root=pipeline_dir,
                tolerate_failed=False,
            )
        with _caught_warnings(caplog) as direct_warnings:
            direct = tracked_restore.restore_tracked(
                images, record, cache_dir, pipeline_dir, state_dir, [], tolerate_missing=False
            )
    finally:
        data.chmod(0o755)

    assert predicted.outcome is direct is tracked_restore.Outcome.ABSENT
    assert predicted_warnings == direct_warnings == []
    assert not os.path.lexists(images)


@stage
def _helper_shout(raw: str) -> str:
    return raw.upper()


def test_a_library_runs_tracked_restores_are_judged_on_the_configured_caches_refusals(
    pipeline_dir: pathlib.Path,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library run given another cache (``cache_dir``) registers in that cache, but restores a
    missing tracked file from the configured cache, registering there first
    (``executor.core._restored``). Where the configured cache's registration refuses this
    process's links (its register on a read-only mount) and no COPY is among the checkout modes,
    that restore refuses the link: the run's start, and its prediction's, judge the restore by the
    configured cache's refusals, not the other cache's, and refuse alike before any stage."""
    (pipeline_dir / ".pivot" / "config.yaml").write_text("cache:\n  checkout_mode: [hardlink]\n")
    data_path = pipeline_dir / "cached.csv"
    data_path.write_text("cached data")
    helpers.track_then_remove(runner, pipeline_dir, data_path.name)
    (pipeline_dir / "raw.txt").write_text("raw")
    other = pipeline_dir / "other-cache"
    (other / "files").mkdir(parents=True)
    helpers.register_on_a_read_only_mount(monkeypatch, config.locate_cache_dir())
    with Pipeline("p", root=pipeline_dir) as pipeline:
        _helper_shout(pipeline.input("raw.txt", path="raw.txt", t=str))

    def started(*, writes: bool) -> None:
        with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
            start.plan(
                pipeline,
                None,
                single_stage=False,
                force=False,
                on_error=OnError.FAIL,
                all_pipelines=False,
                allow_uncached_incremental=False,
                checkout_missing=True,
                resource_capacity={},
                cpu_capacity=1,
                cache_dir=other,
                writes=writes,
            )

    with pytest.raises(exceptions.CacheError) as foreseen:
        started(writes=False)
    with pytest.raises(exceptions.CacheError) as met:
        started(writes=True)

    assert str(foreseen.value) == str(met.value)
    assert str(met.value).startswith(f"Refusing to link {data_path} to "), met.value
    assert not os.path.lexists(data_path)


def test_a_tree_the_restore_does_not_link_leaves_a_directory_lacking_a_member_absent(
    pipeline_dir: pathlib.Path, runner: click.testing.CliRunner
) -> None:
    """With checkout_missing and SYMLINK first among the checkout modes, a missing tracked
    directory whose whole tree the cache holds, but whose tree's marker names other listing
    bytes, so the restore does not link it as it is, and whose member b.jpg's object is gone:
    the restore goes file by file, finds that object missing and leaves the directory absent,
    with no failure, and so does the dry run's view."""
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        "cache:\n  checkout_mode: [symlink, copy]\n"
    )
    config_io.clear_config_cache()
    images = pipeline_dir / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"image1")
    (images / "b.jpg").write_bytes(b"image2")
    helpers.track_then_remove(runner, pipeline_dir, "images")
    _ = helpers.cache_whole_tree_lacking(pipeline_dir, images, "b.jpg")
    record = track.read_pvt_file(track.get_pvt_path(images))
    assert record is not None
    marker = cache._tree_layout_marker(
        cache.tree_path(pipeline_dir / ".pivot" / "cache" / "files", record["hash"])
    )
    marker.chmod(0o644)
    marker.write_bytes(b"another listing's bytes")

    found = _predicted(pipeline_dir)
    missing = _restored(pipeline_dir)

    assert missing == ownership.MissingTracked(paths=[str(images)], checkout_attempted=True)
    assert found.missing == missing
    assert list(found.restorable) == []
    assert not os.path.lexists(images)


def test_the_leftover_a_planned_restore_clears_first_is_gone_for_the_stages_after_it(
    pipeline_dir: pathlib.Path, runner: click.testing.CliRunner
) -> None:
    """A killed restore of the missing tracked file `data.csv` left its staging entry beside it.
    The run's --checkout-missing restore clears that entry under the restore lock before it
    checks the file out, so no stage after it finds the entry in the directory. The plan each
    prediction makes hands that removal on with the paths it brings back, for the walk's view."""
    path = pipeline_dir / "data.csv"
    path.write_text("a,b\n")
    helpers.track_then_remove(runner, pipeline_dir, "data.csv")
    leftover = cache.restore_staging_path(path)
    leftover.write_text("partial")

    found = _predicted(pipeline_dir)
    assert os.path.lexists(leftover), "the plan clears nothing"
    _restored(pipeline_dir)

    removals = [write.path for write in found.effects.writes if write.entry is None]
    assert (list(found.restorable), removals) == ([str(path)], [leftover])
    assert (os.path.lexists(leftover), path.read_text()) == (False, "a,b\n")
