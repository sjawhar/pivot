from __future__ import annotations

import errno
import logging
import os
from typing import TYPE_CHECKING

import pytest

from pivot import types
from pivot.storage import cache, listing, lock, stage_files
from pivot.storage import store as store_mod
from pivot.types import FileHash, LockData
from tests import helpers

if TYPE_CHECKING:
    import pathlib


def _helper_rewrite(path: pathlib.Path, data: bytes) -> None:
    """Put ``data`` at ``path`` with a modification time a second past the old one, so the file
    reads as changed whatever the file system's time resolution."""
    mtime_ns = path.stat().st_mtime_ns + 1_000_000_000
    path.unlink()
    path.write_bytes(data)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def _helper_listed_output(
    root: pathlib.Path,
) -> tuple[store_mod.WorkspaceStore, types.ArtifactRef, types.DirHash, lock.StageLock]:
    """A directory output of ``helpers.WORKER_STAGE`` at project ``root``, recorded by its lock
    with its listing committed beside the lock and no copy of that listing in the cache, then
    removed from the workspace, so a check of the output reads its listing."""
    (root / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(root, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory = store.prepare_output(ref)
    (directory / "a.txt").write_text("a")
    hashed = cache.hash_directory(directory)
    record = hashed["record"]
    stage_lock = lock.StageLock(helpers.WORKER_STAGE, root / ".pivot" / "stages")
    stage_lock.write(
        LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={ref.identity: record}),
        hashed_dirs={record["hash"]: hashed},
    )
    cache.remove_output(directory)
    assert store.cached_listing(record) is None, "the cache holds no copy of the listing"
    return store, ref, record, stage_lock


def _helper_check(
    store: store_mod.WorkspaceStore,
    ref: types.ArtifactRef,
    record: types.DirHash,
    stage_lock: lock.StageLock,
) -> stage_files.OutputRestoreResult:
    """The check a decision makes of ``ref`` against its lock's ``record``."""
    return stage_files.restore_outputs_to_hashes(
        store,
        [ref],
        {ref.identity: record},
        None,
        listing_lock=stage_lock,
        restore=False,
        report_changes=True,
    )


def test_a_listing_that_cannot_be_restored_from_is_named_once_until_it_changes_on_disk(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The run and each prediction check a stage's outputs under READ and again under WRITE,
    and a watch, serve or API process checks them at each call: a committed listing that does
    not hash to its record, with no copy in the cache, is named once while it is unchanged on
    disk, and once more after it changes."""
    store, ref, record, stage_lock = _helper_listed_output(tmp_path)
    listed = stage_lock.output_listing_path(ref.identity)
    _helper_rewrite(listed, b"not a listing\n")

    with caplog.at_level(logging.WARNING, logger="pivot.storage.stage_files"):
        checks = [_helper_check(store, ref, record, stage_lock) for _ in range(2)]
        _helper_rewrite(listed, b"still not a listing\n")
        checks.extend(_helper_check(store, ref, record, stage_lock) for _ in range(2))

    assert [check.unavailable for check in checks] == [[ref]] * 4
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2, messages
    assert all(str(listed) in message for message in messages), messages


def test_a_foreseen_restore_of_downloaded_objects_meets_a_read_only_output_as_the_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote row's objects are downloaded before the run restores them: a foreseen restore
    given what it downloads counts an object the cache lacks as held, and checks the output's
    path as the run's restore meets it, so an output on a read-only mount raises EROFS, where a
    check without the downloads finds the object missing."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    output = store.prepare_output(ref)
    helpers.mount_read_only(monkeypatch, output.parent)
    hashes: dict[types.ArtifactIdentity, types.HashInfo] = {
        ref.identity: FileHash(hash="0123456789abcdef", isexec=False)
    }

    checked = stage_files.restore_outputs_to_hashes(
        store, [ref], hashes, None, restore=False, foresee=True, report_changes=True
    )
    with pytest.raises(OSError, match="Read-only") as raised:
        stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            restore=False,
            foresee=True,
            report_changes=True,
            downloads={},
        )

    assert checked.unavailable == [ref]
    assert raised.value.errno == errno.EROFS
    assert raised.value.filename == str(output)


def test_a_foreseen_restore_takes_a_downloaded_listing_and_refuses_unrecorded_empty_dirs(
    tmp_path: pathlib.Path,
) -> None:
    """A directory output holding its row's files and an empty directory the row's listing does
    not record: given the listing the run downloads, a foreseen restore refuses the output for
    that empty directory, as the run's restore does, where a check without it finds the listing
    missing."""
    store, ref, record, stage_lock = _helper_listed_output(tmp_path)
    members = listing.read(stage_lock.output_listing_path(ref.identity), record, None)
    directory = store.prepare_output(ref)
    (directory / "a.txt").write_text("a")
    (directory / "empty").mkdir()

    checks = [
        stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: record},
            None,
            restore=False,
            foresee=True,
            report_changes=True,
            downloads=downloads,
        )
        for downloads in (None, {record["hash"]: members})
    ]

    assert [(check.unavailable, check.empty_dirs_unrecorded) for check in checks] == [
        ([ref], []),
        ([], [ref]),
    ]


def test_a_foreseen_restore_counts_a_downloaded_object_only_where_nothing_stands_at_its_path(
    tmp_path: pathlib.Path,
) -> None:
    """The run's download publishes an object the cache lacks only where nothing stands at its
    path (``cache.publish_cache_object`` keeps what stands there), and its restore then finds no
    object where a FIFO stands: a foreseen restore given the downloads counts the object held
    where its path is free, and the output unavailable where a FIFO stands there."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    store.prepare_output(ref)
    record = FileHash(hash="0123456789abcdef", isexec=False)
    assert store.cache_dir is not None
    object_path = cache.get_cache_path(store.cache_dir, record["hash"])

    def check() -> stage_files.OutputRestoreResult:
        return stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: record},
            None,
            restore=False,
            foresee=True,
            report_changes=True,
            downloads={},
        )

    free = check()
    object_path.parent.mkdir()
    helpers.occupy(object_path, "fifo")
    occupied = check()

    assert [(checked.to_restore, checked.unavailable) for checked in (free, occupied)] == [
        ([ref], []),
        ([], [ref]),
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_foreseen_restores_keep_the_directory_an_earlier_restore_makes_writable(
    tmp_path: pathlib.Path,
) -> None:
    """The run's restore of a file over an entry in a directory without the owner's write bit
    makes the directory writable, so its next restore of a new file there succeeds: foreseen
    restores that share one set of the directories they make writable end as the run's restores
    end, where without it the second meets EACCES."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    assert store.cache_dir is not None
    replaced, added = (helpers.artifact_ref(helpers.WORKER_STAGE, key) for key in ("a", "b"))
    hashes = dict[types.ArtifactIdentity, types.HashInfo]()
    for ref in (replaced, added):
        output = store.prepare_output(ref)
        output.write_text(ref.identity.key or "")
        hashes[ref.identity] = cache.save_to_cache(output, store.cache_dir)
        output.unlink()
    directory = store.resolve_display_path(replaced).parent
    store.resolve_display_path(replaced).write_text("edited")
    directory.chmod(0o555)

    def foreseen(writable: set[pathlib.Path] | None) -> stage_files.OutputRestoreResult:
        return stage_files.restore_outputs_to_hashes(
            store,
            [replaced, added],
            hashes,
            None,
            restore=False,
            foresee=True,
            report_changes=True,
            writable=writable,
        )

    kept = foreseen(set())
    with pytest.raises(PermissionError) as raised:
        foreseen(None)
    restored = stage_files.restore_outputs_to_hashes(store, [replaced, added], hashes, None)

    assert kept.to_restore == [replaced, added]
    assert raised.value.filename == str(store.resolve_display_path(added))
    assert restored is True
    assert [store.resolve_display_path(ref).read_text() for ref in (replaced, added)] == ["a", "b"]
