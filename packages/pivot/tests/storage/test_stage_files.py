from __future__ import annotations

import errno
import logging
import os
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from pivot import config, decision_inputs, exceptions, run_history, types
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, disk, listing, lock, run_writes, stage_files, workspace
from pivot.storage import store as store_mod
from pivot.types import FileHash, LockData
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _helper_rewrite(path: pathlib.Path, data: bytes) -> None:
    """Put ``data`` at ``path`` with a modification time a second past the old one, so the file
    reads as changed whatever the file system's time resolution."""
    mtime_ns = path.stat().st_mtime_ns + 1_000_000_000
    path.unlink()
    path.write_bytes(data)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def _helper_published(
    store: store_mod.WorkspaceStore,
    *objects: str,
    listings: dict[str, listing.DirListing] | None = None,
) -> cache.Published:
    """What a prediction counts the run's downloads into ``store``'s cache as publishing: the
    ``objects`` and directory ``listings`` of the remote rows it read."""
    published = cache.Published(store.cache_dir)
    published.add_row(objects, listings or {})
    return published


def _helper_foreseen(root: pathlib.Path) -> cache.ForeseenRestores:
    """A prediction's foreseen restores in project ``root`` before the run writes anything."""
    return cache.ForeseenRestores({}, workspace.Foreseen.empty(), root / ".pivot")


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
    hashed = cache.hash_directory(directory, view=disk.DISK, published=None)
    record = hashed["record"]
    stage_lock = lock.StageLock(helpers.WORKER_STAGE, root / ".pivot" / "stages")
    stage_lock.write(
        LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={ref.identity: record}),
        hashed_dirs={record["hash"]: hashed},
    )
    cache.remove_output(directory)
    assert store.cached_listing(record, published=None) is None, (
        "the cache holds no copy of the listing"
    )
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
        published=cache.Published(store.cache_dir),
        through=disk.DISK,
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


def test_a_listing_that_cannot_be_read_again_after_a_clean_read_is_named_again(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A committed listing that cannot be read, with no copy in the cache, is named; a check
    that reads it shows that problem gone, so the same unreadable state put back (a symbolic
    link to itself, unchanged on disk each time) is named again."""
    store, ref, record, stage_lock = _helper_listed_output(tmp_path)
    listed = stage_lock.output_listing_path(ref.identity)
    readable = listed.read_bytes()

    with caplog.at_level(logging.WARNING, logger="pivot.storage.stage_files"):
        for looped in (True, True, False, True):
            listed.unlink()
            if looped:
                listed.symlink_to(listed.name)
            else:
                listed.write_bytes(readable)
            _helper_check(store, ref, record, stage_lock)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2, messages
    assert len(set(messages)) == 1, messages
    assert str(listed) in messages[0]


def test_a_foreseen_restore_of_downloaded_objects_meets_a_read_only_output_as_the_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote row's objects are downloaded before the run restores them: a foreseen restore
    given what the downloads publish counts an object the cache lacks as held, and checks the
    output's path as the run's restore meets it, so an output on a read-only mount raises EROFS,
    where a check without the downloads finds the object missing."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    output = store.prepare_output(ref)
    helpers.mount_read_only(monkeypatch, output.parent)
    hashes: dict[types.ArtifactIdentity, types.HashInfo] = {
        ref.identity: FileHash(hash="0123456789abcdef", isexec=False)
    }

    restores = _helper_foreseen(tmp_path)
    checked = stage_files.restore_outputs_to_hashes(
        store,
        [ref],
        hashes,
        None,
        restore=False,
        report_changes=True,
        published=cache.Published(store.cache_dir),
        through=restores,
    )
    restores = _helper_foreseen(tmp_path)
    with pytest.raises(OSError, match="Read-only") as raised:
        stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            restore=False,
            report_changes=True,
            published=_helper_published(store, "0123456789abcdef"),
            through=restores,
        )

    assert checked.unavailable == [ref]
    assert raised.value.errno == errno.EROFS
    assert raised.value.filename == str(output)


def test_a_foreseen_restore_takes_a_downloaded_listing_and_refuses_unrecorded_empty_dirs(
    tmp_path: pathlib.Path,
) -> None:
    """A directory output holding its row's files and an empty directory the row's listing does
    not record: given the listing the run downloads (what its downloads publish), a foreseen
    restore refuses the output for that empty directory, as the run's restore does, where a
    check without it finds the listing missing."""
    store, ref, record, stage_lock = _helper_listed_output(tmp_path)
    members = listing.read(
        stage_lock.output_listing_path(ref.identity),
        record,
        None,
        view=disk.DISK,
        published=None,
    )
    directory = store.prepare_output(ref)
    (directory / "a.txt").write_text("a")
    (directory / "empty").mkdir()

    checks = list[stage_files.OutputRestoreResult]()
    for published in (
        cache.Published(store.cache_dir),
        _helper_published(store, listings={record["hash"]: members}),
    ):
        restores = _helper_foreseen(tmp_path)
        checks.append(
            stage_files.restore_outputs_to_hashes(
                store,
                [ref],
                {ref.identity: record},
                None,
                restore=False,
                report_changes=True,
                published=published,
                through=restores,
            )
        )

    assert [(check.unavailable, check.empty_dirs_unrecorded) for check in checks] == [
        ([ref], []),
        ([], [ref]),
    ]


@pytest.mark.parametrize(
    ("nfiles", "size"), [pytest.param(2, 1, id="nfiles"), pytest.param(1, 2, id="size")]
)
def test_a_foreseen_row_restore_checks_a_downloaded_listing_against_the_row_that_reads_it(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, nfiles: int, size: int
) -> None:
    """A row records a directory at the hash of a listing the run's downloads publish, with
    another file count or size than that listing holds. The run's restore from the row reads
    the listing from the cache and refuses it against the row's record; a foreseen check, whose
    cache lacks the listing, reads the downloaded one and refuses it in the same words, and both
    find the output unavailable."""
    store, ref, record, stage_lock = _helper_listed_output(tmp_path)
    members = listing.read(
        stage_lock.output_listing_path(ref.identity),
        record,
        None,
        view=disk.DISK,
        published=None,
    )
    row = types.DirHash(hash=record["hash"], size=size, nfiles=nfiles)

    restores = _helper_foreseen(tmp_path)
    with caplog.at_level(logging.WARNING, logger="pivot.storage.stage_files"):
        foreseen = stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: row},
            None,
            restore=False,
            report_changes=True,
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            published=_helper_published(store, listings={record["hash"]: members}),
            through=restores,
        )
        listing.store_object(
            tmp_path / ".pivot" / "cache" / "files", record["hash"], listing.encode(members)
        )
        ran = stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: row},
            None,
            report_changes=True,
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            published=cache.Published(store.cache_dir),
            through=disk.DISK,
        )

    messages = [r.getMessage() for r in caplog.records if r.name == "pivot.storage.stage_files"]
    assert [foreseen.unavailable, ran.unavailable] == [[ref], [ref]]
    assert len(messages) == 2, messages
    assert messages[0] == messages[1], messages
    assert messages[0].startswith(
        f"cache object {record['hash']}: lists 1 files of 1 bytes, but "
        + f"{listing.RUN_CACHE_ROW_RECORDS} {nfiles} files of {size} bytes. "
    ), messages


def test_a_foreseen_restore_counts_a_downloaded_object_only_where_nothing_stands_at_its_path(
    tmp_path: pathlib.Path,
) -> None:
    """The run's download publishes an object the cache lacks only where nothing stands at its
    path (``cache.publish_cache_object`` keeps what stands there), and its restore then finds no
    object where a FIFO stands: a foreseen restore given what the downloads publish counts the
    object held where its path is free, and the output unavailable where a FIFO stands there."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    store.prepare_output(ref)
    record = FileHash(hash="0123456789abcdef", isexec=False)
    assert store.cache_dir is not None
    object_path = cache.get_cache_path(store.cache_dir, record["hash"])

    def check() -> stage_files.OutputRestoreResult:
        restores = _helper_foreseen(tmp_path)
        return stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: record},
            None,
            restore=False,
            report_changes=True,
            published=_helper_published(store, record["hash"]),
            through=restores,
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
    end, where the second, foreseen apart from the first, meets EACCES."""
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

    def foreseen(refs: list[types.ArtifactRef]) -> stage_files.OutputRestoreResult:
        restores = _helper_foreseen(tmp_path)
        return stage_files.restore_outputs_to_hashes(
            store,
            refs,
            hashes,
            None,
            restore=False,
            report_changes=True,
            published=cache.Published(store.cache_dir),
            through=restores,
        )

    kept = foreseen([replaced, added])
    foreseen([replaced])
    with pytest.raises(PermissionError) as raised:
        foreseen([added])
    restored = stage_files.restore_outputs_to_hashes(
        store,
        [replaced, added],
        hashes,
        None,
        published=cache.Published(store.cache_dir),
        through=disk.DISK,
    )

    assert kept.to_restore == [replaced, added]
    assert raised.value.filename == str(directory)
    assert restored is True
    assert [store.resolve_display_path(ref).read_text() for ref in (replaced, added)] == ["a", "b"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
@pytest.mark.parametrize("stop", ["unrecorded empty directory", "unavailable"])
@pytest.mark.parametrize("fault", ["read-only mount", "replaced in a read-only directory"])
def test_a_foreseen_restore_stops_at_the_output_the_restore_stops_at(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, stop: str, fault: str
) -> None:
    """A remote row's outputs D, a directory, then F, a file: the run's restore stops at D, which
    holds an empty directory its listing does not record, or whose listing it cannot get, and
    restores nothing. A foreseen restore stops there too: it meets nothing at F, where a read-only
    mount would refuse the restore, and keeps no directory F's replace would make writable."""
    store, directory_ref, record, stage_lock = _helper_listed_output(tmp_path)
    members = listing.read(
        stage_lock.output_listing_path(directory_ref.identity),
        record,
        None,
        view=disk.DISK,
        published=None,
    )
    directory = store.prepare_output(directory_ref)
    (directory / "a.txt").write_text("a")
    (directory / "empty").mkdir()
    file_ref = helpers.artifact_ref("other/stage")
    file_path = store.prepare_output(file_ref)
    if fault == "read-only mount":
        helpers.mount_read_only(monkeypatch, file_path.parent)
    else:
        file_path.write_text("edited")
        file_path.parent.chmod(0o555)
    writable = workspace.Foreseen.empty()

    checked = stage_files.restore_outputs_to_hashes(
        store,
        [directory_ref, file_ref],
        {
            directory_ref.identity: record,
            file_ref.identity: FileHash(hash="0123456789abcdef", isexec=False),
        },
        None,
        restore=False,
        report_changes=True,
        published=_helper_published(
            store,
            listings={record["hash"]: members} if stop == "unrecorded empty directory" else {},
        ),
        through=cache.ForeseenRestores({}, writable, tmp_path / ".pivot"),
    )

    assert (checked.available, checked.empty_dirs_unrecorded, checked.unavailable) == (
        False,
        [directory_ref] if stop == "unrecorded empty directory" else [],
        [] if stop == "unrecorded empty directory" else [directory_ref],
    )
    assert writable.bits() == set()


@pytest.mark.parametrize("kind", ["fifo", "directory", "dangling_symlink"])
def test_a_foreseen_row_restore_refuses_a_read_object_the_download_cannot_publish(
    set_project_root: pathlib.Path, kind: str
) -> None:
    """A remote row whose run read object H by hash: the run downloads H into the cache before it
    restores, and the download keeps whatever stands at H's path, so where a FIFO, a directory or
    a symlink to nothing stands there, and the remote index does not record H, the restore finds
    H unavailable (``reads.unavailable``) and uses no row. A foreseen restore given what the
    downloads publish refuses the row alike, and takes it where nothing stands at H's path."""
    (set_project_root / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(set_project_root, {})
    assert store.cache_dir is not None
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    store.prepare_output(ref)
    read = "fedcba9876543210"
    entry = run_history.RunCacheEntry(
        run_id="the-run",
        output_hashes=[
            {"path": types.identity_key(ref.identity), "hash": "0123456789abcdef", "isexec": False}
        ],
        reads=[read],
    )

    def foreseen() -> decision_inputs.RunCacheSkipResult | None:
        restores = _helper_foreseen(set_project_root)
        return decision_inputs.try_skip_via_run_cache(
            entry,
            [ref],
            store,
            None,
            restore=False,
            published=_helper_published(store, read, "0123456789abcdef"),
            through=restores,
        )

    free = foreseen()
    read_path = cache.get_cache_path(store.cache_dir, read)
    read_path.parent.mkdir()
    helpers.occupy(read_path, kind)
    occupied = foreseen()

    assert free is not None
    assert occupied is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
@pytest.mark.parametrize("mode", [0o755, 0o555], ids=["owner bit set", "owner bit clear"])
def test_a_replace_in_a_directory_this_user_cannot_make_writable_meets_eacces(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    """An output file that differs from its record, in a directory another user owns and this
    user cannot write: the run's checkout would make such a directory writable only where the
    owner's write bit is clear and this user owns it (``cache._checkout_from_cache``), so the
    restore's check before it writes (``cache.restore_problem``, ``removal.chmod_makes_writable``)
    refuses with EACCES naming the output's directory, and a foreseen restore meets it alike and
    keeps no directory it makes writable. The checkout's own chmod is never reached."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    assert store.cache_dir is not None
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    output = store.prepare_output(ref)
    output.write_text("recorded")
    hashes = {ref.identity: cache.save_to_cache(output, store.cache_dir)}
    output.unlink()
    output.write_text("edited")
    helpers.owned_by_another_user(monkeypatch, output.parent, mode)
    writable = workspace.Foreseen.empty()

    with pytest.raises(PermissionError) as foreseen:
        stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            restore=False,
            through=cache.ForeseenRestores({}, writable, tmp_path / ".pivot"),
            published=cache.Published(store.cache_dir),
        )
    with pytest.raises(PermissionError) as restored:
        stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            published=cache.Published(store.cache_dir),
            through=disk.DISK,
        )

    assert [(error.value.errno, error.value.filename) for error in (foreseen, restored)] == [
        (errno.EACCES, str(output.parent))
    ] * 2
    assert writable.bits() == set()
    assert output.read_text() == "edited"


@pytest.mark.parametrize("output", ["file", "directory linked whole", "directory file by file"])
def test_a_foreseen_restore_meets_the_link_refusal_the_run_meets(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, output: str
) -> None:
    """Where the run's registration refuses this process's links into the cache (its filesystem
    is read-only here) and no COPY is among the checkout modes, the run's restore refuses at its
    first link into the cache (``cache.refuse_unregistered_link``): a file's object, a directory's
    whole tree where it links the tree as it is, else the directory's first file. A foreseen
    restore told of that refusal (``cache.ForeseenRestores.refused``) meets the same one."""
    cache_root = tmp_path / ".pivot" / "cache"
    (cache_root / "files").mkdir(parents=True)
    modes = [
        config.CheckoutMode.SYMLINK
        if output == "directory linked whole"
        else config.CheckoutMode.HARDLINK
    ]
    store = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="skip",
        input_bindings={},
        cache_dir=cache_root / "files",
        checkout_modes=modes,
    )
    if output == "file":
        ref = helpers.artifact_ref(helpers.WORKER_STAGE)
        path = store.prepare_output(ref)
        path.write_text("a")
    else:
        ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
        path = store.prepare_output(ref)
        (path / "a.txt").write_text("a")
    hashes = {ref.identity: cache.save_to_cache(path, cache_root / "files", checkout_modes=modes)}
    cache.remove_output(path)

    restores = cache.ForeseenRestores(
        cache.unregistered_roots(cache_root, (cache_root,)),
        workspace.Foreseen.empty(),
        tmp_path / ".pivot",
    )
    with pytest.raises(exceptions.CacheError) as foreseen:
        stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            restore=False,
            published=cache.Published(store.cache_dir),
            through=restores,
        )
    monkeypatch.setattr(cache, "_UNREGISTERED_ROOTS", dict[str, str]())
    cache.refuse_links_from(cache_root, (cache_root,))
    with pytest.raises(exceptions.CacheError) as restored:
        stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            published=cache.Published(store.cache_dir),
            through=disk.DISK,
        )

    assert str(foreseen.value) == str(restored.value)
    assert str(foreseen.value).startswith("Refusing to link"), foreseen.value


def _helper_outcome(check: Callable[[], object]) -> object:
    """What ``check`` returns, else the message of the ``CacheError`` it raises."""
    try:
        return check()
    except exceptions.CacheError as error:
        return str(error)


@pytest.mark.parametrize(
    ("mode", "edited", "hidden", "expected"),
    [
        (config.CheckoutMode.HARDLINK, b"EDIT\n", False, False),
        (config.CheckoutMode.HARDLINK, b"EDIT\n", True, "file 'out.txt' has content hash"),
        (config.CheckoutMode.HARDLINK, b"EDITED\n", True, "file 'out.txt' has size 7, expected 5"),
        (config.CheckoutMode.COPY, b"EDIT\n", False, True),
    ],
    ids=["hard-link", "hidden-same-size", "hidden-other-size", "copy-control"],
)
def test_a_foreseen_directory_restore_meets_an_edit_made_through_its_object(
    tmp_path: pathlib.Path,
    mode: config.CheckoutMode,
    edited: bytes,
    hidden: bool,
    expected: bool | str,
) -> None:
    """The directory output holds a.txt and out.txt, committed with ``mode``; then out.txt is
    made writable and its bytes changed in place. As a hard link, out.txt is its object's inode,
    so the edit changes the object, which then counts as missing: there is nothing to restore
    from. Where the edit is ``hidden``, the run's restore of the directory stages out.txt from
    the edited object, finds its staging unlike the listing, and fails. As a copy, the object
    stays intact and the restore succeeds. The prediction, which hashed out.txt in its check and
    reads the object's inode and size, foresees the same."""
    cache_root = tmp_path / ".pivot" / "cache"
    (cache_root / "files").mkdir(parents=True)
    store = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="skip",
        input_bindings={},
        cache_dir=cache_root / "files",
        checkout_modes=[mode],
    )
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    path = store.prepare_output(ref)
    (path / "a.txt").write_text("a\n")
    member = path / "out.txt"
    member.write_bytes(b"SEED\n")
    hashes = {ref.identity: cache.save_to_cache(path, cache_root / "files", checkout_modes=[mode])}
    assert member.stat().st_nlink == (2 if mode is config.CheckoutMode.HARDLINK else 1)
    helpers.write_in_place(member, edited, hidden=hidden)

    predicted = _helper_outcome(
        lambda: stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            restore=False,
            published=cache.Published(store.cache_dir),
            through=_helper_foreseen(tmp_path),
        )
    )
    ran = _helper_outcome(
        lambda: stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            hashes,
            None,
            published=cache.Published(store.cache_dir),
            through=disk.DISK,
        )
    )

    assert predicted == ran
    if isinstance(expected, bool):
        assert (ran, member.read_bytes()) == (expected, b"SEED\n" if expected else edited)
    else:
        assert isinstance(ran, str), ran
        assert ran.startswith(f"Cannot restore {path}: staged directory does not match"), ran
        assert expected in ran, ran


@pytest.mark.parametrize("directory", [False, True], ids=["file-checked", "directory-checked"])
@pytest.mark.parametrize(
    ("mode", "hidden", "expected"),
    [
        pytest.param(config.CheckoutMode.HARDLINK, False, False, id="shared-inode"),
        pytest.param(
            config.CheckoutMode.HARDLINK,
            True,
            "file 'out.txt' has content hash",
            id="shared-inode-hidden",
        ),
        pytest.param(config.CheckoutMode.COPY, False, True, id="copy-control"),
    ],
)
def test_cross_output_restore_uses_an_earlier_checks_changed_inode(
    tmp_path: pathlib.Path,
    directory: bool,
    mode: config.CheckoutMode,
    hidden: bool,
    expected: bool | str,
) -> None:
    """A's check reads an edit made through its checkout; B is missing and restores the same
    object into a directory. A hard link of that object changed it, so the object counts as
    missing for both; where the edit is ``hidden``, B's staging fails its listing check. A copy
    leaves the object intact. A and B have separate output checks, as stages in a prediction
    walk do."""
    files = tmp_path / ".pivot" / "cache" / "files"
    files.mkdir(parents=True)
    store = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="skip",
        input_bindings={},
        cache_dir=files,
        checkout_modes=[mode],
    )
    first = helpers.artifact_ref(
        "skip/first",
        tag=types.ArtifactTag.DIRECTORY if directory else types.ArtifactTag.DATA,
    )
    first_path = store.prepare_output(first)
    edited = first_path / "out.txt" if directory else first_path
    edited.write_bytes(b"SEED\n")
    first_hash = cache.save_to_cache(first_path, files, checkout_modes=[mode])
    second = helpers.artifact_ref("skip/second", tag=types.ArtifactTag.DIRECTORY)
    second_path = store.prepare_output(second)
    (second_path / "out.txt").write_bytes(b"SEED\n")
    second_hash = cache.save_to_cache(second_path, files, checkout_modes=[mode])
    cache.remove_output(second_path)
    helpers.write_in_place(edited, b"EDIT\n", hidden=hidden)
    foresight = _helper_foreseen(tmp_path)

    assert stage_files.restore_outputs_to_hashes(
        store,
        [first],
        {first.identity: first_hash},
        None,
        restore=False,
        published=cache.Published(files),
        through=foresight.workspace,
    ) is (expected is not False)
    predicted = _helper_outcome(
        lambda: stage_files.restore_outputs_to_hashes(
            store,
            [second],
            {second.identity: second_hash},
            None,
            restore=False,
            published=cache.Published(files),
            through=foresight,
        )
    )
    ran = _helper_outcome(
        lambda: stage_files.restore_outputs_to_hashes(
            store,
            [second],
            {second.identity: second_hash},
            None,
            published=cache.Published(files),
            through=disk.DISK,
        )
    )

    assert predicted == ran
    if isinstance(expected, bool):
        assert ran is expected
    else:
        assert isinstance(ran, str), ran
        assert ran.startswith(f"Cannot restore {second_path}: staged directory does not match"), ran
        assert expected in ran, ran


class _RefusingFinder:
    """A meta path finder whose cache drop raises, as a third-party finder's can."""

    def find_spec(self, *_args: object) -> None:
        return None

    def invalidate_caches(self) -> None:
        raise RuntimeError("finder refused invalidation")


def test_a_failed_restore_keeps_its_own_error_where_its_note_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's restore of a missing file output fails where a regular file stands in place of
    its restore lock's directory, and an import finder refuses the cache drop of the note after
    it: the restore's own error is raised, and the note still starts a new generation of the
    run's writes."""
    state_dir = tmp_path / ".pivot"
    (state_dir / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    assert store.cache_dir is not None
    ref, output = _helper_file_output(store)
    hashes = {ref.identity: cache.save_to_cache(output, store.cache_dir)}
    output.unlink()
    (state_dir / "locks").write_text("not a directory")
    before = run_writes.disk_writes()

    with monkeypatch.context() as patched:
        patched.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder()])
        with pytest.raises(FileExistsError) as raised:
            stage_files.restore_outputs_to_hashes(
                store,
                [ref],
                hashes,
                None,
                state_dir=state_dir,
                published=cache.Published(store.cache_dir),
                through=disk.DISK,
            )

    assert raised.value.filename == str(state_dir / "locks")
    assert run_writes.disk_writes() == before + 1
    assert not output.exists()


def _helper_file_output(store: store_mod.WorkspaceStore) -> tuple[types.ArtifactRef, pathlib.Path]:
    """A file output of ``helpers.WORKER_STAGE``, written."""
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    path = store.prepare_output(ref)
    path.write_text("a")
    return ref, path


def _helper_directory_output(
    store: store_mod.WorkspaceStore,
) -> tuple[types.ArtifactRef, pathlib.Path]:
    """A directory output of ``helpers.WORKER_STAGE`` holding a.txt and cut@x.yaml, written."""
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    path = store.prepare_output(ref)
    (path / "a.txt").write_text("a")
    (path / "cut@x.yaml").write_text("cut: 2\n")
    return ref, path


def _helper_itself(output: pathlib.Path) -> pathlib.Path:
    return output


def _helper_its_directory(output: pathlib.Path) -> pathlib.Path:
    return output.parent


def _helper_a_member(output: pathlib.Path) -> pathlib.Path:
    return output / "cut@x.yaml"


def _helper_delete(path: pathlib.Path) -> None:
    """Delete ``path`` as the run's removal does: a directory with all it holds."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _helper_removals_check(
    store: store_mod.WorkspaceStore,
    ref: types.ArtifactRef,
    hashes: dict[types.ArtifactIdentity, types.HashInfo],
    view: state_dir_mod.View,
) -> stage_files.OutputRestoreResult:
    """The check a decision makes of ``ref`` against ``hashes``, its lock's, through ``view``
    (a prediction's; the run's is the disk)."""
    return stage_files.restore_outputs_to_hashes(
        store,
        [ref],
        hashes,
        None,
        restore=False,
        report_changes=True,
        published=cache.Published(store.cache_dir),
        through=view,
    )


@pytest.mark.parametrize(
    ("written", "removal"),
    [
        pytest.param(_helper_file_output, _helper_itself, id="a-file-output"),
        pytest.param(_helper_file_output, _helper_its_directory, id="the-directory-holding-it"),
        pytest.param(_helper_directory_output, _helper_itself, id="a-directory-output"),
        pytest.param(_helper_directory_output, _helper_a_member, id="a-file-inside-it"),
    ],
)
def test_a_check_reads_an_output_as_the_removals_before_it_leave_it(
    tmp_path: pathlib.Path,
    written: Callable[[store_mod.WorkspaceStore], tuple[types.ArtifactRef, pathlib.Path]],
    removal: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """The run's removals of instances no plan holds delete a path before a stage settles: a
    file output, the directory holding it, a directory output, or a file inside one. Through a
    view that records that path (``workspace.Foreseen``), a prediction's check of the output finds
    it to restore from the cache, as the run's check finds it once the path is deleted, where a
    check that reads the disk before the removal finds it matching its record."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    assert store.cache_dir is not None
    ref, output = written(store)
    hashes = {ref.identity: cache.save_to_cache(output, store.cache_dir)}
    gone = removal(output)
    removed = workspace.Foreseen.empty()
    removed.remove([gone])

    before = _helper_removals_check(store, ref, hashes, disk.DISK)
    foreseen = _helper_removals_check(store, ref, hashes, removed)
    _helper_delete(gone)
    ran = _helper_removals_check(store, ref, hashes, disk.DISK)

    assert before.to_restore == []
    assert foreseen == ran
    assert ran.to_restore == [ref]
