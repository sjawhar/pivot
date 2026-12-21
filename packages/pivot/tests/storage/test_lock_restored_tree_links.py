"""A stage's lock and committed listing files read through a user's symlink into a directory a
restore of the run writes: each read of the decide path finds the restored files, as the run's
reads find them once the restore ran."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import xxhash

from pivot import config, exceptions
from pivot.storage import cache, listing, lock, removal, restore_record, workspace
from pivot.types import ArtifactIdentity, DirHash, DirManifestEntry, FileHash, LockData

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _helper_lock_data() -> LockData:
    return LockData(
        code_manifest={"self:b": "aaaaaaaaaaaaaaaa"},
        params={},
        dep_hashes={
            ArtifactIdentity("data/a.csv", None): FileHash(hash="1111111111111111", isexec=False)
        },
        output_hashes={
            ArtifactIdentity("data/b.csv", None): FileHash(hash="2222222222222222", isexec=False)
        },
    )


def _helper_restored(cache_dir: pathlib.Path, files: dict[str, bytes]) -> restore_record.Restored:
    """The restore of a directory holding ``files`` (by relpath), each a copy of its object,
    which the cache at ``cache_dir`` holds."""
    members = list[DirManifestEntry]()
    checkouts = dict[str, restore_record.Checkout]()
    for relpath, data in files.items():
        content_hash = xxhash.xxh64(data).hexdigest()
        held = cache.get_cache_path(cache_dir, content_hash)
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_bytes(data)
        members.append(
            DirManifestEntry(relpath=relpath, hash=content_hash, size=len(data), isexec=False)
        )
        checkouts[relpath] = restore_record.Checkout(config.CheckoutMode.COPY, held)
    return restore_record.Restored(
        DirHash(hash="0011223344556677", size=sum(map(len, files.values())), nfiles=len(files)),
        {"files": members, "empty_dirs": []},
        checkouts=checkouts,
    )


def _helper_restore_on_disk(path: pathlib.Path, files: dict[str, bytes]) -> None:
    """What the run's restore of the directory holding ``files`` leaves at ``path``."""
    removal.clear_path(path)
    for relpath, data in files.items():
        (path / relpath).parent.mkdir(parents=True, exist_ok=True)
        (path / relpath).write_bytes(data)


def _helper_linked(entry: pathlib.Path, target: pathlib.Path, members: dict[str, bytes]) -> None:
    """``entry``, a user's symlink to ``target``, which the run's restore writes."""
    del members
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.symlink_to(target)


def _helper_written(entry: pathlib.Path, target: pathlib.Path, members: dict[str, bytes]) -> None:
    """``entry`` of its own, holding ``members`` by relpath: the file ``entry`` itself for the
    empty relpath."""
    del target
    for relpath, data in members.items():
        path = entry / relpath if relpath else entry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


_PLACES = pytest.mark.parametrize(
    "place",
    [
        pytest.param(_helper_linked, id="link-into-the-restored-tree"),
        pytest.param(_helper_written, id="file-of-its-own-control"),
    ],
)


@_PLACES
def test_a_lock_linked_into_a_restored_tree_reads_as_the_restore_writes_it(
    tmp_path: pathlib.Path, place: Callable[[pathlib.Path, pathlib.Path, dict[str, bytes]], None]
) -> None:
    """.pivot/stages/b.lock is a user's symlink to data/a/b.lock (a file of its own in the
    control); the run restores data/a, whose listing holds b.lock, before b's lock is read. The
    prediction's read of the lock (``StageLock.read`` with the walk's stores, and
    ``read_through``, which reads the cache's own object) takes the restored bytes, as the run's
    read takes the file once the restore ran."""
    scratch = lock.StageLock("b", tmp_path / "scratch")
    _ = scratch.write(_helper_lock_data())
    files = {"b.lock": scratch.path.read_bytes()}
    data_a = tmp_path / "data" / "a"
    stages_dir = tmp_path / ".pivot" / "stages"
    place(stages_dir / "b.lock", data_a / "b.lock", {"": files["b.lock"]})
    view = workspace.Foreseen.empty()
    view.restore(data_a, _helper_restored(tmp_path / "cache", files))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)

    foreseen = lock.StageLock("b", stages_dir).read(foresee=stores)
    through = lock.StageLock("b", stages_dir).read_through(view, published=None)
    _helper_restore_on_disk(data_a, files)
    run = lock.StageLock("b", stages_dir).read(foresee=None)

    assert run is not None
    assert foreseen == through == run


@_PLACES
def test_a_lock_the_ordering_reads_through_a_link_into_a_restored_tree_decodes_as_restored(
    tmp_path: pathlib.Path, place: Callable[[pathlib.Path, pathlib.Path, dict[str, bytes]], None]
) -> None:
    """.pivot/stages/b.lock is a user's symlink to data/a/b.lock (a file of its own in the
    control); the run restores data/a, whose listing holds b.lock. Ordering a stage's two locks
    reads each without a word (``lock._LockFile.committed``): through the prediction's view it
    decodes the restored lock, as the run's read decodes the file once the restore ran."""
    scratch = lock.StageLock("b", tmp_path / "scratch")
    _ = scratch.write(_helper_lock_data())
    files = {"b.lock": scratch.path.read_bytes()}
    data_a = tmp_path / "data" / "a"
    path = tmp_path / ".pivot" / "stages" / "b.lock"
    place(path, data_a / "b.lock", {"": files["b.lock"]})
    view = workspace.Foreseen.empty()
    view.restore(data_a, _helper_restored(tmp_path / "cache", files))
    foreseen_identity = lock._lock_identity(path, view)
    assert foreseen_identity is not None

    foreseen = lock._LockFile(
        path, foreseen_identity, view, cache.Published(tmp_path / "cache")
    ).committed()
    _helper_restore_on_disk(data_a, files)
    run_identity = lock._lock_identity(path, workspace.DISK)
    assert run_identity is not None
    run = lock._LockFile(path, run_identity, workspace.DISK, None).committed()

    assert run is not None
    assert foreseen == run


@_PLACES
def test_an_instance_directory_linked_into_a_restored_tree_lists_its_restored_locks(
    tmp_path: pathlib.Path, place: Callable[[pathlib.Path, pathlib.Path, dict[str, bytes]], None]
) -> None:
    """.pivot/stages/grp is a user's symlink to data/a (in the control, a directory holding
    T@x.lock of its own); the run restores data/a, whose listing holds T@x.lock, an instance of
    grp/T. The prediction's scan (``lock.instance_files``) lists the restored directory and finds
    the instance, as the run's scan does once the restore ran."""
    files = {"T@x.lock": b"lock\n"}
    data_a = tmp_path / "data" / "a"
    stages_dir = tmp_path / ".pivot" / "stages"
    place(stages_dir / "grp", data_a, files)
    view = workspace.Foreseen.empty()
    view.restore(data_a, _helper_restored(tmp_path / "cache", files))

    foreseen = lock.instance_files([stages_dir], {"grp/T"}, view)
    _helper_restore_on_disk(data_a, files)
    run = lock.instance_files([stages_dir], {"grp/T"}, workspace.DISK)

    assert foreseen == run == {"grp/T@x": [stages_dir / "grp" / "T@x.lock"]}


@_PLACES
def test_a_stages_directory_linked_into_a_restored_tree_lists_its_restored_locks(
    tmp_path: pathlib.Path, place: Callable[[pathlib.Path, pathlib.Path, dict[str, bytes]], None]
) -> None:
    """.pivot/stages is a user's symlink to data/a (in the control, a directory holding b.lock
    of its own); the run restores data/a, whose listing holds b.lock. The prediction's scan of
    the lock files (``lock.stage_lock_files``) lists the restored directory and finds b's lock,
    as the run's scan does once the restore ran."""
    files = {"b.lock": b"lock\n"}
    data_a = tmp_path / "data" / "a"
    stages_dir = tmp_path / ".pivot" / "stages"
    place(stages_dir, data_a, files)
    view = workspace.Foreseen.empty()
    view.restore(data_a, _helper_restored(tmp_path / "cache", files))

    foreseen = lock.stage_lock_files(stages_dir, view)
    _helper_restore_on_disk(data_a, files)
    run = lock.stage_lock_files(stages_dir, workspace.DISK)

    assert foreseen == run == {"b": stages_dir / "b.lock"}


@_PLACES
def test_a_stages_directory_linked_into_a_restored_tree_lists_its_orphaned_files(
    tmp_path: pathlib.Path, place: Callable[[pathlib.Path, pathlib.Path, dict[str, bytes]], None]
) -> None:
    """.pivot/stages is a user's symlink to data/a (in the control, a directory holding the same
    files of its own); the run restores data/a, whose listing holds b's lock beside a listing and
    a restart proof of ``old``, which no stage is. The prediction's report of the files of no
    registered stage (``lock.find_orphaned_locks``) lists the restored directory and finds both,
    as the run's report does once the restore ran."""
    files = {"b.lock": b"lock\n", "old=x.listing": b"listing\n", "old.incremental": b"proof\n"}
    data_a = tmp_path / "data" / "a"
    stages_dir = tmp_path / ".pivot" / "stages"
    place(stages_dir, data_a, files)
    view = workspace.Foreseen.empty()
    view.restore(data_a, _helper_restored(tmp_path / "cache", files))

    foreseen = lock.find_orphaned_locks(stages_dir, {"b"}, view)
    _helper_restore_on_disk(data_a, files)
    run = lock.find_orphaned_locks(stages_dir, {"b"}, workspace.DISK)

    assert foreseen == run == ["old.incremental", "old=x.listing"]


def _helper_listing(relpath: str) -> tuple[bytes, DirHash]:
    """The bytes and record of the listing of a directory holding the file ``relpath``."""
    members = listing.DirListing(
        files=[DirManifestEntry(relpath=relpath, hash="3333333333333333", size=3, isexec=False)],
        empty_dirs=[],
    )
    data = listing.encode(members)
    return data, listing.record_of(members, data)


@_PLACES
def test_a_listing_linked_into_a_restored_tree_is_taken_when_it_matches(
    tmp_path: pathlib.Path, place: Callable[[pathlib.Path, pathlib.Path, dict[str, bytes]], None]
) -> None:
    """b's committed listing is a user's symlink to data/a/b.listing (a file of its own in the
    control), which the run's restore of data/a writes with bytes that hash to b's record. The
    read that takes the file only where it matches (``listing.read_bytes_if_matching``) takes the
    restored bytes, as the run's does once the restore ran."""
    data, record = _helper_listing("x.csv")
    files = {"b.listing": data}
    data_a = tmp_path / "data" / "a"
    committed = tmp_path / ".pivot" / "stages" / "b=data%2Fb.listing"
    place(committed, data_a / "b.listing", {"": data})
    view = workspace.Foreseen.empty()
    view.restore(data_a, _helper_restored(tmp_path / "cache", files))

    foreseen = listing.read_bytes_if_matching(committed, record, tmp_path / "cache", view=view)
    _helper_restore_on_disk(data_a, files)
    run = listing.read_bytes_if_matching(committed, record, tmp_path / "cache", view=workspace.DISK)

    assert foreseen == run == data


def _helper_refusal(
    committed: pathlib.Path,
    record: DirHash,
    cache_dir: pathlib.Path,
    view: workspace.Disk | workspace.Foreseen,
) -> tuple[str, str]:
    """The class and message of the error a refusing read of the listing raises."""
    with pytest.raises(exceptions.CacheError) as raised:
        listing.read(
            committed,
            record,
            cache_dir,
            view=view,
            on_stale=listing.OnStale.REFUSE,
            published=cache.Published(cache_dir),
        )
    return type(raised.value).__name__, str(raised.value)


@_PLACES
def test_a_stale_listing_linked_into_a_restored_tree_is_refused_by_its_bytes(
    tmp_path: pathlib.Path, place: Callable[[pathlib.Path, pathlib.Path, dict[str, bytes]], None]
) -> None:
    """b's committed listing is a user's symlink to data/a/b.listing (a file of its own in the
    control), which the run's restore of data/a writes with bytes that do not hash to b's
    record. A read that refuses a stale listing (``listing.read`` with ``OnStale.REFUSE``) reads
    the restored bytes and refuses them by name, as the run's read does once the restore ran;
    it never takes the restored file for a missing one."""
    stale, _ = _helper_listing("old.csv")
    _, record = _helper_listing("x.csv")
    files = {"b.listing": stale}
    data_a = tmp_path / "data" / "a"
    committed = tmp_path / ".pivot" / "stages" / "b=data%2Fb.listing"
    place(committed, data_a / "b.listing", {"": stale})
    view = workspace.Foreseen.empty()
    view.restore(data_a, _helper_restored(tmp_path / "cache", files))

    foreseen = _helper_refusal(committed, record, tmp_path / "cache", view)
    _helper_restore_on_disk(data_a, files)
    run = _helper_refusal(committed, record, tmp_path / "cache", workspace.DISK)

    assert foreseen == run
    assert run[0] == "CorruptListingError"
