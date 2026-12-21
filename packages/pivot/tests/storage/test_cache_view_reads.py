from __future__ import annotations

import errno
import fcntl
import os
import pathlib
import shutil
import stat
import time
from typing import TYPE_CHECKING, NamedTuple

import pytest
import xxhash

from pivot import exceptions, loaders, types
from pivot.executor import tracked_restore
from pivot.storage import (
    cache,
    listing,
    ownership,
    restore_record,
    store,
    workspace,
)
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable

    from pivot.types import FileHash


def _helper_input(name: str) -> types.ArtifactRef:
    """The pipeline input ``name``, as its binding names it."""
    return types.ArtifactRef(
        identity=types.ArtifactIdentity(producer=name, key=None),
        format=loaders.PathOnly(),
        python_type=pathlib.Path,
        tag=types.ArtifactTag.INPUT,
    )


def _helper_stored(root: pathlib.Path, cache_dir: pathlib.Path, text: str) -> FileHash:
    """The record of a file holding ``text``, stored in the cache at ``cache_dir``, not
    executable."""
    source = root / "source.txt"
    source.write_text(text)
    source.chmod(0o644)
    stored = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    source.unlink()
    return {"hash": stored["hash"], "isexec": False}


def _helper_kept(directory: pathlib.Path) -> None:
    """``directory`` made, holding kept.txt."""
    directory.mkdir(parents=True)
    (directory / "kept.txt").write_text("kept\n")


def _helper_words(
    error: BaseException | bool | None | restore_record.Restored,
) -> tuple[str, object, object] | bool | None | restore_record.Restored:
    """What a restore error says: its class, number and the path it names; a return value stays
    unchanged."""
    if error is None or isinstance(error, (bool, restore_record.Restored)):
        return error
    assert isinstance(error, OSError), error
    return type(error).__name__, error.errno, str(error.filename)


def _helper_met(restore: Callable[[], object]) -> OSError | exceptions.CacheError | bool:
    """The error ``restore`` raises, else what it returns."""
    try:
        returned = restore()
    except (OSError, exceptions.CacheError) as error:
        return error
    assert isinstance(returned, bool), returned
    return returned


# =============================================================================
# A link in a hashed directory whose resolution meets an entry the run removes
# =============================================================================


_CHECKED_OUT = b"x,y\n"


def _helper_object_held(objects: pathlib.Path, key: str) -> cache.Published:
    """The cache holds the object ``key``: what the prediction's downloads publish, nothing."""
    del key
    return cache.Published(objects)


def _helper_object_downloaded(objects: pathlib.Path, key: str) -> cache.Published:
    """The cache lacks the object ``key``, which an earlier row's read downloads: what the
    prediction's downloads publish, the object, with the size the remote gives."""
    cache.get_cache_path(objects, key).unlink()
    published = cache.Published(
        objects, read_sizes=lambda keys: dict.fromkeys(keys, len(_CHECKED_OUT))
    )
    published.add_row({key}, {})
    return published


def _helper_download(objects: pathlib.Path, key: str) -> None:
    """Publish the object ``key`` in the cache at ``objects`` where it lacks it, read-only, as
    the run's download does."""
    held = cache.get_cache_path(objects, key)
    if not held.exists():
        held.write_bytes(_CHECKED_OUT)
        held.chmod(0o444)


@pytest.mark.parametrize(
    "cached",
    [
        pytest.param(_helper_object_held, id="object-held"),
        pytest.param(_helper_object_downloaded, id="object-a-row-downloads"),
    ],
)
def test_a_link_in_a_directory_input_into_an_entry_the_run_removes_is_left_out_of_its_hash(
    tmp_path: pathlib.Path, cached: Callable[[pathlib.Path, str], cache.Published]
) -> None:
    """data/S@x.csv, an output of an old instance the run removes first, is a symlink checkout
    of its cache object, which the cache holds or an earlier row's read downloads, and the
    directory input inputs holds kept.txt and the user's link ref to data/S@x.csv. Once the run
    removed data/S@x.csv, ref dangles and the input's hash leaves it out. The prediction, whose
    view records that removal, classifies ref through the view, so it hashes inputs as the run
    does: as a directory holding kept.txt alone."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    record = _helper_stored(tmp_path, cache_dir, _CHECKED_OUT.decode())
    old_output = tmp_path / "data" / "S@x.csv"
    old_output.parent.mkdir()
    old_output.symlink_to(os.path.realpath(cache.get_cache_path(cache_dir, record["hash"])))
    _helper_kept(tmp_path / "inputs")
    (tmp_path / "inputs" / "ref").symlink_to("../data/S@x.csv")
    _helper_kept(tmp_path / "clean")
    workspace_store = helpers.workspace_store(tmp_path, {"inputs": "inputs", "clean": "clean"})
    published = cached(cache_dir, record["hash"])
    view = workspace.Foreseen.empty()
    view.remove([old_output])

    foreseen = workspace_store.hash_artifact(
        _helper_input("inputs"), published=published, view=view
    )
    old_output.unlink()
    _helper_download(cache_dir, record["hash"])
    ran = workspace_store.hash_artifact(
        _helper_input("inputs"), view=workspace.DISK, published=None
    )

    clean = workspace_store.hash_artifact(
        _helper_input("clean"), view=workspace.DISK, published=None
    )
    assert foreseen == ran == clean


# =============================================================================
# A sidecar link's bytes past an entry the run removes
# =============================================================================


def test_a_sidecar_link_through_an_entry_the_run_removes_reads_no_downloaded_bytes(
    tmp_path: pathlib.Path,
) -> None:
    """data/s.pvt, the sidecar of stage output data/s, is the user's link to N/sub@x/meta.pvt,
    the symlink checkout of object K, which the cache lacks and an earlier row's read downloads;
    K's bytes are a .pvt naming data/meta. The run removes data/N/sub@x, an old instance's
    output, first: data/s.pvt dangles, so the restore of data/s finds a sidecar it cannot read
    and refuses. The prediction, whose view records that removal, reads no byte of K through
    the link and refuses the same."""
    objects = tmp_path / ".pivot" / "cache" / "files"
    old = tmp_path / "data" / "N" / "sub@x"
    old.mkdir(parents=True)
    tracker = b"path: meta\nhash: 0123456789abcdef\nsize: 1\n"
    key = xxhash.xxh64(tracker).hexdigest()
    (old / "meta.pvt").symlink_to(cache.get_cache_path(objects, key))
    sidecar = tmp_path / "data" / "s.pvt"
    sidecar.symlink_to("N/sub@x/meta.pvt")
    read = list[str]()

    def read_object(wanted: str) -> bytes | None:
        read.append(wanted)
        return tracker if wanted == key else None

    published = cache.Published(objects, read_object=read_object)
    published.add_row({key}, {})
    view = workspace.Foreseen.empty()
    view.remove([old])
    replacements = [ownership.stage_output(tmp_path / "data" / "s", "S")]

    foreseen = ownership.find_output_overlaps(
        tmp_path, replacements, published=published, view=view
    )
    shutil.rmtree(old)
    held = cache.get_cache_path(objects, key)
    held.parent.mkdir(parents=True)
    held.write_bytes(tracker)
    ran = ownership.find_output_overlaps(
        tmp_path, replacements, published=cache.Published(objects), view=workspace.DISK
    )

    assert [ownership.overlap_path(overlap) for overlap in foreseen] == [sidecar]
    assert [ownership.overlap_path(overlap) for overlap in ran] == [sidecar]
    assert read == []


# =============================================================================
# The checkout a restore leaves in place, where the run removes it first
# =============================================================================


def _helper_hard_link_in_an_old_output(
    root: pathlib.Path,
) -> tuple[pathlib.Path, FileHash, pathlib.Path, pathlib.Path, workspace.Foreseen]:
    """Old instance T@x's directory output data/T@x holds f.csv, a hard link of the cached
    object stage f's output records, which the run removes first. Returns f.csv, its record,
    the cache, the object, and a prediction's view that records the removal of data/T@x."""
    cache_dir = root / "cache" / "files"
    record = _helper_stored(root, cache_dir, "f\n")
    target = cache.get_cache_path(cache_dir, record["hash"])
    old = root / "data" / "T@x"
    old.mkdir(parents=True)
    path = old / "f.csv"
    os.link(target, path)
    view = workspace.Foreseen.empty()
    view.remove([old])
    return path, record, cache_dir, target, view


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a mode-000 file")
def test_restore_problem_reads_a_hard_link_checkout_the_run_removes_first_as_absent(
    tmp_path: pathlib.Path,
) -> None:
    """f.csv, inside data/T@x, is a hard link of the object stage f's output records, which this
    user cannot read (mode 000). The run removes data/T@x first; f's HARDLINK restore then
    links the object anew and fails opening it through the link (EACCES, naming the object). The
    prediction, whose view records the removal, finds no checkout at f.csv to leave in place
    (``cache._already_checked_out``) and foresees the same error."""
    path, record, cache_dir, target, view = _helper_hard_link_in_an_old_output(tmp_path)
    state_dir = tmp_path / ".pivot"
    modes = [cache.CheckoutMode.HARDLINK]

    target.chmod(0)
    try:
        foreseen = cache.restore_problem(
            path,
            record,
            cache_dir,
            cache.ForeseenRestores({}, view, state_dir),
            published=cache.Published(cache_dir),
            checkout_modes=modes,
        )
        shutil.rmtree(path.parent)
        ran = _helper_met(
            lambda: cache.restore_from_cache(
                path, record, cache_dir, checkout_modes=modes, state_dir=state_dir
            )
        )
    finally:
        target.chmod(0o444)

    assert _helper_words(foreseen) == _helper_words(ran)
    assert _helper_words(ran) == ("PermissionError", errno.EACCES, str(target))


@pytest.mark.skipif(os.geteuid() == 0, reason="root links any file")
def test_restore_problem_foresees_protected_hard_links_where_the_run_removes_the_checkout_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """f.csv, inside data/T@x, is the hard link another user's checkout made of the object stage
    f's output records, which that user owns (mode 0444); this user is not root, the kernel
    protects hard links, and f restores in HARDLINK mode alone. The run removes data/T@x first,
    so f's restore must link the object anew, and the kernel refuses it (EPERM). The prediction,
    whose view records the removal, foresees that refusal (``cache._hardlink_problem``), as it
    does once data/T@x is gone. Another user is this process under another effective user id
    (``os.geteuid``), with the protection read as on (``cache._protected_hardlinks``)."""
    path, record, cache_dir, target, view = _helper_hard_link_in_an_old_output(tmp_path)
    state_dir = tmp_path / ".pivot"
    modes = [cache.CheckoutMode.HARDLINK]
    monkeypatch.setattr(cache, "_protected_hardlinks", lambda: True)
    monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)

    foreseen = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, view, state_dir),
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )
    shutil.rmtree(path.parent)
    after = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir),
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )

    assert _helper_words(foreseen) == _helper_words(after)
    assert _helper_words(after) == ("PermissionError", errno.EPERM, str(target))


def test_restore_problem_names_the_restore_lock_by_the_directory_the_run_leaves(
    tmp_path: pathlib.Path,
) -> None:
    """data/T@x, an old instance's output the run removes first, is a symlink to real. A restore
    names its lock by its target with the target's directory resolved: once the run removed the
    link, the restore of data/T@x/f.txt makes data/T@x a directory and locks by data/T@x/f.txt,
    not real/f.txt. A directory stands at the lock name real/f.txt gives, none at the run's: the
    restore takes its lock and restores. The prediction, whose view records the removal, names
    the lock the run's way (``View.resolve``) and foresees no refusal."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    record = _helper_stored(tmp_path, cache_dir, "f\n")
    (tmp_path / "real").mkdir()
    old = tmp_path / "data" / "T@x"
    old.parent.mkdir()
    old.symlink_to(tmp_path / "real")
    path = old / "f.txt"
    state_dir = tmp_path / ".pivot"
    through_link = cache._restore_target_token(path)
    (state_dir / "locks" / f"{cache._RESTORE_LOCK_PREFIX}{through_link}").mkdir(parents=True)
    view = workspace.Foreseen.empty()
    view.remove([old])
    modes = [cache.CheckoutMode.COPY]

    foreseen = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, view, state_dir),
        published=cache.Published(cache_dir),
        checkout_modes=modes,
    )
    old.unlink()
    restored = cache.restore_from_cache(
        path, record, cache_dir, checkout_modes=modes, state_dir=state_dir
    )

    assert isinstance(foreseen, restore_record.Restored), foreseen
    assert restored is True
    assert path.read_text() == "f\n"


# =============================================================================
# The deletions a restore makes before it writes, in the view a later hash reads
# =============================================================================


@pytest.mark.usefixtures("set_project_root")
def test_a_directory_restores_removal_of_a_stale_temporary_is_in_the_view_a_later_hash_reads(
    tmp_path: pathlib.Path,
) -> None:
    """Stage S's directory output data/S is missing, and data holds kept.txt and a restore
    temporary older than an hour, a directory holding left.txt. S's restore removes that
    temporary before it writes (``cache._cleanup_stale_restore_temps``), so a stage that hashes
    data after it reads no temporary. The prediction of S's restore, as a stage's
    (``store.WorkspaceStore.restore_problem``), records that removal and the restored S in its
    view, so its hash of data through the view is the run's after the restore: kept.txt and S's
    files, no temporary."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert types.is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
    data = tmp_path / "data"
    _helper_kept(data)
    stale = data / ".pivot_restore_stale.d1"
    stale.mkdir()
    (stale / "left.txt").write_text("left")
    old = time.time() - 2 * 3600
    os.utime(stale, (old, old))
    workspace_store = store.WorkspaceStore(
        tmp_path,
        "p",
        {"data": "data"},
        cache_dir=cache_dir,
        checkout_modes=[cache.CheckoutMode.COPY],
    )
    output = helpers.artifact_ref("S", tag=types.ArtifactTag.DIRECTORY)
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot")

    workspace_store.restore_problem(
        output, record, members=members, foreseen=foreseen, published=cache.Published(cache_dir)
    )
    predicted = workspace_store.hash_artifact(
        _helper_input("data"), view=foreseen.workspace, published=None
    )
    restored = workspace_store.restore_from_cache(
        output,
        record,
        state_dir=tmp_path / ".pivot",
        members=members,
        published=cache.Published(cache_dir),
    )

    ran = workspace_store.hash_artifact(_helper_input("data"), view=workspace.DISK, published=None)
    assert (restored, predicted) == (True, ran)
    assert sorted(os.listdir(data)) == ["S", "kept.txt"]


def test_a_directory_restore_into_a_parent_an_earlier_restore_makes_finds_no_leftover(
    tmp_path: pathlib.Path,
) -> None:
    """data does not exist; the run first restores the file data/other.txt, which makes data,
    then the directory data/out into it. A directory an earlier restore makes holds no killed
    restore's temporary, so the second restore clears nothing and restores. The prediction,
    whose view records the first restore, reads no data on the disk and foresees the second
    restore's entry, as the run writes it."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    state_dir = tmp_path / ".pivot"
    other_record = _helper_stored(tmp_path, cache_dir, "other\n")
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("a")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert types.is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
    other = tmp_path / "data" / "other.txt"
    path = tmp_path / "data" / "out"
    modes = [cache.CheckoutMode.COPY]
    view = workspace.Foreseen.empty()
    view.restore(other, restore_record.Restored(other_record, None, size=len("other\n")))

    predicted = cache.restore_problem(
        path,
        record,
        cache_dir,
        cache.ForeseenRestores({}, view, state_dir),
        published=cache.Published(cache_dir),
        members=members,
        checkout_modes=modes,
    )
    first = cache.restore_from_cache(
        other, other_record, cache_dir, checkout_modes=modes, state_dir=state_dir
    )
    second = cache.restore_from_cache(
        path, record, cache_dir, checkout_modes=modes, state_dir=state_dir, members=members
    )

    assert isinstance(predicted, restore_record.Restored), predicted
    assert (first, second) == (True, True)
    assert sorted(os.listdir(path.parent)) == ["other.txt", "out"]


def test_a_directory_restore_into_a_directory_restored_over_a_file_finds_no_leftover(
    tmp_path: pathlib.Path,
) -> None:
    """data is a user's file; the run first restores the directory data, holding other.txt, in
    its place, then the directory data/out into it. The restored data holds no killed restore's
    temporary, so the second restore clears nothing and restores. The prediction, whose view
    records the first restore, lists data through the view, not the file on the disk, and
    foresees the second restore's entry, as the run writes it."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    state_dir = tmp_path / ".pivot"
    records = dict[str, types.DirHash]()
    for name, relpath in (("first", "other.txt"), ("second", "a.txt")):
        source = tmp_path / name
        source.mkdir()
        (source / relpath).write_text(relpath)
        record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
        assert types.is_dir_hash(record)
        records[name] = record
    data = tmp_path / "data"
    data.write_text("the user's")
    path = data / "out"
    modes = [cache.CheckoutMode.COPY]
    members = {
        name: listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
        for name, record in records.items()
    }
    view = workspace.Foreseen.empty()
    view.restore(data, restore_record.Restored(records["first"], members["first"]))

    predicted = cache.restore_problem(
        path,
        records["second"],
        cache_dir,
        cache.ForeseenRestores({}, view, state_dir),
        published=cache.Published(cache_dir),
        members=members["second"],
        checkout_modes=modes,
    )
    first = cache.restore_from_cache(
        data,
        records["first"],
        cache_dir,
        checkout_modes=modes,
        state_dir=state_dir,
        members=members["first"],
    )
    second = cache.restore_from_cache(
        path,
        records["second"],
        cache_dir,
        checkout_modes=modes,
        state_dir=state_dir,
        members=members["second"],
    )

    assert isinstance(predicted, restore_record.Restored), predicted
    assert (first, second) == (True, True)
    assert sorted(os.listdir(data)) == ["other.txt", "out"]


def test_a_link_to_an_object_a_download_publishes_hashes_from_its_listing_past_a_restores_link(
    tmp_path: pathlib.Path,
) -> None:
    """dir/a.txt links to object O, which the cache lacks and the run's download publishes; an
    earlier restore of the run checks other.txt out as a symlink to O too. The run hashes dir
    once the download ran: a.txt is O's file. The prediction, whose view records the earlier
    restore's link, sizes a.txt from the listing it reads, as it does with no such restore,
    and reads no O on the disk."""
    files = tmp_path / "cache" / "files"
    source = tmp_path / "source.txt"
    source.write_bytes(b"a\n")
    record = cache.save_to_cache(source, files, checkout_mode=cache.CheckoutMode.COPY)
    assert not types.is_dir_hash(record)
    target = cache.get_cache_path(pathlib.Path(os.path.realpath(files)), record["hash"])
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "a.txt").symlink_to(target)
    shutil.rmtree(files)
    files.mkdir()
    member = types.DirManifestEntry(relpath="a.txt", hash=record["hash"], size=2, isexec=False)
    listed = listing.DirListing(files=[member], empty_dirs=[])
    published = cache.Published(files)
    published.add_row([record["hash"]], {"0123456789abcdef": listed})
    view = workspace.Foreseen.empty()
    view.restore(
        tmp_path / "other.txt",
        restore_record.Restored(
            record,
            None,
            size=2,
            checkouts={"": restore_record.Checkout(cache.CheckoutMode.SYMLINK, target)},
        ),
    )

    predicted = cache.hash_directory(
        tmp_path / "dir", cache_dir=files, published=published, view=view
    )
    target.parent.mkdir(parents=True)
    target.write_bytes(b"a\n")
    target.chmod(0o444)
    ran = cache.hash_directory(
        tmp_path / "dir", cache_dir=files, view=workspace.DISK, published=None
    )

    assert predicted["listing"] == ran["listing"] == listed


def test_a_file_restores_clear_of_a_killed_restores_leftover_is_in_the_view_a_later_hash_reads(
    tmp_path: pathlib.Path,
) -> None:
    """Tracked file data/t.csv is missing, and data holds kept.txt and the staging entry a
    killed restore of t.csv left (``cache.restore_staging_path``). The restore clears that entry
    first, under its lock, so a stage that hashes data after it reads no leftover. The
    prediction of the restore, as a tracked file's (``cache.restore_problem`` with only the
    objects the cache holds), records that removal in its view, so its hash of data through the
    view is that of kept.txt alone, t.csv being the restore's to add."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    record = _helper_stored(tmp_path, cache_dir, "t\n")
    data = tmp_path / "data"
    _helper_kept(data)
    path = data / "t.csv"
    leftover = cache.restore_staging_path(path)
    leftover.write_text("half a copy")
    _helper_kept(tmp_path / "clean")
    workspace_store = helpers.workspace_store(tmp_path, {"data": "data", "clean": "clean"})
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), tmp_path / ".pivot")
    modes = [cache.CheckoutMode.COPY]

    problem = cache.restore_problem(
        path,
        record,
        cache_dir,
        foreseen,
        published=cache.Published(cache_dir),
        checkout_modes=modes,
        held_only=True,
    )
    predicted = workspace_store.hash_artifact(
        _helper_input("data"), view=foreseen.workspace, published=None
    )
    restored = cache.restore_from_cache(
        path, record, cache_dir, checkout_modes=modes, state_dir=tmp_path / ".pivot"
    )

    clean = workspace_store.hash_artifact(
        _helper_input("clean"), view=workspace.DISK, published=None
    )
    assert isinstance(problem, restore_record.Restored), problem
    assert (restored, predicted) == (True, clean)
    assert sorted(os.listdir(data)) == ["kept.txt", "t.csv"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory it lacks the read bit of")
@pytest.mark.parametrize("present", [False, True], ids=["restored-owner", "present-owner"])
@pytest.mark.parametrize("prefix_mode", [0o755, 0o300], ids=["readable", "unreadable"])
@pytest.mark.parametrize(
    "mode",
    [cache.CheckoutMode.COPY, cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK],
    ids=["copy", "hardlink", "symlink"],
)
def test_a_predictive_sweep_reads_the_restored_target_of_its_prefix_lock(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode, prefix_mode: int, present: bool
) -> None:
    """A prefix lock links to the tracked file data/lock-owner, which the run restores from a
    fresh cache object with ``mode`` before it stages a download in that prefix, which holds a
    killed pivot's temporary. The owner keeps the time its restore leaves, the object's (a copy
    or a hard link keeps it, a symlink names the object), so the lock records a sweep under an
    hour old: the run neither sweeps nor reads the prefix, and keeps the temporary, readable
    prefix or not. The prediction, made before the restore writes anything, does the same and
    opens nothing the restore writes; an owner already on disk behaves alike."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    content = b"lock owner\n"
    record = _helper_stored(tmp_path, cache_dir, content.decode())
    owner = tmp_path / "data" / "lock-owner"
    owner.parent.mkdir()
    modes = [mode]
    if present:
        assert cache.restore_from_cache(owner, record, cache_dir, checkout_modes=modes)
    target = cache.get_cache_path(cache_dir, "ab0123456789abcd")
    target.parent.mkdir(exist_ok=True)
    lock_path = target.parent / cache.PREFIX_LOCK
    lock_path.symlink_to(owner)
    killed = target.parent / ".pivot_tmp_killed"
    killed.write_bytes(b"half a download")
    target.parent.chmod(prefix_mode)
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        owner,
        record,
        None,
        cache_dir,
        modes,
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )

    predicted = cache.staging_problem(target, view)

    assert isinstance(restored, restore_record.Restored), restored
    assert owner.exists() is present, "the prediction materialized the restored owner"
    assert (predicted, view.removed(killed)) == (None, False)
    assert cache.restore_from_cache(owner, record, cache_dir, checkout_modes=modes)
    before = (owner.read_bytes(), owner.stat().st_mode, owner.stat().st_ino)
    with cache.staged_cache_file(target) as staged:
        staged.write_bytes(b"downloaded bytes")
        assert staged.read_bytes() == b"downloaded bytes"
    assert not staged.exists()
    assert (owner.read_bytes(), owner.stat().st_mode, owner.stat().st_ino) == before
    assert owner.read_bytes() == content
    assert os.readlink(lock_path) == str(owner)
    assert killed.exists(), "the run kept the temporary"


def test_a_predictive_sweep_opens_no_lock_through_a_tree_a_restore_links(
    tmp_path: pathlib.Path,
) -> None:
    """The prefix lock is a link to ../../../../data/d/lock, and the run restores the tracked
    directory data/d with SYMLINK as a link to the cache's whole tree, which holds lock, a file
    two hours old. The run opens the lock through that link and sweeps, removing a killed
    pivot's temporary. The prediction, made before data/d exists, finds the lock's open passing
    the restore's link, so it opens nothing on the disk, and sweeps alike."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source"
    source.mkdir()
    (source / "lock").write_text("lock\n")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert types.is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
    old = time.time() - 2 * 3600
    os.utime(cache.tree_path(cache_dir, record["hash"]) / "lock", (old, old))
    directory = tmp_path / "data" / "d"
    directory.parent.mkdir()
    target = cache.get_cache_path(cache_dir, "ab0123456789abcd")
    target.parent.mkdir(exist_ok=True)
    lock_path = target.parent / cache.PREFIX_LOCK
    lock_path.symlink_to("../../../../data/d/lock")
    killed = target.parent / ".pivot_tmp_killed"
    killed.write_bytes(b"half a download")
    modes = [cache.CheckoutMode.SYMLINK]
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        directory,
        record,
        members,
        cache_dir,
        modes,
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )

    predicted = cache.staging_problem(target, view)

    assert isinstance(restored, restore_record.Restored), restored
    assert [name for name, _ in restored.links()] == [""]
    assert (predicted, view.removed(killed)) == (None, True)
    assert cache.restore_from_cache(
        directory, record, cache_dir, members=members, checkout_modes=modes
    )
    assert directory.is_symlink()
    with cache.staged_cache_file(target):
        pass
    assert not killed.exists(), "the run swept the temporary"


def _helper_staged(target: pathlib.Path) -> int | None:
    """The error number the run's staging of the object ``target`` meets, or None."""
    try:
        with cache.staged_cache_file(target):
            pass
    except OSError as error:
        return error.errno
    return None


def _helper_errno(problem: OSError | None) -> int | None:
    """The error number of a predicted staging problem, or None."""
    return None if problem is None else problem.errno


class _Locked(NamedTuple):
    """Two prefix directories, ab/ and cd/ (which this user cannot list), whose locks link to
    the tracked files data/a and data/b; their object, two hours old; and the object paths to
    stage in each."""

    cache_dir: pathlib.Path
    record: FileHash
    ab: pathlib.Path
    cd: pathlib.Path


def _helper_locked_prefixes(root: pathlib.Path) -> _Locked:
    """``_Locked`` under ``root``: data/a and data/b missing, their object two hours old."""
    cache_dir = root / ".pivot" / "cache" / "files"
    record = _helper_stored(root, cache_dir, "same\n")
    old = time.time() - 2 * 3600
    os.utime(cache.get_cache_path(cache_dir, record["hash"]), (old, old))
    (root / "data").mkdir()
    ab = cache.get_cache_path(cache_dir, "ab0123456789abcd")
    cd = cache.get_cache_path(cache_dir, "cd0123456789abcd")
    for target, owner in ((ab, root / "data" / "a"), (cd, root / "data" / "b")):
        target.parent.mkdir(exist_ok=True)
        (target.parent / cache.PREFIX_LOCK).symlink_to(owner)
    cd.parent.chmod(0o300)
    return _Locked(cache_dir, record, ab, cd)


def _helper_foresee(
    root: pathlib.Path,
    locked: _Locked,
    view: workspace.Foreseen,
    name: str,
    mode: cache.CheckoutMode,
) -> None:
    """Foresee the restore of the tracked file data/``name`` from ``locked``'s object."""
    restored = tracked_restore.foresee_restore(
        root / "data" / name,
        locked.record,
        None,
        locked.cache_dir,
        [mode],
        foreseen=cache.ForeseenRestores({}, view, root / ".pivot"),
        published=cache.Published(locked.cache_dir),
        project_root=root,
    )
    assert isinstance(restored, restore_record.Restored), restored


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory it lacks the read bit of")
@pytest.mark.parametrize(
    ("mode", "later"),
    [
        (cache.CheckoutMode.HARDLINK, False),
        (cache.CheckoutMode.HARDLINK, True),
        (cache.CheckoutMode.COPY, True),
    ],
    ids=["hard-link", "later-hard-link", "later-copy"],
)
def test_the_time_a_sweep_sets_reaches_each_name_of_the_locks_inode(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode, later: bool
) -> None:
    """The prefix lock of ab/ links to data/a, restored as a hard link of a two-hour-old object;
    the lock of cd/ links to data/b, the same bytes, restored with ``mode`` before the run stages
    into ab/, or after it (``later``). The run's staging into ab/ sweeps it and sets the time of
    the object's inode, so data/b, another name of that inode or a copy made after, which keeps
    its time, reads fresh: the run's staging into cd/ does not sweep the directory it cannot
    list, and both stagings succeed. The prediction of both does the same."""
    locked = _helper_locked_prefixes(tmp_path)
    view = workspace.Foreseen.empty()
    _helper_foresee(tmp_path, locked, view, "a", cache.CheckoutMode.HARDLINK)
    if not later:
        _helper_foresee(tmp_path, locked, view, "b", mode)
    predicted = [_helper_errno(cache.staging_problem(locked.ab, view))]
    if later:
        _helper_foresee(tmp_path, locked, view, "b", mode)
    predicted.append(_helper_errno(cache.staging_problem(locked.cd, view)))

    data = tmp_path / "data"
    hardlink = [cache.CheckoutMode.HARDLINK]
    assert cache.restore_from_cache(
        data / "a", locked.record, locked.cache_dir, checkout_modes=hardlink
    )
    if not later:
        assert cache.restore_from_cache(
            data / "b", locked.record, locked.cache_dir, checkout_modes=[mode]
        )
    ran = [_helper_staged(locked.ab)]
    if later:
        assert cache.restore_from_cache(
            data / "b", locked.record, locked.cache_dir, checkout_modes=[mode]
        )
    ran.append(_helper_staged(locked.cd))

    assert predicted == ran == [None, None]


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory it lacks the read bit of")
def test_a_sweep_sets_no_time_on_a_lock_object_another_user_owns(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The locks of ab/ and cd/ link to data/a and data/b, both restored as symlinks to one
    two-hour-old object that another user owns (mode 0o444). The run's staging into ab/ sweeps,
    but its ``os.utime`` of the object fails (EPERM), so its staging into cd/ sweeps too, and
    meets cd/'s refusal to be listed. The prediction of both stagings does the same. Another user
    is this process under another effective user id (``os.geteuid``) in the prediction, and in
    the run an ``os.utime`` the kernel refuses."""
    locked = _helper_locked_prefixes(tmp_path)
    view = workspace.Foreseen.empty()
    for name in ("a", "b"):
        _helper_foresee(tmp_path, locked, view, name, cache.CheckoutMode.SYMLINK)
    with monkeypatch.context() as patched:
        patched.setattr(os, "geteuid", lambda: os.getuid() + 1)
        predicted = [
            _helper_errno(cache.staging_problem(target, view)) for target in (locked.ab, locked.cd)
        ]

    for name in ("a", "b"):
        assert cache.restore_from_cache(
            tmp_path / "data" / name,
            locked.record,
            locked.cache_dir,
            checkout_modes=[cache.CheckoutMode.SYMLINK],
        )

    def refused(*args: object, **kwargs: object) -> None:
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))

    with monkeypatch.context() as patched:
        patched.setattr(os, "utime", refused)
        ran = [_helper_staged(target) for target in (locked.ab, locked.cd)]

    assert predicted == ran == [None, errno.EACCES]


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory it lacks the read bit of")
@pytest.mark.parametrize(
    "mode", [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK], ids=["hard-link", "symlink"]
)
@pytest.mark.parametrize(
    ("answer", "staged"),
    [(errno.EBADF, None), (errno.EWOULDBLOCK, errno.EACCES)],
    ids=["refused-read-only", "held-by-another"],
)
def test_a_sweep_through_a_restored_lock_owner_takes_its_exclusive_lock_as_the_run_opens_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: cache.CheckoutMode,
    answer: int,
    staged: int | None,
) -> None:
    """The lock of cd/, which this user cannot list, links to data/b, restored with ``mode`` from
    a two-hour-old object (mode 0o444), which the run's open of the lock reaches read-only. Where
    the filesystem refuses an exclusive lock on a file open read-only (NFS; faked as EBADF), the
    run takes no sweep lock and stages without listing cd/; the prediction probes the object as
    the run opens it and agrees. A lock another process holds when the prediction reads
    (EWOULDBLOCK, faked then alone) is no refusal: the prediction sweeps as the run does, and
    both meet cd/'s refusal to be listed."""
    locked = _helper_locked_prefixes(tmp_path)
    view = workspace.Foreseen.empty()
    _helper_foresee(tmp_path, locked, view, "b", mode)
    obj = os.stat(cache.get_cache_path(locked.cache_dir, locked.record["hash"]))
    real_flock = fcntl.flock

    def answering(fd: int, operation: int) -> None:
        read_only = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
        found = os.fstat(fd)
        on_object = (found.st_dev, found.st_ino) == (obj.st_dev, obj.st_ino)
        if operation & fcntl.LOCK_EX and on_object and (read_only or answer != errno.EBADF):
            raise OSError(answer, os.strerror(answer))
        real_flock(fd, operation)

    with monkeypatch.context() as patched:
        patched.setattr(fcntl, "flock", answering)
        predicted = _helper_errno(cache.staging_problem(locked.cd, view))

    assert cache.restore_from_cache(
        tmp_path / "data" / "b", locked.record, locked.cache_dir, checkout_modes=[mode]
    )
    with monkeypatch.context() as patched:
        if answer == errno.EBADF:
            patched.setattr(fcntl, "flock", answering)
        ran = _helper_staged(locked.cd)

    assert predicted == ran == staged


@pytest.mark.parametrize(
    "held", [".pivot_tmp_y", ".pivot_tmp_d/lock"], ids=["temporary", "inside-a-temporary"]
)
def test_a_sweep_that_removes_what_the_prefix_lock_reaches_stages_as_the_run_does(
    tmp_path: pathlib.Path, held: str
) -> None:
    """The prefix lock of ab/ links to ``held``: a pivot temporary in ab/ two hours old, or a
    file inside one. The run's staging opens the lock, sweeps the temporary away, sets the time
    through the descriptor it opened, and stages. The prediction foresees the same and raises
    nothing."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    target = cache.get_cache_path(cache_dir, "ab0123456789abcd")
    prefix = target.parent
    lock = prefix / held
    lock.parent.mkdir(parents=True)
    lock.write_text("lock\n")
    old = time.time() - 2 * 3600
    os.utime(lock, (old, old))
    (prefix / cache.PREFIX_LOCK).symlink_to(held)
    temporary = prefix / pathlib.PurePath(held).parts[0]
    view = workspace.Foreseen.empty()

    predicted = (_helper_errno(cache.staging_problem(target, view)), view.removed(temporary))
    ran = (_helper_staged(target), not os.path.lexists(temporary))

    assert predicted == ran == (None, True)


@pytest.mark.parametrize(
    "mode",
    [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY],
    ids=["hard-link", "symlink", "copy"],
)
def test_a_prefix_lock_on_a_restore_of_an_object_the_run_downloads_opens_as_the_run_opens_it(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode
) -> None:
    """The cache lacks object O, which the run's download publishes (read-only, this user's)
    before its restore of the tracked file data/b checks O out with ``mode``; the prefix lock of
    ab/ links to data/b. The run's staging in ab/ opens that lock and stages. The prediction,
    made before the download, reads the lock through the restore as the download leaves O, and
    agrees."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    record = _helper_stored(tmp_path, cache_dir, _CHECKED_OUT.decode())
    published = _helper_object_downloaded(cache_dir, record["hash"])
    data = tmp_path / "data"
    data.mkdir()
    target = cache.get_cache_path(cache_dir, "ab0123456789abcd")
    target.parent.mkdir()
    (target.parent / cache.PREFIX_LOCK).symlink_to(data / "b")
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        data / "b",
        record,
        None,
        cache_dir,
        [mode],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=published,
        project_root=tmp_path,
    )
    assert isinstance(restored, restore_record.Restored), restored

    predicted = _helper_errno(cache.staging_problem(target, view))
    _helper_download(cache_dir, record["hash"])
    assert cache.restore_from_cache(data / "b", record, cache_dir, checkout_modes=[mode])

    assert predicted == _helper_staged(target) is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
@pytest.mark.parametrize(
    ("mode", "staged"),
    [(cache.CheckoutMode.COPY, None), (cache.CheckoutMode.SYMLINK, errno.EACCES)],
    ids=["copy", "symlink"],
)
def test_a_prefix_directory_a_link_leads_into_a_restored_directory_is_listed_as_restored(
    tmp_path: pathlib.Path, mode: cache.CheckoutMode, staged: int | None
) -> None:
    """The cache's prefix directory ab/ is a user's link to ../../../data/ab, a tracked directory
    that is missing and that the run restores with ``mode`` before it stages an object in ab/.
    Restored as copies, the directory takes the prefix lock, and the sweep lists it as restored;
    restored as a link to the cache's whole tree (read-only), the lock cannot be made there. The
    prediction, made before data/ab exists, meets what the run meets and raises nothing."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    source = tmp_path / "source"
    source.mkdir()
    (source / "m.txt").write_text("member\n")
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.SYMLINK)
    assert types.is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
    (tmp_path / "data").mkdir()
    target = cache.get_cache_path(cache_dir, "ab0123456789abcd")
    assert not target.parent.exists()
    target.parent.symlink_to("../../../data/ab")
    directory = tmp_path / "data" / "ab"
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        directory,
        record,
        members,
        cache_dir,
        [mode],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )
    assert isinstance(restored, restore_record.Restored), restored

    predicted = _helper_errno(cache.staging_problem(target, view))
    assert cache.restore_from_cache(
        directory, record, cache_dir, members=members, checkout_modes=[mode]
    )

    assert predicted == _helper_staged(target) == staged


def test_a_tracked_link_an_earlier_restore_resolves_to_its_object_reads_as_the_link_it_is(
    tmp_path: pathlib.Path,
) -> None:
    """data/raw/link.txt is the user's relative link to gone.txt, which is missing; both are
    tracked with the same bytes and restored with SYMLINK, gone.txt first. Once gone.txt links to
    the object, link.txt already resolves to it, so the run's restore of link.txt leaves the link
    as it stands. The prediction reads link.txt as that link (``lstat``: a symlink holding
    gone.txt) and reaches the object through it (``stat``), as the run's reads do."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    record = _helper_stored(tmp_path, cache_dir, "data\n")
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    link = raw / "link.txt"
    link.symlink_to("gone.txt")
    modes = [cache.CheckoutMode.SYMLINK]
    view = workspace.Foreseen.empty()
    for path in (raw / "gone.txt", link):
        restored = tracked_restore.foresee_restore(
            path,
            record,
            None,
            cache_dir,
            modes,
            foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
            published=cache.Published(cache_dir),
            project_root=tmp_path,
        )
        assert isinstance(restored, restore_record.Restored), restored
    predicted = [(stat.S_IFMT(s.st_mode), s.st_size) for s in (view.lstat(link), view.stat(link))]

    for path in (raw / "gone.txt", link):
        assert cache.restore_from_cache(path, record, cache_dir, checkout_modes=modes)
    ran = [(stat.S_IFMT(s.st_mode), s.st_size) for s in (os.lstat(link), os.stat(link))]

    assert predicted == ran == [(stat.S_IFLNK, len("gone.txt")), (stat.S_IFREG, len("data\n"))]


def test_a_hard_link_is_foreseen_whatever_link_limit_pathconf_reports(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Object O's filesystem reports a link limit of 2 (``PC_LINK_MAX``, faked: glibc answers a
    guess, 127, on each filesystem it does not know), and O has 2 links already: its own name and
    data/a. The run's hard link of data/b succeeds, as the limit is only what the link attempt
    meets; the prediction foresees that hard link, not a copy."""
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    record = _helper_stored(tmp_path, cache_dir, "same\n")
    target = cache.get_cache_path(cache_dir, record["hash"])
    data = tmp_path / "data"
    data.mkdir()
    os.link(target, data / "a")
    real_pathconf = os.pathconf

    def two_links(path: pathlib.Path, name: str) -> int:
        return 2 if name == "PC_LINK_MAX" else real_pathconf(path, name)

    monkeypatch.setattr(os, "pathconf", two_links)
    view = workspace.Foreseen.empty()
    restored = tracked_restore.foresee_restore(
        data / "b",
        record,
        None,
        cache_dir,
        [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY],
        foreseen=cache.ForeseenRestores({}, view, tmp_path / ".pivot"),
        published=cache.Published(cache_dir),
        project_root=tmp_path,
    )
    assert isinstance(restored, restore_record.Restored), restored
    predicted = (restored.checkout(""), view.stat(data / "b").st_ino)

    assert cache.restore_from_cache(
        data / "b",
        record,
        cache_dir,
        checkout_modes=[cache.CheckoutMode.HARDLINK, cache.CheckoutMode.COPY],
    )
    ran = (
        restore_record.Checkout(cache.CheckoutMode.HARDLINK, target),
        os.stat(data / "b").st_ino,
    )

    assert predicted == ran
    assert ran[1] == os.stat(target).st_ino
