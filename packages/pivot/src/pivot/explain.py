from __future__ import annotations

import contextlib
import functools
import pathlib
from typing import TYPE_CHECKING, NamedTuple

from pivot import exceptions, project, registry, types
from pivot.storage import cache, listing, lock, path_forms, stage_files, state, track
from pivot.storage import store as store_mod
from pivot.types import ArtifactIdentity, FileHashEntry, HashInfo, LockData, identity_from_key

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    import pygtrie

    from pivot import state_dir as state_dir_mod
    from pivot.executor import tracked_restore

OUTPUTS_MISSING_REASON = "Outputs missing from cache"
"""Reason for a stage whose lock is current but whose cacheable outputs are absent locally.

It is never used when the only unavailable outputs are metrics, which are not cached. The
explanation's ``recovery`` is ``Recovery.PULL_OUTPUTS`` only when ``pivot pull`` restores every
output the stage lacks (``skip.decide``): beside an edited metric, the stage still runs.
"""


def read_locks(
    stage_names: Iterable[str],
    all_stages: dict[str, registry.RegistryStageInfo],
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    *,
    failed: dict[str, Exception] | None = None,
) -> dict[str, LockData | None]:
    """Read each named stage's lock once, from the disk; None for a stage that has not run.
    ``cache_dir`` receives the listings a lock an older pivot wrote holds (``StageLock.read``).

    With ``failed``, a stage whose lock cannot be read is put there with the error, and read as
    having no lock: a run fails that stage alone, since each stage's settle reads its own lock.
    Without it the error is raised."""
    locks = dict[str, LockData | None]()
    for stage_name in stage_names:
        stage_lock = lock.StageLock(
            stage_name, stages_dir(all_stages[stage_name], default_state_dir)
        )
        if failed is None:
            locks[stage_name] = stage_lock.read(cache_dir=cache_dir, foresee=None)
            continue
        try:
            locks[stage_name] = stage_lock.read(cache_dir=cache_dir, foresee=None)
        except Exception as error:  # noqa: BLE001 - the run fails the stage for any error
            failed[stage_name] = error
            locks[stage_name] = None
    return locks


def stages_dir(
    stage_info: registry.RegistryStageInfo, default_state_dir: pathlib.Path
) -> pathlib.Path:
    """The stage's configured stages directory, where its lock is written. During a
    ``core.state_dir`` move its current lock, and the listings beside it, may be in the
    project's other one (``lock.current_stages_dir``)."""
    return lock.get_stages_dir(registry.get_stage_state_dir(stage_info, default_state_dir))


type ReadListings = dict[
    tuple[pathlib.Path | None, str, str],
    listing.DirListing | exceptions.ListingMissingError | exceptions.CorruptListingError,
]
"""Each directory listing read (``listing.read``), by its committed file, directory hash and
``recorded_by`` words: the listing, or why it could not be read (``listed_file_hashes``)."""


class WalkListing(NamedTuple):
    """What the run-cache walk holds of the listing of a directory whose producer it resolved
    from a row (``ResolvedListingLookup``)."""

    members: listing.DirListing | None
    """The listing the walk read from the remote; None when it read none, and a reader takes the
    cache's object, which a restore of the row reads: the listing file beside the producer's lock
    is an older lock's, which the restore replaces."""


type ResolvedListingLookup = Callable[[ArtifactIdentity, str], WalkListing | None]
"""Look up, by directory identity and hash, the run-cache walk's listing of a directory whose
producer it resolved from a row (``WalkListing``); None for a producer no row resolved, whose
listing is read as without the walk."""


def listed_file_hashes(  # noqa: PLR0913 - one value per place a listing can come from
    outputs: Mapping[ArtifactIdentity, HashInfo],
    locks: Mapping[str, LockData | None],
    deps: Iterable[types.ArtifactRef],
    stages_dirs: Mapping[str, pathlib.Path],
    cache_dir: pathlib.Path | None,
    unreadable: dict[ArtifactIdentity, str] | None = None,
    *,
    resolved: ResolvedListingLookup | None = None,
    read: ReadListings | None = None,
    published: cache.Published,
    view: state_dir_mod.View,
) -> dict[ArtifactIdentity, HashInfo]:
    """The hash of each dependency in ``deps`` on one file of a directory output, by the
    directory's record in ``outputs``, its producer's decided result
    (``decision_inputs.Producers``), whose lock, if one gave it, ``locks`` holds by stage.

    The file's hash is in the directory's listing: for a producer whose lock the walk
    synthesized from a row, from ``resolved`` (``WalkListing``): the walk's listing, else the
    cache's object, as a restore of the row reads it, never the committed listing file of the
    producer's older lock. For any other producer, its committed listing file beside its current
    lock (``lock.current_stages_dir`` of its configured directory in ``stages_dirs``), read
    through ``view``, as are both stages directories, else the cache's object. The cache is read
    as the run's downloads leave it (``published``; the run's is empty): where it lacks the
    object, the listing a row's read downloaded stands in for it, past a committed file that is
    missing or refused alike, as in the run (``listing.read``). A listing the walk read is
    checked against the record as the run's read of the cache object checks it
    (``listing.read_downloaded``). A listing is read only for a dependency on one of
    its directory's files, once per directory, so a fresh clone needs no pull; ``read``, when
    given, keeps each listing read, so a caller that asks for many stages reads each one once, as
    the run's record of its producers does (``decision_inputs.Producers``). If the listing is
    missing or its committed file cannot be used (``listing.read``), the files are left to be
    hashed on disk. For an unusable listing, ``unreadable`` receives the reason for each
    dependency on it. Hash, count and size refusals name the run-cache row for a producer a row
    resolved, its lock otherwise. It is the consumer's problem, not every stage's.
    """
    hashes = dict[ArtifactIdentity, HashInfo]()
    wanted = dict[ArtifactIdentity, set[ArtifactIdentity]]()
    for ref in deps:
        if ref.directory is not None:
            wanted.setdefault(ref.directory, set[ArtifactIdentity]()).add(ref.identity)
    for directory, files in wanted.items():
        record = outputs.get(directory)
        if record is None or not types.is_dir_hash(record) or directory.producer not in stages_dirs:
            continue
        walked = None if resolved is None else resolved(directory, record["hash"])
        # None, the cache's object, for a producer a row resolved: what its restore reads
        committed: pathlib.Path | None = None
        recorded_by = listing.RUN_CACHE_ROW_RECORDS
        if walked is None:
            committed = listing.output_listing_path(
                lock.current_stages_dir(stages_dirs[directory.producer], directory.producer, view),
                directory,
            )
            recorded_by = listing.LOCK_OR_PVT_RECORDS
            producer_lock = locks.get(directory.producer)
            if producer_lock is not None:
                committed = lock.committed_listing(producer_lock, committed)
        try:
            if walked is not None and walked.members is not None:
                assert cache_dir is not None, "the walk reads a row's listings into a cache"
                found = listing.read_downloaded(
                    walked.members, record, cache_dir, recorded_by=recorded_by
                )
            else:
                found = _read_listing(
                    committed,
                    record,
                    cache_dir,
                    read,
                    recorded_by=recorded_by,
                    published=published,
                    view=view,
                )
        except exceptions.CorruptListingError as e:
            found = e
        if isinstance(found, exceptions.ListingMissingError):
            continue
        if isinstance(found, exceptions.CorruptListingError):
            if unreadable is not None:
                unreadable.update(dict.fromkeys(files, str(found)))
            continue
        for entry in found["files"]:
            file_identity = types.directory_file_identity(directory, entry["relpath"])
            if file_identity in files:
                hashes[file_identity] = types.FileHash(hash=entry["hash"], isexec=entry["isexec"])
    return hashes


def _read_listing(  # noqa: PLR0913 - the listing's places beside the reads kept
    committed: pathlib.Path | None,
    record: types.DirHash,
    cache_dir: pathlib.Path | None,
    read: ReadListings | None,
    *,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    published: cache.Published,
    view: state_dir_mod.View,
) -> listing.DirListing | exceptions.ListingMissingError | exceptions.CorruptListingError:
    """The listing or its read error (``listing.read`` with ``published``, the committed file
    read through ``view``), reused from ``read`` when present: the first read's answer stands, as
    the run's record of a listing it read does. Hash, count and size refusals name
    ``recorded_by``."""
    key = (committed, record["hash"], recorded_by)
    if read is not None and key in read:
        return read[key]
    try:
        members: (
            listing.DirListing | exceptions.ListingMissingError | exceptions.CorruptListingError
        ) = listing.read(
            committed, record, cache_dir, view=view, recorded_by=recorded_by, published=published
        )
    except (exceptions.ListingMissingError, exceptions.CorruptListingError) as e:
        members = e
    if read is not None:
        read[key] = members
    return members


def _to_identity_keyed(str_hashes: dict[str, HashInfo]) -> dict[ArtifactIdentity, HashInfo]:
    return {identity_from_key(k): v for k, v in str_hashes.items()}


def _find_tracked_ancestor(dep: Path, tracked_trie: pygtrie.Trie[str]) -> Path | None:
    """Find the tracked path that contains dep (exact match or ancestor)."""
    dep_key = dep.parts

    # Exact match
    if dep_key in tracked_trie:
        return pathlib.Path(tracked_trie[dep_key])

    # Dependency is inside a tracked directory
    prefix_item = tracked_trie.shortest_prefix(dep_key)
    if prefix_item is not None and prefix_item.value is not None:
        return pathlib.Path(prefix_item.value)

    return None


def find_tracked_hash(  # noqa: PLR0913 - the listing's places beside the tracked paths
    dep: Path,
    tracked_files: Mapping[str, track.PvtData],
    tracked_trie: pygtrie.Trie[str],
    cache_dir: pathlib.Path | None,
    *,
    published: cache.Published,
    view: state_dir_mod.View,
    restored: RestoredTracked | None,
) -> HashInfo | None:
    """Find hash for dep from tracked files data.

    Returns HashInfo if dep is tracked (exact match, or a file or directory inside a tracked
    directory, found in its listing: ``_tracked_listing``, with ``published``, ``view`` and
    ``restored``), None otherwise. ``tracked_trie`` keys each path of ``tracked_files`` by its
    ``Path.parts``. A missing dependency's explanation takes its hash from here
    (``dependency_hashes``).
    """
    tracked_path = _find_tracked_ancestor(dep, tracked_trie)
    if not tracked_path:
        return None

    pvt_data = tracked_files[str(tracked_path)]

    # Exact match - use top-level hash
    if dep == tracked_path:
        return track.pvt_to_hash_info(pvt_data)

    # Nested path - find in the directory's listing
    if "nfiles" not in pvt_data:
        return None  # Single file .pvt can't contain nested paths
    try:
        members = _tracked_listing(
            tracked_path, pvt_data, cache_dir, published=published, view=view, restored=restored
        )
    except exceptions.ListingMissingError:
        return None
    return _listed_hash(members, dep.relative_to(tracked_path).as_posix())


def restored_hash(dep: Path, restored: RestoredTracked) -> HashInfo | None:
    """The hash ``dep`` has once the restore writes the path of ``restored`` that is it, else
    the outermost one that holds it, by either form of that path (``RestoredTracked.at``): the
    path's ``.pvt`` hash, or that of ``dep``'s entry in the listing its restore read
    (``RestoredTracked.listings``). None where no such path is or holds ``dep``, and where that
    listing holds no entry for it."""
    key = dep.parts
    if key not in restored.at:
        step = restored.at.shortest_prefix(key)
        if step is None or not step.is_set:
            return None
        key = step.key
    path = restored.at[key]
    pvt_data = restored.files[path]
    if key == dep.parts:
        return track.pvt_to_hash_info(pvt_data)
    if "nfiles" not in pvt_data:
        return None
    return _listed_hash(restored.listings[path], "/".join(dep.parts[len(key) :]))


def _tracked_listing(  # noqa: PLR0913 - the listing's places beside the tracked directory
    tracked_path: Path,
    pvt_data: track.PvtData,
    cache_dir: pathlib.Path | None,
    *,
    published: cache.Published,
    view: state_dir_mod.View,
    restored: RestoredTracked | None,
) -> listing.DirListing:
    """The listing of tracked directory ``tracked_path``, whose ``.pvt`` holds ``pvt_data``, as
    the run's start reads it at step 4: for one ``restored`` brings back, the listing its restore
    read there (``RestoredTracked.listings``), which the run reads no more; else its ``.pvt`` and
    listing read through ``view``, a prediction's view of the workspace as the start finds it
    once step 4 ran (``decision_inputs.TrackedFiles.start``), never as the run's removals before
    a stage leave it, and the cache as the run's downloads leave it (``track.tracked_members``,
    with ``published``). Raises ``ListingMissingError`` or ``CorruptListingError``."""
    if restored is not None and str(tracked_path) in restored.files:
        return restored.listings[str(tracked_path)]
    return track.tracked_members(tracked_path, pvt_data, cache_dir, published=published, view=view)


def _listed_hash(members: listing.DirListing, relpath: str) -> HashInfo | None:
    """The hash of the file or directory at ``relpath`` inside the directory ``members`` lists,
    as hashing it once restored from that listing gives it; None for one it does not hold."""
    for entry in members["files"]:
        if entry["relpath"] == relpath:
            return types.FileHash(hash=entry["hash"], isexec=entry["isexec"])
    directory = _sub_listing(members, relpath)
    if directory is None:
        return None
    return listing.record_of(directory, listing.encode(directory))


def _sub_listing(members: listing.DirListing, relpath: str) -> listing.DirListing | None:
    """The listing of the directory ``relpath`` inside the directory that ``members`` lists, as
    hashing it on disk once restored lists it; None when ``members`` holds no such directory."""
    prefix = f"{relpath}/"
    files = list[types.DirManifestEntry]()
    for entry in members["files"]:
        if entry["relpath"].startswith(prefix):
            member = entry.copy()
            member["relpath"] = entry["relpath"].removeprefix(prefix)
            files.append(member)
    empty_dirs = [
        path.removeprefix(prefix) for path in members["empty_dirs"] if path.startswith(prefix)
    ]
    if not files and not empty_dirs and relpath not in members["empty_dirs"]:
        return None
    return listing.DirListing(files=files, empty_dirs=empty_dirs)


def tracked_directory_listing(  # noqa: PLR0913 - the listing's places beside the tracked paths
    dep: Path,
    tracked_files: Mapping[str, track.PvtData],
    tracked_trie: pygtrie.Trie[str],
    cache_dir: pathlib.Path | None,
    published: cache.Published,
    view: state_dir_mod.View,
    restored: RestoredTracked | None,
) -> listing.DirListing:
    """The listing of directory ``dep``, a tracked directory or one inside it, which
    ``find_tracked_hash`` gave a directory hash, from the tracked directory's listing as
    ``find_tracked_hash`` takes it (``_tracked_listing``, with ``published``, ``view`` and
    ``restored``). Raises ``ListingMissingError`` or ``CorruptListingError`` when the tracked
    directory's listing cannot be read."""
    tracked_path = _find_tracked_ancestor(dep, tracked_trie)
    assert tracked_path is not None, "find_tracked_hash found the tracked directory"
    members = _tracked_listing(
        tracked_path,
        tracked_files[str(tracked_path)],
        cache_dir,
        published=published,
        view=view,
        restored=restored,
    )
    if dep == tracked_path:
        return members
    directory = _sub_listing(members, dep.relative_to(tracked_path).as_posix())
    assert directory is not None, "find_tracked_hash found the directory in the listing"
    return directory


class RestoredTracked(NamedTuple):
    """The missing tracked paths that a ``--checkout-missing`` restore brings back, as a
    prediction that restores nothing hashes a directory holding one (``dependency_hashes``)."""

    files: Mapping[str, track.PvtData]
    """Each such path, with its ``.pvt`` data
    (``executor.tracked_restore.RestorableTracked.files``)."""
    listings: Mapping[str, listing.DirListing]
    """Each directory of ``files``, with the listing its restore read at the run's start, before
    any other write of the run (``executor.tracked_restore.RestorableTracked.listings``): the
    run reads it no more, so neither does a prediction."""
    written: pygtrie.Trie[str]
    """Each such path that a directory holding it lists once it is restored, keyed by the parts
    of where the restore writes it, its directory resolved, then its name: the hash of a
    directory follows no symlink below it (``cache.walk_artifact_members``), so it lists a
    restored path whose real location lies inside its own. A path the restore makes a symlink
    to the cache's whole tree (``RestorableTracked.linked``) is not here: that hash leaves a
    symlinked directory out."""
    at: pygtrie.Trie[str]
    """Each such path, keyed by the parts of both its forms (``path_forms.forms_trie``): a
    dependency that is one or lies inside one takes its hash from the restore, whatever stands
    in its place on disk, which a restore outside leave-out mode replaces."""

    @classmethod
    def of(
        cls, restorable: tracked_restore.RestorableTracked, view: state_dir_mod.View
    ) -> RestoredTracked:
        """The paths of ``restorable``, of which the restore links those of its ``linked`` as
        the cache's whole tree, each resolved through ``view``, the workspace as the restores
        leave it."""
        return cls(
            restorable.files,
            restorable.listings,
            path_forms.parts_trie(
                (view.resolve(pathlib.Path(path).parent) / pathlib.Path(path).name, path)
                for path in restorable.files
                if path not in restorable.linked
            ),
            path_forms.forms_trie(view, restorable.files),
        )


def _keeps_every_member(relpath: str, is_dir: bool) -> bool:
    """The ``ignore.MemberFilter`` that leaves out no member."""
    del relpath, is_dir
    return False


def _restored_members(
    ref: types.ArtifactRef,
    store: store_mod.WorkspaceStore,
    members: listing.DirListing,
    restored: RestoredTracked,
    view: state_dir_mod.View,
) -> listing.DirListing | None:
    """The listing of directory dependency ``ref``, which lists ``members``, once the restore
    writes each path of ``restored`` that the directory holds, the directory resolved through
    ``view``: a file at its ``.pvt``'s hash, size and executable bit, a directory with the files
    and empty directories of the listing its restore read (``RestoredTracked.listings``). None
    for a directory that holds none."""
    root = view.resolve(store.checkout(ref)).parts
    if not restored.written.has_subtrie(root):
        return None
    files = list(members["files"])
    empty_dirs = list(members["empty_dirs"])
    for parts in restored.written.keys(prefix=root):
        relpath = "/".join(parts[len(root) :])
        path = restored.written[parts]
        pvt_data = restored.files[path]
        record = track.pvt_to_hash_info(pvt_data)
        if "nfiles" not in record:
            files.append(
                types.DirManifestEntry(
                    relpath=relpath,
                    hash=record["hash"],
                    size=pvt_data["size"],
                    # A .pvt without the bit restores the file without it
                    isexec=record["isexec"] or False,
                )
            )
            continue
        tracked = restored.listings[path]
        files.extend(
            types.DirManifestEntry(
                relpath=f"{relpath}/{entry['relpath']}",
                hash=entry["hash"],
                size=entry["size"],
                isexec=entry["isexec"],
            )
            for entry in tracked["files"]
        )
        # The directory itself, and its empty directories: the listing below names the
        # deepest empty ones (``cache.filter_listing``)
        empty_dirs += [relpath, *(f"{relpath}/{empty}" for empty in tracked["empty_dirs"])]
    return listing.DirListing(files=files, empty_dirs=empty_dirs)


def _listed_input_hash(
    ref: types.ArtifactRef, store: store_mod.WorkspaceStore, members: listing.DirListing
) -> HashInfo:
    """The hash ``store.hash_artifact`` gives directory dependency ``ref`` holding the tree
    ``members`` lists: what ``.pivotignore`` leaves of it (``store.recorded_input_hash``)."""
    whole = cache.filter_listing(members, _keeps_every_member)["record"]
    return store.recorded_input_hash(ref, whole, lambda: members)


class DependencyHashes(NamedTuple):
    """A stage's dependencies as ``dependency_hashes`` found them."""

    hashes: dict[ArtifactIdentity, HashInfo]
    """The hash of each dependency that has one, by identity."""
    missing: list[str]
    """The key of each dependency that exists nowhere and that no tracked file gives a hash."""
    unreadable: list[str]
    """Each dependency that cannot be read, named with why (``stage_files.hash_dependencies``)."""


def dependency_hashes(  # noqa: PLR0913 - one value per source a dependency's hash can come from
    deps: dict[str, types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None,
    *,
    known: Mapping[ArtifactIdentity, HashInfo],
    recorded: Mapping[ArtifactIdentity, HashInfo] | None,
    allow_missing: bool,
    tracked_files: dict[str, track.PvtData] | None,
    tracked_trie: pygtrie.Trie[str] | None,
    restored: RestoredTracked | None,
    tracked_view: state_dir_mod.View,
    view: state_dir_mod.View,
    file_hash_entries: list[FileHashEntry] | None,
    hashed_dirs: dict[str, listing.HashedDirectory] | None,
    published: cache.Published,
) -> DependencyHashes:
    """The hash of each of a stage's dependencies, as a stage's decision takes them
    (``decision_inputs.Observer``), in the run and in the prediction walk: ``known``'s for a
    dependency it holds, the disk's for every
    other (``stage_files.hash_dependencies``, with ``state_db``), and, for one
    missing on disk, the ``.pvt`` hash of the tracked file of ``tracked_files`` that tracks it,
    a tracked directory's listing read through ``tracked_view``, the workspace as the run's start
    finds it once its step 4 ran (``find_tracked_hash``), else, with ``allow_missing``, the hash
    ``recorded`` (the stage's lock, None for none) holds.
    With ``restored``, the paths a ``--checkout-missing`` restore brings back, a directory on
    disk that holds one takes the hash it has once they are restored (``_restored_members``);
    ``tracked_files`` then holds them too, so a dependency that is one of them or lies inside one
    takes its ``.pvt``'s hash, whatever stands in its place on disk (``RestoredTracked.at``), and
    a restored directory's listing is the one its restore read (``RestoredTracked.listings``).
    ``view`` reads the workspace as the run's writes before the stage leave it (a prediction's;
    the run's is the disk): a dependency whose resolution they remove is missing
    (``View.removed``), and a directory is hashed leaving out, unread, each entry they remove
    there (``View.skipped``, ``stage_files.hash_dependencies``); the restore's paths, which the
    run's start restores before those removals, join a directory's listing, less each the
    removals delete. A dependency's resolved form, by which it is or lies inside a restored or
    tracked path, is its resolution through ``view`` (``path_forms.forms``), so a symlink those
    writes remove leads it nowhere.
    ``file_hash_entries``, when given, receives the file-hash entry of every file read, and
    ``hashed_dirs`` each directory hashed from the disk, by hash, with its listing. The disk is
    hashed as the run's downloads leave it (``published``; the run's is empty,
    ``stage_files.hash_dependencies``)."""
    pending_deps = {name: ref for name, ref in deps.items() if ref.identity not in known}
    restoring = (
        set[str]()
        if restored is None
        else {
            name
            for name, ref in pending_deps.items()
            if path_forms.enclosing(
                restored.at, *path_forms.forms(view, project.normalize_path(store.checkout(ref)))
            )
            is not None
        }
    )
    deleted = [
        name
        for name, ref in pending_deps.items()
        if name not in restoring and view.removed(project.normalize_path(store.checkout(ref)))
    ]
    # Each directory hashed from the disk whose listing the restore changes
    rewritten = (
        None
        if restored is None
        else dict[str, listing.HashedDirectory]()
        if hashed_dirs is None
        else hashed_dirs
    )
    str_hashes, missing_deps, unreadable_deps, dep_entries = stage_files.hash_dependencies(
        {
            name: ref
            for name, ref in pending_deps.items()
            if name not in restoring and name not in deleted
        },
        store,
        state_db,
        hashed_dirs=hashed_dirs if rewritten is None else rewritten,
        published=published,
        view=view,
    )
    missing_deps += [
        types.identity_key(pending_deps[name].identity) for name in [*restoring, *deleted]
    ]
    if file_hash_entries is not None:
        file_hash_entries.extend(dep_entries)
    dep_hashes = _to_identity_keyed(str_hashes)
    if restored is not None and rewritten is not None:
        for ref in pending_deps.values():
            on_disk = dep_hashes.get(ref.identity)
            if on_disk is None or not types.is_dir_hash(on_disk):
                continue
            members = rewritten[on_disk["hash"]]["listing"]
            after = _restored_members(ref, store, members, restored, view)
            skipped = None if after is None else view.skipped(store.checkout(ref))
            if after is not None and skipped is not None:
                after = cache.filter_listing(after, skipped)["listing"]
            if after is not None:
                dep_hashes[ref.identity] = _listed_input_hash(ref, store, after)
    for ref in deps.values():
        if ref.identity in known:
            dep_hashes[ref.identity] = known[ref.identity]

    if allow_missing or tracked_files is not None:
        unresolved = list[str]()
        for dep_key in missing_deps:
            ref = next(ref for ref in deps.values() if types.identity_key(ref.identity) == dep_key)
            tracked_hash = None
            if tracked_files is not None and tracked_trie is not None:
                # By its path, else through the symlinks on it as ``view`` resolves them
                # (``storage.path_forms``), as the dependency check counts the restored path
                # present (``engine.graph.get_runnable_stages``' ``restored_tracked``)
                dep_path = project.normalize_path(store.checkout(ref))
                for form in path_forms.forms(view, dep_path):
                    tracked_hash = find_tracked_hash(
                        form,
                        tracked_files,
                        tracked_trie,
                        store.cache_dir,
                        published=published,
                        view=tracked_view,
                        restored=restored,
                    )
                    if tracked_hash is not None:
                        dep_path = form
                        break
                if tracked_hash is not None and types.is_dir_hash(tracked_hash):
                    # A .pvt keeps every file; the dependency hash leaves out what
                    # .pivotignore names, as hashing the restored input would, and the filtered
                    # hash comes from the directory's whole listing.
                    with contextlib.suppress(
                        exceptions.ListingMissingError, exceptions.CorruptListingError
                    ):
                        # Without a readable listing the .pvt's whole hash stands, as
                        # 0.6.0 compares it: at worst the stage reads stale. The lock's own
                        # hash would compare with itself and call a changed input unchanged.
                        tracked_hash = store.recorded_input_hash(
                            ref,
                            tracked_hash,
                            functools.partial(
                                tracked_directory_listing,
                                dep_path,
                                tracked_files,
                                tracked_trie,
                                store.cache_dir,
                                published,
                                tracked_view,
                                restored,
                            ),
                        )
            if tracked_hash is None and allow_missing and recorded is not None:
                tracked_hash = recorded.get(ref.identity)
            if tracked_hash is None:
                unresolved.append(dep_key)
            else:
                dep_hashes[ref.identity] = tracked_hash
        missing_deps = unresolved
    return DependencyHashes(dep_hashes, missing_deps, unreadable_deps)
