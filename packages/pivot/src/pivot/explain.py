from __future__ import annotations

import contextlib
import functools
import pathlib
from typing import TYPE_CHECKING, NamedTuple

from pivot import exceptions, parameters, project, reads, registry, skip, types
from pivot.executor import worker
from pivot.storage import cache, listing, lock, path_forms, state, track
from pivot.storage import store as store_mod
from pivot.types import (
    ArtifactIdentity,
    FileHashEntry,
    HashInfo,
    LockData,
    UnavailableReads,
    identity_from_key,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from pathlib import Path

    import pygtrie

    from pivot.remote import run_cache
    from pivot.storage import ownership

OUTPUTS_MISSING_REASON = "Outputs missing from cache"
"""Reason for a stage whose lock is current but whose cacheable outputs are absent locally.

It is never used when the only unavailable outputs are metrics, which are not cached. The
explanation's ``recovery`` is ``Recovery.PULL_OUTPUTS`` only when ``pivot pull`` restores every
output the stage lacks (``skip.decide``): beside an edited metric, the stage still runs.
"""


def _unavailable_outputs_reason(
    store: store_mod.WorkspaceStore, unavailable: list[types.ArtifactRef]
) -> str:
    """Say why a stage whose lock is current must still run to regenerate ``unavailable``."""
    if any(ref.tag is not types.ArtifactTag.METRIC for ref in unavailable):
        return OUTPUTS_MISSING_REASON
    changed = list[str]()
    missing = list[str]()
    for ref in unavailable:
        key = types.identity_key(ref.identity)
        (changed if store.resolve_display_path(ref).exists() else missing).append(key)
    reasons = list[str]()
    if changed:
        reasons.append(f"Metric output changed: {', '.join(changed)}")
    if missing:
        reasons.append(f"Metric output missing: {', '.join(missing)}")
    return "; ".join(reasons)


def read_locks(
    stage_names: Iterable[str],
    all_stages: dict[str, registry.RegistryStageInfo],
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    *,
    failed: dict[str, Exception] | None = None,
) -> dict[str, LockData | None]:
    """Read each named stage's lock once; None for a stage that has not run. ``cache_dir``
    receives the listings a lock an older pivot wrote holds (``StageLock.read``).

    With ``failed``, a stage whose lock cannot be read is put there with the error, and read as
    having no lock: a run fails that stage alone, since each stage's settle reads its own lock.
    Without it the error is raised."""
    locks = dict[str, LockData | None]()
    for stage_name in stage_names:
        stage_lock = lock.StageLock(
            stage_name, stages_dir(all_stages[stage_name], default_state_dir)
        )
        if failed is None:
            locks[stage_name] = stage_lock.read(cache_dir=cache_dir)
            continue
        try:
            locks[stage_name] = stage_lock.read(cache_dir=cache_dir)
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


def _current_stage_lock(stage_name: str, state_dir: pathlib.Path) -> lock.StageLock:
    """A ``StageLock`` on the stages directory of the stage's current lock in ``state_dir`` or
    the project's other state directory (``lock.current_stages_dir``), for a caller that read
    the lock already: its ``path``, listings and restart proof are those of that lock."""
    return lock.StageLock(
        stage_name, lock.current_stages_dir(lock.get_stages_dir(state_dir), stage_name)
    )


def producer_output_hashes(
    locks: Mapping[str, LockData | None],
    deps: Iterable[types.ArtifactRef],
    stages_dirs: Mapping[str, pathlib.Path],
    cache_dir: pathlib.Path | None,
    unreadable: dict[ArtifactIdentity, str] | None = None,
) -> dict[ArtifactIdentity, HashInfo]:
    """Merge the locked output hashes of already-read producer locks (by stage name)
    (``merged_output_hashes``), with the hash of each dependency in ``deps`` on one file of a
    directory output (``listed_file_hashes``)."""
    hashes = merged_output_hashes(locks.values())
    hashes.update(listed_file_hashes(hashes, locks, deps, stages_dirs, cache_dir, unreadable))
    return hashes


def merged_output_hashes(
    locks: Iterable[LockData | None],
) -> dict[ArtifactIdentity, HashInfo]:
    """The output hashes of each of ``locks`` (None: a stage that has not run), merged: each
    identity names its own stage, so no two locks hold one."""
    hashes = dict[ArtifactIdentity, HashInfo]()
    for lock_data in locks:
        if lock_data is not None:
            hashes.update(lock_data["output_hashes"])
    return hashes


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
) -> dict[ArtifactIdentity, HashInfo]:
    """The hash of each dependency in ``deps`` on one file of a directory output, by the
    directory's record in ``outputs`` (its producer's lock in ``locks``, merged by
    ``merged_output_hashes``).

    The file's hash is in the directory's listing: for a producer whose lock the walk
    synthesized from a row, from ``resolved`` (``WalkListing``): the walk's listing, else the
    cache's object, as a restore of the row reads it, never the committed listing file of the
    producer's older lock. For any other producer, its committed listing file beside its current
    lock (``lock.current_stages_dir`` of its configured directory in ``stages_dirs``), else the
    cache's object. A listing is read only for a dependency on one of its directory's files,
    once per directory, so a fresh clone needs no pull; ``read``, when given, keeps each listing
    read, so a caller that asks for many stages reads each one once. If the listing is missing
    or its committed file cannot be used (``listing.read``), the files are left to be hashed on
    disk. For an unusable listing, ``unreadable`` receives the reason for each dependency on it.
    Hash, count and size refusals name the run-cache row for a producer a row resolved, its lock
    otherwise. It is the consumer's problem, not every stage's.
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
        members = None if walked is None else walked.members
        if members is None:
            # None, the cache's object, for a producer a row resolved: what its restore reads
            committed: pathlib.Path | None = None
            recorded_by = listing.RUN_CACHE_ROW_RECORDS
            if walked is None:
                committed = listing.output_listing_path(
                    lock.current_stages_dir(stages_dirs[directory.producer], directory.producer),
                    directory,
                )
                recorded_by = listing.LOCK_OR_PVT_RECORDS
                producer_lock = locks.get(directory.producer)
                if producer_lock is not None:
                    committed = lock.committed_listing(producer_lock, committed)
            found = _read_listing(committed, record, cache_dir, read, recorded_by=recorded_by)
            if isinstance(found, exceptions.ListingMissingError):
                continue
            if isinstance(found, exceptions.CorruptListingError):
                if unreadable is not None:
                    unreadable.update(dict.fromkeys(files, str(found)))
                continue
            members = found
        for entry in members["files"]:
            file_identity = types.directory_file_identity(directory, entry["relpath"])
            if file_identity in files:
                hashes[file_identity] = types.FileHash(hash=entry["hash"], isexec=entry["isexec"])
    return hashes


def _read_listing(
    committed: pathlib.Path | None,
    record: types.DirHash,
    cache_dir: pathlib.Path | None,
    read: ReadListings | None,
    *,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
) -> listing.DirListing | exceptions.ListingMissingError | exceptions.CorruptListingError:
    """The listing or its read error, reused from ``read`` when present. Hash, count and size
    refusals name ``recorded_by`` (``listing.read``)."""
    key = (committed, record["hash"], recorded_by)
    if read is not None and key in read:
        return read[key]
    try:
        members: (
            listing.DirListing | exceptions.ListingMissingError | exceptions.CorruptListingError
        ) = listing.read(committed, record, cache_dir, recorded_by=recorded_by)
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


def find_tracked_hash(
    dep: Path,
    tracked_files: Mapping[str, track.PvtData],
    tracked_trie: pygtrie.Trie[str],
    cache_dir: pathlib.Path | None,
) -> HashInfo | None:
    """Find hash for dep from tracked files data.

    Returns HashInfo if dep is tracked (exact match, or a file or directory inside a tracked
    directory, found in its listing), None otherwise. ``tracked_trie`` keys each path of
    ``tracked_files`` by its ``Path.parts``. A missing dependency's explanation takes its hash
    from here (``dependency_hashes``).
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
        members = track.tracked_members(tracked_path, pvt_data, cache_dir)
    except exceptions.ListingMissingError:
        return None

    relpath = dep.relative_to(tracked_path).as_posix()
    for entry in members["files"]:
        if entry["relpath"] == relpath:
            return types.FileHash(hash=entry["hash"], isexec=entry["isexec"])

    directory = _sub_listing(members, relpath)
    if directory is None:
        return None  # Path not found in the listing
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


def tracked_directory_listing(
    dep: Path,
    tracked_files: Mapping[str, track.PvtData],
    tracked_trie: pygtrie.Trie[str],
    cache_dir: pathlib.Path | None,
) -> listing.DirListing:
    """The listing of directory ``dep``, a tracked directory or one inside it, which
    ``find_tracked_hash`` gave a directory hash. Raises ``ListingMissingError`` or
    ``CorruptListingError`` when the tracked directory's listing cannot be read."""
    tracked_path = _find_tracked_ancestor(dep, tracked_trie)
    assert tracked_path is not None, "find_tracked_hash found the tracked directory"
    members = track.tracked_members(tracked_path, tracked_files[str(tracked_path)], cache_dir)
    if dep == tracked_path:
        return members
    directory = _sub_listing(members, dep.relative_to(tracked_path).as_posix())
    assert directory is not None, "find_tracked_hash found the directory in the listing"
    return directory


class RestoredTracked(NamedTuple):
    """The missing tracked paths that a ``--checkout-missing`` restore brings back, as a
    prediction that restores nothing hashes a directory holding one (``dependency_hashes``)."""

    files: Mapping[str, track.PvtData]
    """Each such path, with its ``.pvt`` data (``executor.core.MissingTrackedFiles.restorable``)."""
    written: pygtrie.Trie[str]
    """Each such path that a directory holding it lists once it is restored, keyed by the parts
    of where the restore writes it, its directory resolved, then its name: the hash of a
    directory follows no symlink below it (``cache.walk_artifact_members``), so it lists a
    restored path whose real location lies inside its own. A path the restore makes a symlink
    to the cache's whole tree (``MissingTrackedFiles.linked``) is not here: that hash leaves a
    symlinked directory out."""
    at: pygtrie.Trie[str]
    """Each such path, keyed by the parts of both its forms (``path_forms.forms_trie``): a
    dependency that is one or lies inside one takes its hash from the restore, whatever stands
    in its place on disk, which a restore outside leave-out mode replaces."""

    @classmethod
    def of(
        cls, restorable: Mapping[str, track.PvtData], linked: Collection[str]
    ) -> RestoredTracked:
        """The paths of ``restorable`` (``MissingTrackedFiles.restorable``), of which the restore
        links those of ``linked`` as the cache's whole tree (``MissingTrackedFiles.linked``)."""
        return cls(
            restorable,
            path_forms.parts_trie(
                (path_forms.resolved(pathlib.Path(path).parent) / pathlib.Path(path).name, path)
                for path in restorable
                if path not in linked
            ),
            path_forms.forms_trie(restorable),
        )


def _keeps_every_member(relpath: str, is_dir: bool) -> bool:
    """The ``ignore.MemberFilter`` that leaves out no member."""
    del relpath, is_dir
    return False


def _restored_directory_hash(
    ref: types.ArtifactRef,
    store: store_mod.WorkspaceStore,
    hashed: listing.HashedDirectory,
    restored: RestoredTracked,
) -> HashInfo | None:
    """The hash ``store.hash_artifact`` gives directory dependency ``ref``, which it hashed from
    the disk as ``hashed``, once the restore writes each path of ``restored`` that the
    directory holds: a file at its ``.pvt``'s hash, size and executable bit, a directory with
    its listing's files and empty directories. None for a directory that holds none."""
    root = path_forms.resolved(store.checkout(ref)).parts
    if not restored.written.has_subtrie(root):
        return None
    files = list(hashed["listing"]["files"])
    empty_dirs = list(hashed["listing"]["empty_dirs"])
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
        members = track.tracked_members(pathlib.Path(path), pvt_data, store.cache_dir)
        files.extend(
            types.DirManifestEntry(
                relpath=f"{relpath}/{entry['relpath']}",
                hash=entry["hash"],
                size=entry["size"],
                isexec=entry["isexec"],
            )
            for entry in members["files"]
        )
        # The directory itself, and its empty directories: the listing below names the
        # deepest empty ones (``cache.filter_listing``)
        empty_dirs += [relpath, *(f"{relpath}/{empty}" for empty in members["empty_dirs"])]
    merged = listing.DirListing(files=files, empty_dirs=empty_dirs)
    whole = cache.filter_listing(merged, _keeps_every_member)["record"]
    return store.recorded_input_hash(ref, whole, lambda: merged)


class DependencyHashes(NamedTuple):
    """A stage's dependencies as ``dependency_hashes`` found them."""

    hashes: dict[ArtifactIdentity, HashInfo]
    """The hash of each dependency that has one, by identity."""
    missing: list[str]
    """The key of each dependency that exists nowhere and that no tracked file gives a hash."""
    unreadable: list[str]
    """Each dependency that cannot be read, named with why (``worker.hash_dependencies``)."""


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
    file_hash_entries: list[FileHashEntry] | None,
    hashed_dirs: dict[str, listing.HashedDirectory] | None,
) -> DependencyHashes:
    """The hash of each of a stage's dependencies, as its explanation takes them
    (``WorkspaceObserver``) and the run-cache walk keys its row by them
    (``status.walk_run_cache``): ``known``'s for a dependency it holds, the disk's for every
    other (``worker.hash_dependencies``, with ``state_db``), and, for one
    missing on disk, the ``.pvt`` hash of the tracked file of ``tracked_files`` that tracks it,
    else, with ``allow_missing``, the hash ``recorded`` (the stage's lock, None for none) holds.
    With ``restored``, the paths a ``--checkout-missing`` restore brings back, a directory on
    disk that holds one takes the hash it has once they are restored
    (``_restored_directory_hash``); ``tracked_files`` then holds them too, so a dependency that
    is one of them or lies inside one takes its ``.pvt``'s hash, whatever stands in its place
    on disk (``RestoredTracked.at``).
    ``file_hash_entries``, when given, receives the file-hash entry of every file read, and
    ``hashed_dirs`` each directory hashed from the disk, by hash, with its listing."""
    pending_deps = {name: ref for name, ref in deps.items() if ref.identity not in known}
    restoring = (
        set[str]()
        if restored is None
        else {
            name
            for name, ref in pending_deps.items()
            if path_forms.enclosing(
                restored.at, *path_forms.forms(project.normalize_path(store.checkout(ref)))
            )
            is not None
        }
    )
    if hashed_dirs is None and restored is not None:
        hashed_dirs = dict[str, listing.HashedDirectory]()
    str_hashes, missing_deps, unreadable_deps, dep_entries = worker.hash_dependencies(
        {name: ref for name, ref in pending_deps.items() if name not in restoring},
        store,
        state_db,
        hashed_dirs=hashed_dirs,
    )
    missing_deps += [types.identity_key(pending_deps[name].identity) for name in restoring]
    if file_hash_entries is not None:
        file_hash_entries.extend(dep_entries)
    dep_hashes = _to_identity_keyed(str_hashes)
    if restored is not None and hashed_dirs is not None:
        for ref in pending_deps.values():
            on_disk = dep_hashes.get(ref.identity)
            if on_disk is None or not types.is_dir_hash(on_disk):
                continue
            after = _restored_directory_hash(ref, store, hashed_dirs[on_disk["hash"]], restored)
            if after is not None:
                dep_hashes[ref.identity] = after
    for ref in deps.values():
        if ref.identity in known:
            dep_hashes[ref.identity] = known[ref.identity]

    if allow_missing or tracked_files is not None:
        unresolved = list[str]()
        for dep_key in missing_deps:
            ref = next(ref for ref in deps.values() if types.identity_key(ref.identity) == dep_key)
            tracked_hash = None
            if tracked_files is not None and tracked_trie is not None:
                # By its path, else through the symlinks on it (``storage.path_forms``), as the
                # dependency check counts the restored path present
                # (``engine.graph.get_runnable_stages``' ``restored_tracked``)
                dep_path = project.normalize_path(store.checkout(ref))
                for form in path_forms.forms(dep_path):
                    tracked_hash = find_tracked_hash(
                        form, tracked_files, tracked_trie, store.cache_dir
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


class WorkspaceObserver:
    """Observe one stage's workspace, lock and run-cache rows without restoring anything."""

    def __init__(  # noqa: PLR0913 - the sources of workspace and producer observations
        self,
        store: store_mod.WorkspaceStore,
        state_db: state.StateDB | None,
        *,
        state_dir: pathlib.Path,
        project_root: pathlib.Path,
        known: Mapping[ArtifactIdentity, HashInfo] | None = None,
        lock_known: Mapping[ArtifactIdentity, HashInfo | None] | None = None,
        allow_missing: bool = False,
        tracked_files: dict[str, track.PvtData] | None = None,
        tracked_trie: pygtrie.Trie[str] | None = None,
        file_hash_entries: list[FileHashEntry] | None = None,
        unreadable_listings: Mapping[ArtifactIdentity, str] | None = None,
        restored: RestoredTracked | None = None,
        read_remote: Callable[[skip.DecisionStage, str], skip.RowFound | run_cache.RowMiss | None]
        | None = None,
        claims: ownership.StageClaims | None = None,
        hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
    ) -> None:
        self.store: store_mod.WorkspaceStore = store
        self.state_db: state.StateDB | None = state_db
        self.state_dir: pathlib.Path = state_dir
        self.project_root: pathlib.Path = project_root
        self.known: Mapping[ArtifactIdentity, HashInfo] = known if known is not None else {}
        self.lock_known: Mapping[ArtifactIdentity, HashInfo | None] = (
            lock_known if lock_known is not None else {}
        )
        self.allow_missing: bool = allow_missing
        self.tracked_files: dict[str, track.PvtData] | None = tracked_files
        self.tracked_trie: pygtrie.Trie[str] | None = tracked_trie
        self.file_hash_entries: list[FileHashEntry] | None = file_hash_entries
        self.unreadable_listings: Mapping[ArtifactIdentity, str] | None = unreadable_listings
        self.restored: RestoredTracked | None = restored
        self.read_remote: (
            Callable[[skip.DecisionStage, str], skip.RowFound | run_cache.RowMiss | None] | None
        ) = read_remote
        self.claims: ownership.StageClaims | None = claims
        # Receives each directory dependency hashed from the disk, by hash, with its listing
        self.hashed_dirs: dict[str, listing.HashedDirectory] | None = hashed_dirs
        self._dep_hashes: dict[ArtifactIdentity, HashInfo] = {}

    def dependency_hashes(
        self, stage: skip.DecisionStage, lock_data: LockData | None, *, waiting: bool
    ) -> DependencyHashes:
        recorded = lock_data["dep_hashes"] if lock_data is not None else None
        known = dict(self.known)
        deps = stage.deps
        if waiting:
            # A producer with no lock still owns its dependency: its consumer waits rather
            # than diagnosing a missing workspace file or guessing a run key.
            deps = {
                name: ref for name, ref in stage.deps.items() if ref.identity not in self.lock_known
            }
            for identity, hash_info in self.lock_known.items():
                known.pop(identity, None)
                if hash_info is not None:
                    known[identity] = hash_info
        hashed = dependency_hashes(
            deps,
            self.store,
            self.state_db,
            known=known,
            recorded=recorded,
            allow_missing=self.allow_missing,
            tracked_files=self.tracked_files,
            tracked_trie=self.tracked_trie,
            restored=self.restored,
            file_hash_entries=self.file_hash_entries,
            hashed_dirs=self.hashed_dirs,
        )
        hashes = hashed.hashes
        if waiting:
            hashes.update(
                (ref.identity, known[ref.identity])
                for ref in stage.deps.values()
                if ref.identity in self.lock_known and ref.identity in known
            )
        self._dep_hashes = hashes
        missing = hashed.missing
        if missing and self.unreadable_listings:
            unreadable_by_key = {
                types.identity_key(identity): problem
                for identity, problem in self.unreadable_listings.items()
            }
            missing = [
                f"{key} ({unreadable_by_key[key]})" if key in unreadable_by_key else key
                for key in missing
            ]
        return DependencyHashes(hashes, missing, hashed.unreadable)

    def restart_refusal(
        self, name: str, outs: Sequence[types.ArtifactRef], lock_data: LockData
    ) -> str | None:
        return lock.current_lock_restart_reason(
            lock.get_stages_dir(self.state_dir), name, outs, lock_data
        )

    def unavailable_reads(self, lock_data: LockData) -> UnavailableReads | None:
        return reads.lock_unavailable(lock_data, self.store.cache_dir)

    def outputs(self, stage: skip.DecisionStage, lock_data: LockData) -> worker.OutputRestoreResult:
        listing_lock = (
            _current_stage_lock(stage.name, self.state_dir)
            if "older_format" not in lock_data
            and any(types.is_dir_hash(record) for record in lock_data["output_hashes"].values())
            else None
        )
        return worker.restore_outputs_to_hashes(
            self.store,
            stage.outs,
            lock_data["output_hashes"],
            self.state_db,
            state_dir=self.state_dir,
            listing_lock=listing_lock,
            restore=False,
            report_changes=True,
            file_hash_entries=self.file_hash_entries,
            recorded_by=listing.LOCK_OR_PVT_RECORDS,
        )

    def unavailable_outputs_reason(self, unavailable: list[types.ArtifactRef]) -> str:
        return _unavailable_outputs_reason(self.store, unavailable)

    def local_row(
        self, stage: skip.DecisionStage, input_hash: str
    ) -> skip.RowFound | skip.LocalRow | None:
        entry = worker.run_cache_row(self.state_db, stage.name, input_hash)
        if entry is None:
            return None
        checked = worker.try_skip_via_run_cache(
            entry,
            stage.outs,
            self.store,
            self.state_db,
            state_dir=self.state_dir,
            claims=self.claims,
            restore=False,
        )
        if checked is None:
            return skip.LocalRow.UNUSABLE
        entries = checked["file_hash_entries"]
        if self.file_hash_entries is not None:
            self.file_hash_entries.extend(entries)
        return skip.RowFound(
            source="local",
            entry=entry,
            output_hashes=checked["output_hashes"],
            reads=checked["reads"],
            lock_data=worker.restored_lock_data(
                stage.fingerprint,
                parameters.get_effective_params(stage.params_instance, stage.name, stage.overrides),
                {
                    types.identity_key(identity): hash_info
                    for identity, hash_info in self._dep_hashes.items()
                },
                checked["output_hashes"],
                checked["reads"],
                stage.outs,
                self.store,
                self.project_root,
                instance_of=stage.instance_of,
            ),
            file_hash_entries=entries,
            hit=None,
            fetched=[],
        )

    def remote_row(
        self, stage: skip.DecisionStage, run_key: str
    ) -> skip.RowFound | run_cache.RowMiss | None:
        return self.read_remote(stage, run_key) if self.read_remote is not None else None
