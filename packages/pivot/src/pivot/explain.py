from __future__ import annotations

import contextlib
import functools
import pathlib
from typing import TYPE_CHECKING, NamedTuple

from pivot import exceptions, project, registry, types
from pivot.storage import (
    cache,
    listing,
    lock,
    path_forms,
    restore_record,
    stage_files,
    state,
    track,
    workspace,
)
from pivot.storage import store as store_mod
from pivot.types import ArtifactIdentity, FileHashEntry, HashInfo, LockData, identity_from_key

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    import pygtrie

    from pivot import state_dir as state_dir_mod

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
                lock.current_stages_dir(
                    stages_dirs[directory.producer], directory.producer, view, published=published
                ),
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


class TrackedFiles(NamedTuple):
    """How a prediction's decisions count tracked files (``decision_inputs.Observer``): with
    ``allow_missing``, each of ``files`` as present with its ``.pvt``'s hash, ``trie`` keying
    their paths by ``Path.parts`` (``find_tracked_hash``); ``start``, the workspace as the run's
    start finds it once its step 4 ran (``engine.start.Start.foresight``), which no later write
    of the run reaches, through which a tracked directory's listing is read, as the start reads
    it. Every path a restore of the run writes takes its hash from the decision's view, as the
    shared hashing reads it (``state_dir.View.restored``, ``state_dir.View.writes_inside``)."""

    allow_missing: bool
    files: Mapping[str, track.PvtData] | None
    trie: pygtrie.Trie[str] | None
    start: state_dir_mod.View


UNTRACKED = TrackedFiles(allow_missing=False, files=None, trie=None, start=workspace.DISK)
"""What the run's settle and ``pivot commit`` decide with: the disk alone."""


def find_tracked_hash(
    dep: Path, tracked: TrackedFiles, cache_dir: pathlib.Path | None, *, published: cache.Published
) -> HashInfo | None:
    """The hash of ``dep`` where it is a tracked path ``tracked`` counts present
    (``TrackedFiles.files``), its ``.pvt``'s hash, or lies inside a tracked directory, its
    entry's in that directory's listing (``_tracked_listing``, read through ``tracked.start`` and
    ``published``); None otherwise. A missing dependency's explanation takes its hash from here
    (``dependency_hashes``)."""
    if tracked.files is None or tracked.trie is None:
        return None
    tracked_path = _find_tracked_ancestor(dep, tracked.trie)
    if not tracked_path:
        return None

    pvt_data = tracked.files[str(tracked_path)]

    # Exact match - use top-level hash
    if dep == tracked_path:
        return track.pvt_to_hash_info(pvt_data)

    # Nested path - find in the directory's listing
    if "nfiles" not in pvt_data:
        return None  # Single file .pvt can't contain nested paths
    try:
        members = _tracked_listing(
            tracked_path, pvt_data, cache_dir, published=published, view=tracked.start
        )
    except exceptions.ListingMissingError:
        return None
    return _listed_hash(members, dep.relative_to(tracked_path).as_posix())


def _tracked_listing(
    tracked_path: Path,
    pvt_data: track.PvtData,
    cache_dir: pathlib.Path | None,
    *,
    published: cache.Published,
    view: state_dir_mod.View,
) -> listing.DirListing:
    """The listing of tracked directory ``tracked_path``, whose ``.pvt`` holds ``pvt_data``, as
    the run's start reads it at step 4: its ``.pvt`` and listing read through ``view``, a
    prediction's view of the workspace as the start finds it once step 4 ran
    (``TrackedFiles.start``), never as the run's removals before a stage leave it, and the cache
    as the run's downloads leave it (``track.tracked_members``, with ``published``). Raises
    ``ListingMissingError`` or ``CorruptListingError``."""
    return track.tracked_members(tracked_path, pvt_data, cache_dir, published=published, view=view)


def _listed_hash(members: listing.DirListing, relpath: str) -> HashInfo | None:
    """The hash of the file or directory at ``relpath`` inside the directory ``members`` lists,
    as hashing it once restored from that listing gives it; None for one it does not hold."""
    for entry in members["files"]:
        if entry["relpath"] == relpath:
            return types.FileHash(hash=entry["hash"], isexec=entry["isexec"])
    directory = restore_record.sub_listing(members, relpath)
    if directory is None:
        return None
    return listing.record_of(directory, listing.encode(directory))


def tracked_directory_listing(
    dep: Path, tracked: TrackedFiles, cache_dir: pathlib.Path | None, published: cache.Published
) -> listing.DirListing:
    """The listing of directory ``dep``, a tracked directory or one inside it, which
    ``find_tracked_hash`` gave a directory hash, from the tracked directory's listing as
    ``find_tracked_hash`` takes it (``_tracked_listing``, with ``published`` and
    ``tracked.start``). Raises ``ListingMissingError`` or ``CorruptListingError`` when the
    tracked directory's listing cannot be read."""
    assert tracked.files is not None and tracked.trie is not None, "find_tracked_hash found it"
    tracked_path = _find_tracked_ancestor(dep, tracked.trie)
    assert tracked_path is not None, "find_tracked_hash found the tracked directory"
    members = _tracked_listing(
        tracked_path,
        tracked.files[str(tracked_path)],
        cache_dir,
        published=published,
        view=tracked.start,
    )
    if dep == tracked_path:
        return members
    directory = restore_record.sub_listing(members, dep.relative_to(tracked_path).as_posix())
    assert directory is not None, "find_tracked_hash found the directory in the listing"
    return directory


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
    tracked: TrackedFiles,
    view: state_dir_mod.View,
    file_hash_entries: list[FileHashEntry] | None,
    hashed_dirs: dict[str, listing.HashedDirectory] | None,
    published: cache.Published,
) -> DependencyHashes:
    """The hash of each of a stage's dependencies, as a stage's decision takes them
    (``decision_inputs.Observer``), in the run and in the prediction walk: ``known``'s for a
    dependency it holds; the workspace's for every other, as ``view`` reads it
    (``stage_files.hash_dependencies``, with ``state_db``): an entry a restore of the run's
    earlier writes leaves in place, and a directory holding one, hashed as that restore writes it
    (``state_dir.View.restored``, ``state_dir.View.writes_inside``: a prediction's, as those
    writes leave it; the run's disk holds what it restored), a dependency whose resolution the
    earlier writes remove missing (``View.removed``), and a directory hashed leaving out, unread,
    each entry they remove there (``View.writes_inside``). For one missing, the ``.pvt`` hash of
    the tracked file ``tracked`` counts present that tracks it, a tracked directory's listing read
    as the run's start finds it once its step 4 ran (``find_tracked_hash``), else, with
    ``tracked.allow_missing``, the hash ``recorded`` (the stage's lock, None for none) holds. A
    dependency's resolved form, by which it is or lies inside a tracked path, is its resolution
    through ``view`` (``path_forms.forms``), so a symlink those writes remove leads it nowhere.
    ``file_hash_entries``, when given, receives the file-hash entry of every file read, and
    ``hashed_dirs`` each directory hashed, by hash, with its listing. The workspace is hashed as
    the run's downloads leave the cache (``published``; the run's is empty)."""
    pending_deps = {name: ref for name, ref in deps.items() if ref.identity not in known}
    str_hashes, missing_deps, unreadable_deps, dep_entries = stage_files.hash_dependencies(
        pending_deps,
        store,
        state_db,
        hashed_dirs=hashed_dirs,
        published=published,
        view=view,
    )
    if file_hash_entries is not None:
        file_hash_entries.extend(dep_entries)
    dep_hashes = _to_identity_keyed(str_hashes)
    for ref in deps.values():
        if ref.identity in known:
            dep_hashes[ref.identity] = known[ref.identity]

    if tracked.allow_missing or tracked.files is not None:
        unresolved = list[str]()
        for dep_key in missing_deps:
            ref = next(ref for ref in deps.values() if types.identity_key(ref.identity) == dep_key)
            tracked_hash = None
            if tracked.files is not None:
                # By its path, else through the symlinks on it as ``view`` resolves them
                # (``storage.path_forms``), as the dependency check counts the path present
                dep_path = project.normalize_path(store.checkout(ref))
                for form in path_forms.forms(view, dep_path):
                    tracked_hash = find_tracked_hash(
                        form, tracked, store.cache_dir, published=published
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
                                tracked,
                                store.cache_dir,
                                published,
                            ),
                            view=view,
                            published=published,
                        )
            if tracked_hash is None and tracked.allow_missing and recorded is not None:
                tracked_hash = recorded.get(ref.identity)
            if tracked_hash is None:
                unresolved.append(dep_key)
            else:
                dep_hashes[ref.identity] = tracked_hash
        missing_deps = unresolved
    return DependencyHashes(dep_hashes, missing_deps, unreadable_deps)
