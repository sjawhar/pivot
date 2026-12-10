"""Detailed explanations for stage change detection.

Compares current state against lock files to explain WHY stages would run,
showing specific code, param, and dependency changes.
"""

from __future__ import annotations

import contextlib
import functools
import pathlib
from typing import TYPE_CHECKING, NamedTuple

import pydantic

from pivot import exceptions, parameters, project, reads, registry, skip, types
from pivot.executor import worker
from pivot.storage import listing, lock, state, track
from pivot.storage import store as store_mod
from pivot.types import (
    ArtifactIdentity,
    FileHashEntry,
    HashInfo,
    LockData,
    StageExplanation,
    identity_from_key,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping
    from pathlib import Path

    import pygtrie

OUTPUTS_MISSING_REASON = "Outputs missing from cache"
"""Reason for a stage whose lock is current but whose cacheable outputs are absent locally.

It is never used when the only unavailable outputs are metrics, which are not cached. The
explanation's ``recovery`` is ``Recovery.PULL_OUTPUTS`` only when ``pivot pull`` restores every
output the stage lacks (``_pull_restores_all``): beside an edited metric, the stage still runs.
"""


def _pull_restores_all(
    unavailable: list[types.ArtifactRef], empty_dirs_unrecorded: list[types.ArtifactRef]
) -> bool:
    """Whether ``pivot pull`` restores every output of ``unavailable``: none is a metric, which is
    not cached, and no output holds empty directories its listing does not record, which a
    restore would delete."""
    return not empty_dirs_unrecorded and all(
        ref.tag is not types.ArtifactTag.METRIC for ref in unavailable
    )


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
) -> dict[str, LockData | None]:
    """Read each named stage's lock once; None for a stage that has not run. ``cache_dir``
    receives the listings a lock an older pivot wrote holds (``StageLock.read``)."""
    locks = dict[str, LockData | None]()
    for stage_name in stage_names:
        locks[stage_name] = lock.StageLock(
            stage_name, stages_dir(all_stages[stage_name], default_state_dir)
        ).read(cache_dir=cache_dir)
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
    """The listing the walk read from the remote or decoded from an inline row; None when it
    read none, and a reader takes the cache's object, which a restore of the row reads: the
    listing file beside the producer's lock is an older lock's, which the restore replaces."""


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
            if walked is None:
                committed = listing.output_listing_path(
                    lock.current_stages_dir(stages_dirs[directory.producer], directory.producer),
                    directory,
                )
                producer_lock = locks.get(directory.producer)
                if producer_lock is not None:
                    committed = lock.committed_listing(producer_lock, committed)
            found = _read_listing(
                committed,
                record,
                cache_dir,
                read,
                recorded_by=(
                    listing.RUN_CACHE_ROW_RECORDS
                    if walked is not None
                    else listing.LOCK_OR_PVT_RECORDS
                ),
            )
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
                hashes[file_identity] = types.FileHash(hash=entry["hash"])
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

    Returns HashInfo if dep is tracked (exact match or inside tracked directory, found in its
    listing), None otherwise. ``tracked_trie`` keys each path of ``tracked_files`` by its
    ``Path.parts``. A missing dependency's explanation takes its hash from here
    (``get_stage_explanation``), and the dry run's notice of a restore it cannot follow asks the
    same, with the same store and cache (``status.restore_limits``).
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

    relpath = str(dep.relative_to(tracked_path))
    for entry in members["files"]:
        if entry["relpath"] == relpath:
            return types.FileHash(hash=entry["hash"])

    return None  # Path not found in the listing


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
    file_hash_entries: list[FileHashEntry] | None,
    hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
) -> DependencyHashes:
    """The hash of each of a stage's dependencies, as its explanation takes them
    (``get_stage_explanation``) and the run-cache walk keys its row by them
    (``status.walk_run_cache``): ``known``'s for a dependency it holds, the disk's for every
    other (``worker.hash_dependencies``, with ``state_db`` and ``hashed_dirs``), and, for one
    missing on disk, the ``.pvt`` hash of the tracked file of ``tracked_files`` that tracks it,
    else, with ``allow_missing``, the hash ``recorded`` (the stage's lock, None for none) holds.
    ``file_hash_entries``, when given, receives the file-hash entry of every file read."""
    pending_deps = {name: ref for name, ref in deps.items() if ref.identity not in known}
    str_hashes, missing_deps, unreadable_deps, dep_entries = worker.hash_dependencies(
        pending_deps,
        store,
        state_db,
        hashed_dirs=hashed_dirs,
    )
    if file_hash_entries is not None:
        file_hash_entries.extend(dep_entries)
    dep_hashes = _to_identity_keyed(str_hashes)
    for ref in deps.values():
        if ref.identity in known:
            dep_hashes[ref.identity] = known[ref.identity]

    if allow_missing or tracked_files is not None:
        unresolved = list[str]()
        for dep_key in missing_deps:
            ref = next(ref for ref in deps.values() if types.identity_key(ref.identity) == dep_key)
            tracked_hash = None
            if tracked_files is not None and tracked_trie is not None:
                dep_path = project.normalize_path(store.checkout(ref))
                tracked_hash = find_tracked_hash(
                    dep_path, tracked_files, tracked_trie, store.cache_dir
                )
                if tracked_hash is not None and types.is_dir_hash(tracked_hash):
                    # Only the tracked directory itself gives a directory hash, so its .pvt
                    # is the one at this path. A .pvt keeps every file; the dependency hash
                    # leaves out what .pivotignore names, as hashing the restored input
                    # would, and the filtered hash comes from the whole listing.
                    pvt_data = tracked_files[str(dep_path)]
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
                                track.tracked_members, dep_path, pvt_data, store.cache_dir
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


def get_stage_explanation(
    stage_name: str,
    fingerprint: dict[str, str],
    deps: dict[str, types.ArtifactRef],
    outs: list[types.ArtifactRef],
    params_instance: pydantic.BaseModel | None,
    overrides: parameters.ParamsOverrides | None,
    state_dir: pathlib.Path,
    store: store_mod.WorkspaceStore,
    *,
    lock_data: LockData | None,
    force: bool = False,
    allow_missing: bool = False,
    tracked_files: dict[str, track.PvtData] | None = None,
    tracked_trie: pygtrie.Trie[str] | None = None,
    producer_hashes: dict[ArtifactIdentity, HashInfo] | None = None,
    file_hash_entries: list[FileHashEntry] | None = None,
    unreadable_listings: Mapping[ArtifactIdentity, str] | None = None,
    assume_restored: Collection[ArtifactIdentity] = (),
) -> StageExplanation:
    """Compute detailed explanation of why a stage would run.

    ``lock_data`` is the stage's lock, already read by the caller (None when the stage has
    not run). A stage is stale when repro will rewrite its lock by running it or restoring
    from the run cache; it is cached when its lock already matches and repro at most
    restores outputs. ``unreadable_listings`` says, by file dependency, why the listing that
    would give its hash cannot be used (``producer_output_hashes``); a missing dependency's
    reason names it.

    The explanation reads the state database and writes nothing. ``file_hash_entries``, when
    given, receives the file-hash entry of every file whose content it read, for the caller to
    save with ``state.save_file_hashes``.

    ``tracked_files`` (with ``tracked_trie``, keyed by their paths' parts) gives a missing
    dependency the hash of the ``.pvt`` that tracks it. With ``allow_missing`` they hold every
    tracked file, and a missing dependency none of them tracks takes the lock's hash. Without it
    they hold the missing tracked files that the restore brings back (a dry run with
    ``--checkout-missing``), whose ``.pvt`` hash the restore gives back, and a dependency none
    of them tracks stays missing: the lock's own hash would compare with itself and call an
    input the restore changes unchanged.

    ``assume_restored`` names dependencies taken as if a restore brought each back to what the
    stage last read (the dry run's notice, ``status.restore_limits``): each one ``lock_data``
    records takes the lock's hash, and the disk is not read for it; one it does not record is
    hashed from the disk as always, as is every other input.
    """
    if lock_data is None:
        return StageExplanation(
            stage_name=stage_name,
            will_run=True,
            is_forced=force,
            reason="forced" if force else "No previous run",
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=[],
        )
    if not force and lock.may_hold_restart_proofs(lock_data, outs):
        stage_lock = _current_stage_lock(stage_name, state_dir)
        restarted = lock.restart_proofs(stage_lock, lock_data, outs)
        if restarted:
            return StageExplanation(
                stage_name=stage_name,
                will_run=True,
                is_forced=False,
                reason=f"Refused: {lock.restarted_reason(stage_lock, restarted)}",
                code_changes=[],
                param_changes=[],
                dep_changes=[],
                upstream_stale=[],
            )

    try:
        current_params = parameters.get_effective_params(params_instance, stage_name, overrides)
    except pydantic.ValidationError as error:
        assert params_instance is not None, "only params validation raises here"
        return StageExplanation(
            stage_name=stage_name,
            will_run=True,
            is_forced=force,
            reason="Invalid params.yaml:\n"
            + parameters.describe_validation_error(type(params_instance), error),
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=[],
        )

    with state.open_readonly(state_dir, create=False) as state_db:
        known_hashes = producer_hashes or {}
        if assume_restored:
            # A dependency the lock does not record is hashed as always: it changes the stage
            recorded = lock_data["dep_hashes"]
            known_hashes = {
                **known_hashes,
                **{key: recorded[key] for key in assume_restored if key in recorded},
            }
        hashed = dependency_hashes(
            deps,
            store,
            state_db,
            known=known_hashes,
            recorded=lock_data["dep_hashes"],
            allow_missing=allow_missing,
            tracked_files=tracked_files,
            tracked_trie=tracked_trie,
            file_hash_entries=file_hash_entries,
        )
        dep_hashes = hashed.hashes
        missing_deps = hashed.missing
        unreadable_deps = hashed.unreadable

        if missing_deps or unreadable_deps:
            code_changes = skip.diff_code_manifests(lock_data["code_manifest"], fingerprint)
            param_changes = skip.diff_params(lock_data["params"], current_params)
            reasons = list[str]()
            if code_changes:
                reasons.append("Code changed")
            if param_changes:
                reasons.append("Params changed")
            if missing_deps:
                unreadable_by_key = {
                    types.identity_key(identity): problem
                    for identity, problem in (unreadable_listings or {}).items()
                }
                shown = [
                    f"{dep_key} ({unreadable_by_key[dep_key]})"
                    if dep_key in unreadable_by_key
                    else dep_key
                    for dep_key in missing_deps
                ]
                reasons.append(f"Missing deps: {', '.join(shown)}")
            if unreadable_deps:
                reasons.append(f"Unreadable deps: {', '.join(unreadable_deps)}")
            return StageExplanation(
                stage_name=stage_name,
                will_run=True,
                is_forced=force,
                reason="; ".join(reasons),
                code_changes=code_changes,
                param_changes=param_changes,
                dep_changes=[],
                upstream_stale=[],
            )

        # An object the run read by hash that is not in the cache and not known to be on the
        # remote makes the stage stale, as repro decides. `allow_missing` (verify --allow-missing,
        # the engine's display) ignores what is missing locally, so it checks no objects either.
        decision = skip.check_stage(
            lock_data=lock_data,
            fingerprint=fingerprint,
            params=current_params,
            dep_hashes=dep_hashes,
            out_paths=[out.identity for out in outs],
            explain=True,
            force=force,
            unavailable_reads=None
            if allow_missing or force
            else reads.lock_unavailable(lock_data, store.cache_dir),
        )
        unavailable = list[types.ArtifactRef]()
        empty_dirs_unrecorded = list[types.ArtifactRef]()
        if not allow_missing:
            # Only a directory output's restore check reads a committed listing, beside the
            # current lock; an older pivot's lock has none (``lock.committed_listing``).
            listing_lock = (
                _current_stage_lock(stage_name, state_dir)
                if "older_format" not in lock_data
                and any(types.is_dir_hash(record) for record in lock_data["output_hashes"].values())
                else None
            )
            try:
                restoration = worker.restore_outputs_to_hashes(
                    store,
                    outs,
                    lock_data["output_hashes"],
                    state_db,
                    state_dir=state_dir,
                    listing_lock=listing_lock,
                    restore=False,
                    report_changes=True,
                    file_hash_entries=file_hash_entries,
                )
            except exceptions.UnreadableLinkError as error:
                # An output holds a link the check cannot read: its message, which names the
                # link, is the stage's reason and the one report of it. Raised, it would also be
                # logged as a warning by the caller (status, verify, repro --dry-run).
                return StageExplanation(
                    stage_name=stage_name,
                    will_run=True,
                    is_forced=force,
                    reason=str(error),
                    code_changes=[],
                    param_changes=[],
                    dep_changes=[],
                    upstream_stale=[],
                )
            unavailable = restoration.unavailable
            empty_dirs_unrecorded = restoration.empty_dirs_unrecorded
        if not decision["changed"] and (unavailable or empty_dirs_unrecorded):
            explanation = StageExplanation(
                stage_name=stage_name,
                will_run=True,
                is_forced=force,
                reason=(
                    _unavailable_outputs_reason(store, unavailable)
                    if unavailable
                    else worker.empty_dirs_unrecorded_reason(empty_dirs_unrecorded)
                ),
                code_changes=[],
                param_changes=[],
                dep_changes=[],
                upstream_stale=[],
            )
            if unavailable and _pull_restores_all(unavailable, empty_dirs_unrecorded):
                explanation["recovery"] = types.Recovery.PULL_OUTPUTS
            return explanation
        explanation = StageExplanation(
            stage_name=stage_name,
            will_run=decision["changed"],
            is_forced=force,
            reason=decision["reason"],
            code_changes=decision.get("code_changes", []),
            param_changes=decision.get("param_changes", []),
            dep_changes=decision.get("dep_changes", []),
            upstream_stale=[],
        )
        # Pull fetches the read objects the decision names; it recovers the stage only when it
        # also restores every output the stage lacks.
        if "recovery" in decision and _pull_restores_all(unavailable, empty_dirs_unrecorded):
            explanation["recovery"] = decision["recovery"]
        return explanation
