from __future__ import annotations

import logging
import os
import pathlib
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

from pivot import exceptions, metrics, read_warnings, types
from pivot.storage import cache, listing, ownership, track
from pivot.types import FileHashEntry, HashInfo, LockData, is_dir_hash

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Mapping

    from pivot.storage import lock, state
    from pivot.storage import store as store_mod

logger = logging.getLogger(__name__)


class OutputRestoreResult(NamedTuple):
    """Whether output restoration succeeded and wrote workspace bytes
    (``restore_outputs_to_hashes``).

    ``unavailable`` lists outputs that neither match their locked hash nor can be restored
    from the cache. ``empty_dirs_unrecorded`` lists outputs that hold every file their locked
    listing records plus empty directories it records none of (``unrecorded_empty_dirs_only``):
    restoring such an output would delete the directories, so the stage runs instead.
    ``to_restore`` lists outputs that differ from their locked hash and that the cache holds: a
    restore writes them from the cache, a check only names them, so a check whose result is
    available with nothing to restore writes nothing when restored. A check (``restore=False``)
    lists every such output; a restore stops at the first unusable one, since the stage must run
    anyway.
    """

    available: bool
    outputs_restored: bool
    unavailable: list[types.ArtifactRef]
    empty_dirs_unrecorded: list[types.ArtifactRef]
    to_restore: list[types.ArtifactRef]


def identity_hashes(hashes: Mapping[str, HashInfo]) -> dict[types.ArtifactIdentity, HashInfo]:
    """``hashes``, keyed by identity key, keyed by identity."""
    return {types.identity_from_key(key): info for key, info in hashes.items()}


def unrecorded_empty_dirs_only(expected: listing.DirListing, actual: listing.DirListing) -> bool:
    """Whether a directory output holding ``actual`` is ``expected``'s files plus empty
    directories, where ``expected`` records none.

    Pivot before 0.3.4 listed a directory's files alone, and a lock pivot 0.3.4 or later wrote
    for a directory with no empty directories looks the same; pivot reads such a lock as it is
    (``StageLock.read``), its listing recording no empty directories. Restoring an output to it
    deletes the empty directories on disk, and the stages that read the output then hash the
    stripped tree to the old value and stay cached, though a fresh build of a stage that makes
    the directories would hold them. Running the stage instead costs one run where the
    directories were only added by hand; that run rebuilds the output without them.
    """
    return (
        not expected["empty_dirs"]
        and bool(actual["empty_dirs"])
        and actual["files"] == expected["files"]
    )


def stage_claims(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    lock_data: LockData | None,
    no_commit_record: types.NoCommitRecord | None,
    project_root: pathlib.Path,
    recorder: ownership.MemberRecorder | None = None,
    *,
    stage_lock: lock.StageLock,
) -> ownership.StageClaims:
    """The stage's claims on the ``*.pvt`` files in its workspace outputs
    (``ownership.StageClaims``), from its lock (``stage_lock``, which read ``lock_data``; a
    directory's members from the listing committed beside it) and its ``nocommit:`` record."""
    locked = lock_data["output_hashes"] if lock_data is not None else {}
    paths = {out.identity: store.resolve_display_path(out) for out in outs}
    return ownership.stage_claims(
        project_root,
        {path: locked[identity] for identity, path in paths.items() if identity in locked},
        no_commit_record,
        cache_dir=store.cache_dir,
        recorder=recorder,
        listing_readers=ownership.lock_listing_readers(
            stage_lock, lock_data, paths, store.cache_dir
        ),
    )


def _listing_file(
    store: store_mod.WorkspaceStore,
    listing_lock: lock.StageLock | None,
    ref: types.ArtifactRef,
    record: types.DirHash,
) -> pathlib.Path:
    """The file a read of directory output ``ref``'s listing at ``record`` takes first: its
    committed file beside ``listing_lock``, else the cache's object."""
    if listing_lock is not None:
        return listing_lock.output_listing_path(ref.identity)
    assert store.cache_dir is not None, "a listing that cannot be read is read from a cache"
    return cache.get_cache_path(store.cache_dir, record["hash"])


def _downloaded(
    cache_dir: pathlib.Path | None, output_hash: HashInfo, members: listing.DirListing | None
) -> bool:
    """Whether the run's download of a remote run-cache row leaves the cache at ``cache_dir``
    holding each object of the output ``output_hash`` (a directory's files, by ``members``): one
    the cache holds, or one it lacks where nothing stands at its path, as the download publishes
    an object only there (``cache.publish_cache_object`` keeps what stands there)."""
    if cache_dir is None:
        return False
    hashes = (
        [output_hash["hash"]] if members is None else [entry["hash"] for entry in members["files"]]
    )
    return all(
        not os.path.lexists(cache.get_cache_path(cache_dir, content_hash))
        or cache.resolve_cache_object_path(cache_dir, content_hash) is not None
        for content_hash in hashes
    )


@overload
def restore_outputs_to_hashes(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    output_hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path | None = None,
    listing_lock: lock.StageLock | None = None,
    restore: bool = True,
    foresee: bool = False,
    report_changes: Literal[False] = False,
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], None] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    downloads: Mapping[str, listing.DirListing] | None = None,
    writable: set[pathlib.Path] | None = None,
    stop: threading.Event | None = None,
) -> bool: ...


@overload
def restore_outputs_to_hashes(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    output_hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path | None = None,
    listing_lock: lock.StageLock | None = None,
    restore: bool = True,
    foresee: bool = False,
    report_changes: Literal[True],
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], None] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    downloads: Mapping[str, listing.DirListing] | None = None,
    writable: set[pathlib.Path] | None = None,
    stop: threading.Event | None = None,
) -> OutputRestoreResult: ...


def restore_outputs_to_hashes(  # noqa: PLR0913 - the outputs' records beside how far it goes
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    output_hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path | None = None,
    listing_lock: lock.StageLock | None = None,
    restore: bool = True,
    foresee: bool = False,
    report_changes: bool = False,
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], None] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    downloads: Mapping[str, listing.DirListing] | None = None,
    writable: set[pathlib.Path] | None = None,
    stop: threading.Event | None = None,
) -> bool | OutputRestoreResult:
    """Verify outputs match their recorded records and restore cacheable mismatches. A single
    file matches by its hash and its executable bit, so a file whose bit alone differs (a hand
    `chmod`) is restored with the recorded bit.

    ``listing_lock`` supplies a directory output's committed listing before the cache object,
    so an evicted listing object does not make a still-restorable output unavailable.
    ``file_hash_entries``, when given, receives a StateDB file-hash entry for every file the
    check had to read and every file restored from the cache, so the next check finds each
    without reading it. ``register``, when given, runs once before the first restore: a restore
    links cache objects into the workspace outside a publishing unit, so the project must be in
    the register of the cache it restores from first. A caller inside a naming unit passes none
    (that unit registered). ``claims`` (the stage's) decide which ``*.pvt`` files in an output
    are the stage's own, and record the ones a restore writes that the lock does not list
    (``store.WorkspaceStore.restore_from_cache``). With no ``listing_lock``, ``recorded_by``
    supplies the words for hash, count and size refusals: ``listing.RUN_CACHE_ROW_RECORDS``
    for a run-cache row's records, a lock's or a ``.pvt``'s words by default. Reads through
    ``listing_lock`` keep a lock's words. With ``restore`` off, ``foresee`` raises what the
    restore of each output it would restore meets before it writes, as reads tell
    (``store.WorkspaceStore.restore_problem``): a prediction of the restore ends as it ends;
    ``writable``, where given, holds each directory the prediction's earlier restores make
    writable, and gains the ones these make writable. ``downloads``, given for a foreseen restore
    of a remote run-cache row, whose objects the run downloads into the cache before it
    restores, counts an output held whose objects the download leaves in the cache
    (``_downloaded``), and supplies each directory listing the cache lacks, by directory hash.
    Once ``stop`` is set, a restore's wait for an output's restore lock ends with
    ``exceptions.RunStopped``. A listing that cannot be restored from is named once while the
    file the read took first is unchanged on disk (``read_warnings.warn_once``).
    """
    unavailable = list[types.ArtifactRef]()
    empty_dirs_unrecorded = list[types.ArtifactRef]()
    to_restore = list[types.ArtifactRef]()
    outputs_restored = False
    for ref in outs:
        expected_hash = output_hashes.get(ref.identity)
        if expected_hash is not None:
            output_path = store.resolve_display_path(ref)
            read = list[tuple[pathlib.Path, os.stat_result, str]]()
            actual_hash: HashInfo | None
            actual_listing: listing.DirListing | None
            try:
                actual_hash, actual_listing = hash_output(
                    output_path,
                    state_db,
                    cache_dir=store.cache_dir,
                    pending=None if file_hash_entries is None else read,
                )
            except OSError:
                # An output the check cannot read differs from its lock. A symlink it cannot
                # classify raises UnreadableLinkError instead, so a caller refuses rather
                # than restoring over a link that may be a user's.
                actual_hash, actual_listing = None, None
            if file_hash_entries is not None:
                file_hash_entries.extend(cache.deferred_file_hash_entries(read))
            if actual_hash == expected_hash:
                continue
            members = None
            if is_dir_hash(expected_hash):
                try:
                    members = (
                        listing.read(
                            listing_lock.output_listing_path(ref.identity),
                            expected_hash,
                            store.cache_dir,
                        )
                        if listing_lock is not None
                        else store.cached_listing(expected_hash, recorded_by=recorded_by)
                    )
                except exceptions.ListingMissingError:
                    pass
                except exceptions.CorruptListingError as e:
                    # The output cannot be restored from this listing: the stage runs, which
                    # rewrites it
                    listed = _listing_file(store, listing_lock, ref, expected_hash)
                    read_warnings.warn_once(
                        logger, listed, read_warnings.mtime_ns(listed), e.with_remedy()
                    )
                if members is None and downloads is not None:
                    members = downloads.get(expected_hash["hash"])
            if (
                members is not None
                and actual_listing is not None
                and unrecorded_empty_dirs_only(members, actual_listing)
            ):
                empty_dirs_unrecorded.append(ref)
                if restore:
                    break
                continue
            if (members is not None or not is_dir_hash(expected_hash)) and (
                store.cache_contains(ref, expected_hash, members)
                or (downloads is not None and _downloaded(store.cache_dir, expected_hash, members))
            ):
                to_restore.append(ref)
                if not restore:
                    if foresee:
                        store.restore_problem(
                            ref, expected_hash, members=members, claims=claims, writable=writable
                        )
                    continue
                restored = list[tuple[pathlib.Path, os.stat_result, str]]()
                if register is not None:
                    register()
                    register = None
                if store.restore_from_cache(
                    ref,
                    expected_hash,
                    state_dir=state_dir,
                    members=members,
                    recorded=restored,
                    claims=claims,
                    stop=stop,
                ):
                    outputs_restored = True
                    if file_hash_entries is not None:
                        file_hash_entries.extend(cache.deferred_file_hash_entries(restored))
                    continue
        unavailable.append(ref)
        if restore:
            break
    available = not unavailable and not empty_dirs_unrecorded
    if report_changes:
        return OutputRestoreResult(
            available=available,
            outputs_restored=outputs_restored,
            unavailable=unavailable,
            empty_dirs_unrecorded=empty_dirs_unrecorded,
            to_restore=to_restore,
        )
    return available


def hash_output(
    path: pathlib.Path,
    state_db: state.StateDB | None = None,
    *,
    cache_dir: pathlib.Path | None = None,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
) -> tuple[HashInfo, listing.DirListing | None]:
    """Compute output hash without saving to cache, with a directory's listing (None for a
    file).

    ``cache_dir`` is the cache object root whose symlinks count as directory content.
    ``pending`` receives the file-hash entry of each file read, as ``cache.hash_file`` says.
    """
    if path.is_dir():
        hashed = cache.hash_directory(path, state_db, cache_dir=cache_dir, pending=pending)
        return hashed["record"], hashed["listing"]
    return cache.hash_file_record(path, state_db, pending=pending), None


def unreadable_dependency(key: str, error: OSError | exceptions.UnreadableLinkError) -> str:
    """How a stage's reason names its dependency ``key`` that cannot be read (``error``): with why
    where that is known, a directory where a file is read (``key (a directory, not a file)``), a
    FIFO, a socket or a device, which is never opened, by the rule
    ``storage.regular_file.open_regular_file`` states (``exceptions.NotAFileError``: ``key (a
    FIFO, not a file)``), a symlink in a directory input that cannot be classified
    (``exceptions.UnreadableLinkError``), or any other ``OSError`` (a permission error: ``key``)."""
    match error:
        case IsADirectoryError():
            # One file of a directory output names a directory the producer wrote there
            return f"{key} (a directory, not a file)"
        case exceptions.NotAFileError():
            return f"{key} ({error.kind}, not a file)"
        case exceptions.UnreadableLinkError():
            return f"{key} ({error})"
        case _:
            return key


def lock_output_paths(
    outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
) -> dict[types.ArtifactIdentity, str]:
    """Project-relative, POSIX output paths for a production workspace lock."""
    root = project_root.resolve()
    return {
        ref.identity: store.resolve_display_path(ref).relative_to(root).as_posix() for ref in outs
    }


def hash_dependencies(
    deps: dict[str, types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None = None,
    *,
    hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
) -> tuple[dict[str, HashInfo], list[str], list[str], list[FileHashEntry]]:
    """Hash all dependencies and collect file-hash cache write-backs.

    Every dependency hash is ``store.hash_artifact``'s, so a directory input leaves out the
    files ``.pivotignore`` names wherever a stage's staleness is decided.

    A dependency that does not exist is missing. One that cannot be read is unreadable, named
    as ``unreadable_dependency`` names it.

    With a read-only (or no) ``state_db``, the write-backs are the StateDB file-hash entries of
    every file read, a file of a directory dependency included, for the coordinator to save; a
    writable ``state_db`` saves them itself. ``hashed_dirs`` receives each directory
    dependency, by hash, so the lock writer has its listing.
    """
    _t = metrics.start()
    hashes = dict[str, HashInfo]()
    missing = list[str]()
    unreadable = list[str]()
    read = list[tuple[pathlib.Path, os.stat_result, str]]()
    pending = read if state_db is None or state_db.readonly else None
    for ref in deps.values():
        key = types.identity_key(ref.identity)
        try:
            hashes[key] = store.hash_artifact(
                ref, state_db, pending=pending, hashed_dirs=hashed_dirs
            )
        except FileNotFoundError:
            missing.append(key)
        except track.UNREADABLE_ERRORS as exc:
            unreadable.append(unreadable_dependency(key, exc))
    metrics.end("stage_files.hash_dependencies", _t)
    return hashes, missing, unreadable, cache.deferred_file_hash_entries(read)


def input_listing_paths(
    deps: dict[str, types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    dep_hashes: Mapping[types.ArtifactIdentity, HashInfo],
) -> dict[types.ArtifactIdentity, str]:
    """Each pipeline input dependency's project-relative path, which names the listing file of
    one that is a directory. Empty when ``dep_hashes``, the lock's, records no directory: the
    lock writer reads a path only for a directory."""
    if not any(is_dir_hash(hash_info) for hash_info in dep_hashes.values()):
        return {}
    return {
        ref.identity: store.input_relpath(ref)
        for ref in deps.values()
        if ref.tag is types.ArtifactTag.INPUT
    }
