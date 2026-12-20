from __future__ import annotations

import logging
import os
import pathlib
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

from pivot import exceptions, metrics, read_warnings, types
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, listing, ownership, run_writes, track, workspace
from pivot.types import FileHashEntry, HashInfo, LockData, is_dir_hash

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Mapping

    from pivot import ignore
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
    published: cache.Published,
    view: state_dir_mod.View,
) -> ownership.StageClaims:
    """The stage's claims on the ``*.pvt`` files in its workspace outputs
    (``ownership.StageClaims``), from its lock (``stage_lock``, which read ``lock_data``; a
    directory's members from the listing committed beside it) and its ``nocommit:`` record, read
    in the cache as the run's downloads leave it (``published``; the run's is empty) and the
    workspace through ``view`` (a prediction's walk's; the disk for the run)."""
    locked = lock_data["output_hashes"] if lock_data is not None else {}
    paths = {out.identity: store.resolve_display_path(out) for out in outs}
    return ownership.stage_claims(
        project_root,
        {path: locked[identity] for identity, path in paths.items() if identity in locked},
        no_commit_record,
        cache_dir=store.cache_dir,
        recorder=recorder,
        published=published,
        view=view,
        listing_readers=ownership.lock_listing_readers(
            stage_lock, lock_data, paths, store.cache_dir, published=published, view=view
        ),
    )


class _ListingOnce:
    """The listing of directory output ``ref`` at ``record`` as the run reads it once its
    downloads ran, read at most once: its committed file beside ``listing_lock``, read through
    ``view``, else the cache's object as those downloads leave it, also past a committed file the
    read refuses (``listing.read`` with ``published``). Hash, count and size refusals name a
    lock's words with a ``listing_lock``, else ``recorded_by``. An output check's hash reads it
    for the size of an object a link names (``read``), its restore for its members
    (``members``), which names a listing that cannot be restored from (the stage runs, which
    rewrites it) once while the file the read took first is unchanged on disk
    (``read_warnings.warn_once``). A read that takes the file shows that problem gone, so it is
    named again if it comes back (``_LISTING_CHECK``)."""

    def __init__(  # noqa: PLR0913 - the output and its record beside where the run reads it
        self,
        store: store_mod.WorkspaceStore,
        listing_lock: lock.StageLock | None,
        ref: types.ArtifactRef,
        record: types.DirHash,
        recorded_by: str,
        published: cache.Published,
        view: state_dir_mod.View,
    ) -> None:
        self._store: store_mod.WorkspaceStore = store
        self._committed: pathlib.Path | None = (
            None if listing_lock is None else listing_lock.output_listing_path(ref.identity)
        )
        self._record: types.DirHash = record
        self._recorded_by: str = (
            recorded_by if listing_lock is None else listing.LOCK_OR_PVT_RECORDS
        )
        self._published: cache.Published = published
        self._view: state_dir_mod.View = view
        self._found: tuple[listing.DirListing | None, exceptions.CorruptListingError | None] | None
        self._found = None

    def read(self) -> listing.DirListing | None:
        """The listing, None where no read gives it or it cannot be restored from."""
        if self._found is None:
            self._found = self._take()
        return self._found[0]

    def _take(self) -> tuple[listing.DirListing | None, exceptions.CorruptListingError | None]:
        try:
            found = listing.read(
                self._committed,
                self._record,
                self._store.cache_dir,
                view=self._view,
                recorded_by=self._recorded_by,
                published=self._published,
            )
        except exceptions.ListingMissingError:
            found = None
        except exceptions.CorruptListingError as e:
            return None, e
        return found, None

    def members(self) -> listing.DirListing | None:
        """The listing, for the output's restore, which names a refusal of it once."""
        members = self.read()
        error = None if self._found is None else self._found[1]
        committed = self._committed
        cache_dir = self._store.cache_dir
        listed = (
            committed
            if committed is not None
            else None
            if cache_dir is None
            else cache.get_cache_path(cache_dir, self._record["hash"])
        )
        if error is not None:
            assert listed is not None, "a listing that cannot be read is read from a cache"
            read_warnings.warn_once(
                logger,
                listed,
                read_warnings.mtime_ns(listed),
                error.with_remedy(),
                check=_LISTING_CHECK,
            )
        elif members is not None and listed is not None:
            read_warnings.forget(logger, listed, _LISTING_CHECK)
        return members


# The check of the listing a stage's output check reads, keying the warning about one that
# cannot be restored from (``read_warnings.warn_once``).
_LISTING_CHECK = "listing"


def _checked_hash(  # noqa: PLR0913 - the output beside where its check reads it
    output_path: pathlib.Path,
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None,
    file_hash_entries: list[FileHashEntry] | None,
    published: cache.Published,
    listed: Callable[[], listing.DirListing | None] | None,
    view: state_dir_mod.View,
) -> tuple[HashInfo | None, listing.DirListing | None]:
    """The output at ``output_path`` as an output check hashes it (``hash_output``, with
    ``published`` and the listing ``listed`` reads), its directory's listing; None for both
    where it cannot be read. Read through ``view``: where a prediction's view records the run's
    removals before it, an output they remove (``View.removed``) is missing, and a directory is
    hashed leaving out each entry they remove there, unread (``View.skipped``), as the run
    hashes what they leave. ``file_hash_entries`` receives the entry of each file read."""
    if view.removed(output_path):
        return None, None
    read = list[tuple[pathlib.Path, os.stat_result, str]]()
    try:
        return hash_output(
            output_path,
            state_db,
            cache_dir=store.cache_dir,
            pending=None if file_hash_entries is None else read,
            published=published,
            listed=listed,
            skipped=view.skipped(output_path),
            view=view,
        )
    except OSError:
        # An output the check cannot read differs from its lock. A symlink it cannot classify
        # raises UnreadableLinkError instead, so a caller refuses rather than restoring over a
        # link that may be a user's.
        return None, None
    finally:
        if file_hash_entries is not None:
            file_hash_entries.extend(cache.deferred_file_hash_entries(read))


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
    report_changes: Literal[False] = False,
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], object] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    published: cache.Published,
    through: state_dir_mod.View | cache.ForeseenRestores,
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
    report_changes: Literal[True],
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], object] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    published: cache.Published,
    through: state_dir_mod.View | cache.ForeseenRestores,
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
    report_changes: bool = False,
    file_hash_entries: list[FileHashEntry] | None = None,
    claims: ownership.StageClaims | None = None,
    register: Callable[[], object] | None = None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
    published: cache.Published,
    through: state_dir_mod.View | cache.ForeseenRestores,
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
    ``listing_lock`` keep a lock's words. ``through`` says how the check reads the workspace: a
    view, for a check that foresees no restore (a prediction's decision's, as the run's writes
    before the stage leave it, or the disk, ``workspace.DISK``, the run's), or a prediction's
    foreseen restores (what its earlier restores leave, which gains what these leave), read
    through their ``workspace``, with which, with ``restore`` off, it raises what the restore of
    each output it would restore meets before it writes, as reads tell
    (``store.WorkspaceStore.restore_problem``), and stops where the restore stops, at the first
    output it cannot get or that holds empty directories its listing does not record: a
    prediction of the restore ends as it ends. The check hashes an output as they leave it
    (``_checked_hash``), the listing committed beside ``listing_lock`` is read through it
    (``_ListingOnce``), and the restore's checks read through it. A prediction's view
    (``workspace.Foreseen``) keeps the content hash the check read of each file it found unlike
    the record (``_record_changed``), for each later restore of the walk that stages that inode.
    ``published`` is what the run's downloads put into the cache before it reads
    (``cache.Published``; the run's is empty): the check hashes an output as they leave it, with
    the listing it compares with read first for the size of an object a link names, asks the
    cache whether it holds an output's objects (``store.WorkspaceStore.cache_contains``), and
    reads a listing the cache lacks from them, checked against its record (``_ListingOnce``). Once
    ``stop`` is set, a restore's wait for an output's restore lock ends with
    ``exceptions.RunStopped``. A listing that cannot be restored from is named once while the
    file the read took first is unchanged on disk (``_ListingOnce``). After each restore it
    makes, the run's later lookups of modules and memo of disk reads read the disk again
    (``run_writes.disk_written``).
    """
    if isinstance(through, cache.ForeseenRestores):
        foreseen: cache.ForeseenRestores | None = through
        view: state_dir_mod.View = through.workspace
    else:
        foreseen = None
        view = through
    unavailable = list[types.ArtifactRef]()
    empty_dirs_unrecorded = list[types.ArtifactRef]()
    to_restore = list[types.ArtifactRef]()
    outputs_restored = False
    for ref in outs:
        expected_hash = output_hashes.get(ref.identity)
        if expected_hash is not None:
            output_path = store.resolve_display_path(ref)
            listed = (
                _ListingOnce(store, listing_lock, ref, expected_hash, recorded_by, published, view)
                if is_dir_hash(expected_hash)
                else None
            )
            actual_hash, actual_listing = _checked_hash(
                output_path,
                store,
                state_db,
                file_hash_entries,
                published,
                None if listed is None else listed.read,
                view,
            )
            if actual_hash == expected_hash:
                continue
            members = None if listed is None else listed.members()
            if isinstance(view, workspace.Foreseen) and actual_hash is not None:
                _record_changed(
                    output_path, expected_hash, actual_hash, members, actual_listing, view
                )
            if (
                members is not None
                and actual_listing is not None
                and unrecorded_empty_dirs_only(members, actual_listing)
            ):
                empty_dirs_unrecorded.append(ref)
                if restore or foreseen is not None:
                    break
                continue
            if (members is not None or not is_dir_hash(expected_hash)) and store.cache_contains(
                ref, expected_hash, members, published
            ):
                to_restore.append(ref)
                if not restore:
                    if foreseen is not None:
                        store.restore_problem(
                            ref,
                            expected_hash,
                            members=members,
                            claims=claims,
                            foreseen=foreseen,
                            published=published,
                        )
                    continue
                restored = list[tuple[pathlib.Path, os.stat_result, str]]()
                if register is not None:
                    register()
                    register = None
                try:
                    written = store.restore_from_cache(
                        ref,
                        expected_hash,
                        state_dir=state_dir,
                        members=members,
                        recorded=restored,
                        claims=claims,
                        stop=stop,
                        published=published,
                    )
                finally:
                    # Also after a failure: the restore may have written before it.
                    run_writes.disk_written()
                if written:
                    outputs_restored = True
                    if file_hash_entries is not None:
                        file_hash_entries.extend(cache.deferred_file_hash_entries(restored))
                    continue
        unavailable.append(ref)
        if restore or foreseen is not None:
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


def _record_changed(  # noqa: PLR0913 - the output beside its record and what its check read
    output: pathlib.Path,
    recorded: HashInfo,
    found: HashInfo,
    members: listing.DirListing | None,
    found_listing: listing.DirListing | None,
    view: workspace.Foreseen,
) -> None:
    """Record in ``view`` the content hash the check of ``output`` read (``found``, a directory's
    with its listing ``found_listing``) of each file it found unlike the record (``recorded``, a
    directory's with its listing ``members``): the file itself, or each member the listing holds
    another hash for, by its status as reads through ``view`` tell
    (``workspace.Foreseen.record_changed``)."""
    if found_listing is None:
        if is_dir_hash(recorded) or found["hash"] == recorded["hash"]:
            return
        changed = [(output, found["hash"])]
    elif members is None:
        return
    else:
        hashes = {entry["relpath"]: entry["hash"] for entry in members["files"]}
        changed = [
            (output / entry["relpath"], entry["hash"])
            for entry in found_listing["files"]
            if hashes.get(entry["relpath"]) != entry["hash"]
        ]
    for path, digest in changed:
        try:
            held = view.stat(path)
        except OSError:
            continue
        view.record_changed(held, digest)


def hash_output(
    path: pathlib.Path,
    state_db: state.StateDB | None = None,
    *,
    cache_dir: pathlib.Path | None = None,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
    published: cache.Published,
    listed: Callable[[], listing.DirListing | None] | None = None,
    skipped: ignore.MemberFilter | None = None,
    view: state_dir_mod.View,
) -> tuple[HashInfo, listing.DirListing | None]:
    """Compute output hash without saving to cache, with a directory's listing (None for a
    file).

    ``cache_dir`` is the cache object root whose symlinks count as directory content.
    ``pending`` receives the file-hash entry of each file read, as ``cache.hash_file`` says.
    The output is hashed as the run's downloads leave it (``published``; the run's is empty), a
    directory with the listing ``listed`` reads for the size of an object a link names
    (``cache.hash_directory``, ``cache.hash_file_record``), leaving out unread each member
    ``skipped`` names, a prediction's, the members the run removes before the check
    (``state_dir.View.skipped``). Each link is read through ``view``: one whose resolution meets
    an entry the run removes first dangles, as the run reads it once that removal ran, and an
    entry a restore of the run writes is read as it writes it (``View.restored``).
    """
    if state_dir_mod.is_dir(view, path):
        hashed = cache.hash_directory(
            path,
            state_db,
            cache_dir=cache_dir,
            pending=pending,
            published=published,
            listed=listed,
            ignored=skipped,
            view=view,
        )
        return hashed["record"], hashed["listing"]
    return cache.hash_file_record(
        path, state_db, pending=pending, published=published, view=view
    ), None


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
    published: cache.Published | None = None,
    view: state_dir_mod.View,
) -> tuple[dict[str, HashInfo], list[str], list[str], list[FileHashEntry]]:
    """Hash all dependencies and collect file-hash cache write-backs.

    Every dependency hash is ``store.hash_artifact``'s, so a directory input leaves out the
    files ``.pivotignore`` names wherever a stage's staleness is decided.

    A dependency that does not exist is missing. One that cannot be read is unreadable, named
    as ``unreadable_dependency`` names it.

    With a read-only (or no) ``state_db``, the write-backs are the StateDB file-hash entries of
    every file read, a file of a directory dependency included, for the coordinator to save; a
    writable ``state_db`` saves them itself. ``hashed_dirs`` receives each directory
    dependency, by hash, so the lock writer has its listing. ``published``, a decision's, hashes
    each dependency as the run's downloads leave it (``store.WorkspaceStore.hash_artifact``); a
    caller outside a decision passes none, which answers as an empty one (the run's) does. A
    directory dependency is hashed through ``view`` (``store.WorkspaceStore.hash_artifact``).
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
                ref,
                state_db,
                pending=pending,
                hashed_dirs=hashed_dirs,
                published=published,
                view=view,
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
