from __future__ import annotations

import contextlib
import dataclasses
import inspect
import pathlib
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

from pivot import exceptions, explain, loaded_source, reads, registry, run_history, skip, types
from pivot import state_dir as state_dir_mod
from pivot.remote import run_cache
from pivot.storage import artifact_lock, listing, lock, stage_files, state
from pivot.types import (
    ArtifactIdentity,
    FileHashEntry,
    HashInfo,
    LockData,
    StageResult,
    StageStatus,
    UnavailableReads,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    import pygtrie

    from pivot import parameters
    from pivot.storage import ownership, track
    from pivot.storage import store as store_mod


class StageCode(NamedTuple):
    """A stage's fingerprint as the one fingerprint function gives it (``stage_code``): what its
    decision compares, and what the worker that runs it is sent."""

    manifest: dict[str, str]
    """``ensure_fingerprint``'s, as ``worker.WorkerStageInfo.fingerprint`` sends it."""
    effective: dict[str, str]
    """``manifest`` with the marks of the user modules it uses that changed after pivot loaded
    them or whose source pivot cannot read (``source_marked_fingerprint``)."""
    sources_token: str
    """The token of the loaded-source records the stage carries (``loaded_source.stage_records``)."""
    sources: dict[str, str] | None
    """Those records, where the worker's own token is another."""
    declared_code_files: tuple[str, ...]
    """A ``@no_fingerprint`` stage's declared code files, as spelled; none for any other."""


def stage_code(
    pipeline: registry.PipelineLike, info: registry.RegistryStageInfo, project_root: pathlib.Path
) -> StageCode:
    """The fingerprint of the stage ``info`` registers, from ``pipeline`` and the loaded-source
    records of its load: the one function the run's settle, the prediction walk and
    ``pivot commit`` take a stage's code from.

    Raises:
        PivotError: The stage's definition cannot be fingerprinted.
    """
    manifest = pipeline.ensure_fingerprint(info["name"])
    token, sources = loaded_source.stage_records(
        manifest, info["source_evidence"].records if "source_evidence" in info else None
    )
    declared = (
        tuple(
            str(code_file.spelled.absolute())
            for code_file in registry.code_files(
                info["func"], info["code_deps"], project_root, info["name"]
            )
        )
        if info["no_fingerprint"]
        else ()
    )
    effective = source_marked_fingerprint(
        manifest,
        func=info["func"],
        outs=info["outs"],
        no_fingerprint=info["no_fingerprint"],
        declared_code_files=declared,
        project_root=project_root,
        sources_token=token,
        sources=sources,
    )
    return StageCode(manifest, effective, token, sources, declared)


def used_modules(
    func: Callable[..., Any],
    no_fingerprint: bool,
    declared_code_files: tuple[str, ...],
    manifest: dict[str, str],
    project_root: pathlib.Path,
) -> tuple[dict[str, str], set[str]]:
    """The entries of ``manifest`` a source check reads, and the user modules the stage's code
    is: a ``@no_fingerprint`` stage's declared files (its loaders' entries kept, the files that
    no run read marked unreadable), else the module that defines ``func`` when pivot holds a
    record of it or it lies in ``project_root``."""
    if no_fingerprint:
        files = set(declared_code_files)
        # The body contributes only file hashes; code and owner entries belong to loaders.
        # check_stage uses manifest_entries to parse their dependency/output prefixes.
        loaders = {
            key: value
            for key, value in manifest.items()
            if key.startswith(("dep:", "out:", "owner:"))
        }
        skip.mark_unreadable_source(loaders, loaded_source.modules_without_one_run(files))
        return loaders, loaded_source.modules_from_files(files)
    used = set[str]()
    stage_func = inspect.unwrap(func)
    stage_file = inspect.getsourcefile(stage_func)
    if (
        loaded_source.coordinator_record(stage_func.__module__) is not None
        or isinstance(stage_file, str)
        and pathlib.Path(stage_file).resolve().is_relative_to(project_root)
    ):
        used.add(stage_func.__module__)
    return manifest, used


def source_marked_fingerprint(  # noqa: PLR0913 - the parts of a stage its source check reads
    manifest: dict[str, str],
    *,
    func: Callable[..., Any],
    outs: list[types.ArtifactRef],
    no_fingerprint: bool,
    declared_code_files: tuple[str, ...],
    project_root: pathlib.Path,
    sources_token: str,
    sources: dict[str, str] | None,
) -> dict[str, str]:
    """``manifest`` with the marks of the user modules the stage uses that changed after pivot
    loaded them or whose source pivot cannot read (``loaded_source.check_stage`` against the
    loaded-source records ``sources_token`` and ``sources``); ``manifest`` itself when none
    does."""
    outputs = {types.identity_key(out.identity) for out in outs}
    checked_manifest, used = used_modules(
        func, no_fingerprint, declared_code_files, manifest, project_root
    )
    edited, unreadable = loaded_source.check_stage(
        checked_manifest, outputs, used, sources_token, sources
    )
    if not edited and not unreadable:
        return manifest
    effective = dict(manifest)
    if edited:
        skip.mark_edited_source(effective, edited)
    if unreadable:
        skip.mark_unreadable_source(effective, unreadable)
    return effective


class Prepared(NamedTuple):
    """A stage as its step decides it (``prepare``)."""

    stage: skip.DecisionStage
    code: StageCode


def prepare(
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    *,
    overrides: parameters.ParamsOverrides | None,
    project_root: pathlib.Path,
) -> Prepared:
    """The stage ``info`` registers, built from that registry entry, its code (``stage_code``)
    and ``overrides``. The fingerprint comes first: it sets the entry's ``unsafe_fingerprint``."""
    code = stage_code(pipeline, info, project_root)
    return Prepared(
        skip.DecisionStage.of(info, fingerprint=code.effective, overrides=overrides), code
    )


type RemoteRead = Callable[
    [skip.DecisionStage, str], tuple[run_cache.RowHit | run_cache.RowMiss | None, list[str]]
]
"""A read of the stage's row on a remote at a run key: the row found or the miss (None for no
read), and the objects the read downloaded into the cache."""


class RunCacheSkipResult(TypedDict):
    """Result from successful run cache skip."""

    output_hashes: dict[str, HashInfo]
    outputs_restored: bool
    file_hash_entries: list[FileHashEntry]
    reads: list[str]  # the objects the restored run read by hash, for the lock it writes


def run_cache_row(
    state_db: state.StateDB | None,
    stage_name: str,
    input_hash: str,
) -> run_history.RunCacheEntry | None:
    """The run-cache row at ``input_hash`` that could restore this stage's outputs, or None (and
    None for no state database). Whether the stage may take a row at all, ``skip.decide``
    decides before it calls this.

    Read twice per restore: by the decision, before the naming unit (so a stage with no row, as
    in every stage of a cold run, takes no unit for it), and again inside it by the restore
    (``executor.settle``), so a row a prune removed in between restores nothing.
    """
    if state_db is None:
        return None
    return state_db.lookup_run_cache(stage_name, input_hash)


def row_output_hashes(
    entry: run_history.RunCacheEntry, stage_outs: list[types.ArtifactRef]
) -> dict[str, HashInfo] | None:
    """The hash of each output a run-cache row records, by output key, when it records exactly
    the stage's outputs (``stage_outs``); None otherwise, and for an output entry
    ``run_history.entry_to_output_hash`` does not read (an older pivot's directory that lists its
    files inline, which no pivot files at a key this one computes)."""
    output_hashes = dict[str, HashInfo]()
    for output in entry["output_hashes"]:
        output_hash = run_history.entry_to_output_hash(output)
        if output_hash is None:
            return None
        output_hashes[output["path"]] = output_hash
    expected_keys = {types.identity_key(ref.identity) for ref in stage_outs}
    if output_hashes.keys() != expected_keys:
        return None
    return output_hashes


def try_skip_via_run_cache(
    entry: run_history.RunCacheEntry,
    stage_outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path,
    claims: ownership.StageClaims | None = None,
    restore: bool = True,
    foresee: bool = False,
    stop: threading.Event | None = None,
) -> RunCacheSkipResult | None:
    """Restore all cached outputs from the run-cache row ``entry``: the local one
    (``run_cache_row``) or one read from the remote (``executor.settle``). With ``restore``
    False, only check that every output can be restored, writing nothing to the workspace or
    cache (``stage_files.restore_outputs_to_hashes``), and with ``foresee`` raise what the
    restore meets before it writes, as reads tell. Once ``stop`` is set, a wait for an output's
    restore lock ends with ``exceptions.RunStopped``.

    No lock records the entry's outputs until one is written (never, under ``--no-commit``), so
    each restore records the ``*.pvt`` members it writes as the stage's (``claims``) first. An
    entry whose run read objects by hash that are now unavailable (``reads.unavailable``) is not
    used: the lock written from it would record objects the stage cannot read again.
    """
    entry_reads = entry["reads"] if "reads" in entry else []
    if entry_reads and reads.unavailable(entry_reads, store.cache_dir) is not None:
        return None
    output_hashes = row_output_hashes(entry, stage_outs)
    if output_hashes is None:
        return None
    restored_entries = list[FileHashEntry]()
    restoration = stage_files.restore_outputs_to_hashes(
        store,
        stage_outs,
        stage_files.identity_hashes(output_hashes),
        state_db,
        state_dir=state_dir,
        restore=restore,
        foresee=foresee,
        report_changes=True,
        file_hash_entries=restored_entries,
        claims=claims,
        recorded_by=listing.RUN_CACHE_ROW_RECORDS,
        stop=stop,
    )
    if not restoration.available:
        return None
    return RunCacheSkipResult(
        output_hashes=output_hashes,
        outputs_restored=restoration.outputs_restored,
        file_hash_entries=restored_entries,
        reads=entry_reads,
    )


def restored_lock_data(
    stage: skip.DecisionStage,
    params: dict[str, Any],
    dep_hashes: Mapping[ArtifactIdentity, HashInfo],
    output_hashes: dict[str, HashInfo],
    row_reads: list[str],
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
) -> LockData:
    """The lock a restore from a run-cache row writes: the stage's current fingerprint and the
    decision's ``params`` and dependency hashes, the row's output hashes, each sorted and keyed
    by identity, its outputs' paths (``stage_files.lock_output_paths``), ``row_reads``, the objects
    the row's run read by hash, when it read any, and the mapped stage of an instance, when it is
    one."""
    lock_data = LockData(
        code_manifest=stage.fingerprint,
        params=params,
        dep_hashes=dict(sorted(dep_hashes.items(), key=lambda item: types.identity_key(item[0]))),
        output_hashes={
            types.identity_from_key(key): info for key, info in sorted(output_hashes.items())
        },
        output_paths=stage_files.lock_output_paths(stage.outs, store, project_root),
    )
    if row_reads:
        lock_data["reads"] = row_reads
    if stage.instance_of is not None:
        lock_data["instance_of"] = stage.instance_of
    return lock_data


def _unavailable_outputs_reason(
    store: store_mod.WorkspaceStore, unavailable: list[types.ArtifactRef]
) -> str:
    """Say why a stage whose lock is current must still run to regenerate ``unavailable``."""
    if any(ref.tag is not types.ArtifactTag.METRIC for ref in unavailable):
        return explain.OUTPUTS_MISSING_REASON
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


def _current_stage_lock(stage_name: str, state_dir: pathlib.Path) -> lock.StageLock:
    """A ``StageLock`` on the stages directory of the stage's current lock in ``state_dir`` or
    the project's other state directory (``lock.current_stages_dir``), for a caller that read
    the lock already: its ``path``, listings and restart proof are those of that lock."""
    return lock.StageLock(
        stage_name, lock.current_stages_dir(lock.get_stages_dir(state_dir), stage_name)
    )


class Observer:
    """Observe one stage's workspace, lock and run-cache rows without restoring anything: the
    ``skip.Observer`` the step's decision reads."""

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
        restored: explain.RestoredTracked | None = None,
        remote: RemoteRead | None = None,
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
        self.restored: explain.RestoredTracked | None = restored
        self.remote: RemoteRead | None = remote
        self.claims: ownership.StageClaims | None = claims
        # Receives each directory dependency hashed from the disk, by hash, with its listing
        self.hashed_dirs: dict[str, listing.HashedDirectory] | None = hashed_dirs

    def dependency_hashes(
        self, stage: skip.DecisionStage, lock_data: LockData | None, *, waiting: bool
    ) -> explain.DependencyHashes:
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
        hashed = explain.dependency_hashes(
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
        return explain.DependencyHashes(hashes, missing, hashed.unreadable)

    def restart_refusal(
        self, name: str, outs: Sequence[types.ArtifactRef], lock_data: LockData
    ) -> str | None:
        return lock.current_lock_restart_reason(
            lock.get_stages_dir(self.state_dir), name, outs, lock_data
        )

    def unavailable_reads(self, lock_data: LockData) -> UnavailableReads | None:
        return reads.lock_unavailable(lock_data, self.store.cache_dir)

    def outputs(
        self, stage: skip.DecisionStage, lock_data: LockData
    ) -> stage_files.OutputRestoreResult:
        listing_lock = (
            _current_stage_lock(stage.name, self.state_dir)
            if "older_format" not in lock_data
            and any(types.is_dir_hash(record) for record in lock_data["output_hashes"].values())
            else None
        )
        return stage_files.restore_outputs_to_hashes(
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
        self,
        stage: skip.DecisionStage,
        input_hash: str,
        *,
        params: dict[str, Any],
        hashes: dict[ArtifactIdentity, HashInfo],
    ) -> skip.RowFound | skip.LocalRow | None:
        entry = run_cache_row(self.state_db, stage.name, input_hash)
        if entry is None:
            return None
        checked = try_skip_via_run_cache(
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
            lock_data=restored_lock_data(
                stage,
                params,
                hashes,
                checked["output_hashes"],
                checked["reads"],
                self.store,
                self.project_root,
            ),
            file_hash_entries=entries,
            hit=None,
            fetched=[],
        )

    def remote_row(
        self,
        stage: skip.DecisionStage,
        run_key: str,
        *,
        params: dict[str, Any],
        hashes: dict[ArtifactIdentity, HashInfo],
    ) -> skip.RowFound | run_cache.RowMiss | None:
        if self.remote is None:
            return None
        found, fetched = self.remote(stage, run_key)
        if not isinstance(found, run_cache.RowHit):
            return found
        entry = run_history.as_remote_row(found.entry)
        output_hashes = row_output_hashes(entry, stage.outs)
        assert output_hashes is not None, "the remote read checked the row's outputs"
        row_reads = entry["reads"] if "reads" in entry else []
        return skip.RowFound(
            source="remote",
            entry=entry,
            output_hashes=output_hashes,
            reads=row_reads,
            lock_data=restored_lock_data(
                stage, params, hashes, output_hashes, row_reads, self.store, self.project_root
            ),
            file_hash_entries=[],
            hit=found,
            fetched=fetched,
        )


class Produced(NamedTuple):
    """A stage's decided result as the stages that read its outputs take it (``Producers``)."""

    outputs: dict[ArtifactIdentity, HashInfo]
    """The hash of each of its outputs: its lock's where it skips or is restored, the row's lock's
    where a row restores it, its result's where it ran, committed or not."""
    lock_data: LockData | None
    """The lock a listing of one of its directory outputs is read beside (``lock.committed_listing``);
    None for a result no lock read gave."""


@dataclasses.dataclass(slots=True)
class Producers:
    """The decided results of the stages whose outputs others read, by stage: the one source of a
    consumer's dependency hashes beside the disk, for the run and the prediction walk alike
    (``hashes``)."""

    cache_dir: pathlib.Path | None
    produced: dict[str, Produced] = dataclasses.field(default_factory=dict[str, Produced])
    locks: dict[str, LockData | None] = dataclasses.field(
        default_factory=dict[str, LockData | None]
    )
    """Each recorded result's ``Produced.lock_data``, by stage."""
    stages_dirs: dict[str, pathlib.Path] = dataclasses.field(
        default_factory=dict[str, pathlib.Path]
    )
    outputs: dict[ArtifactIdentity, HashInfo] = dataclasses.field(
        default_factory=dict[ArtifactIdentity, HashInfo]
    )
    """Every recorded result's output hashes, merged: each identity names its own stage."""
    read: explain.ReadListings = dataclasses.field(default_factory=dict)
    """Each directory listing read, once (``explain.listed_file_hashes``)."""

    def record(self, stage_name: str, produced: Produced, stages_dir: pathlib.Path) -> None:
        """Make ``produced`` the decided result of ``stage_name``, whose configured stages
        directory is ``stages_dir``, in place of the one it held."""
        replaced = self.produced.get(stage_name)
        if replaced is not None:
            for identity in replaced.outputs:
                self.outputs.pop(identity, None)
        self.produced[stage_name] = produced
        self.locks[stage_name] = produced.lock_data
        self.stages_dirs[stage_name] = stages_dir
        self.outputs.update(produced.outputs)

    def hashes(
        self,
        deps: Iterable[types.ArtifactRef],
        unreadable: dict[ArtifactIdentity, str],
        *,
        resolved: explain.ResolvedListingLookup | None = None,
    ) -> dict[ArtifactIdentity, HashInfo]:
        """The hash of each of ``deps`` a recorded result gives: an output's, and a file's of a
        directory output, from the directory's listing (``explain.listed_file_hashes``, each
        listing read once). ``unreadable`` receives why for each dependency on a listing that
        cannot be used; any other dependency is left to be hashed from the disk."""
        refs = list(deps)
        hashes = {
            ref.identity: self.outputs[ref.identity] for ref in refs if ref.identity in self.outputs
        }
        hashes.update(
            explain.listed_file_hashes(
                self.outputs,
                self.locks,
                refs,
                self.stages_dirs,
                self.cache_dir,
                unreadable,
                resolved=resolved,
                read=self.read,
            )
        )
        return hashes


class Decided(NamedTuple):
    """One decision of a stage, with the lock and the state database it was made on."""

    decision: skip.Decision
    lock_data: LockData | None
    stage_lock: lock.StageLock  # the stage's lock that read ``lock_data``, which a restore writes
    file_hash_entries: list[FileHashEntry]  # of each file the decision read
    # Each directory dependency the decision hashed from the disk, by hash, with its listing,
    # which the lock a run-cache restore writes puts beside it
    hashed_dirs: dict[str, listing.HashedDirectory]
    state_db: state.StateDB | None  # the database the decision read, None where there was none


def failed_reason(error: Exception) -> str:
    """The reason a stage whose step failed with ``error`` gives, on every surface."""
    return exceptions.describe_error(error)


def failed_decision(
    stage_name: str, error: Exception, after: skip.Decision | None
) -> skip.Decision:
    """The decision of a stage whose step failed with ``error``: ``cannot_run`` with no run key
    where no decision had returned, else the outcome, source and run key of ``after``, the last
    one; its reason is the error's (``failed_reason``). The run fails the stage whatever its
    outcome (``failed_result``)."""
    if after is None:
        return skip.make_decision(
            stage_name,
            "cannot_run",
            failed_reason(error),
            force=False,
            run_key=None,
            params=None,
            dep_hashes={},
        )
    return skip.make_decision(
        stage_name,
        after.outcome,
        failed_reason(error),
        force=False,
        run_key=after.run_key,
        params=None,
        dep_hashes={},
        source=after.source,
    )


def failed_result(decision: skip.Decision) -> StageResult:
    """The result of a stage that fails with ``decision`` (``failed_decision``, or ``decide``'s
    cannot_run): FAILED with its reason, outcome and run key. Its caller logs the one line that
    names the stage and why, so the console prints no second copy (``display_reason``)."""
    return StageResult(
        status=StageStatus.FAILED,
        reason=decision.reason,
        display_reason="",
        outcome=decision.outcome,
        run_key=decision.run_key,
        input_hash=None,
        output_lines=[],
    )


class StateDBs:
    """The state database of each state directory a run's settles, a walk's steps or a commit
    read, opened once and shared, each reading in transactions of its own: read-only, where a
    directory with no database yet is opened by the first step that finds one there, or, for a
    commit (``writes``), opened to write, made where there is none."""

    def __init__(self, *, writes: bool = False) -> None:
        self._writes: bool = writes
        self._lock: threading.Lock = threading.Lock()
        self._opened: contextlib.ExitStack = contextlib.ExitStack()
        self._dbs: dict[pathlib.Path, state.StateDB] = {}

    def get(self, state_dir: pathlib.Path) -> state.StateDB | None:
        """``state_dir``'s database; None, read-only, where there is none to read."""
        with self._lock:
            if state_dir not in self._dbs:
                db = self._opened.enter_context(
                    state.StateDB(state_dir)
                    if self._writes
                    else state.open_readonly(state_dir, create=False)
                )
                if db is None:
                    return None
                self._dbs[state_dir] = db
            return self._dbs[state_dir]

    def close(self) -> None:
        """Close every database this opened; every step that read one has ended."""
        with self._lock:
            self._dbs.clear()
            self._opened.close()


class Step:
    """One stage's step, which the run's settle, the prediction walk and ``pivot commit`` share:
    it makes the stage's state directory or tells why it cannot be made (``make_state_dir``),
    prepares the stage (``prepare``), reads its lock, builds the observer and decides it
    (``decide``), and names any error inside it the stage's (``run``). Only what the caller does
    with a decision differs. A step without writes (a prediction) meets, as reads tell, the
    errors the run's settle meets at its writes around the decision (``decide``).
    The worker still hashes the disk for its lock, which must record the bytes the stage read."""

    def __init__(  # noqa: PLR0913 - where the stage's step reads beside how it decides
        self,
        name: str,
        *,
        store: store_mod.WorkspaceStore,
        state_dir: pathlib.Path,
        project_root: pathlib.Path,
        force: bool,
        writes: bool,
    ) -> None:
        self.name: str = name
        self.store: store_mod.WorkspaceStore = store
        self.state_dir: pathlib.Path = state_dir
        self.project_root: pathlib.Path = project_root
        self.force: bool = force
        self.writes: bool = writes
        """Whether the step writes: the run's settle and ``pivot commit`` do; a prediction does
        not, and foresees the errors of the settle's writes instead (``decide``)."""
        self.decision: skip.Decision | None = None
        """The decision the step made last, None before one returns."""
        self.file_hash_entries: list[FileHashEntry] = []
        """The file-hash entry of each file every decision of the step read."""

    def run[T](self, body: Callable[[], T], failed: Callable[[skip.Decision, Exception], T]) -> T:
        """``body``'s result; for an ``Exception`` inside it, ``failed``'s for the stage's
        decision that names it (``failed_decision``). Cancellation is no ``Exception``
        (``KeyboardInterrupt``, ``SystemExit``, anyio's cancellation, ``exceptions.RunStopped``),
        so it passes, with no decision."""
        try:
            return body()
        except Exception as error:  # noqa: BLE001 - any error of a stage's step is the stage's
            return failed(failed_decision(self.name, error, self.decision), error)

    def tell(self, decision: skip.Decision | None) -> None:
        """Keep ``decision`` as the step's last; None as a decision starts, so an error in it
        comes after none."""
        self.decision = decision

    def read_lock(self) -> tuple[lock.StageLock, LockData | None]:
        """The stage's lock and what it records, None for a stage that has not run."""
        stage_lock = lock.StageLock(self.name, lock.get_stages_dir(self.state_dir))
        return stage_lock, stage_lock.read(cache_dir=self.store.cache_dir)

    def make_state_dir(self) -> None:
        """Make the stage's state directory, where its lock and records go
        (``state_dir.make_state_dir``); without ``writes``, raise the error making it meets, as
        reads tell (``state_dir.make_problem``)."""
        if self.writes:
            state_dir_mod.make_state_dir(self.state_dir)
        elif (problem := state_dir_mod.make_problem(self.state_dir)) is not None:
            raise problem

    def _foresee_locks(self, stage: skip.DecisionStage) -> None:
        """Raise what taking the artifact locks the run's settle takes before it decides meets
        (READ on the stage's dependencies and outputs, in ``state_dir``'s ``locks``): the check
        that names the settle's acquisition error (``artifact_lock.acquire_problem``); none where
        the settle refuses the params first (``skip.effective_params``), taking no lock."""
        if isinstance(skip.effective_params(stage, force=self.force), skip.Decision):
            return
        requests = artifact_lock.expand_lock_requests(
            stage.deps, stage.outs, self.project_root, outs_mode=artifact_lock.LockMode.READ
        )
        problem = artifact_lock.acquire_problem(self.state_dir / "locks", requests)
        if problem is not None:
            raise problem

    def _foresee_apply(  # noqa: PLR0913 - the decision beside the lock and database it read
        self,
        stage: skip.DecisionStage,
        decision: skip.Decision,
        lock_data: LockData | None,
        stage_lock: lock.StageLock,
        state_db: state.StateDB | None,
        *,
        no_commit: bool,
    ) -> None:
        """Raise what the run's settle meets applying ``decision`` before it writes, as reads
        tell: the restore of the outputs a matching lock records, or of a run-cache row's outputs
        (a remote row's objects reach the cache only in the run), then, committing, the write of
        the lock the row restores (``lock.StageLock.write_problem``), each with the stage's
        claims as the settle reads them (``stage_files.stage_claims``). It comes after the
        decision, as the run's apply does."""
        if decision.outcome not in ("restore", "run_cache"):
            return
        claims = stage_files.stage_claims(
            self.store,
            stage.outs,
            lock_data,
            None if state_db is None else state_db.get_no_commit_record(stage.name),
            self.project_root,
            stage_lock=stage_lock,
        )
        if decision.outcome == "restore":
            assert lock_data is not None, "a restore decision has a lock"
            stage_files.restore_outputs_to_hashes(
                self.store,
                decision.to_restore,
                lock_data["output_hashes"],
                state_db,
                listing_lock=None if "older_format" in lock_data else stage_lock,
                restore=False,
                foresee=True,
                claims=claims,
            )
            return
        row = decision.row
        assert row is not None, "a run-cache decision has its row"
        restored = try_skip_via_run_cache(
            row.entry,
            stage.outs,
            self.store,
            state_db,
            state_dir=self.state_dir,
            claims=claims,
            restore=False,
            foresee=True,
        )
        # A prediction downloads no remote row's objects, which the run restores once it has
        if no_commit or (restored is None and row.source == "local"):
            return
        problem = stage_lock.write_problem()
        if problem is not None:
            raise problem

    def decide(  # noqa: PLR0913 - the observer's sources beside the decision's own inputs
        self,
        stage: skip.DecisionStage,
        open_db: Callable[[], state.StateDB | None],
        *,
        waits_on: Sequence[str] = (),
        recovering: Collection[str] = (),
        known: Mapping[ArtifactIdentity, HashInfo] | None = None,
        lock_known: Mapping[ArtifactIdentity, HashInfo | None] | None = None,
        unreadable_listings: Mapping[ArtifactIdentity, str] | None = None,
        allow_missing: bool = False,
        tracked_files: dict[str, track.PvtData] | None = None,
        tracked_trie: pygtrie.Trie[str] | None = None,
        restored: explain.RestoredTracked | None = None,
        remote: RemoteRead | None = None,
        no_commit: bool = False,
    ) -> Decided:
        """Open the stage's state database (``open_db``, after the artifact locks, as the settle
        opens it once it holds them), read the stage's lock (``read_lock``), observe the
        workspace through that database and decide the stage on them (``skip.decide``),
        dependencies taking ``known``'s hashes before the disk's. A stage that waits on
        producers decides with no lock where its lock cannot be read: a run reads that lock when
        it settles the stage, once those producers are current; ``recovering`` names those of
        them that come up to date without running (``skip.decide``). The step keeps None as its
        decision first and the decision once it returns.

        Without writes, the step takes the run's settle's path with its writes off: before the
        lock it meets what the settle's artifact locks meet (``_foresee_locks``), and after the
        decision what its apply meets before writing (``_foresee_apply``; ``no_commit``, the
        run's ``--no-commit``, writes no lock), each as reads tell, so an error there is the
        stage's as the settle's is."""
        self.tell(None)
        # The run settles a stage that waits on producers only once they are current, so its
        # prediction meets none of that settle's writes yet
        foresees = not self.writes and not waits_on
        if foresees:
            self._foresee_locks(stage)
        state_db = open_db()
        try:
            stage_lock, lock_data = self.read_lock()
        except Exception:  # noqa: BLE001 - any error reading the lock, which the run meets later
            if not waits_on:
                raise
            stage_lock = lock.StageLock(self.name, lock.get_stages_dir(self.state_dir))
            lock_data = None
        entries = list[FileHashEntry]()
        hashed_dirs = dict[str, listing.HashedDirectory]()
        observer = Observer(
            self.store,
            state_db,
            state_dir=self.state_dir,
            project_root=self.project_root,
            known=known,
            lock_known=lock_known,
            allow_missing=allow_missing,
            tracked_files=tracked_files,
            tracked_trie=tracked_trie,
            file_hash_entries=entries,
            unreadable_listings=unreadable_listings,
            restored=restored,
            remote=remote,
            hashed_dirs=hashed_dirs,
        )
        try:
            decision = skip.decide(
                stage,
                lock_data,
                observer,
                force=self.force,
                waits_on=waits_on,
                recovering=recovering,
            )
        finally:
            self.file_hash_entries.extend(entries)
        self.tell(decision)
        if foresees:
            self._foresee_apply(
                stage, decision, lock_data, stage_lock, state_db, no_commit=no_commit
            )
        return Decided(decision, lock_data, stage_lock, entries, hashed_dirs, state_db)
