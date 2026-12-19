from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import os
import pathlib
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

from pivot import (
    code_files,
    exceptions,
    explain,
    loaded_source,
    reads,
    registry,
    run_history,
    skip,
    types,
)
from pivot.remote import run_cache
from pivot.storage import cache, listing, lock, stage_files, state, workspace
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

    from pivot import parameters, source_provenance
    from pivot import state_dir as state_dir_mod
    from pivot.storage import ownership, track
    from pivot.storage import store as store_mod


class StageCode(NamedTuple):
    """A stage's fingerprint as the one fingerprint function gives it (``stage_code``): what its
    decision compares, and what the worker that runs it is sent."""

    manifest: dict[str, str]
    """The stage's fingerprint (``_fingerprint``), as ``worker.WorkerStageInfo.fingerprint`` sends
    it."""
    effective: dict[str, str]
    """``manifest`` with the marks of the user modules it uses that changed after pivot loaded
    them or whose source pivot cannot read (``source_marked_fingerprint``)."""
    sources_token: str
    """The token of the loaded-source records the stage carries (``loaded_source.stage_records``)."""
    sources: dict[str, str] | None
    """Those records, where the worker's own token is another."""
    declared_code_files: tuple[str, ...]
    """A ``@no_fingerprint`` stage's declared code files, as spelled; none for any other."""
    unsafe_fingerprint: bool
    """Whether unsafe fingerprinting let a refusal of this fingerprint pass, as
    ``worker.WorkerStageInfo.unsafe_fingerprint`` sends it."""
    read_submodules: tuple[str, ...]
    """The submodules the stage reads through their packages, which the coordinator sends with it
    (``executor.core.add_sent_submodules``)."""


def stage_code(
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    project_root: pathlib.Path,
    *,
    view: state_dir_mod.View,
    restored: code_files.RestoredDigest | None = None,
) -> StageCode:
    """The fingerprint of the stage ``info`` registers (``_fingerprint``), from ``pipeline`` and
    the loaded-source records of its load: the one function the run's settle, the prediction walk
    and ``pivot commit`` take a stage's code from. What the fingerprint sets beside the manifest
    (``unsafe_fingerprint``, ``read_submodules``) is read at once, so the worker gets what this
    fingerprint set, whatever a later one sets there. The source check finds the stage's module
    through ``view`` (``source_marked_fingerprint``). ``restored``, a prediction's, gives the
    digest of each file the run's start restores (``restored_code``); the run's settle and
    ``pivot commit`` give none: their disk holds what the start restored.

    Raises:
        PivotError: The stage's definition cannot be fingerprinted, on the disk or through
            ``view``.
    """
    fingerprinted = _fingerprint(pipeline, info, project_root, view, restored)
    manifest = fingerprinted.manifest
    declared = code_files.declared_files(info, project_root)
    token, sources = loaded_source.stage_records(manifest, fingerprinted.records)
    effective = source_marked_fingerprint(
        manifest,
        func=info["func"],
        outs=info["outs"],
        no_fingerprint=info["no_fingerprint"],
        declared_code_files=declared,
        project_root=project_root,
        view=view,
        sources_token=token,
        sources=sources,
    )
    return StageCode(
        manifest,
        effective,
        token,
        sources,
        declared,
        fingerprinted.unsafe,
        fingerprinted.read_submodules,
    )


class _Fingerprint(NamedTuple):
    """A stage's fingerprint as ``stage_code`` takes it (``_fingerprint``)."""

    manifest: dict[str, str]
    unsafe: bool
    read_submodules: tuple[str, ...]
    # The loaded-source records it was computed from (``fingerprint.SourceEvidence.records``)
    records: Mapping[str, source_provenance.SourceWitness] | None


def _fingerprint(
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    project_root: pathlib.Path,
    view: state_dir_mod.View,
    restored: code_files.RestoredDigest | None,
) -> _Fingerprint:
    """The fingerprint of the stage ``info`` registers: the registry's, the disk's
    (``ensure_fingerprint``), where it holds each code file's entry that a fingerprint computed
    now gives through ``view`` and ``restored`` (``code_files.current``, which raises that
    fingerprint's error for a code file missing there). Else, for a ``@no_fingerprint`` stage,
    that fingerprint, computed now and kept in no cache (``registry.fingerprint_through``): where
    the run's earlier writes lead a code file to another file or the run's start restores one,
    and where the disk's fingerprint fails, as the run's need not: the restore writes a file the
    disk lacks, or the run fails first on a code file its start removes. A watch or serve
    session's run, whose start cached the fingerprint before those writes, takes it so as a
    one-shot run computes it at the stage's turn."""
    try:
        cached = pipeline.ensure_fingerprint(info["name"])
    except exceptions.PivotError:
        if not info["no_fingerprint"]:
            raise
    else:
        hashed = info["hashed_code_files"] if "hashed_code_files" in info else {}
        if code_files.current(
            info, project_root, view, code_files.Cached(cached, hashed), restored
        ):
            return _Fingerprint(
                cached,
                info["unsafe_fingerprint"],
                info["read_submodules"] if "read_submodules" in info else (),
                info["source_evidence"].records if "source_evidence" in info else None,
            )
    computed, evidence = registry.fingerprint_through(info, view, restored)
    return _Fingerprint(
        computed.manifest, computed.unsafe, computed.read_submodules, evidence.records
    )


def used_modules(
    func: Callable[..., Any],
    no_fingerprint: bool,
    declared_code_files: tuple[str, ...],
    manifest: dict[str, str],
    project_root: pathlib.Path,
    view: state_dir_mod.View,
) -> tuple[dict[str, str], set[str]]:
    """The entries of ``manifest`` a source check reads, and the user modules the stage's code
    is: a ``@no_fingerprint`` stage's declared files (its loaders' entries kept, the files that
    no run read marked unreadable), else the module that defines ``func`` when pivot holds a
    record of it or its file, resolved through ``view`` (``View.resolve``: a prediction's, as
    the run's writes before the stage leave the workspace; the disk for the run), lies in
    ``project_root``."""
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
    if loaded_source.coordinator_record(stage_func.__module__) is not None:
        used.add(stage_func.__module__)
        return manifest, used
    stage_file = inspect.getsourcefile(stage_func)
    if isinstance(stage_file, str) and view.resolve(pathlib.Path(stage_file)).is_relative_to(
        project_root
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
    view: state_dir_mod.View,
    sources_token: str,
    sources: dict[str, str] | None,
) -> dict[str, str]:
    """``manifest`` with the marks of the user modules the stage uses that changed after pivot
    loaded them or whose source pivot cannot read (``loaded_source.check_stage`` against the
    loaded-source records ``sources_token`` and ``sources``); ``manifest`` itself when none
    does. The stage's own module is found through ``view`` (``used_modules``)."""
    outputs = {types.identity_key(out.identity) for out in outs}
    checked_manifest, used = used_modules(
        func, no_fingerprint, declared_code_files, manifest, project_root, view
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
    view: state_dir_mod.View,
    restored: code_files.RestoredDigest | None = None,
) -> Prepared:
    """The stage ``info`` registers, built from that registry entry, its code (``stage_code``,
    reading through ``view`` and ``restored``) and ``overrides``. The fingerprint comes first:
    it sets the entry's ``unsafe_fingerprint``."""
    code = stage_code(pipeline, info, project_root, view=view, restored=restored)
    return Prepared(
        skip.DecisionStage.of(info, fingerprint=code.effective, overrides=overrides), code
    )


_FINGERPRINTING_POLL_SECONDS = 0.1
"""How often a step waiting for the fingerprinting lock looks at its run's stop flag."""


def prepare_held(  # noqa: PLR0913 - the lock and the stop flag beside the stage's
    fingerprinting: threading.Lock | None,
    pipeline: registry.PipelineLike,
    info: registry.RegistryStageInfo,
    *,
    overrides: parameters.ParamsOverrides | None,
    project_root: pathlib.Path,
    view: state_dir_mod.View,
    stop: threading.Event | None = None,
    restored: code_files.RestoredDigest | None = None,
) -> Prepared:
    """``prepare``, holding ``fingerprinting`` where given (``engine.Engine.fingerprinting``): how
    the run's settle, the prediction walk and ``pivot commit`` prepare a stage, the walk's
    through its view and the digests of the files the run's start restores (``restored``,
    ``restored_code``), the others' through the disk (``view``). With ``stop``, the run's, a
    wait for the lock ends with ``exceptions.RunStopped`` once it is set, as a settle's waits for
    an artifact lock and the naming lock end; a free lock is taken while it is set."""
    held = functools.partial(
        prepare,
        pipeline,
        info,
        overrides=overrides,
        project_root=project_root,
        view=view,
        restored=restored,
    )
    if fingerprinting is None:
        return held()
    if stop is None:
        fingerprinting.acquire()
    else:
        while not fingerprinting.acquire(timeout=_FINGERPRINTING_POLL_SECONDS):
            if stop.is_set():
                raise exceptions.RunStopped(
                    f"stopped while waiting to fingerprint stage {info['name']}"
                )
    try:
        return held()
    finally:
        fingerprinting.release()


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


def try_skip_via_run_cache(  # noqa: PLR0913 - the row's restore beside how far it goes
    entry: run_history.RunCacheEntry,
    stage_outs: list[types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    state_db: state.StateDB | None,
    *,
    state_dir: pathlib.Path | None = None,
    claims: ownership.StageClaims | None = None,
    restore: bool = True,
    published: cache.Published,
    through: state_dir_mod.View | cache.ForeseenRestores,
    stop: threading.Event | None = None,
) -> RunCacheSkipResult | None:
    """Restore all cached outputs from the run-cache row ``entry``: the local one
    (``run_cache_row``) or one read from the remote (``executor.settle``), with ``state_dir``
    the restore's (``stage_files.restore_outputs_to_hashes``). With ``restore`` False, only check
    that every output can be restored, writing nothing to the workspace or cache, and, where
    ``through`` is a prediction's foreseen restores (what its earlier restores leave), raise what
    the restore meets before it writes, as reads tell. ``published`` is what the run's downloads
    put into the cache before it restores (``cache.Published``; the run's is empty): the read
    objects' check and the restore read the cache as they leave it (``reads.unavailable``,
    ``stage_files.restore_outputs_to_hashes``). The outputs' check reads the workspace through
    ``through``: a view (a prediction's decision's, as the run's writes before the stage leave
    it; the disk, ``workspace.DISK``, for the run) or the foreseen restores' ``workspace``. Once
    ``stop`` is set, a wait for an output's restore lock ends with ``exceptions.RunStopped``.

    No lock records the entry's outputs until one is written (never, under ``--no-commit``), so
    each restore records the ``*.pvt`` members it writes as the stage's (``claims``) first. An
    entry whose run read objects by hash that are unavailable when it restores
    (``reads.unavailable``) is not used: the lock written from it would record objects the stage
    cannot read again.
    """
    entry_reads = entry["reads"] if "reads" in entry else []
    if entry_reads and reads.unavailable(entry_reads, published) is not None:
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
        report_changes=True,
        file_hash_entries=restored_entries,
        claims=claims,
        recorded_by=listing.RUN_CACHE_ROW_RECORDS,
        published=published,
        through=through,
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
    store: store_mod.WorkspaceStore,
    unavailable: list[types.ArtifactRef],
    view: state_dir_mod.View,
) -> str:
    """Say why a stage whose lock is current must still run to regenerate ``unavailable``: a
    metric output is changed where its path reaches an entry, symlinks followed, as ``view``
    reads the workspace (a prediction's, as the run's writes before the stage leave it; the disk
    for the run), else missing."""
    if any(ref.tag is not types.ArtifactTag.METRIC for ref in unavailable):
        return explain.OUTPUTS_MISSING_REASON
    changed = list[str]()
    missing = list[str]()
    for ref in unavailable:
        key = types.identity_key(ref.identity)
        present = view.access(store.resolve_display_path(ref), os.F_OK)
        (changed if present else missing).append(key)
    reasons = list[str]()
    if changed:
        reasons.append(f"Metric output changed: {', '.join(changed)}")
    if missing:
        reasons.append(f"Metric output missing: {', '.join(missing)}")
    return "; ".join(reasons)


def _current_stage_lock(
    stage_name: str, state_dir: pathlib.Path, view: state_dir_mod.View
) -> lock.StageLock:
    """A ``StageLock`` on the stages directory of the stage's current lock in ``state_dir`` or
    the project's other state directory, as ``view`` reads both (``lock.current_stages_dir``),
    for a caller that read the lock already: its ``path``, listings and restart proof are those
    of that lock."""
    return lock.StageLock(
        stage_name, lock.current_stages_dir(lock.get_stages_dir(state_dir), stage_name, view)
    )


class TrackedFiles(NamedTuple):
    """How a prediction's decisions count tracked files (``Observer``): with ``allow_missing``,
    each of ``files`` as present with its ``.pvt``'s hash; ``trie``, their paths; ``restored``,
    the missing ones a ``--checkout-missing`` restore brings back (``status.walk_plan``);
    ``start``, the workspace as the run's start finds it once its step 4 ran
    (``start.Start.tracked_view``), which no later write of the run reaches: a tracked
    directory no restore brings back is read through it, as the start reads it, and one a
    restore brings back takes the listing that restore read (``explain.find_tracked_hash``)."""

    allow_missing: bool
    files: dict[str, track.PvtData] | None
    trie: pygtrie.Trie[str] | None
    restored: explain.RestoredTracked | None
    start: state_dir_mod.View


UNTRACKED = TrackedFiles(
    allow_missing=False, files=None, trie=None, restored=None, start=workspace.DISK
)
"""What the run's settle and ``pivot commit`` decide with: the disk alone."""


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
        tracked: TrackedFiles = UNTRACKED,
        file_hash_entries: list[FileHashEntry] | None = None,
        unreadable_listings: Mapping[ArtifactIdentity, str] | None = None,
        view: state_dir_mod.View,
        remote: RemoteRead | None = None,
        claims: ownership.StageClaims | None = None,
        hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
        published: cache.Published,
    ) -> None:
        self.store: store_mod.WorkspaceStore = store
        self.state_db: state.StateDB | None = state_db
        self.state_dir: pathlib.Path = state_dir
        self.project_root: pathlib.Path = project_root
        self.known: Mapping[ArtifactIdentity, HashInfo] = known if known is not None else {}
        self.lock_known: Mapping[ArtifactIdentity, HashInfo | None] = (
            lock_known if lock_known is not None else {}
        )
        self.tracked: TrackedFiles = tracked
        self.file_hash_entries: list[FileHashEntry] | None = file_hash_entries
        self.unreadable_listings: Mapping[ArtifactIdentity, str] | None = unreadable_listings
        # How the stage's dependencies and outputs are read: a prediction's view of the
        # workspace as the run's writes before the stage leave it; the disk for the run
        self.view: state_dir_mod.View = view
        self.remote: RemoteRead | None = remote
        self.claims: ownership.StageClaims | None = claims
        # Receives each directory dependency hashed from the disk, by hash, with its listing
        self.hashed_dirs: dict[str, listing.HashedDirectory] | None = hashed_dirs
        # What the run's downloads put into the cache (the run's is empty): every read of the
        # cache below consults it, as the run reads the cache those downloads left
        self.published: cache.Published = published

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
            allow_missing=self.tracked.allow_missing,
            tracked_files=self.tracked.files,
            tracked_trie=self.tracked.trie,
            restored=self.tracked.restored,
            tracked_view=self.tracked.start,
            view=self.view,
            file_hash_entries=self.file_hash_entries,
            hashed_dirs=self.hashed_dirs,
            published=self.published,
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
            lock.get_stages_dir(self.state_dir), name, outs, lock_data, self.view
        )

    def unavailable_reads(self, lock_data: LockData) -> UnavailableReads | None:
        return reads.lock_unavailable(lock_data, self.published)

    def outputs(
        self, stage: skip.DecisionStage, lock_data: LockData
    ) -> stage_files.OutputRestoreResult:
        listing_lock = (
            _current_stage_lock(stage.name, self.state_dir, self.view)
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
            published=self.published,
            through=self.view,
        )

    def unavailable_outputs_reason(self, unavailable: list[types.ArtifactRef]) -> str:
        return _unavailable_outputs_reason(self.store, unavailable, self.view)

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
            published=self.published,
            through=self.view,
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
        published: cache.Published,
        view: state_dir_mod.View,
    ) -> dict[ArtifactIdentity, HashInfo]:
        """The hash of each of ``deps`` a recorded result gives: an output's, and a file's of a
        directory output, from the directory's listing as the run reads it once its downloads ran
        (``explain.listed_file_hashes`` with ``published``, each listing read once, beside its
        producer's current lock as ``view`` reads it).
        ``unreadable`` receives why for each dependency on a listing that cannot be used; any
        other dependency is left to be hashed from the disk."""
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
                published=published,
                view=view,
            )
        )
        return hashes


def decided_result(
    lock_data: LockData | None, *, row_lock: LockData | None = None
) -> Produced | None:
    """The decided result a stage gives the stages that read its outputs (``Producers.record``),
    by the one rule the run's settle and the prediction walk follow: where a run-cache row
    resolves it, the lock that row's restore writes (``row_lock``); else its lock
    (``lock_data``), where it skips or is restored. None where it has neither."""
    given = lock_data if row_lock is None else row_lock
    return None if given is None else Produced(given["output_hashes"], given)


def ran_result(output_hashes: Mapping[str, HashInfo]) -> Produced:
    """The decided result a stage a worker ran gives the stages that read its outputs
    (``Producers.record``): its result's output hashes, by output key, beside no lock, as its
    worker wrote that lock in its own process."""
    return Produced(
        {types.identity_from_key(key): hash_info for key, hash_info in output_hashes.items()}, None
    )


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
    return skip.make_decision(
        stage_name,
        "cannot_run" if after is None else after.outcome,
        failed_reason(error),
        force=False,
        run_key=None if after is None else after.run_key,
        params=None,
        dep_hashes={},
        source=None if after is None else after.source,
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
    """The state database of each state directory a run, a prediction walk or a commit reads or
    writes, each opened once and shared: read-only (``read``), each reader in transactions of its
    own, where a directory with no database yet is opened by the first reader that finds one
    there; and to write (``write``), made where there is none."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._opened: contextlib.ExitStack = contextlib.ExitStack()
        self._read: dict[pathlib.Path, state.StateDB] = {}
        self._written: dict[pathlib.Path, state.StateDB] = {}

    def read(self, state_dir: pathlib.Path) -> state.StateDB | None:
        """``state_dir``'s database to read, from any thread; None where there is none to read."""
        with self._lock:
            if state_dir not in self._read:
                db = self._opened.enter_context(state.open_readonly(state_dir, create=False))
                if db is None:
                    return None
                self._read[state_dir] = db
            return self._read[state_dir]

    def write(self, state_dir: pathlib.Path) -> state.StateDB:
        """``state_dir``'s database to write, made where there is none. Only one thread writes
        (the run's event loop, the commit's own), so it takes no lock."""
        db = self._written.get(state_dir)
        if db is None:
            db = self._written[state_dir] = state.StateDB(state_dir)
        return db

    def close(self) -> None:
        """Close every database this opened; every reader and writer of one has ended."""
        with self._lock:
            self._read.clear()
            self._opened.close()
        for db in self._written.values():
            db.close()
        self._written.clear()


def restored_code(tracked: TrackedFiles) -> code_files.RestoredDigest | None:
    """The digest a prediction's fingerprint takes for a code file the run's start restores
    (``--checkout-missing``, ``TrackedFiles.restored``): the hash its restored path's ``.pvt`` or
    the listing that path's restore read records for it (``explain.restored_hash``), as a
    restored dependency takes its hash (``explain.dependency_hashes``); None where the plan
    restores nothing."""
    if tracked.restored is None:
        return None
    return functools.partial(_restored_hash, tracked.restored)


def _restored_hash(restored: explain.RestoredTracked, path: pathlib.Path) -> str | None:
    """The hash the restore gives the file at ``path``, a resolved path, where ``path`` is or
    lies inside a path ``restored`` brings back; None elsewhere, and for a directory."""
    found = explain.restored_hash(path, restored)
    return None if found is None or types.is_dir_hash(found) else found["hash"]


class Step:
    """One stage's step, which the run's settle, the prediction walk and ``pivot commit`` share:
    it is opened (``executor.settle.open_step``: its state directory, the stage prepared under the
    fingerprinting lock, its producers' hashes and its params), reads the stage's lock, builds
    the observer and decides the stage (``decide``), and names any error inside it the stage's
    (``run``). The writes around a decision are those of the settle's one sequence
    (``executor.settle.StepWrites``), which the run makes and a prediction foresees.
    The worker still hashes the disk for its lock, which must record the bytes the stage read."""

    def __init__(
        self,
        name: str,
        *,
        store: store_mod.WorkspaceStore,
        state_dir: pathlib.Path,
        project_root: pathlib.Path,
        force: bool,
    ) -> None:
        self.name: str = name
        self.store: store_mod.WorkspaceStore = store
        self.state_dir: pathlib.Path = state_dir
        self.project_root: pathlib.Path = project_root
        self.force: bool = force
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

    def read_lock(
        self, foresee: lock.ForeseenStores | None
    ) -> tuple[lock.StageLock, LockData | None]:
        """The stage's lock and what it records, None for a stage that has not run, read through
        the disk, or with ``foresee``, a prediction's, through its view; a lock an older pivot
        wrote stores its inline listings in the cache, or, with ``foresee``, writes nothing and
        keeps them in the walk's model of it (``lock.StageLock.read``)."""
        stage_lock = lock.StageLock(self.name, lock.get_stages_dir(self.state_dir))
        return stage_lock, stage_lock.read(cache_dir=self.store.cache_dir, foresee=foresee)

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
        tracked: TrackedFiles = UNTRACKED,
        remote: RemoteRead | None = None,
        published: cache.Published,
        foresee: lock.ForeseenStores | None,
    ) -> Decided:
        """Open the stage's state database (``open_db``, after the settle's artifact locks, as the
        settle opens it once it holds them), read the stage's lock (``read_lock``), observe the
        workspace through that database, tracked files as ``tracked`` counts them and the cache
        as ``published`` says the run's downloads leave it (the run's is empty), the workspace
        through ``foresee``'s view (a prediction's, as the run's writes before the stage leave
        it; the disk for the run, ``lock.view_of``), and decide the stage on them
        (``skip.decide``), dependencies taking ``known``'s hashes before the disk's. ``foresee``
        is a prediction's stores, whose model of the cache is ``published``: its read of a lock an
        older pivot wrote keeps the listings that lock holds inline there, writing nothing
        (``lock.ForeseenStores``); None for the run and ``pivot commit``, whose read stores them
        in the cache. A stage that waits on producers decides with no lock where its lock cannot
        be read: a run reads that lock when it settles the stage, once those producers are
        current; ``recovering`` names those of them that come up to date without running
        (``skip.decide``). The step keeps None as its decision first and the decision once it
        returns."""
        self.tell(None)
        state_db = open_db()
        try:
            stage_lock, lock_data = self.read_lock(foresee)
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
            tracked=tracked,
            file_hash_entries=entries,
            unreadable_listings=unreadable_listings,
            view=lock.view_of(foresee),
            remote=remote,
            hashed_dirs=hashed_dirs,
            published=published,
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
        return Decided(decision, lock_data, stage_lock, entries, hashed_dirs, state_db)
