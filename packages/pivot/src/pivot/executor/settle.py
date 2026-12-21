from __future__ import annotations

import abc
import contextlib
import dataclasses
import functools
import logging
import os
from typing import TYPE_CHECKING, Any, NamedTuple, final, override

from pivot import (
    decision_inputs,
    exceptions,
    explain,
    inline_settle,
    reads,
    run_history,
    skip,
    stage_code,
    stage_io,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.executor import worker

# The engine's name for an inline settle's restart (``settle_stage``); the steps below the
# settle raise it from the module they all import
from pivot.inline_settle import MustWait as MustWait
from pivot.remote import protocol, run_cache
from pivot.storage import artifact_lock, cache, listing, lock, naming, ownership, stage_files, state
from pivot.storage import store as store_mod
from pivot.storage import workspace as workspace_mod
from pivot.types import (
    ArtifactIdentity,
    DeferredWrites,
    FileHashEntry,
    HashInfo,
    LockData,
    StageResult,
    StageStatus,
)

if TYPE_CHECKING:
    import pathlib
    import threading
    from collections.abc import Callable, Collection

_logger = logging.getLogger(__name__)


class SettleRequest(NamedTuple):
    """What the settle of one stage takes from its run (``settle_stage``)."""

    prepare: Callable[[], stage_code.Prepared]
    """The stage, built from its registry entry, its code and the run's params overrides
    (``stage_code.prepare_held``)."""
    run_id: str
    force: bool
    no_commit: bool
    project_root: pathlib.Path
    state_dir: pathlib.Path
    """The stage's state directory: its lock, its artifact locks and its records."""
    store_spec: store_mod.StoreSpec


class Settled(NamedTuple):
    """What the settle of one stage did (``settle_stage``)."""

    decision: skip.Decision  # the decision the settle applied, its last
    result: (
        StageResult | None
    )  # CACHED (skip, restore, run_cache) or FAILED (cannot_run, or an error); None: run it
    held: artifact_lock.LockHandle | None  # run: READ on deps and WRITE on outs, held until it ends
    remote_miss: str | None  # why the remote's row restored nothing (``run_cache.describe_miss``)
    remote_unreachable: bool  # this settle's row read found the remote unreachable
    # The file hashes the decisions read that ``result`` does not carry, kept where the stage's
    # state directory holds a database to save them in (``_Settle._kept``), for the coordinator to
    # save with the stage's writes when it ends
    file_hash_entries: list[FileHashEntry]
    # The code the decisions compared, for the worker a stage sent to run gets; None where
    # preparing the stage failed
    code: stage_code.StageCode | None
    # A cached stage's decided result, for the stages that read its outputs; None otherwise
    produced: decision_inputs.Produced | None


def with_file_hashes(result: StageResult, entries: list[FileHashEntry]) -> StageResult:
    """``result`` with ``entries`` (``Settled.file_hash_entries``) ahead of its own file hashes
    in its deferred writes: the stage's completion saves both, its own winning for one path."""
    if not entries:
        return result
    deferred = result["deferred_writes"].copy() if "deferred_writes" in result else DeferredWrites()
    own = deferred["file_hash_entries"] if "file_hash_entries" in deferred else []
    deferred["file_hash_entries"] = [*entries, *own]
    merged = result.copy()
    merged["deferred_writes"] = deferred
    return merged


def report_failure(stage_name: str, decision: skip.Decision, error: BaseException) -> None:
    """Log the one line that names ``stage_name`` and why it failed, ``decision``'s reason
    (``decision_inputs.failed_decision``'s, the one formatter's), with ``error``'s traceback at
    debug level, which --verbose shows. The stage's result keeps the console from printing a
    second copy (``decision_inputs.failed_result``)."""
    _logger.error("Stage %s failed: %s", stage_name, decision.reason)
    _logger.debug("Traceback of stage %s's failure", stage_name, exc_info=error)


def settle_stage(  # noqa: PLR0913 - the run's shared state each settle reads beside its stage's
    stage_name: str,
    request: SettleRequest,
    cache_dir: pathlib.Path,
    *,
    remote: run_cache.RemoteRef | None,
    remote_unreachable: threading.Event,
    producers: decision_inputs.Producers | None = None,
    on_lock_status: artifact_lock.StatusCallback | None = None,
    read_dbs: decision_inputs.StateDBs | None = None,
    stop: threading.Event | None = None,
    inline: bool = False,
) -> Settled:
    """Decide ``stage_name`` and do what the decision says, in the coordinator's process: no
    worker decides. Its sequence (``_Settle.settle``) is the one each prediction of the run takes
    with its writes foreseen (``foresee_stage``); here each write is made (``StepWrites``).

    The step is opened first (``open_step``): the stage's state directory made, the stage
    prepared (``request.prepare``), and its params checked, before any artifact lock
    (``skip.effective_params``): params that do not validate fail the stage (cannot_run), with no
    lock file made. Under READ on its dependencies and outputs the settle reads the stage's lock
    and decides it. A skip records the stage's membership (``record_membership``, not under
    ``--no-commit``) and caches it; a stage that cannot run fails. For a restore, a run-cache row
    or a run, it lets READ go, takes READ on the dependencies and WRITE on the outputs, reads the
    lock again and decides again, since another process may have written in between: a restore
    writes the outputs from the cache; a row is restored, its lock and deferred writes written,
    inside one naming unit, where the local row is read again (a row a prune removed, or one the
    restore cannot use, sends the settle back to decide once more); a run keeps the locks for the
    worker. Every result carries the decision's outcome and run key, and the file hashes that
    decision and the restore read. ``Settled.file_hash_entries`` holds those the earlier
    decisions read (all of them for a stage sent to run) where the stage's state directory holds
    a database to save them in, for the coordinator to save with the stage's other writes; each
    decision under WRITE that reads that database matches them first
    (``state.StateDB.with_known_file_hashes``). A restore that finds nothing to restore again
    after that second decision raises ``exceptions.CacheRestoreError`` inside the step.

    Each decision takes a dependency's hash from the decided result of its producer in the run
    that ``producers`` records, before the disk's (``decision_inputs.Producers.hashes``).

    The step's error rule (``decision_inputs.Step.run``): an ``Exception`` anywhere in the settle,
    preparing the stage, reading its lock or its database, deciding, its artifact locks or the
    apply, fails the stage with that error as its reason, cannot_run with no run key where no
    decision had returned, else with the outcome and run key of the last one; the file hashes
    its decisions read are saved, every artifact lock let go, and one line names the stage and
    why. Cancellation is no ``Exception``, and passes; a stop (``exceptions.RunStopped``) saves
    the file hashes its decisions read first, as that rule does.

    ``cache_dir`` is the cache root the engine resolved (the directory holding ``files/``),
    whose naming lock a restore takes. ``remote`` is the run's remote whose run-cache rows the
    decision under WRITE reads, None for none; the read downloads every object a row names into
    the cache, at most once for a run key in this settle. The decision under READ reads no remote
    row: a row only turns a run into a run-cache restore, and both go on to WRITE. Once any
    settle of the run finds the remote unreachable, it sets ``remote_unreachable``, and no settle
    reads the remote after that. ``on_lock_status`` is told each time an artifact lock is not
    free yet (``artifact_lock.LocalFlockLockService.acquire_many``). ``read_dbs`` holds the run's
    state databases, shared by its settles, which read them (``decision_inputs.StateDBs.read``);
    without it, the settle opens its own for its decisions. Once ``stop`` is set, a wait for an
    artifact lock, the naming lock or an output's restore lock, and a read of the remote's row,
    end with ``exceptions.RunStopped``.

    With ``inline``, the settle runs on the event loop's thread, where nothing may wait. At the
    first step that would wait or do work that grows with a file's size it lets every artifact
    lock it holds go and raises ``MustWait``, naming that step, for the caller to settle the stage
    again from the start on a worker thread, which decides as a settle there always decides: an
    artifact lock or the fingerprinting lock that is not free on a first try, a recompute of the
    fingerprint, a hash of bytes the file-hash cache lacks, a read of a lock or a listing that is
    not a regular file, an ordering of a stage's locks in two state directories, a read of the
    remote's row, a restore of outputs or of a row (which copies or links files and waits for
    the naming and restore locks), a membership record that writes a state database, and any
    error, whose failure the settle there meets and reports, its file hashes saved there
    (``failed``). It writes no record before the last of these: what it may write first repeats
    safely (the state directory, empty artifact lock files, an older lock's listings put in the
    cache), and the one record it writes, a skip's membership in its lock, is replaced whole
    (``cache.atomic_write_file``). It never calls ``on_lock_status``.
    """
    own_dbs = read_dbs is None
    dbs = decision_inputs.StateDBs() if read_dbs is None else read_dbs
    on_loop = inline_settle.Inline() if inline else None
    entered = None if on_loop is None else inline_settle.enter(on_loop)
    try:
        store = store_mod.store_from_spec(request.store_spec)
        one = _Settle(
            step=decision_inputs.Step(
                stage_name,
                store=store,
                state_dir=request.state_dir,
                project_root=request.project_root,
                force=request.force,
            ),
            writes=StepWrites(
                RunWrites(
                    cache_dir=cache_dir,
                    project_root=request.project_root,
                    project_state_dir=state_dir_mod.locate_state_dir(request.project_root),
                    run_id=request.run_id,
                    stop=stop,
                    on_lock_status=on_lock_status,
                ),
                cache.Published(store.cache_dir),
            ),
            prepare=request.prepare,
            no_commit=request.no_commit,
            store=store,
            producers=producers,
            state_dbs=dbs,
            tracked=explain.UNTRACKED,
            rows=None
            if remote is None or store.cache_dir is None
            else _RemoteRows(remote, remote_unreachable, store.cache_dir, stop),
            inline=on_loop,
        )
        try:
            return one.step.run(one.settle, one.failed)
        except exceptions.RunStopped:
            one.save_read_hashes()
            raise
    finally:
        if entered is not None:
            inline_settle.leave(entered)
        if own_dbs:
            dbs.close()
        # An exception that leaves pivot's own I/O here, as a failed write of the lock, is kept in
        # this thread's stage state (`stage_io`), and a coordinator thread settles many stages:
        # drop it with its frames.
        stage_io.clear()


def foresee_stage(  # noqa: PLR0913 - the walk's sources beside the stage's step
    step: decision_inputs.Step,
    prepare: Callable[[], stage_code.Prepared],
    *,
    store: store_mod.WorkspaceStore,
    producers: decision_inputs.Producers,
    selected: Collection[str] | None,
    resolved: explain.ResolvedListingLookup | None,
    state_dbs: decision_inputs.StateDBs,
    tracked: explain.TrackedFiles,
    rows: RowReads | None,
    foresight: Foresight,
    no_commit: bool,
) -> tuple[skip.Decision, decision_inputs.Decided | None, StageResult | None]:
    """The run's settle of ``step``'s stage (``settle_stage``) as a prediction of the run takes
    it: the same sequence, each write foreseen (``StepWrites``, with the walk's ``foresight``),
    so the stage fails where and as the run's settle fails it, writing nothing; each error the
    settle fails it with is raised, for the step's error rule to name the stage's
    (``decision_inputs.Step.run``). It decides where the run decides, under its READ and again
    under its WRITE, though a prediction takes and lets go of no lock. Its dependencies take the
    hashes of ``producers``' decided results, of the ``selected`` producers alone where given, a
    listing of one a row resolves read through ``resolved`` (``open_step``); its decision reads
    ``state_dbs``, counts tracked files as ``tracked`` does, reads its dependencies and outputs
    as the run's writes so far leave them (``Foresight.workspace``), and reads the remote's rows
    through ``rows``, which downloads nothing. ``no_commit`` is the run's ``--no-commit``, under
    which no lock is written. Returns the decision, what it read (None where the params refused
    the stage before any lock, as the run refuses them), and the result the settle applied, with
    the deferred writes the run's coordinator applies for a stage that succeeds (None for a stage
    the run sends to a worker)."""
    one = _Settle(
        step=step,
        writes=StepWrites(None, foresight.published, foresight),
        prepare=prepare,
        no_commit=no_commit,
        store=store,
        producers=producers,
        state_dbs=state_dbs,
        selected=selected,
        resolved=resolved,
        tracked=tracked,
        rows=rows,
    )
    settled = one.settle()
    return settled.decision, one.decided, settled.result


class Foresight(NamedTuple):
    """What a prediction's reads and foreseen writes read beside the disk (``StepWrites``,
    ``decision_inputs.Step.decide``): one for each walk, as what the run's downloads, writes and
    removals do stays for the rest of the run."""

    published: cache.Published
    """What the run's downloads and reads of locks put into the cache before each read the walk
    foresees: the remote rows the walk read and the listings each lock an older pivot wrote
    holds inline, from the stage that read each on (``status._WalkRows``,
    ``lock.ForeseenStores``; ``cache.Published`` names every writer)."""
    restores: cache.ForeseenRestores
    """What the walk's foreseen restores leave for its later ones (``cache.restore_problem``)."""

    @property
    def workspace(self) -> workspace_mod.Foreseen:
        """The walk's one view of the workspace as the run's writes so far leave it
        (``cache.ForeseenRestores.workspace``): the paths its removals of instances no plan holds
        delete, those its start makes and then those of each mapped stage it expanded
        (``orphans.orphan_removal``), and the write bits its chmods set, which every decision and
        foreseen write of the walk reads through."""
        return self.restores.workspace

    def lock_stores(self) -> lock.ForeseenStores:
        """How the walk's reads of locks keep the listings a lock an older pivot wrote holds
        inline, which the run's reads store in the cache (``lock.StageLock.read``): in the walk's
        model of the cache (``published``), writing nothing, the store's staging and each such
        read reading the workspace through the walk's view (``workspace``). Every holder of a
        walk's foresight takes them from here: its steps (``StepWrites``), its removals
        (``orphans.RemovalWrites``), the walk itself and, once it ends, a command's own reads
        (``status.WalkResult.stores``)."""
        return lock.ForeseenStores(self.published, self.workspace)


class RunWrites(NamedTuple):
    """Where the run's settle of a stage makes its writes (``StepWrites``)."""

    cache_dir: pathlib.Path
    """The cache root the engine resolved (the directory holding ``files/``), whose naming lock a
    restore takes and in whose register it records the project first."""
    project_root: pathlib.Path
    project_state_dir: pathlib.Path
    """The project's state directory (``state_dir.locate_state_dir``), which that register names."""
    run_id: str
    """The run whose id a lock written from a run-cache row records."""
    stop: threading.Event | None
    """Once set, a wait for an artifact lock, the naming lock or an output's restore lock ends
    with ``exceptions.RunStopped``."""
    on_lock_status: artifact_lock.StatusCallback | None
    """Told each time an artifact lock is not free yet."""


@final
class StepWrites:
    """Each write point of a stage's step, one method each, in the one sequence the run's settle
    and each prediction of the run take (``open_step``, ``_Settle.settle``): made, as the run's
    settle makes it (``run`` says where), or foreseen (no ``run``), as a prediction checks it
    (``foresee_stage``).

    A foreseen write makes nothing: it raises the error the write meets as reads tell, which the
    step then fails the stage with as it fails it with that write's own error, so the prediction
    ends where and as the run's settle ends. What only the write tells (a full disk, an I/O
    error, a change between the read and the write) is the run's alone. A foreseen artifact lock
    holds nothing and waits for no other process. A foreseen naming unit takes no lock: the
    prediction foresaw the registration it makes at its start (``naming.check_use``). Every read
    of the cache a step makes, in the run and in a prediction, reads it as the run's downloads
    leave it (``published``; the run's is empty, since its downloads are in the cache): the row
    reads of the stage's ancestors and its own come before its restore in the run; a row a stage
    the DAG does not order before it read comes before it only with one worker
    (``core.max_workers: 1``), since the run settles stages the DAG does not order at once, and a
    walk applies every earlier read. A foreseen restore checks each output as the run's restore
    meets it, as far as the run's restore goes, and reads what the walk's earlier foreseen
    restores leave (``foresight``, ``Foresight.restores``, ``cache.restore_problem``) and the
    workspace as the run's writes before it leave it (``view``, ``Foresight.workspace``; the
    run's step reads the disk, ``workspace.DISK``); the run's step and ``pivot commit``'s, which
    foresees no restore, have no ``foresight``. Every decision of the step reads its dependencies
    and outputs through ``view`` too. A membership record fails no stage, and a record of the
    ``*.pvt`` members a restore writes fails one only where the write itself fails: the database
    it writes is the project's, as a run refuses a pipeline whose stages keep state under another
    root (``discovery.require_project_roots``), and one this user cannot write refuses the run at
    its start, as it refuses ``pivot commit`` (``storage.state.open_state_database``). So neither
    is foreseen."""

    def __init__(
        self,
        run: RunWrites | None,
        published: cache.Published,
        foresight: Foresight | None = None,
    ) -> None:
        self.run: RunWrites | None = run
        self.published: cache.Published = published
        self.foresight: Foresight | None = foresight

    @property
    def view(self) -> state_dir_mod.View:
        """How the step's checks and decisions read the workspace: the walk's view of the run's
        writes before the stage (a prediction's ``Foresight.workspace``: a stage's own state
        directory, missing before its first run, is made in a directory an earlier restore of the
        run may have made writable), else the disk."""
        return workspace_mod.DISK if self.foresight is None else self.foresight.workspace

    def lock_stores(self) -> lock.ForeseenStores | None:
        """How the step's reads of its lock keep the listings a lock an older pivot wrote holds
        inline (``lock.StageLock.read``): the run's and ``pivot commit``'s store them in the cache
        and read the disk (None); a prediction's are its walk's (``Foresight.lock_stores``)."""
        return None if self.foresight is None else self.foresight.lock_stores()

    def make_state_dir(self, state_dir: pathlib.Path) -> None:
        """Make the stage's state directory, where its lock and records go
        (``state_dir.make_state_dir``; foreseen: ``state_dir.make_problem``, through ``view``)."""
        if self.run is not None:
            state_dir_mod.make_state_dir(state_dir)
        elif (problem := state_dir_mod.make_problem(state_dir, self.view)) is not None:
            raise problem

    def lock(
        self,
        step: decision_inputs.Step,
        stage: skip.DecisionStage,
        outs_mode: artifact_lock.LockMode,
    ) -> artifact_lock.LockHandle:
        """Take READ on ``stage``'s dependencies and ``outs_mode`` on its outputs, in its
        state directory's ``locks`` (``artifact_lock.LocalFlockLockService.acquire_many``;
        foreseen: ``artifact_lock.acquire_problem``, with the walk's write bits and the
        filesystem's refusal of ``flock()``, and a handle that holds nothing)."""
        requests = artifact_lock.expand_lock_requests(
            stage.deps, stage.outs, step.project_root, outs_mode=outs_mode
        )
        if self.run is not None:
            # By name: the acquire opens each lock file by name, so no path object is made here
            return artifact_lock.LocalFlockLockService(
                os.path.join(step.state_dir, "locks")
            ).acquire_many(requests, on_status=self.run.on_lock_status, stop=self.run.stop)
        lock_dir = step.state_dir / "locks"
        if (problem := artifact_lock.acquire_problem(lock_dir, requests, self.view)) is not None:
            raise problem
        return artifact_lock.LockHandle([])

    def member_recorder(
        self, project_root: pathlib.Path, state_dir: pathlib.Path, stage_name: str
    ) -> ownership.MemberRecorder | None:
        """What records each ``*.pvt`` member a restore writes as the stage's
        (``ownership.record_members``); none foreseen, since only the write tells its failure."""
        if self.run is None:
            return None
        return functools.partial(ownership.record_members, project_root, state_dir, stage_name)

    def record_membership(
        self,
        stage_lock: lock.StageLock,
        lock_data: LockData,
        state_dir: pathlib.Path,
        instance_of: str | None,
        *,
        reader: state.StateDB | None,
    ) -> None:
        """``record_membership``; nothing foreseen."""
        if self.run is not None:
            record_membership(stage_lock, lock_data, state_dir, instance_of, reader=reader)

    def restore(  # noqa: PLR0913 - the outputs and their records beside the stage's claims
        self,
        store: store_mod.WorkspaceStore,
        outs: list[types.ArtifactRef],
        output_hashes: dict[ArtifactIdentity, HashInfo],
        state_db: state.StateDB | None,
        *,
        listing_lock: lock.StageLock | None,
        file_hash_entries: list[FileHashEntry],
        claims: ownership.StageClaims,
    ) -> bool:
        """Restore each of ``outs`` the workspace lacks or holds edited from the cache, the
        project registered in it first (``stage_files.restore_outputs_to_hashes``, ``register``):
        whether every output is available. Foreseen: ``restore_outputs_to_hashes`` with the
        walk's foreseen restores and removals, on the cache the run's downloads leave."""
        if self.run is None:
            assert self.foresight is not None, "a step that foresees a restore has the walk's"
            return stage_files.restore_outputs_to_hashes(
                store,
                outs,
                output_hashes,
                state_db,
                listing_lock=listing_lock,
                restore=False,
                claims=claims,
                published=self.published,
                through=self.foresight.restores,
            )
        run = self.run
        return stage_files.restore_outputs_to_hashes(
            store,
            outs,
            output_hashes,
            state_db,
            state_dir=run.project_state_dir,
            listing_lock=listing_lock,
            file_hash_entries=file_hash_entries,
            claims=claims,
            # A restore links objects outside a naming unit: the run's start registered the
            # project in its configured cache, and a restore can read another
            register=functools.partial(
                naming.register_use,
                run.cache_dir,
                run.project_root,
                run.project_state_dir,
                stop=run.stop,
            ),
            published=self.published,
            through=workspace_mod.DISK,
            stop=run.stop,
        )

    def naming_unit(self) -> contextlib.AbstractContextManager[None]:
        """The naming unit a row's restore and the lock it writes take, registering the project
        (``naming.naming_unit``); foreseen, none."""
        if self.run is None:
            return contextlib.nullcontext()
        run = self.run
        return naming.naming_unit(
            run.cache_dir, project=(run.project_root, run.project_state_dir), stop=run.stop
        )

    def restore_row(
        self,
        row: skip.RowFound,
        outs: list[types.ArtifactRef],
        store: store_mod.WorkspaceStore,
        state_db: state.StateDB | None,
        *,
        claims: ownership.StageClaims,
    ) -> decision_inputs.RunCacheSkipResult | None:
        """Restore ``row``'s outputs (``decision_inputs.try_skip_via_run_cache``), None where it
        cannot. Foreseen: with the walk's foreseen restores and removals, on the cache the run's
        downloads leave, a remote row's own download among them."""
        if self.run is not None:
            return decision_inputs.try_skip_via_run_cache(
                row.entry,
                outs,
                store,
                state_db,
                state_dir=self.run.project_state_dir,
                claims=claims,
                published=self.published,
                through=workspace_mod.DISK,
                stop=self.run.stop,
            )
        assert self.foresight is not None, "a step that foresees a restore has the walk's"
        return decision_inputs.try_skip_via_run_cache(
            row.entry,
            outs,
            store,
            state_db,
            claims=claims,
            restore=False,
            published=self.published,
            through=self.foresight.restores,
        )

    def write_lock(  # noqa: PLR0913 - the row's restore beside the lock it writes
        self,
        row: skip.RowFound,
        input_hash: str,
        output_hashes: dict[str, HashInfo],
        stage_lock: lock.StageLock,
        *,
        stage: skip.DecisionStage,
        store: store_mod.WorkspaceStore,
        hashed_dirs: dict[str, listing.HashedDirectory],
        file_hash_entries: list[FileHashEntry],
    ) -> DeferredWrites:
        """Write the lock ``row``'s restore records and return its deferred writes
        (``worker.commit_lock_and_build_deferred``). Foreseen: ``lock.StageLock.write_problem``,
        with the walk's write bits, and no writes."""
        if self.run is None:
            if (problem := stage_lock.write_problem(self.view)) is not None:
                raise problem
            return DeferredWrites()
        return worker.commit_lock_and_build_deferred(
            row.lock_data,
            input_hash,
            output_hashes,
            stage_lock,
            deps=stage.deps,
            outs=stage.outs,
            unsafe_fingerprint=stage.unsafe_fingerprint,
            run_id=self.run.run_id,
            store=store,
            hashed_dirs=hashed_dirs,
            file_hash_entries=file_hash_entries,
            remote_row=run_history.is_remote_row(row.entry),
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
        )


def record_membership(
    stage_lock: lock.StageLock,
    lock_data: LockData,
    state_dir: pathlib.Path,
    instance_of: str | None,
    *,
    reader: state.StateDB | None,
) -> None:
    """Record the membership the pipeline gives a stage now, as a committed run skips it on
    ``lock_data``, its lock as read under the artifact locks the skip holds: ``instance_of``, the
    mapped stage of an instance (``Pipeline.map``), or None for every other stage, such as a
    variant that skips on the lock an instance of its name left. Its lock
    (``lock.StageLock.record_instance_of``) and each of its `nocommit:` records in ``state_dir``
    and the project's other state directory (``state.record_instance_of``) get it where they
    record another; nothing else in either changes, and no run-cache row is
    written. So a record an earlier run left agrees with the lock again, as the rule that every
    recorded membership must agree expects (``expansion.recorded_instance_of``).

    A stage whose name holds no ``@`` is neither an instance nor a stage of an instance's name,
    so no lock or record of it can hold the field: it is left alone, and a run of such stages
    reads nothing and opens no database for them.

    The run's settle calls it (``StepWrites.record_membership``) as it skips or restores a stage
    on its lock, under the artifact locks it decided under, and never for a run that commits
    nothing; no prediction or command that only reads (``status``, ``verify``, ``--explain``, a
    dry run) makes it."""
    if "@" not in stage_lock.stage_name:
        return
    stage_lock.record_instance_of(lock_data, instance_of)
    state.record_instance_of(state_dir, stage_lock.stage_name, instance_of, reader=reader)


def _membership_writes_database(
    state_dir: pathlib.Path,
    stage_name: str,
    instance_of: str | None,
    *,
    reader: state.StateDB | None,
) -> bool:
    """Whether ``record_membership`` of ``instance_of`` writes a state database: a `nocommit:`
    record of the stage in ``state_dir`` (read through ``reader``) or the project's other state
    directory names another mapped stage, which ``state.record_instance_of`` rewrites under the
    database's write lock."""
    for directory in state_dir_mod.readable_state_dirs(state_dir):
        if reader is not None and directory == state_dir:
            record = reader.get_no_commit_record(stage_name)
        else:
            with state.open_readonly(directory, create=False) as state_db:
                record = None if state_db is None else state_db.get_no_commit_record(stage_name)
        if (
            record is not None
            and (record["instance_of"] if "instance_of" in record else None) != instance_of
        ):
            return True
    return False


class Opened(NamedTuple):
    """A stage's step once it is open (``open_step``)."""

    prepared: stage_code.Prepared
    known: dict[ArtifactIdentity, HashInfo]
    """The hash of each dependency its producer's decided result gives."""
    unreadable: dict[ArtifactIdentity, str]
    """Why each dependency on a producer's listing that cannot be used is unreadable."""
    params: dict[str, Any] | skip.Decision
    """The stage's effective params, or the cannot_run decision of params that do not validate
    (``skip.effective_params``)."""


def open_step(  # noqa: PLR0913 - where the stage's producers stand beside its step
    step: decision_inputs.Step,
    writes: StepWrites | None,
    prepare: Callable[[], stage_code.Prepared],
    producers: decision_inputs.Producers | None,
    *,
    selected: Collection[str] | None = None,
    resolved: explain.ResolvedListingLookup | None = None,
    published: cache.Published,
    view: state_dir_mod.View,
) -> Opened:
    """Open ``step``'s stage, as the run's settle, each prediction of the run and ``pivot commit``
    open it: its state directory made (``writes``; none for a commit, whose database open makes
    it, nor for a stage a prediction finds waiting on producers, which the run settles only once
    they are current), the stage prepared (``prepare``, ``stage_code.prepare_held``), the
    hash of each dependency its producer's decided result gives (``producers``, of the
    ``selected`` producers alone where given, a listing of one a row resolves read through
    ``resolved``, a listing read as the run's downloads leave the cache, ``published``:
    ``decision_inputs.Producers.hashes``, each listing beside its producer's current lock as
    ``view`` reads it), and its params (``skip.effective_params``), which come
    from its definition and ``params.yaml`` alone, so the settle checks them before it takes any
    lock.
    Raises:
        PipelineConfigError: The params are nested too deep to serialize
            (``skip.effective_params``).
    """
    if writes is not None:
        writes.make_state_dir(step.state_dir)
    prepared = prepare()
    stage = prepared.stage
    unreadable = dict[ArtifactIdentity, str]()
    known = (
        {}
        if producers is None
        else producers.hashes(
            (
                ref
                for ref in stage.deps.values()
                if selected is None or ref.identity.producer in selected
            ),
            unreadable,
            resolved=resolved,
            published=published,
            view=view,
        )
    )
    return Opened(prepared, known, unreadable, skip.effective_params(stage, force=step.force))


class RowReads(abc.ABC):
    """Where a settle reads its stage's rows on ``remote``: the run's settle, whose read downloads
    what a row names (``_RemoteRows``), or a prediction's, which downloads nothing
    (``status._WalkRows``). Each reads a stage's row at a run key at most once, as a run's settle
    reads at most one, so a stage decided twice reads and names a miss once, and reads none once
    a read found the remote unreachable (``unreachable``, which the run's settles share)."""

    def __init__(self, remote: run_cache.RemoteRef, unreachable: threading.Event) -> None:
        self._remote: run_cache.RemoteRef = remote
        self._unreachable: threading.Event = unreachable
        self._read: dict[
            tuple[str, str], tuple[run_cache.RowHit | run_cache.RowMiss | None, list[str]]
        ] = {}
        # This reader's own read that found the remote unreachable: stage, run key and miss
        self._unreachable_read: tuple[str, str, run_cache.RowMiss] | None = None

    def row(
        self, stage: skip.DecisionStage, run_key: str
    ) -> tuple[run_cache.RowHit | run_cache.RowMiss | None, list[str]]:
        """The row of ``stage`` at ``run_key`` and the objects its read downloaded
        (``decision_inputs.RemoteRead``, ``_fetch``)."""
        key = (stage.name, run_key)
        if key in self._read:
            return self._read[key]
        if self._unreachable.is_set():
            return None, []
        found, fetched = self._fetch(stage, run_key)
        if isinstance(found, run_cache.RowMiss) and found.kind == "unreachable":
            self._unreachable.set()
            self._unreachable_read = (stage.name, run_key, found)
        self._read[key] = (found, fetched)
        return found, fetched

    def forget(self, stage_name: str, run_key: str) -> None:
        """Read the row of ``stage_name`` at ``run_key`` as none from now on: its restore failed."""
        self._read[(stage_name, run_key)] = (None, [])

    @abc.abstractmethod
    def _fetch(
        self, stage: skip.DecisionStage, run_key: str
    ) -> tuple[run_cache.RowHit | run_cache.RowMiss, list[str]]:
        """Read the row of ``stage`` at ``run_key`` from the remote, with each object the run's
        read of it downloads into the cache."""

    def fetched_writes(self, fetched: list[str]) -> DeferredWrites:
        """The remote index entries for the objects a restore from this remote's row downloaded
        (``fetched``), as ``pivot pull`` records them, for the coordinator to record once the
        stage succeeds."""
        if not fetched:
            return DeferredWrites()
        return DeferredWrites(
            remote_hashes=[
                types.RemoteHashes(
                    name=self._remote.name, url=self._remote.url, hashes=sorted(set(fetched))
                )
            ]
        )

    @abc.abstractmethod
    def miss_line(self, stage_name: str, decision: skip.Decision) -> str | None:
        """The line that names why the remote's row restored nothing for ``decision``, for the
        stage's result (``Settled.remote_miss``)."""

    @property
    @abc.abstractmethod
    def found_unreachable(self) -> bool:
        """Whether this settle's own read found the remote unreachable."""


class _RemoteRows(RowReads):
    """A settle's reads of its stage's rows on the run's remote (``run_cache.fetch_row``): none
    once a settle of the run found the remote unreachable, whose flag an unreachable finding sets
    at once."""

    def __init__(
        self,
        remote: run_cache.RemoteRef,
        unreachable: threading.Event,
        objects_root: pathlib.Path,
        stop: threading.Event | None,
    ) -> None:
        super().__init__(remote, unreachable)
        self._objects_root: pathlib.Path = objects_root
        self._stop: threading.Event | None = stop

    @override
    def _fetch(
        self, stage: skip.DecisionStage, run_key: str
    ) -> tuple[run_cache.RowHit | run_cache.RowMiss, list[str]]:
        inline_settle.refuse_wait("a read of the stage's run-cache row on {}", self._remote.url)
        storage = protocol.open_remote(self._remote.url)
        found, fetched = reads.run_async(
            lambda: run_cache.fetch_row(
                storage, stage.name, run_key, stage.outs, self._objects_root, stop=self._stop
            )
        )
        return found, fetched

    @override
    def miss_line(self, stage_name: str, decision: skip.Decision) -> str | None:
        """``decision``'s miss (``run_cache.describe_miss``), else this settle's unreachable
        finding."""
        if decision.miss is not None and decision.run_key is not None:
            return run_cache.describe_miss(
                stage_name, self._remote, decision.run_key, decision.miss
            )
        if self._unreachable_read is None:
            return None
        name, run_key, miss = self._unreachable_read
        return run_cache.describe_miss(name, self._remote, run_key, miss)

    @property
    @override
    def found_unreachable(self) -> bool:
        return self._unreachable_read is not None


@dataclasses.dataclass(slots=True, kw_only=True)
class _Settle:
    """One stage's settle: the one sequence of its step (``settle``), which the run takes with
    each write made and a prediction of the run with each foreseen (``writes``), and where it
    reads."""

    step: decision_inputs.Step
    writes: StepWrites
    prepare: Callable[[], stage_code.Prepared]
    no_commit: bool
    store: store_mod.WorkspaceStore
    producers: decision_inputs.Producers | None
    state_dbs: decision_inputs.StateDBs
    tracked: explain.TrackedFiles
    # The producers whose decided results the dependencies take, every one where None, and the
    # lookup of a listing of one a row resolves (``open_step``)
    selected: Collection[str] | None = None
    resolved: explain.ResolvedListingLookup | None = None
    rows: RowReads | None = None  # where the decision under WRITE reads the remote's rows
    # The run's settle on the event loop's thread (``settle_stage`` with ``inline``), else None
    inline: inline_settle.Inline | None = None
    opened: Opened | None = None
    decided: decision_inputs.Decided | None = None
    """The last decision and what it read."""

    @property
    def stage(self) -> skip.DecisionStage:
        assert self.opened is not None, "the settle opens its step first"
        return self.opened.prepared.stage

    @property
    def state_dir(self) -> pathlib.Path:
        """The stage's state directory: its lock, its artifact locks and its records."""
        return self.step.state_dir

    def _state_db(self) -> state.StateDB | None:
        """The stage's state database to read, opened once (``decision_inputs.StateDBs``)."""
        return self.state_dbs.read(self.state_dir)

    def _reader(self, known: list[FileHashEntry]) -> state.StateDB | None:
        """``_state_db``, matching ``known``'s file hashes first
        (``state.StateDB.with_known_file_hashes``)."""
        state_db = self._state_db()
        return None if state_db is None else state_db.with_known_file_hashes(known)

    def settle(self) -> Settled:
        opened = self.opened = open_step(
            self.step,
            self.writes,
            self.prepare,
            self.producers,
            selected=self.selected,
            resolved=self.resolved,
            published=self.writes.published,
            view=self.writes.view,
        )
        stage = opened.prepared.stage
        if isinstance(opened.params, skip.Decision):
            self.step.tell(opened.params)
            return self._settled(
                opened.params, self._result(opened.params, StageStatus.FAILED, DeferredWrites())
            )
        # Another process can write between the READ and the WRITE, so the decision under WRITE
        # reads the stage's lock again; a remote's row is read only there, since it only turns a
        # run into a run-cache restore, and both go on to WRITE
        with self.writes.lock(self.step, stage, artifact_lock.LockMode.READ):
            decided = self._decide(self._state_db, read_remote=False)
            if decided.decision.outcome in ("skip", "cannot_run"):
                result = self._apply(decided)
                assert result is not None, "a skip or a refusal always applies"
                return self._settled(decided.decision, result, decided=decided)
        known = self._kept([], decided.file_hash_entries)
        held: artifact_lock.LockHandle | None = None
        try:
            held = self.writes.lock(self.step, stage, artifact_lock.LockMode.WRITE)
            # The first decision under WRITE, and one more when what the first found to apply was
            # gone when it applied it (a row a prune removed, a remote row the restore cannot use)
            for _ in range(2):
                decided = self._decide(functools.partial(self._reader, known), read_remote=True)
                to_worker = skip.runs_in_a_worker(decided.decision.outcome)
                result = None if to_worker else self._apply(decided)
                if result is not None:
                    return self._settled(
                        decided.decision, result, file_hash_entries=known, decided=decided
                    )
                known = self._kept(known, decided.file_hash_entries)
                if to_worker:
                    settled = self._settled(decided.decision, None, held, known)
                    held = None
                    return settled
            raise exceptions.CacheRestoreError(
                f"Stage '{stage.name}': its {decided.decision.outcome} decision failed to "
                + "apply twice; what it found to restore was gone each time the restore read it "
                + "again"
            )
        finally:
            if held is not None:
                held.release()

    def failed(self, decision: skip.Decision, error: Exception) -> Settled:
        """The settle of a stage its step's error rule fails: the file hashes every decision read
        saved, as no result carries them (``save_read_hashes``), and its failure reported
        (``report_failure``). On the event loop's thread (``inline``), before the settle's first
        record, the error (a refusal itself, or any other) ends the settle (``MustWait``)
        instead: the settle that starts again on a worker thread meets it and fails the stage
        there, where the save of the file hashes may wait for the database's write lock."""
        if self.inline is not None and not self.inline.writing:
            if isinstance(error, MustWait):
                raise error
            raise MustWait(
                "an error, which the settle on a worker thread meets and reports: "
                + decision.reason
            ) from error
        self.save_read_hashes()
        report_failure(self.step.name, decision, error)
        return self._settled(decision, decision_inputs.failed_result(decision))

    def save_read_hashes(self) -> None:
        """Save the file hashes every decision of the settle read, for a settle that hands back
        no result to carry them."""
        state.save_file_hashes(
            self.state_dir, self._kept([], self.step.file_hash_entries), create=False
        )

    def _kept(
        self, known: list[FileHashEntry], entries: list[FileHashEntry]
    ) -> list[FileHashEntry]:
        """``known`` with ``entries``, a decision's file hashes, one entry for each path, the
        later winning, where the stage's state directory holds a database now, the one a save
        without ``create`` writes (``state.has_database``); where it holds none, the settle
        neither saves nor hands on what that decision read, and each later reader reads it
        again."""
        if not state.has_database(self.state_dir):
            return known
        return list({entry[0]: entry for entry in [*known, *entries]}.values())

    def _decide(
        self, open_db: Callable[[], state.StateDB | None], *, read_remote: bool
    ) -> decision_inputs.Decided:
        """Decide the stage through its step on a fresh read of its lock, through the database
        ``open_db`` opens, dependencies taking its producers' hashes (``open_step``), then the
        disk's through the file-hash cache; with ``read_remote``, a key with no local row reads
        the remote's row. Every read of the cache reads it as the run's downloads leave it
        (``StepWrites.published``), and its lock, dependencies and outputs read the workspace
        through the step's view of it, as the step's lock reads take it
        (``StepWrites.lock_stores``)."""
        assert self.opened is not None, "the settle opens its step first"
        remote = self.rows.row if read_remote and self.rows is not None else None
        self.decided = self.step.decide(
            self.stage,
            open_db,
            known=self.opened.known,
            unreadable_listings=self.opened.unreadable,
            tracked=self.tracked,
            remote=remote,
            published=self.writes.published,
            foresee=self.writes.lock_stores(),
        )
        return self.decided

    def _apply(self, decided: decision_inputs.Decided) -> StageResult | None:
        """The result of doing what ``decided`` says, through the database it read; None when
        what it found to restore was gone when the restore read it again."""
        decision = decided.decision
        state_db = decided.state_db
        match decision.outcome:
            case "skip":
                self._record_membership(decided, state_db)
                return self._result(
                    decision,
                    StageStatus.CACHED,
                    DeferredWrites(file_hash_entries=decided.file_hash_entries),
                )
            case "cannot_run":
                return self._result(
                    decision,
                    StageStatus.FAILED,
                    DeferredWrites(file_hash_entries=decided.file_hash_entries),
                )
            case "restore":
                inline_settle.refuse_wait(
                    "a restore of the stage's outputs from the cache, which copies or links files"
                )
                return self._restore(decided, state_db)
            case "run_cache":
                inline_settle.refuse_wait(
                    "a restore of the outputs of the stage's run-cache row, which copies or links "
                    + "files"
                )
                return self._restore_row(decided, state_db)
            case "run" | "waits":
                raise AssertionError(f"a {decision.outcome} decision has nothing to apply")

    def _restore(
        self, decided: decision_inputs.Decided, state_db: state.StateDB | None
    ) -> StageResult | None:
        """Restore the outputs a matching lock records that the workspace lacks or holds edited,
        from the cache, and record the stage's membership."""
        lock_data = decided.lock_data
        assert lock_data is not None, "a restore decision has a lock"
        entries = list(decided.file_hash_entries)
        restored = self.writes.restore(
            self.store,
            decided.decision.to_restore,
            lock_data["output_hashes"],
            state_db,
            listing_lock=None if "older_format" in lock_data else decided.stage_lock,
            file_hash_entries=entries,
            claims=self._claims(decided, state_db),
        )
        if not restored:
            return None
        self._record_membership(decided, state_db)
        return self._result(
            decided.decision, StageStatus.CACHED, DeferredWrites(file_hash_entries=entries)
        )

    def _restore_row(
        self, decided: decision_inputs.Decided, state_db: state.StateDB | None
    ) -> StageResult | None:
        """Restore the run-cache row the decision found, and write the lock it restores and its
        deferred writes, inside one naming unit (none under ``--no-commit``, which records what
        it restored for `pivot commit`). Hashing, downloads and every other read come before the
        unit."""
        decision = decided.decision
        row = decision.row
        assert row is not None, "a run-cache decision has its row"
        assert decision.run_key is not None, "a run-cache decision has its run key"
        assert decision.params is not None, "a run-cache decision has valid params"
        stage = self.stage
        input_hash = run_history.local_run_cache_key(decision.run_key)
        entries = list(decided.file_hash_entries)
        claims = self._claims(decided, state_db)
        with self.writes.naming_unit():
            if (
                row.source == "local"
                and decision_inputs.run_cache_row(state_db, stage.name, input_hash) != row.entry
            ):
                return None
            restored = self.writes.restore_row(row, stage.outs, self.store, state_db, claims=claims)
            if restored is None:
                if row.source == "remote" and self.rows is not None:
                    self.rows.forget(stage.name, decision.run_key)
                return None
            entries.extend(restored["file_hash_entries"])
            fetched = (
                self.rows.fetched_writes(row.fetched)
                if row.source == "remote" and self.rows is not None
                else DeferredWrites()
            )
            if self.no_commit:
                # Nothing is committed. The coordinator keeps the record of the outputs restored
                # and the inputs that chose them, which `pivot commit` records while those inputs
                # are current, and saves the file hashes read.
                writes = DeferredWrites(
                    file_hash_entries=entries,
                    no_commit_record=worker.no_commit_run(
                        stage.outs,
                        self.store,
                        self.step.project_root,
                        code_manifest=stage.fingerprint,
                        dep_hashes={
                            types.identity_key(identity): hash_info
                            for identity, hash_info in decision.dep_hashes.items()
                        },
                        params=decision.params,
                        output_hashes=restored["output_hashes"],
                        read_hashes=restored["reads"],
                        instance_of=stage.instance_of,
                    ),
                )
                if row.source == "remote":
                    # The row read from the remote is a record the remote holds, not a result of
                    # this run: it is filed under --no-commit too
                    # (`engine._deferred_writes_to_apply`)
                    writes["run_cache_input_hash"] = input_hash
                    writes["run_cache_entry"] = row.entry
                    writes.update(fetched)
                return self._result(decision, StageStatus.CACHED, writes)
            deferred = self.writes.write_lock(
                row,
                input_hash,
                restored["output_hashes"],
                decided.stage_lock,
                stage=stage,
                store=self.store,
                hashed_dirs=decided.hashed_dirs,
                file_hash_entries=entries,
            )
            deferred.update(fetched)
            return self._result(decision, StageStatus.CACHED, deferred, lock_written=True)

    def _claims(
        self, decided: decision_inputs.Decided, state_db: state.StateDB | None
    ) -> ownership.StageClaims:
        """The stage's claims on the ``*.pvt`` files in its outputs; a restore records each one
        it writes that its lock does not list (``StepWrites.member_recorder``)."""
        return stage_files.stage_claims(
            self.store,
            self.stage.outs,
            decided.lock_data,
            None if state_db is None else state_db.get_no_commit_record(self.stage.name),
            self.step.project_root,
            self.writes.member_recorder(self.step.project_root, self.state_dir, self.stage.name),
            stage_lock=decided.stage_lock,
            published=self.writes.published,
            view=self.writes.view,
        )

    def _record_membership(
        self, decided: decision_inputs.Decided, state_db: state.StateDB | None
    ) -> None:
        """Record the membership the pipeline gives the stage in its lock and records
        (``StepWrites.record_membership``), unless the run commits nothing. On the event loop's
        thread (``inline``) this is the settle's one record, so every refusal comes first: one a
        step's caller caught (``inline_settle.Inline.check``), and a rewrite of a `nocommit:`
        record, which waits for its database's write lock (``_membership_writes_database``),
        before the lock is written."""
        assert decided.lock_data is not None, "a skip or a restore has a lock"
        if self.no_commit:
            return
        stage_name = decided.stage_lock.stage_name
        if self.inline is not None and "@" in stage_name:
            self.inline.check()
            if _membership_writes_database(
                self.state_dir, stage_name, self.stage.instance_of, reader=state_db
            ):
                self.inline.refuse(f"a record of the membership of {stage_name} in a database")
            self.inline.writing = True
        self.writes.record_membership(
            decided.stage_lock,
            decided.lock_data,
            self.state_dir,
            self.stage.instance_of,
            reader=state_db,
        )

    def _result(
        self,
        decision: skip.Decision,
        status: types.CompletionType,
        deferred_writes: DeferredWrites,
        *,
        lock_written: bool = False,
    ) -> StageResult:
        """The stage's result, which carries the decision's outcome, reason and run key."""
        result = StageResult(
            status=status,
            reason=decision.reason,
            outcome=decision.outcome,
            run_key=decision.run_key,
            input_hash=None
            if decision.run_key is None
            else run_history.local_run_cache_key(decision.run_key),
            output_lines=[],
            deferred_writes=deferred_writes,
        )
        if lock_written:
            result["lock_written"] = True
        return result

    def _settled(
        self,
        decision: skip.Decision,
        result: StageResult | None,
        held: artifact_lock.LockHandle | None = None,
        file_hash_entries: list[FileHashEntry] | None = None,
        *,
        decided: decision_inputs.Decided | None = None,
    ) -> Settled:
        """What the settle did; ``decided``, the decision a cached ``result`` applied, gives the
        stage's decided result to the stages that read its outputs. On the event loop's thread, a
        refusal a step's caller caught refuses again here (``inline_settle.Inline.check``)."""
        if self.inline is not None:
            self.inline.check()
        rows = self.rows
        return Settled(
            decision=decision,
            result=result,
            held=held,
            remote_miss=None if rows is None else rows.miss_line(self.step.name, decision),
            remote_unreachable=rows is not None and rows.found_unreachable,
            file_hash_entries=[] if file_hash_entries is None else file_hash_entries,
            code=None if self.opened is None else self.opened.prepared.code,
            produced=None
            if decided is None or result is None or result["status"] != StageStatus.CACHED
            else decision_inputs.decided_result(
                decided.lock_data,
                row_lock=None if decided.decision.row is None else decided.decision.row.lock_data,
            ),
        )
