"""The coordinator's settle of one ready stage (``settle_stage``).

The settle decides the stage through its step (``decision_inputs.Step``) under its artifact locks
and does what the decision says: a stage whose lock matches is cached, outputs edited by hand are
restored from the cache, a run-cache row is restored, and a stage that cannot run fails, each with
no worker. A stage that must run comes back with its artifact locks held, READ on its
dependencies and WRITE on its outputs, for the worker that runs it until the stage ends. No
worker decides.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import threading
from typing import TYPE_CHECKING, NamedTuple

from pivot import decision_inputs, exceptions, reads, run_history, skip, stage_io, types
from pivot import state_dir as state_dir_mod
from pivot.executor import worker
from pivot.remote import protocol, run_cache
from pivot.storage import artifact_lock, listing, naming, ownership, state
from pivot.storage import store as store_mod
from pivot.types import (
    ArtifactIdentity,
    DeferredWrites,
    FileHashEntry,
    HashInfo,
    StageResult,
    StageStatus,
)

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

_logger = logging.getLogger(__name__)


class ReadStateDBs:
    """The read-only StateDB of each state directory a run's settles read, opened once for the
    run and shared by its settles, each reading in transactions of its own. A directory with no
    database yet is opened by the first settle that finds one there."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._opened: contextlib.ExitStack = contextlib.ExitStack()
        self._dbs: dict[pathlib.Path, state.StateDB] = {}

    def get(self, state_dir: pathlib.Path) -> state.StateDB | None:
        """``state_dir``'s database (``state.open_readonly``), None where there is none to read."""
        with self._lock:
            if state_dir not in self._dbs:
                db = self._opened.enter_context(state.open_readonly(state_dir, create=False))
                if db is None:
                    return None
                self._dbs[state_dir] = db
            return self._dbs[state_dir]

    def close(self) -> None:
        """Close every database this opened; the run's settles have all ended."""
        with self._lock:
            self._dbs.clear()
            self._opened.close()


class SettleRequest(NamedTuple):
    """What the settle of one stage takes from its run (``settle_stage``)."""

    prepare: Callable[[], decision_inputs.Prepared]
    """The stage, built from its registry entry, its code and the run's params overrides
    (``decision_inputs.prepare``)."""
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
    code: decision_inputs.StageCode | None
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


def settle_stage(  # noqa: PLR0913 - the run's shared state each settle reads beside its stage's
    stage_name: str,
    request: SettleRequest,
    cache_dir: pathlib.Path,
    *,
    remote: run_cache.RemoteRef | None,
    remote_unreachable: threading.Event,
    producers: decision_inputs.Producers | None = None,
    on_lock_status: artifact_lock.StatusCallback | None = None,
    on_decided: Callable[[skip.Decision | None], None] | None = None,
    read_dbs: ReadStateDBs | None = None,
    stop: threading.Event | None = None,
) -> Settled:
    """Decide ``stage_name`` and do what the decision says, in the coordinator's process.

    The stage is prepared first (``request.prepare``), then its params, before any artifact lock
    (``skip.effective_params``): params that do not validate fail the stage (cannot_run), with no
    lock file made. Under READ on its dependencies and outputs the settle reads the stage's lock
    and decides it. A skip records the stage's membership (``worker.record_membership``, not
    under ``--no-commit``) and caches it; a stage that cannot run fails. For a restore, a
    run-cache row or a run, it lets READ go, takes READ on the dependencies and WRITE on the
    outputs, reads the lock again and decides again, since another process may have written in
    between: a restore writes the outputs from the cache; a row is restored, its lock and
    deferred writes written, inside one naming unit, where the local row is read again (a row a
    prune removed, or one the restore cannot use, sends the settle back to decide once more); a
    run keeps the locks for the worker. Every result carries the decision's outcome and run key,
    and the file hashes that decision and the restore read. ``Settled.file_hash_entries`` holds
    those the earlier decisions read (all of them for a stage sent to run) where the stage's
    state directory holds a database to save them in, for the coordinator to save with the
    stage's other writes; each decision under WRITE that reads that database matches them first
    (``state.StateDB.with_known_file_hashes``). A restore that finds nothing to restore again
    after that second decision raises ``exceptions.CacheRestoreError`` inside the step.

    Each decision takes a dependency's hash from the decided result of its producer in the run
    that ``producers`` records, before the disk's (``decision_inputs.Producers.hashes``).

    The step's error rule (``decision_inputs.Step.run``): an ``Exception`` anywhere in the settle,
    preparing the stage, reading its lock or its database, deciding, its artifact locks or the
    apply, fails the stage with that error as its reason, cannot_run with no run key where no
    decision had returned, else with the outcome and run key of the last one; the file hashes
    its decisions read are saved, every artifact lock let go, and one line names the stage and
    why. Cancellation is no ``Exception``, and passes.

    ``cache_dir`` is the cache root the engine resolved (the directory holding ``files/``),
    whose naming lock a restore takes. ``remote`` is the run's remote whose run-cache rows the
    decision under WRITE reads, None for none; the read downloads every object a row names into
    the cache, at most once for a run key in this settle. The decision under READ reads no remote
    row: a row only turns a run into a run-cache restore, and both go on to WRITE. Once any
    settle of the run finds the remote unreachable, it sets ``remote_unreachable``, and no settle
    reads the remote after that. ``on_lock_status`` is told each time an artifact lock is not
    free yet (``artifact_lock.LocalFlockLockService.acquire_many``). ``on_decided`` is told None
    before each decision, as the settle starts it, and then the decision (the params' refusal and
    each ``skip.decide``) as soon as the settle has it and before the settle applies it.
    ``read_dbs`` holds the run's read-only state databases, shared by its settles; without it,
    the settle opens the stage's own for each decision. Once ``stop`` is set, a wait for an
    artifact lock or the naming lock and a read of the remote's row end with
    ``exceptions.RunStopped``.
    """
    try:
        store = store_mod.store_from_spec(request.store_spec)
        one = _Settle(
            request=request,
            step=decision_inputs.Step(
                stage_name,
                store=store,
                state_dir=request.state_dir,
                project_root=request.project_root,
                force=request.force,
                on_decided=on_decided,
            ),
            store=store,
            cache_dir=cache_dir,
            project_state_dir=state_dir_mod.locate_state_dir(request.project_root),
            remote=remote,
            remote_unreachable=remote_unreachable,
            producers=producers,
            read_dbs=read_dbs,
            stop=stop,
        )
        return one.step.run(functools.partial(one.settle, on_lock_status), one.failed)
    finally:
        # An exception that leaves pivot's own I/O here, as a failed write of the lock, is kept in
        # this thread's stage state (`stage_io`), and a coordinator thread settles many stages:
        # drop it with its frames.
        stage_io.clear()


class _RemoteRows:
    """A settle's reads of its stage's row on the run's remote (``run_cache.fetch_row``), at most
    one for a run key, and what they found."""

    def __init__(
        self,
        stage: skip.DecisionStage,
        remote: run_cache.RemoteRef,
        unreachable: threading.Event,
        objects_root: pathlib.Path,
        stop: threading.Event | None,
    ) -> None:
        self._stage: skip.DecisionStage = stage
        self._remote: run_cache.RemoteRef = remote
        self._unreachable: threading.Event = unreachable
        self._objects_root: pathlib.Path = objects_root
        self._stop: threading.Event | None = stop
        self._read: dict[str, tuple[run_cache.RowHit | run_cache.RowMiss | None, list[str]]] = {}
        self.unreachable_miss: str | None = None  # the line of this settle's unreachable finding

    def _fetch(self, run_key: str) -> tuple[run_cache.RowHit | run_cache.RowMiss | None, list[str]]:
        """The row at ``run_key`` and the objects its read downloaded: read once for a run key,
        and not at all once a settle of the run found the remote unreachable. An unreachable
        finding sets the run's flag at once."""
        if run_key in self._read:
            return self._read[run_key]
        if self._unreachable.is_set():
            return None, []
        storage = protocol.open_remote(self._remote.url)
        found, fetched = reads.run_async(
            lambda: run_cache.fetch_row(
                storage,
                self._stage.name,
                run_key,
                self._stage.outs,
                self._objects_root,
                stop=self._stop,
            )
        )
        if isinstance(found, run_cache.RowMiss) and found.kind == "unreachable":
            self._unreachable.set()
            self.unreachable_miss = self.describe(run_key, found)
        self._read[run_key] = (found, fetched)
        return found, fetched

    def row(
        self, stage: skip.DecisionStage, run_key: str
    ) -> tuple[run_cache.RowHit | run_cache.RowMiss | None, list[str]]:
        """The decision's read of the remote's row (``decision_inputs.RemoteRead``) for
        ``stage``, the stage this reads for."""
        assert stage.name == self._stage.name, "a settle reads its own stage's rows"
        return self._fetch(run_key)

    def forget(self, run_key: str) -> None:
        """Read the row at ``run_key`` as none from now on: its restore failed."""
        self._read[run_key] = (None, [])

    def describe(self, run_key: str, miss: run_cache.RowMiss) -> str:
        return run_cache.describe_miss(self._stage.name, self._remote, run_key, miss)

    def fetched_writes(self, fetched: list[str]) -> DeferredWrites:
        """The remote index entries for the objects a restore from this remote's row downloaded
        (``fetched``), for the coordinator to record as ``pivot pull`` does."""
        if not fetched:
            return DeferredWrites()
        return DeferredWrites(
            remote_hashes=[
                types.RemoteHashes(
                    name=self._remote.name, url=self._remote.url, hashes=sorted(set(fetched))
                )
            ]
        )


@dataclasses.dataclass(slots=True, kw_only=True)
class _Settle:
    """One stage's settle: the stage, its step and where it reads and writes."""

    request: SettleRequest
    step: decision_inputs.Step
    store: store_mod.WorkspaceStore
    cache_dir: pathlib.Path
    project_state_dir: pathlib.Path
    remote: run_cache.RemoteRef | None
    remote_unreachable: threading.Event
    producers: decision_inputs.Producers | None
    read_dbs: ReadStateDBs | None
    stop: threading.Event | None
    prepared: decision_inputs.Prepared | None = None
    rows: _RemoteRows | None = None

    @property
    def stage(self) -> skip.DecisionStage:
        assert self.prepared is not None, "the settle prepares its stage first"
        return self.prepared.stage

    @property
    def state_dir(self) -> pathlib.Path:
        """The stage's state directory: its lock, its artifact locks and its records."""
        return self.request.state_dir

    def _state_db(self) -> contextlib.AbstractContextManager[state.StateDB | None]:
        """The stage's state database to read, the run's shared one where the run gave them."""
        if self.read_dbs is not None:
            return contextlib.nullcontext(self.read_dbs.get(self.state_dir))
        return state.open_readonly(self.state_dir, create=False)

    def settle(self, on_lock_status: artifact_lock.StatusCallback | None) -> Settled:
        self.prepared = self.request.prepare()
        stage = self.prepared.stage
        if self.remote is not None and self.store.cache_dir is not None:
            self.rows = _RemoteRows(
                stage, self.remote, self.remote_unreachable, self.store.cache_dir, self.stop
            )
        unreadable = dict[ArtifactIdentity, str]()
        produced = (
            {} if self.producers is None else self.producers.hashes(stage.deps.values(), unreadable)
        )
        params = skip.effective_params(stage, force=self.request.force)
        if isinstance(params, skip.Decision):
            self.step.tell(params)
            return self._settled(params, self._result(params, StageStatus.FAILED, DeferredWrites()))
        with (
            self._locked(artifact_lock.LockMode.READ, on_lock_status),
            self._state_db() as state_db,
        ):
            decided = self._decide(state_db, produced, unreadable, read_remote=False)
            if decided.decision.outcome in ("skip", "cannot_run"):
                result = self._apply(decided, state_db)
                assert result is not None, "a skip or a refusal always applies"
                return self._settled(decided.decision, result, decided=decided)
        known = self._kept([], decided.file_hash_entries)
        held: artifact_lock.LockHandle | None = None
        try:
            held = self._locked(artifact_lock.LockMode.WRITE, on_lock_status)
            # The first decision under WRITE, and one more when what the first found to apply was
            # gone when it applied it (a row a prune removed, a remote row the restore cannot use)
            for _ in range(2):
                with self._state_db() as state_db:
                    reader = None if state_db is None else state_db.with_known_file_hashes(known)
                    decided = self._decide(reader, produced, unreadable, read_remote=True)
                    result = (
                        None if decided.decision.outcome == "run" else self._apply(decided, reader)
                    )
                if result is not None:
                    return self._settled(
                        decided.decision, result, file_hash_entries=known, decided=decided
                    )
                known = self._kept(known, decided.file_hash_entries)
                if decided.decision.outcome == "run":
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
        saved, as no result carries them, and one line naming the stage and why (the traceback
        at debug level), which the result's empty ``display_reason`` keeps from being printed
        twice."""
        state.save_file_hashes(
            self.state_dir, self._kept([], self.step.file_hash_entries), create=False
        )
        _logger.error("Stage %s failed: %s", self.step.name, decision.reason)
        _logger.debug("Traceback of stage %s's failure", self.step.name, exc_info=error)
        return self._settled(
            decision,
            StageResult(
                status=StageStatus.FAILED,
                reason=decision.reason,
                display_reason="",
                outcome=decision.outcome,
                run_key=decision.run_key,
                input_hash=None,
                output_lines=[],
            ),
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

    def _locked(
        self, outs_mode: artifact_lock.LockMode, on_lock_status: artifact_lock.StatusCallback | None
    ) -> artifact_lock.LockHandle:
        """READ on the stage's dependencies and ``outs_mode`` on its outputs."""
        requests = artifact_lock.expand_lock_requests(
            self.stage.deps, self.stage.outs, self.request.project_root, outs_mode=outs_mode
        )
        service = artifact_lock.LocalFlockLockService(self.state_dir / "locks")
        return service.acquire_many(requests, on_status=on_lock_status, stop=self.stop)

    def _decide(
        self,
        state_db: state.StateDB | None,
        produced: dict[ArtifactIdentity, HashInfo],
        unreadable: dict[ArtifactIdentity, str],
        *,
        read_remote: bool,
    ) -> decision_inputs.Decided:
        """Decide the stage through its step on a fresh read of its lock, dependencies taking
        ``produced``'s hashes, then the disk's through the file-hash cache; with
        ``read_remote``, a key with no local row reads the remote's row (``_RemoteRows``)."""
        return self.step.decide(
            self.stage,
            state_db,
            known=produced,
            unreadable_listings=unreadable,
            remote=self.rows.row if read_remote and self.rows is not None else None,
        )

    def _apply(
        self, decided: decision_inputs.Decided, state_db: state.StateDB | None
    ) -> StageResult | None:
        """The result of doing what ``decided`` says; None when what it found to restore was gone
        when the restore read it again."""
        decision = decided.decision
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
                return self._restore(decided, state_db)
            case "run_cache":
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
        restored = worker.restore_outputs_to_hashes(
            self.store,
            decided.decision.to_restore,
            lock_data["output_hashes"],
            state_db,
            state_dir=self.project_state_dir,
            listing_lock=None if "older_format" in lock_data else decided.stage_lock,
            file_hash_entries=entries,
            claims=self._claims(decided, state_db),
            register=self._register,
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
        with naming.naming_unit(
            self.cache_dir,
            project=(self.request.project_root, self.project_state_dir),
            stop=self.stop,
        ):
            if (
                row.source == "local"
                and decision_inputs.run_cache_row(state_db, stage.name, input_hash) != row.entry
            ):
                return None
            restored = decision_inputs.try_skip_via_run_cache(
                row.entry,
                stage.outs,
                self.store,
                state_db,
                state_dir=self.project_state_dir,
                claims=claims,
            )
            if restored is None:
                if row.source == "remote" and self.rows is not None:
                    self.rows.forget(decision.run_key)
                return None
            entries.extend(restored["file_hash_entries"])
            fetched = (
                DeferredWrites()
                if row.source == "local" or self.rows is None
                else self.rows.fetched_writes(row.fetched)
            )
            if self.request.no_commit:
                # Nothing is committed. The coordinator keeps the record of the outputs restored
                # and the inputs that chose them, which `pivot commit` records while those inputs
                # are current, and saves the file hashes read.
                writes = DeferredWrites(
                    file_hash_entries=entries,
                    no_commit_record=worker.no_commit_run(
                        stage.outs,
                        self.store,
                        self.request.project_root,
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
            deferred = worker.commit_lock_and_build_deferred(
                row.lock_data,
                input_hash,
                restored["output_hashes"],
                decided.stage_lock,
                deps=stage.deps,
                outs=stage.outs,
                unsafe_fingerprint=stage.unsafe_fingerprint,
                run_id=self.request.run_id,
                store=self.store,
                hashed_dirs=decided.hashed_dirs,
                file_hash_entries=entries,
                remote_row=run_history.is_remote_row(row.entry),
                recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            )
            deferred.update(fetched)
            return self._result(decision, StageStatus.CACHED, deferred, lock_written=True)

    def _claims(
        self, decided: decision_inputs.Decided, state_db: state.StateDB | None
    ) -> ownership.StageClaims:
        """The stage's claims on the ``*.pvt`` files in its outputs; a restore records each one
        it writes that its lock does not list."""
        return worker.stage_claims(
            self.store,
            self.stage.outs,
            decided.lock_data,
            None if state_db is None else state_db.get_no_commit_record(self.stage.name),
            self.request.project_root,
            functools.partial(
                ownership.record_members,
                self.request.project_root,
                self.state_dir,
                self.stage.name,
            ),
            stage_lock=decided.stage_lock,
        )

    def _register(self) -> None:
        """Register the project in the cache before a restore links its objects outside a
        naming unit: ``settle_stage`` is called without the engine's registration too."""
        naming.register_use(
            self.cache_dir, self.request.project_root, self.project_state_dir, stop=self.stop
        )

    def _record_membership(
        self, decided: decision_inputs.Decided, state_db: state.StateDB | None
    ) -> None:
        """Record the membership the pipeline gives the stage in its lock and records
        (``worker.record_membership``), unless the run commits nothing."""
        assert decided.lock_data is not None, "a skip or a restore has a lock"
        if not self.request.no_commit:
            worker.record_membership(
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
        stage's decided result to the stages that read its outputs."""
        remote_miss = None
        if self.rows is not None:
            if decision.miss is not None and decision.run_key is not None:
                remote_miss = self.rows.describe(decision.run_key, decision.miss)
            else:
                remote_miss = self.rows.unreachable_miss
        return Settled(
            decision=decision,
            result=result,
            held=held,
            remote_miss=remote_miss,
            remote_unreachable=self.rows is not None and self.rows.unreachable_miss is not None,
            file_hash_entries=[] if file_hash_entries is None else file_hash_entries,
            code=None if self.prepared is None else self.prepared.code,
            produced=None
            if decided is None or result is None or result["status"] != StageStatus.CACHED
            else _produced(decided),
        )


def _produced(decided: decision_inputs.Decided) -> decision_inputs.Produced:
    """The decided result a cached stage gives the stages that read its outputs: its lock where
    it skipped or was restored, the row's lock where a row restored it."""
    row = decided.decision.row
    if row is not None:
        return decision_inputs.Produced(row.lock_data["output_hashes"], row.lock_data)
    assert decided.lock_data is not None, "a skip or a restore has a lock"
    return decision_inputs.Produced(decided.lock_data["output_hashes"], decided.lock_data)
