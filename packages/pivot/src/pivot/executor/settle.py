"""The coordinator's settle of one ready stage (``settle_stage``).

The settle decides the stage (``skip.decide``) under its artifact locks and does what the
decision says: a stage whose lock matches is cached, outputs edited by hand are restored from the
cache, a run-cache row is restored, and a stage that cannot run fails, each with no worker. A
stage that must run comes back with its artifact locks held, READ on its dependencies and WRITE
on its outputs, for the worker that runs it until the stage ends. No worker decides.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from typing import TYPE_CHECKING, NamedTuple

from pivot import exceptions, explain, parameters, reads, run_history, skip, stage_io, types
from pivot import state_dir as state_dir_mod
from pivot.executor import worker
from pivot.remote import protocol, run_cache
from pivot.storage import artifact_lock, listing, lock, naming, ownership, state
from pivot.storage import store as store_mod
from pivot.types import DeferredWrites, FileHashEntry, HashInfo, LockData, StageResult, StageStatus

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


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


class Settled(NamedTuple):
    """What the settle of one stage did (``settle_stage``)."""

    decision: skip.Decision  # the decision the settle applied, its last
    result: (
        StageResult | None
    )  # CACHED (skip, restore, run_cache) or FAILED (cannot_run); None: run it
    held: artifact_lock.LockHandle | None  # run: READ on deps and WRITE on outs, held until it ends
    remote_miss: str | None  # why the remote's row restored nothing (``run_cache.describe_miss``)
    remote_unreachable: bool  # this settle's row read found the remote unreachable
    # The file hashes the decisions read that ``result`` does not carry, kept where the stage's
    # state directory holds a database to save them in (``_Settle._kept``), for the coordinator to
    # save with the stage's writes when it ends
    file_hash_entries: list[FileHashEntry]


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


def settle_stage(
    stage_name: str,
    stage_info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    *,
    remote: run_cache.RemoteRef | None,
    remote_unreachable: threading.Event,
    on_lock_status: artifact_lock.StatusCallback | None = None,
    on_decided: Callable[[skip.Decision | None], None] | None = None,
    read_dbs: ReadStateDBs | None = None,
    stop: threading.Event | None = None,
) -> Settled:
    """Decide ``stage_name`` and do what the decision says, in the coordinator's process.

    The params come first, before any artifact lock (``skip.effective_params``): params nested
    too deep raise, and params that do not validate fail the stage (cannot_run), with no lock
    file made. Under READ on its dependencies and outputs the settle reads the stage's lock and
    decides it. A skip records the stage's membership (``worker.record_membership``, not under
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
    (``state.StateDB.with_known_file_hashes``), and a settle that fails after a decision, in its
    apply or after it, saves them itself. A restore that finds nothing to restore again after
    that second decision raises ``exceptions.CacheRestoreError``, its artifact locks released.

    ``cache_dir`` is the cache root the engine resolved (the directory holding ``files/``),
    whose naming lock a restore takes. ``remote`` is the run's remote whose run-cache rows the
    decision under WRITE reads, None for none; the read downloads every object a row names into
    the cache, at most once for a run key in this settle. The decision under READ reads no remote
    row: a row only turns a run into a run-cache restore, and both go on to WRITE. Once any
    settle of the run finds the remote unreachable, it sets ``remote_unreachable``, and no settle
    reads the remote after that. ``on_lock_status`` is told each time an artifact lock is not
    free yet (``artifact_lock.LocalFlockLockService.acquire_many``). ``on_decided`` is told None
    before each decision, as the settle starts it, and then the decision (the params' refusal and
    each ``skip.decide``) as soon as the settle has it and before the settle applies it: the
    caller holds the decision that a failed restore came after, and none for an error before a
    decision returned, as the settle's error rule names it. ``read_dbs`` holds the run's
    read-only state databases, shared by its settles; without it, the settle opens the stage's
    own for each decision. Once ``stop`` is set, a wait for an artifact lock and a read of the
    remote's row end with ``exceptions.RunStopped``.
    """
    try:
        store = store_mod.store_from_spec(stage_info["store_spec"])
        project_root = stage_info["project_root"]
        stage = skip.DecisionStage(
            name=stage_name,
            fingerprint=worker.effective_source_fingerprint(stage_info, stage_info["fingerprint"]),
            params_instance=stage_info["params"],
            overrides=stage_info["overrides"],
            deps=stage_info["deps"],
            outs=stage_info["outs"],
            incremental=bool(stage_info["incremental_inputs"]),
            unsafe_fingerprint=stage_info["unsafe_fingerprint"],
            instance_of=stage_info["instance_of"] if "instance_of" in stage_info else None,
        )
        rows = (
            None
            if remote is None or store.cache_dir is None
            else _RemoteRows(stage, remote, remote_unreachable, store.cache_dir, stop)
        )
        return _Settle(
            info=stage_info,
            stage=stage,
            store=store,
            cache_dir=cache_dir,
            project_root=project_root,
            project_state_dir=state_dir_mod.locate_state_dir(project_root),
            rows=rows,
            read_dbs=read_dbs,
            on_decided=on_decided,
            stop=stop,
        ).settle(on_lock_status)
    finally:
        # An exception that leaves pivot's own I/O here, as a failed write of the lock, is kept in
        # this thread's stage state (`stage_io`), and a coordinator thread settles many stages:
        # drop it with its frames.
        stage_io.clear()


class _Decided(NamedTuple):
    """One decision of a stage, with the lock it was made on."""

    decision: skip.Decision
    lock_data: LockData | None
    stage_lock: lock.StageLock  # the stage's lock that read ``lock_data``, which a restore writes
    file_hash_entries: list[FileHashEntry]  # of each file the decision read
    # Each directory dependency the decision hashed from the disk, by hash, with its listing,
    # which the lock a run-cache restore writes puts beside it
    hashed_dirs: dict[str, listing.HashedDirectory]


class _Observer(explain.WorkspaceObserver):
    """``explain.WorkspaceObserver``, which also gives the dependency hashes it found, for the
    lock a restore from a remote row writes (``_RemoteRows.row``)."""

    def found_dep_hashes(self) -> dict[str, HashInfo]:
        """The hash of each dependency, by key, as ``dependency_hashes`` found it last."""
        return {
            types.identity_key(identity): hash_info
            for identity, hash_info in self._dep_hashes.items()
        }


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
        self, observer: _Observer, stage: skip.DecisionStage, run_key: str
    ) -> skip.RowFound | run_cache.RowMiss | None:
        """The decision's read of the remote's row (``explain.WorkspaceObserver.read_remote``):
        a row that can restore the stage, with the lock its restore writes; the miss; or None."""
        found, fetched = self._fetch(run_key)
        if not isinstance(found, run_cache.RowHit):
            return found
        entry = run_history.as_remote_row(found.entry)
        output_hashes = worker.row_output_hashes(entry, stage.outs)
        assert output_hashes is not None, "the remote read checked the row's outputs"
        row_reads = entry["reads"] if "reads" in entry else []
        return skip.RowFound(
            source="remote",
            entry=entry,
            output_hashes=output_hashes,
            reads=row_reads,
            lock_data=worker.restored_lock_data(
                stage.fingerprint,
                parameters.get_effective_params(stage.params_instance, stage.name, stage.overrides),
                observer.found_dep_hashes(),
                output_hashes,
                row_reads,
                stage.outs,
                observer.store,
                observer.project_root,
                instance_of=stage.instance_of,
            ),
            file_hash_entries=[],
            hit=found,
            fetched=fetched,
        )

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


class _Settle(NamedTuple):
    """One stage's settle: the stage and where it reads and writes."""

    info: worker.WorkerStageInfo
    stage: skip.DecisionStage
    store: store_mod.WorkspaceStore
    cache_dir: pathlib.Path
    project_root: pathlib.Path
    project_state_dir: pathlib.Path
    rows: _RemoteRows | None
    read_dbs: ReadStateDBs | None
    on_decided: Callable[[skip.Decision | None], None] | None
    stop: threading.Event | None

    @property
    def state_dir(self) -> pathlib.Path:
        """The stage's state directory: its lock, its artifact locks and its records."""
        return self.info["state_dir"]

    def _state_db(self) -> contextlib.AbstractContextManager[state.StateDB | None]:
        """The stage's state database to read, the run's shared one where the run gave them."""
        if self.read_dbs is not None:
            return contextlib.nullcontext(self.read_dbs.get(self.state_dir))
        return state.open_readonly(self.state_dir, create=False)

    def settle(self, on_lock_status: artifact_lock.StatusCallback | None) -> Settled:
        params = skip.effective_params(self.stage, force=self.info["force"])
        if isinstance(params, skip.Decision):
            self._tell(params)
            return self._settled(params, self._result(params, StageStatus.FAILED, DeferredWrites()))
        with (
            self._locked(artifact_lock.LockMode.READ, on_lock_status),
            self._state_db() as state_db,
        ):
            decided = self._decide(state_db, read_remote=False)
            if decided.decision.outcome in ("skip", "cannot_run"):
                try:
                    result = self._apply(decided, state_db)
                except BaseException:
                    # A settle that fails has no result to carry the hashes its decision read
                    state.save_file_hashes(
                        self.state_dir, self._kept([], decided.file_hash_entries), create=False
                    )
                    raise
                assert result is not None, "a skip or a refusal always applies"
                return self._settled(decided.decision, result)
        known = self._kept([], decided.file_hash_entries)
        held: artifact_lock.LockHandle | None = None
        try:
            held = self._locked(artifact_lock.LockMode.WRITE, on_lock_status)
            # The first decision under WRITE, and one more when what the first found to apply was
            # gone when it applied it (a row a prune removed, a remote row the restore cannot use)
            for _ in range(2):
                with self._state_db() as state_db:
                    reader = None if state_db is None else state_db.with_known_file_hashes(known)
                    decided = self._decide(reader, read_remote=True)
                    result = (
                        None if decided.decision.outcome == "run" else self._apply(decided, reader)
                    )
                if result is not None:
                    return self._settled(decided.decision, result, file_hash_entries=known)
                known = self._kept(known, decided.file_hash_entries)
                if decided.decision.outcome == "run":
                    settled = self._settled(decided.decision, None, held, known)
                    held = None
                    return settled
            raise exceptions.CacheRestoreError(
                f"Stage '{self.stage.name}': its {decided.decision.outcome} decision failed to "
                + "apply twice; what it found to restore was gone each time the restore read it "
                + "again"
            )
        except BaseException:
            # A settle that fails has no result to carry the hashes its decisions read
            state.save_file_hashes(self.state_dir, known, create=False)
            raise
        finally:
            if held is not None:
                held.release()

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
            self.stage.deps, self.stage.outs, self.project_root, outs_mode=outs_mode
        )
        service = artifact_lock.LocalFlockLockService(self.state_dir / "locks")
        return service.acquire_many(requests, on_status=on_lock_status, stop=self.stop)

    def _tell(self, decision: skip.Decision | None) -> None:
        """Tell the caller's ``on_decided`` the decision the settle just made, or None as the
        settle starts a decision."""
        if self.on_decided is not None:
            self.on_decided(decision)

    def _decide(self, state_db: state.StateDB | None, *, read_remote: bool) -> _Decided:
        """Read the stage's lock and decide the stage on it (``skip.decide``), dependencies
        hashed from the workspace through the file-hash cache; with ``read_remote``, a key with
        no local row reads the remote's row (``_RemoteRows``). ``on_decided`` is told None
        first, so a decision made on another read of the lock is not the one an error here comes
        after, and the decision before it is returned."""
        self._tell(None)
        stage_lock = lock.StageLock(self.stage.name, lock.get_stages_dir(self.state_dir))
        lock_data = stage_lock.read(cache_dir=self.store.cache_dir)
        entries = list[FileHashEntry]()
        hashed_dirs = dict[str, listing.HashedDirectory]()
        observer = _Observer(
            self.store,
            state_db,
            state_dir=self.state_dir,
            project_root=self.project_root,
            file_hash_entries=entries,
            hashed_dirs=hashed_dirs,
        )
        if read_remote and self.rows is not None:
            observer.read_remote = functools.partial(self.rows.row, observer)
        decision = skip.decide(self.stage, lock_data, observer, force=self.info["force"])
        self._tell(decision)
        return _Decided(decision, lock_data, stage_lock, entries, hashed_dirs)

    def _apply(self, decided: _Decided, state_db: state.StateDB | None) -> StageResult | None:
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

    def _restore(self, decided: _Decided, state_db: state.StateDB | None) -> StageResult | None:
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

    def _restore_row(self, decided: _Decided, state_db: state.StateDB | None) -> StageResult | None:
        """Restore the run-cache row the decision found, and write the lock it restores and its
        deferred writes, inside one naming unit (none under ``--no-commit``, which records what
        it restored for `pivot commit`). Hashing, downloads and every other read come before the
        unit."""
        decision = decided.decision
        row = decision.row
        assert row is not None, "a run-cache decision has its row"
        assert decision.run_key is not None, "a run-cache decision has its run key"
        assert decision.params is not None, "a run-cache decision has valid params"
        input_hash = run_history.local_run_cache_key(decision.run_key)
        no_commit = self.info["no_commit"]
        entries = list(decided.file_hash_entries)
        claims = self._claims(decided, state_db)
        with naming.naming_unit(
            self.cache_dir, project=(self.project_root, self.project_state_dir)
        ):
            if (
                row.source == "local"
                and worker.run_cache_row(state_db, self.stage.name, input_hash) != row.entry
            ):
                return None
            restored = worker.try_skip_via_run_cache(
                row.entry,
                self.stage.outs,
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
            if no_commit:
                # Nothing is committed. The coordinator keeps the record of the outputs restored
                # and the inputs that chose them, which `pivot commit` records while those inputs
                # are current, and saves the file hashes read.
                writes = DeferredWrites(
                    file_hash_entries=entries,
                    no_commit_record=worker.no_commit_run(
                        self.stage.outs,
                        self.store,
                        self.project_root,
                        code_manifest=self.stage.fingerprint,
                        dep_hashes={
                            types.identity_key(identity): hash_info
                            for identity, hash_info in decision.dep_hashes.items()
                        },
                        params=decision.params,
                        output_hashes=restored["output_hashes"],
                        read_hashes=restored["reads"],
                        instance_of=self.stage.instance_of,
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
                self.info,
                row.lock_data,
                input_hash,
                restored["output_hashes"],
                decided.stage_lock,
                store=self.store,
                hashed_dirs=decided.hashed_dirs,
                file_hash_entries=entries,
                remote_row=run_history.is_remote_row(row.entry),
                recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            )
            deferred.update(fetched)
            return self._result(decision, StageStatus.CACHED, deferred, lock_written=True)

    def _claims(self, decided: _Decided, state_db: state.StateDB | None) -> ownership.StageClaims:
        """The stage's claims on the ``*.pvt`` files in its outputs; a restore records each one
        it writes that its lock does not list."""
        return worker.stage_claims(
            self.store,
            self.stage.outs,
            decided.lock_data,
            None if state_db is None else state_db.get_no_commit_record(self.stage.name),
            self.project_root,
            functools.partial(
                ownership.record_members, self.project_root, self.state_dir, self.stage.name
            ),
            stage_lock=decided.stage_lock,
        )

    def _register(self) -> None:
        """Register the project in the cache before a restore links its objects outside a
        naming unit: ``settle_stage`` is called without the engine's registration too."""
        naming.register_use(self.cache_dir, self.project_root, self.project_state_dir)

    def _record_membership(self, decided: _Decided, state_db: state.StateDB | None) -> None:
        """Record the membership the pipeline gives the stage in its lock and records
        (``worker.record_membership``), unless the run commits nothing."""
        assert decided.lock_data is not None, "a skip or a restore has a lock"
        if not self.info["no_commit"]:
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
    ) -> Settled:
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
        )
