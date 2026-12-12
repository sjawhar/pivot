"""Pipeline status queries using the bipartite artifact-stage graph.

This module provides the primary query API for determining pipeline status.
It orchestrates calls to explain.py for individual stage explanations.

Graph Parameter
---------------
Query functions accept an optional `graph` parameter:

- If provided, uses the bipartite artifact-stage graph directly
- If None, builds a bipartite graph from all_stages

The graph is used for:
1. Computing execution order via get_stage_dag() + get_execution_order()
2. Artifact path-based queries
3. Ensuring consistency between queries and execution

Module Relationships
--------------------
- status.py: Orchestrates queries, handles graph, computes execution order
- explain.py: Provides per-stage explanations (receives data from status.py)
- cli/verify.py: Verification commands (uses status.py internally)

Example::

    from pivot.engine import graph as engine_graph
    from pivot import status

    # Build bipartite graph from Pipeline
    all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}
    graph = engine_graph.build_graph(all_stages)

    # Use graph for status query
    statuses, dag = status.get_pipeline_status(
        ["train"],
        single_stage=False,
        all_stages=all_stages,
        pipeline=pipeline,
        graph=graph,
    )
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import logging
import os
import pathlib
from typing import TYPE_CHECKING, NamedTuple, cast

import pygtrie

from pivot import (
    config,
    display,
    exceptions,
    expansion,
    explain,
    import_artifact,
    metrics,
    parameters,
    project,
    registry,
    run_history,
    skip,
)
from pivot import fingerprint as fingerprint_mod
from pivot import state_dir as state_dir_mod
from pivot.engine import graph as engine_graph
from pivot.executor import worker
from pivot.remote import batch, protocol, run_cache
from pivot.remote import config as remote_config
from pivot.remote import sync as transfer
from pivot.storage import listing, lock, member_skip, path_forms, track
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactTag,
    CodeChange,
    DepChange,
    FileHashEntry,
    HashInfo,
    ImportCheckStatus,
    ImportStatusInfo,
    LockData,
    ParamChange,
    PipelineStatus,
    PipelineStatusInfo,
    Recovery,
    RemoteSyncInfo,
    StageDecision,
    StageExplanation,
    TrackedFileInfo,
    TrackedFileStatus,
    hash_and_bit,
    identity_key,
    is_dir_hash,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    import networkx as nx
    from networkx import DiGraph

    from pivot.registry import RegistryStageInfo
    from pivot.storage.track import PvtData

logger = logging.getLogger(__name__)

UPSTREAM_STALE_REASON_PREFIX = "Upstream stale"
"""Reason prefix for a stage that is current on its own but has a stale upstream."""

NOT_EXPANDED_REASON_PREFIX = "Not yet expanded"
"""Reason prefix for a mapped stage (``Pipeline.map``) whose producer is not current."""

ORPHANED_REASON_PREFIX = "Orphaned"
"""Reason prefix for an instance of a mapped stage whose key left its producer's listing, or
one a stage keeps from when it was mapped."""


def _discover_tracked_files(
    allow_missing: bool, all_stages: dict[str, RegistryStageInfo]
) -> tuple[dict[str, PvtData] | None, pygtrie.Trie[str] | None]:
    """Discover tracked files for .pvt hash lookup when allow_missing is set. A stage's own
    ``*.pvt`` member of its output is none (``member_skip.own_member_skip``)."""
    if not allow_missing:
        return None, None

    project_root = project.get_project_root()
    tracked_files = track.discover_pvt_files(
        project_root,
        skip=member_skip.own_member_skip(
            project_root,
            all_stages,
            config.locate_state_dir(),
            config.locate_cache_dir() / "files",
        ),
    )
    return tracked_files, _tracked_trie(tracked_files)


def _tracked_trie(tracked_files: Iterable[str]) -> pygtrie.Trie[str]:
    """A trie of the tracked paths ``tracked_files`` (absolute normalized), each keyed by its
    ``Path.parts`` to the path itself."""
    return pygtrie.Trie((pathlib.Path(path).parts, path) for path in tracked_files)


def _failed_explanation(stage_name: str, error: Exception) -> StageExplanation:
    """The explanation of a stage whose explanation failed with ``error``: it runs, its reason
    names the error, and a warning says so."""
    message = exceptions.describe_error(error)
    logger.warning(
        display.compose(
            "Failed to get explanation for {stage}: {message}",
            stage=stage_name,
            message=message,
        )
    )
    return StageExplanation(
        stage_name=stage_name,
        will_run=True,
        is_forced=False,
        reason=display.compose("Error: {message}", message=message),
        code_changes=list[CodeChange](),
        param_changes=list[ParamChange](),
        dep_changes=list[DepChange](),
        upstream_stale=[],
        outcome="cannot_run",
        run_key=None,
        waits_on=[],
    )


def _save_file_hashes(
    entries_per_stage: Iterable[tuple[pathlib.Path, list[FileHashEntry]]],
) -> None:
    """Save the file-hash entries the explanations read, once per state directory."""
    entries_by_state_dir = dict[pathlib.Path, list[FileHashEntry]]()
    for state_dir, entries in entries_per_stage:
        entries_by_state_dir.setdefault(state_dir, []).extend(entries)
    for state_dir, entries in entries_by_state_dir.items():
        state_mod.save_file_hashes(state_dir, entries, create=False)


def _make_workspace_store(pipeline: registry.PipelineLike) -> store_mod.WorkspaceStore:
    return store_mod.WorkspaceStore(
        project_root=project.get_project_root(),
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
        cache_dir=config.locate_cache_dir() / "files",
    )


def _tracked_inputs(
    allow_missing: bool,
    all_stages: dict[str, RegistryStageInfo],
    restorable: Mapping[str, PvtData] | None,
) -> tuple[dict[str, PvtData] | None, pygtrie.Trie[str] | None]:
    """The tracked files an explanation takes a missing dependency's hash from: every one with
    ``allow_missing`` (``_discover_tracked_files``), else those of ``restorable``, else none."""
    tracked_files, tracked_trie = _discover_tracked_files(allow_missing, all_stages)
    if tracked_files is None and restorable:
        tracked_files = dict(restorable)
        tracked_trie = _tracked_trie(tracked_files)
    return tracked_files, tracked_trie


def _explanations_for(  # noqa: PLR0913 - the walk's options beside the explanations'
    execution_order: list[str],
    all_stages: dict[str, RegistryStageInfo],
    pipeline: registry.PipelineLike,
    *,
    force: bool,
    allow_missing: bool,
    known: Mapping[str, StageExplanation] | None,
    restorable: Mapping[str, PvtData] | None = None,
    assume_restored: Mapping[str, Collection[ArtifactIdentity]] | None = None,
    remote: run_cache.RemoteRef | None = None,
    walked: WalkResult | None = None,
    stage_dag: nx.DiGraph[str] | None = None,
    single_stage: bool = False,
    targets: Collection[str] | None = None,
    pull_current: bool = False,
) -> dict[str, StageExplanation]:
    """Decide the order through the walk, reusing decisions from this prediction's expansion. A
    ``walked`` that already decided every stage of the order gives its explanations with no
    walk: the walk would keep each one."""
    result = walked
    if result is None or not result.explanations.keys() >= set(execution_order):
        if stage_dag is None:
            stage_dag = engine_graph.get_stage_dag(engine_graph.build_graph(all_stages))
        if walked is None and known is not None:
            walked = WalkResult(
                {
                    name: exp
                    for name, exp in known.items()
                    if "outcome" in exp and exp["outcome"] != "run_cache"
                },
                {},
                {},
                {},
                {},
            )
        result = walk_run_cache(
            execution_order,
            all_stages,
            pipeline,
            remote,
            stage_dag=stage_dag,
            force=force,
            allow_missing=allow_missing,
            known=walked,
            restorable=restorable,
            assume_restored=assume_restored,
            single_stage=single_stage,
            targets=targets,
            pull_current=pull_current,
        )
    explanations = {name: result.explanations[name].copy() for name in execution_order}
    if remote is None:
        for explanation in explanations.values():
            explanation.pop("source", None)
    return explanations


class WalkResult(NamedTuple):
    """What ``walk_run_cache`` decided, by stage."""

    explanations: dict[str, StageExplanation]
    """Each stage's own explanation, before its upstream is counted; a stage the walk calls
    cached carries ``source``."""
    restored_locks: dict[str, LockData]
    """Each stage resolved from a row (local or remote): the lock a restore of it writes
    (``worker.restored_lock_data``)."""
    listings: dict[str, listing.DirListing]
    """Each listing read from the remote during the walk, by directory hash, checked against its
    record."""
    misses: dict[str, run_cache.RowMiss]
    """Each stage whose remote row restores nothing for a cause other than there being no row
    (``run_cache.lookup_row``), with that miss."""
    hits: dict[str, run_cache.RowHit]
    """Each stage resolved from the remote's row: that row as read, at its run key, with every
    object it names, each of which the remote held (``run_cache.lookup_row``)."""

    def resolved_listing(
        self, source: ArtifactIdentity, content_hash: str
    ) -> explain.WalkListing | None:
        """The walk's listing of directory ``source`` at ``content_hash``, for a producer it
        resolved from a row (``explain.ResolvedListingLookup``): the one it read, or none, the
        cache's object then being the listing; None for a producer no row resolved."""
        if source.producer not in self.restored_locks:
            return None
        return explain.WalkListing(self.listings.get(content_hash))

    def settled(self) -> WalkResult:
        """What no listing fetched after this walk can change, for a later walk of the same
        command to take as ``known``: each stage this walk called cached, by its lock, a local
        row or the remote's row (its explanation carries ``source``), and each whose remote row
        it read and could not use (``misses``), with its explanation, hit, miss and restored lock
        and the listing of each directory that lock records; nothing of any other stage. A walk
        keys a stage, reads its row and calls it cached only with every dependency hash known, so
        these decisions hold; the later walk decides again each stage a missing listing left
        stale, and each stage below one. An unreachable miss is kept, so the later walk reads no
        more rows from that remote. A stage whose row read found no row is not kept (``misses``
        leaves out ``no_row``): the later walk keys it and reads its row again, logging
        nothing."""
        kept = {name for name, explanation in self.explanations.items() if "source" in explanation}
        kept.update(self.misses, self.hits)
        restored = {
            name: lock_data for name, lock_data in self.restored_locks.items() if name in kept
        }
        directories = {
            record["hash"]
            for lock_data in restored.values()
            for record in lock_data["output_hashes"].values()
            if is_dir_hash(record)
        }
        return WalkResult(
            {name: explanation for name, explanation in self.explanations.items() if name in kept},
            restored,
            {
                content_hash: members
                for content_hash, members in self.listings.items()
                if content_hash in directories
            },
            dict(self.misses),
            dict(self.hits),
        )


def no_walk() -> WalkResult:
    """A walk that decided nothing."""
    return WalkResult({}, {}, {}, {}, {})


@dataclasses.dataclass(slots=True)
class _Producers:
    """Producers' locks by stage (None: a stage that has not run), and their output hashes,
    merged (``explain.merged_output_hashes``): what a stage's dependency lookups read
    (``_Walk._producer_hashes``)."""

    locks: dict[str, LockData | None]
    outputs: dict[ArtifactIdentity, HashInfo]

    @classmethod
    def of(cls, locks: dict[str, LockData | None]) -> _Producers:
        """``locks``, with their output hashes merged."""
        return cls(locks, explain.merged_output_hashes(locks.values()))

    def replace(self, stage_name: str, lock_data: LockData) -> None:
        """Make ``lock_data`` the lock of ``stage_name``, its output hashes in place of those of
        the lock it replaces."""
        replaced = self.locks.get(stage_name)
        if replaced is not None:
            for identity in replaced["output_hashes"]:
                self.outputs.pop(identity, None)
        self.locks[stage_name] = lock_data
        self.outputs.update(lock_data["output_hashes"])


class _PredictionObserver(explain.WorkspaceObserver):
    def found_dep_hashes(self) -> dict[str, HashInfo]:
        return {
            identity_key(identity): hash_info for identity, hash_info in self._dep_hashes.items()
        }


@dataclasses.dataclass(slots=True)
class _Walk:
    """One walk's state (``walk_run_cache``)."""

    all_stages: dict[str, RegistryStageInfo]
    stage_dag: nx.DiGraph[str]
    store: store_mod.WorkspaceStore
    overrides: parameters.ParamsOverrides | None
    default_state_dir: pathlib.Path
    # Each stage's committed lock (None: no lock), with their output hashes
    lock_producers: _Producers
    # Those locks, each stage a row resolved holding the lock a restore of it writes
    # (``WalkResult.restored_locks``), with their output hashes; kept as stages resolve
    producers: _Producers
    stages_dirs: dict[str, pathlib.Path]
    force: bool
    allow_missing: bool
    tracked_files: dict[str, PvtData] | None
    tracked_trie: pygtrie.Trie[str] | None
    assume_restored: Mapping[str, Collection[ArtifactIdentity]] | None
    remote: run_cache.RemoteRef | None  # None once the remote could not be reached
    result: WalkResult
    not_current: set[str]
    entries: list[tuple[pathlib.Path, list[FileHashEntry]]]
    # Each directory listing the walk read, once (``explain.listed_file_hashes``)
    read_listings: explain.ReadListings
    # The requests at once of each batch a row check sends (``run_cache.lookup_row``)
    jobs: int
    state_dbs: Mapping[pathlib.Path, state_mod.StateDB | None]
    single_stage: bool
    targets: Collection[str] | None
    pull_current: bool
    storage: protocol.RemoteStorage | None = None

    def decide(self, stage_name: str) -> None:
        """Decide after the direct producers, keeping hashes from every resolved row."""
        selected = (
            set(self.stage_dag.successors(stage_name))
            if not self.single_stage
            else (
                set(self.stage_dag.successors(stage_name))
                & set(self.targets or ())
                & self.result.explanations.keys()
            )
        )
        waits_on = [
            name
            for name in self.stage_dag.successors(stage_name)
            if name in selected and name in self.not_current
        ]
        explanation = self.result.explanations.get(stage_name)
        if explanation is None:
            info = self.all_stages[stage_name]
            state_dir = registry.get_stage_state_dir(info, self.default_state_dir)
            entries = list[FileHashEntry]()
            self.entries.append((state_dir, entries))
            try:
                explanation = self._decide(stage_name, info, state_dir, selected, waits_on, entries)
            except Exception as error:
                explanation = _failed_explanation(stage_name, error)
            self.result.explanations[stage_name] = explanation
        assert "outcome" in explanation, "the walk reuses only stage decisions"
        # A waiting stage's own recovery (``skip._waiting_recovery``) brings it up to date only
        # once every producer it waits on is brought up to date without running
        if explanation["outcome"] == "waits" and not all(
            "recovery" in self.result.explanations[name] for name in waits_on
        ):
            explanation.pop("recovery", None)
        if explanation["outcome"] in ("run", "waits", "cannot_run") and not (
            self.pull_current
            and explanation["outcome"] == "run"
            and "recovery" in explanation
            and explanation["recovery"] in (Recovery.PULL_OUTPUTS, Recovery.PULL_READS)
        ):
            self.not_current.add(stage_name)

    def _decide(
        self,
        stage_name: str,
        info: RegistryStageInfo,
        state_dir: pathlib.Path,
        selected: set[str],
        waits_on: list[str],
        entries: list[FileHashEntry],
    ) -> StageExplanation:
        deps = [ref for ref in info["deps"].values() if ref.identity.producer in selected]
        unreadable = dict[ArtifactIdentity, str]()
        known = self._producer_hashes(
            deps, self.producers, unreadable, resolved=self.result.resolved_listing
        )
        waiting_deps = [ref for ref in deps if ref.identity.producer in waits_on]
        lock_hashes = self._producer_hashes(waiting_deps, self.lock_producers, unreadable)
        observer = _PredictionObserver(
            self.store,
            self.state_dbs[state_dir],
            state_dir=state_dir,
            project_root=project.get_project_root(),
            known=known,
            lock_known={ref.identity: lock_hashes.get(ref.identity) for ref in waiting_deps},
            allow_missing=self.allow_missing,
            tracked_files=self.tracked_files,
            tracked_trie=self.tracked_trie,
            file_hash_entries=entries,
            unreadable_listings=unreadable,
            assume_restored=(
                () if self.assume_restored is None else self.assume_restored.get(stage_name, ())
            ),
        )
        if self.remote is not None:
            observer.read_remote = functools.partial(self._lookup, observer)
        stage = skip.DecisionStage.of(
            info, fingerprint=cast("dict[str, str]", info["fingerprint"]), overrides=self.overrides
        )
        decision = skip.decide(
            stage,
            self.lock_producers.locks[stage_name],
            observer,
            force=self.force,
            waits_on=waits_on,
        )
        if decision.miss is not None:
            self.result.misses[stage_name] = decision.miss
        if decision.row is not None:
            row = decision.row
            self.result.restored_locks[stage_name] = row.lock_data
            self.producers.replace(stage_name, row.lock_data)
            if row.hit is not None:
                self.result.hits[stage_name] = row.hit
        return decision.explanation

    def _producer_hashes(
        self,
        deps: Iterable[ArtifactRef],
        producers: _Producers,
        unreadable: dict[ArtifactIdentity, str],
        *,
        resolved: explain.ResolvedListingLookup | None = None,
    ) -> dict[ArtifactIdentity, HashInfo]:
        """What ``explain.producer_output_hashes`` gives a stage whose dependencies are
        ``deps``, for ``producers``: the hash of each dependency their output hashes hold, then
        of each file of a directory output, from its listing (``explain.listed_file_hashes``),
        each listing read once in the walk. Only the stage's own dependencies are looked up, so
        no stage copies every output."""
        refs = list(deps)
        outputs = producers.outputs
        hashes = {ref.identity: outputs[ref.identity] for ref in refs if ref.identity in outputs}
        hashes.update(
            explain.listed_file_hashes(
                outputs,
                producers.locks,
                refs,
                self.stages_dirs,
                self.store.cache_dir,
                unreadable,
                resolved=resolved,
                read=self.read_listings,
            )
        )
        return hashes

    def _lookup(
        self, observer: _PredictionObserver, stage: skip.DecisionStage, run_key: str
    ) -> skip.RowFound | run_cache.RowMiss | None:
        """Read a remote row without downloading its objects, and name each miss once."""
        remote = self.remote
        if remote is None:
            return None
        if self.storage is None:
            self.storage = protocol.open_remote(remote.url)
        cache_dir = self.store.cache_dir
        assert cache_dir is not None, "a prediction walk has a cache object directory"
        found = asyncio.run(
            run_cache.lookup_row(
                self.storage,
                stage.name,
                run_key,
                stage.outs,
                cache_dir,
                jobs=self.jobs,
                listings=self.result.listings,
            )
        )
        if isinstance(found, run_cache.RowMiss):
            if found.kind != "no_row":
                logger.warning("%s", run_cache.describe_miss(stage.name, remote, run_key, found))
                if found.kind == "unreachable":
                    self.remote = None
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
                self.store,
                observer.project_root,
                instance_of=stage.instance_of,
            ),
            file_hash_entries=[],
            hit=found,
            fetched=[],
        )


def walk_run_cache(  # noqa: PLR0913 - the explanations' options beside the walk's
    order: list[str],
    all_stages: dict[str, RegistryStageInfo],
    pipeline: registry.PipelineLike,
    remote: run_cache.RemoteRef | None,
    *,
    stage_dag: nx.DiGraph[str],
    force: bool,
    allow_missing: bool,
    known: WalkResult | None,
    restorable: Mapping[str, PvtData] | None = None,
    assume_restored: Mapping[str, Collection[ArtifactIdentity]] | None = None,
    jobs: int = batch.DEFAULT_CONCURRENCY,
    single_stage: bool = False,
    targets: Collection[str] | None = None,
    pull_current: bool = False,
) -> WalkResult:
    """Predict the order through ``skip.decide``, reading local rows and optionally remote rows.

    ``single_stage`` hashes dependencies outside ``targets`` from workspace bytes; with no
    targets each stage is decided alone. ``pull_current`` keeps stages a pull recovers current
    for verify's own batched remote-object check. One readonly database serves each state dir.
    """
    _t = metrics.start()
    try:
        with (
            state_dir_mod.entry_invocation(pipeline.resolved_state_dirs),
            contextlib.ExitStack() as stack,
        ):
            tracked_files, tracked_trie = _tracked_inputs(allow_missing, all_stages, restorable)
            with fingerprint_mod.fingerprint_pass():
                for stage_name in order:
                    pipeline.ensure_fingerprint(stage_name)
            store = _make_workspace_store(pipeline)
            default_state_dir = config.locate_state_dir()
            locks = explain.read_locks(order, all_stages, default_state_dir, store.cache_dir)
            result = (
                no_walk()
                if known is None
                else WalkResult(
                    dict(known.explanations),
                    dict(known.restored_locks),
                    dict(known.listings),
                    dict(known.misses),
                    dict(known.hits),
                )
            )
            state_dirs = {
                registry.get_stage_state_dir(all_stages[name], default_state_dir) for name in order
            }
            state_dbs = {
                directory: stack.enter_context(state_mod.open_readonly(directory, create=False))
                for directory in state_dirs
            }
            walk = _Walk(
                all_stages=all_stages,
                stage_dag=stage_dag,
                store=store,
                # A value the params class of one of the pipeline's own stages rejects makes that
                # stage cannot_run (``skip.decide``), not the whole walk an error
                overrides=parameters.load_params_yaml(pipeline, validate_values=False),
                default_state_dir=default_state_dir,
                lock_producers=_Producers.of(locks),
                producers=_Producers.of({**locks, **result.restored_locks}),
                stages_dirs={
                    name: explain.stages_dir(all_stages[name], default_state_dir) for name in locks
                },
                force=force,
                allow_missing=allow_missing,
                tracked_files=tracked_files,
                tracked_trie=tracked_trie,
                assume_restored=assume_restored,
                # A remote an earlier walk of this command found unreachable is read no more
                remote=None
                if any(miss.kind == "unreachable" for miss in result.misses.values())
                else remote,
                result=result,
                not_current=set[str](),
                entries=[],
                read_listings={},
                jobs=jobs,
                state_dbs=state_dbs,
                single_stage=single_stage,
                targets=targets,
                pull_current=pull_current,
            )
            for stage_name in order:
                walk.decide(stage_name)
            stack.close()
            _save_file_hashes(walk.entries)
            return result
    finally:
        metrics.end("status.walk_run_cache", _t)


def get_pipeline_explanations(  # noqa: PLR0913 - the walk's options beside the explanations'
    stages: list[str] | None,
    single_stage: bool,
    all_stages: dict[str, RegistryStageInfo],
    pipeline: registry.PipelineLike,
    force: bool = False,
    allow_missing: bool = False,
    graph: nx.DiGraph[str] | None = None,
    *,
    known: Mapping[str, StageExplanation] | None = None,
    restorable: Mapping[str, PvtData] | None = None,
    remote: run_cache.RemoteRef | None = None,
    walked: WalkResult | None = None,
    pull_current: bool = False,
) -> list[StageExplanation]:
    """Explain each stage of ``stages``' execution order. ``known`` holds explanations already
    computed with the same ``force``, ``allow_missing`` and ``restorable``
    (``expand_current``'s). ``restorable``: as ``_explanations_for`` takes it. With ``remote``
    (``--remote-run-cache``), the run-cache walk decides each stage (``walk_run_cache``), taking
    ``walked`` (``expand_current_walked``'s) as known; ``known`` is then None."""
    _t = metrics.start()
    try:
        with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
            if graph is None:
                graph = engine_graph.build_graph(all_stages)
            stage_graph = engine_graph.get_stage_dag(graph)
            execution_order = engine_graph.get_execution_order(
                stage_graph, stages, single_stage=single_stage
            )

            if not execution_order:
                return []

            explanations_by_name = _explanations_for(
                execution_order,
                all_stages,
                pipeline,
                force=force,
                allow_missing=allow_missing,
                known=known,
                restorable=restorable,
                remote=remote,
                walked=walked,
                stage_dag=stage_graph,
                single_stage=single_stage,
                targets=stages,
                pull_current=pull_current,
            )
            return [explanations_by_name[name] for name in execution_order]
    finally:
        metrics.end("status.get_pipeline_explanations", _t)


def pullable_stages(stages: Iterable[tuple[str, Recovery | None, list[str]]]) -> set[str]:
    """The stages, of (name, recovery, stale upstream stages) in execution order with their
    upstream counted, that ``pivot pull`` brings up to date without recomputing anything.

    A stage is pullable when it has a recovery (``Recovery``: pull restores its outputs, fetches
    an object it reads by hash, or brings its stale upstream stages up to date) and every stale
    upstream stage is itself pullable. In a plain clone the downstream stages are stale only
    because their upstream's outputs are missing too, and pull restores all of them; a stage
    downstream of one that must recompute is recomputed by repro.
    """
    pullable = set[str]()
    for name, recovery, upstream_stale in stages:
        if recovery is not None and pullable.issuperset(upstream_stale):
            pullable.add(name)
    return pullable


def expand_current(
    pipeline: registry.PipelineLike,
    *,
    force: bool = False,
    allow_missing: bool = False,
    fetched: Mapping[str, listing.DirListing] | None = None,
    restorable: Mapping[str, PvtData] | None = None,
    checks: expansion.InstanceChecks | None = None,
    no_commit: bool = False,
    not_current: set[str] | None = None,
    pull_current: bool = False,
    listing_errors: dict[ArtifactIdentity, OSError] | None = None,
) -> tuple[expansion.Expansion, dict[str, StageExplanation]]:
    """Expand each mapped stage (``Pipeline.map``) of ``pipeline`` whose producer is current,
    as a run would before running its instances (``expansion.expand_current``, which takes a
    listing the cache lacks from ``fetched``, and adds the instances
    ``expansion.plan_instances`` plans over ``checks``).

    Whether a producer is current is the explain path's decision (``get_pipeline_explanations``
    over the producers and their upstream stages): its explanation, its upstream counted, says it
    would not run; or, with a remote configured, only that it and its stale upstream stages are
    pullable (``pullable_stages``, by each explanation's ``recovery``): its lock matches, and pull
    restores what it lacks. Every other template stays unexpanded, naming what it waits for. A
    run never pulls, so a template whose producer is current only so and whose listing cannot
    be read is not ``refused`` (``expansion.expand_current``'s ``pulled``).
    ``restorable`` holds the missing tracked files that the restore brings back, which the
    explanations count as present (``_explanations_for``). ``no_commit`` reads the keys a
    listing gives as a ``--no-commit`` run reads them, from the workspace where neither the
    committed file nor the cache holds a usable listing, for a producer that run skips, not one
    it runs again (``expansion.expand_current``'s ``workspace``). ``not_current``, when given,
    receives each stage of the producers' execution order that is not current: a template whose
    producer it holds waits for that producer, or is mapped over the instances of one that does.
    ``listing_errors``, which only checkout passes, is ``expansion.expand_current``'s.

    Returns the expansion and the explanations it computed, before their upstream is counted,
    for the caller to pass on as ``known`` (computed with ``force``, ``allow_missing`` and
    ``restorable``).
    """
    result, raw, _ = _expand_current(
        pipeline,
        None,
        force=force,
        allow_missing=allow_missing,
        fetched=fetched,
        restorable=restorable,
        checks=checks,
        no_commit=no_commit,
        not_current=not_current,
        pull_current=pull_current,
        listing_errors=listing_errors,
    )
    return result, raw


def expand_current_walked(
    pipeline: registry.PipelineLike,
    remote: run_cache.RemoteRef | None,
    *,
    force: bool = False,
    allow_missing: bool = False,
    fetched: Mapping[str, listing.DirListing] | None = None,
    restorable: Mapping[str, PvtData] | None = None,
    checks: expansion.InstanceChecks | None = None,
    no_commit: bool = False,
    not_current: set[str] | None = None,
    known: WalkResult | None = None,
    jobs: int = batch.DEFAULT_CONCURRENCY,
    pull_current: bool = False,
) -> tuple[expansion.Expansion, WalkResult]:
    """``expand_current`` under ``--remote-run-cache``: the run-cache walk decides the producers
    and their upstream stages (``walk_run_cache``, on ``remote``, ``jobs`` requests at once), so
    a producer is current when the walk calls it cached, by its lock or a row; a producer
    resolved from a row expands from the lock a restore of it writes, with the listings the walk
    read from the remote beside ``fetched``. ``known``, what an earlier walk of the same command
    settled (``WalkResult.settled``), keeps those decisions: a pull that expands again once it
    fetched the listings the first expansion lacked reads none of those rows again and asks an
    unreachable remote no more. Returns the expansion and the walk, for the caller to pass on as
    ``walked``."""
    result, _, walked = _expand_current(
        pipeline,
        remote,
        force=force,
        allow_missing=allow_missing,
        fetched=fetched,
        restorable=restorable,
        checks=checks,
        no_commit=no_commit,
        not_current=not_current,
        known=known,
        jobs=jobs,
        pull_current=pull_current,
    )
    return result, walked


def _expand_current(  # noqa: PLR0913 - expand_current's options and the walk's remote
    pipeline: registry.PipelineLike,
    remote: run_cache.RemoteRef | None,
    *,
    force: bool,
    allow_missing: bool,
    fetched: Mapping[str, listing.DirListing] | None,
    restorable: Mapping[str, PvtData] | None,
    checks: expansion.InstanceChecks | None,
    no_commit: bool,
    not_current: set[str] | None,
    known: WalkResult | None = None,
    jobs: int = batch.DEFAULT_CONCURRENCY,
    pull_current: bool = False,
    listing_errors: dict[ArtifactIdentity, OSError] | None = None,
) -> tuple[expansion.Expansion, dict[str, StageExplanation], WalkResult]:
    """``expand_current``, its producers decided by the run-cache walk on ``remote`` when one is
    given (``expand_current_walked``, ``known`` and ``jobs`` as ``walk_run_cache`` takes them);
    returns the expansion, the explanations and the walk."""
    pipeline.reset_expansions()
    templates = pipeline.list_templates()
    if not templates:
        return expansion.empty_expansion(), {}, no_walk()
    _t = metrics.start()
    try:
        with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
            all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}
            producers = {pipeline.get_template(name)["source"].producer for name in templates}
            stage_graph = engine_graph.get_stage_dag(engine_graph.build_graph(all_stages))
            order = engine_graph.get_execution_order(
                stage_graph, sorted(producers & set(all_stages)), single_stage=False
            )
            walked = no_walk()
            if not order:
                raw = dict[str, StageExplanation]()
            else:
                walked = walk_run_cache(
                    order,
                    all_stages,
                    pipeline,
                    remote,
                    stage_dag=stage_graph,
                    force=force,
                    allow_missing=allow_missing,
                    known=known,
                    restorable=restorable,
                    jobs=jobs,
                    pull_current=pull_current,
                )
                raw = {name: walked.explanations[name] for name in order}
            enriched = [raw[name] for name in order]
            unchanged = {
                exp["stage_name"]
                for exp in enriched
                if not exp["will_run"]
                or (
                    pull_current
                    and "outcome" in exp
                    and exp["outcome"] == "run"
                    and "recovery" in exp
                    and exp["recovery"] in (Recovery.PULL_OUTPUTS, Recovery.PULL_READS)
                )
            }
            current = set(unchanged)
            if remote_config.list_remotes():
                current |= pullable_stages(
                    (
                        exp["stage_name"],
                        exp["recovery"] if "recovery" in exp else None,
                        exp["upstream_stale"],
                    )
                    for exp in enriched
                )
            waiting = {
                exp["stage_name"]: exp["reason"] or "stale"
                for exp in enriched
                if exp["stage_name"] not in current
            }
            if not_current is not None:
                not_current.update(waiting.keys())
            default_state_dir = config.locate_state_dir()
            files_dir = config.locate_cache_dir() / "files"
            locks = explain.read_locks(
                sorted(producers & current), all_stages, default_state_dir, files_dir
            )
            # A producer a row resolves expands from the lock a restore of it writes
            for name in sorted(walked.restored_locks.keys() & locks.keys()):
                locks[name] = walked.restored_locks[name]
            result = expansion.expand_current(
                pipeline,
                locks,
                waiting,
                default_state_dir=default_state_dir,
                cache_dir=files_dir,
                fetched=fetched,
                resolved=walked.resolved_listing,
                checks=checks,
                pulled=current - unchanged,
                workspace=_make_workspace_store(pipeline) if no_commit else None,
                listing_errors=listing_errors,
            )
            return result, raw, walked
    finally:
        metrics.end("status.expand_current", _t)


def stage_decisions(
    pipeline: registry.PipelineLike,
    targets: list[str] | None,
    *,
    single_stage: bool,
    force: bool,
    remote: run_cache.RemoteRef | None,
) -> list[StageDecision]:
    """The public API's decisions, including unexpanded templates at their graph positions."""
    if targets == []:
        return []
    if not single_stage or targets is None:
        expanded, walked = expand_current_walked(pipeline, remote, force=force)
    else:
        expanded, walked = expansion.empty_expansion(), no_walk()
    templates = pipeline.list_templates()
    stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}
    graph_stages = {
        **stages,
        **{
            name: pipeline.get_template(name)["info"]
            for name in templates
            if name not in expanded["expanded"]
        },
    }
    named = None if targets is None else list[str]()
    if named is not None:
        for name in targets or ():
            template = registry.template_of(name, templates)
            if name in expanded["expanded"]:
                named.extend(expanded["expanded"][name])
            elif name in graph_stages:
                named.append(name)
            elif template in expanded["not_expanded"]:
                named.append(template)
            else:
                raise exceptions.StageNotFoundError([name], available_stages=[*stages, *templates])
    stage_dag = engine_graph.get_stage_dag(engine_graph.build_graph(graph_stages))
    order = engine_graph.get_execution_order(stage_dag, named, single_stage=single_stage)
    decided_order = [name for name in order if name in stages]
    walked = walk_run_cache(
        decided_order,
        stages,
        pipeline,
        remote,
        stage_dag=stage_dag,
        force=force,
        allow_missing=False,
        known=None if single_stage else walked,
        single_stage=single_stage,
        targets=targets,
    )
    rows = list[StageDecision]()
    for name in order:
        if name in stages:
            explanation = walked.explanations[name]
            assert (
                "outcome" in explanation and "run_key" in explanation and "waits_on" in explanation
            )
            rows.append(
                StageDecision(
                    stage=name,
                    outcome=explanation["outcome"],
                    source=explanation["source"] if "source" in explanation else None,
                    reason=explanation["reason"],
                    run_key=explanation["run_key"],
                    waits_on=explanation["waits_on"],
                )
            )
            continue
        template = pipeline.get_template(name)
        upstream = [
            producer
            for producer in template["mapped_deps"].values()
            if producer is not None and producer in expanded["not_expanded"]
        ]
        reason = expanded["not_expanded"][name]
        refused = name in expanded["refused"]
        rows.append(
            StageDecision(
                stage=name,
                outcome="cannot_run" if refused else "waits",
                source=None,
                reason=reason
                if refused
                else display.compose(
                    "{prefix}: {why}", prefix=NOT_EXPANDED_REASON_PREFIX, why=reason
                ),
                run_key=None,
                waits_on=[]
                if refused
                else list(dict.fromkeys(upstream or [template["source"].producer])),
            )
        )
    return rows


def not_expanded_status(
    result: expansion.Expansion, templates: Iterable[str] | None = None
) -> list[PipelineStatusInfo]:
    """A ``NOT_EXPANDED`` row for each template ``result`` left unexpanded, of ``templates``
    (None: every one), in the order the pipeline holds them."""
    wanted = None if templates is None else set(templates)
    rows = list[PipelineStatusInfo]()
    for name, why in result["not_expanded"].items():
        if wanted is not None and name not in wanted:
            continue
        row = PipelineStatusInfo(
            name=name,
            status=PipelineStatus.NOT_EXPANDED,
            reason=display.compose("{prefix}: {why}", prefix=NOT_EXPANDED_REASON_PREFIX, why=why),
            upstream_stale=[],
        )
        if why.startswith("waits for '"):
            row["outcome"] = "waits"
            row["run_key"] = None
        rows.append(row)
    return rows


class RestoreLimit(NamedTuple):
    """Why the run may expand a mapped stage a ``--checkout-missing`` dry run leaves unexpanded."""

    reader: str
    """The producer, or a stage upstream of it, whose explanation reads ``path`` from the disk."""
    path: pathlib.Path
    """The dependency of ``reader`` that the restore changes (absolute normalized)."""
    tracked: str
    """The restorable missing tracked path whose restore changes ``path`` (absolute normalized)."""


def restore_limits(
    pipeline: registry.PipelineLike,
    producers: Collection[str],
    graph: nx.DiGraph[str],
    *,
    present: Iterable[tuple[str, ArtifactRef]],
    restorable: Mapping[str, PvtData],
    known: Mapping[str, StageExplanation],
    force: bool,
) -> dict[str, RestoreLimit]:
    """Each producer of ``producers`` (not current, ``expand_current``) that the run may find
    current although the dry run with ``--checkout-missing`` of the stages in ``graph`` explains
    it as not current, with why. Of it and its upstream stages, each that runs by its own
    explanation (``known``, ``expand_current``'s, with ``force``; a stage that waits on its
    producers there is explained alone, from the files on disk) reads from the disk
    dependencies the restore of ``restorable`` changes (``_restore_reads``, over ``present``),
    and explained again with them at the hashes its lock recorded
    (``WorkspaceObserver``'s ``assume_restored``) would not run; and none that is
    current by its own explanation reads one. The restore may bring back other contents, so the
    run only MAY find it current. The limit names the last such stage in execution order, with
    its first such dependency."""
    if not restorable or not producers:
        return {}
    reads = _restore_reads(pipeline, present, restorable)
    stage_dag = engine_graph.get_stage_dag(graph)
    chains = {
        producer: engine_graph.get_execution_order(stage_dag, [producer], single_stage=False)
        for producer in producers
    }
    own = _own_explanations(
        pipeline, chains, stage_dag, restorable=restorable, known=known, force=force
    )
    running = dict[str, list[str]]()
    for producer, chain in chains.items():
        # A current stage that reads a restored path runs: the restore changes what it reads
        if any(name in reads for name in chain if not own[name]["will_run"]):
            continue
        names = [name for name in chain if own[name]["will_run"]]
        assert names, f"'{producer}' waits, so it or a stage upstream of it runs"
        # A stage that runs with no dependency the restore changes runs after the restore too
        if all(name in reads for name in names):
            running[producer] = names
    if not running:
        return {}
    order = engine_graph.get_execution_order(stage_dag, sorted(running), single_stage=False)
    with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
        restored = _explanations_for(
            order,
            {name: pipeline.get_stage(name) for name in order},
            pipeline,
            force=force,
            # A restorable file exists only in leave-out mode, which refuses --allow-missing
            allow_missing=False,
            known={name: known[name] for name in order if not known[name]["will_run"]},
            restorable=restorable,
            assume_restored={name: reads[name].keys() for name in order if own[name]["will_run"]},
            stage_dag=stage_dag,
        )
    return {
        producer: next(iter(reads[names[-1]].values()))
        for producer, names in running.items()
        if not any(restored[name]["will_run"] for name in names)
    }


def _own_explanations(
    pipeline: registry.PipelineLike,
    chains: Mapping[str, list[str]],
    stage_dag: nx.DiGraph[str],
    *,
    restorable: Mapping[str, PvtData],
    known: Mapping[str, StageExplanation],
    force: bool,
) -> dict[str, StageExplanation]:
    """Each stage of ``chains`` by its own explanation: ``known``'s, but a stage that waits on its
    producers there decided alone from the files on disk, as ``single_stage`` with no target
    decides it, so it runs only where its own lock, code or params differ."""
    stages = {name for chain in chains.values() for name in chain}
    waiting = sorted(name for name in stages if known[name].get("outcome") == "waits")
    own = {name: known[name] for name in stages}
    if not waiting:
        return own
    with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
        own.update(
            _explanations_for(
                waiting,
                {name: pipeline.get_stage(name) for name in waiting},
                pipeline,
                force=force,
                allow_missing=False,
                known=None,
                restorable=restorable,
                stage_dag=stage_dag,
                single_stage=True,
            )
        )
    return own


def _restore_reads(
    pipeline: registry.PipelineLike,
    present: Iterable[tuple[str, ArtifactRef]],
    restorable: Mapping[str, PvtData],
) -> dict[str, dict[ArtifactIdentity, RestoreLimit]]:
    """Each stage of ``present`` (``engine.graph.RunnableStages.present``) with each dependency, by
    identity, that the restore of ``restorable`` changes and its explanation reads from the disk:
    one that is, holds or lies inside a restorable path, by its path or resolved path
    (``engine.graph.tracked_overlap``, which names that path), and takes no hash from a ``.pvt``
    by either form (``explain.find_tracked_hash``, with the explanation's store, cache and
    tracked trie, as ``explain.dependency_hashes`` looks it up)."""
    store = _make_workspace_store(pipeline)
    tracked_trie = _tracked_trie(restorable)
    overlap = engine_graph.tracked_overlap(restorable)
    reads = dict[str, dict[ArtifactIdentity, RestoreLimit]]()
    for stage_name, dep in present:
        path = project.normalize_path(store.checkout(dep))
        tracked = overlap(path)
        if tracked is None:
            continue
        if any(
            explain.find_tracked_hash(form, restorable, tracked_trie, store.cache_dir) is not None
            for form in path_forms.forms(path)
        ):
            # The explanation takes its hash from the .pvt, the hash the restore brings back
            continue
        reads.setdefault(stage_name, {})[dep.identity] = RestoreLimit(stage_name, path, tracked)
    return reads


def orphaned_instances(
    pipeline: registry.PipelineLike, result: expansion.Expansion, removing: Iterable[str]
) -> dict[str, str]:
    """Each orphaned instance a run removes, of each stage and template of ``removing``
    (``cli.helpers.removing_stages``), mapped to that stage or template: for a template
    ``result`` expanded, each instance whose key left its producer's listing (``Expansion``'s
    ``listed``) but which still keeps a lock, listing or restart proof, or a ``nocommit:``
    record, that names the template (``expansion.orphaned_instances``), the next run that
    expands the template removing it with its outputs; for a stage, each instance it keeps from
    when it was mapped (``expansion.old_instances``), which the next run of the stage removes. A
    template not expanded has none, since no plan is known for it. The templates' first, in the
    order the pipeline holds them, each one's sorted, then the stages', sorted."""
    wanted = set(removing)
    default_state_dir = config.locate_state_dir()
    cache_dir = config.locate_cache_dir() / "files"
    templates = pipeline.list_templates()
    found = dict[str, str]()
    for name in templates:
        if name not in result["expanded"] or name not in wanted:
            continue
        found.update(
            expansion.orphaned_instances(
                pipeline.get_template(name),
                result["listed"][name],
                default_state_dir=default_state_dir,
                cache_dir=cache_dir,
            )
        )
    found.update(
        expansion.old_instances(
            {name: pipeline.get_stage(name) for name in wanted.difference(templates)},
            {*pipeline.list_stages(), *templates},
            default_state_dir=default_state_dir,
            cache_dir=cache_dir,
        )
    )
    return found


def orphaned_status(
    pipeline: registry.PipelineLike, orphans: Mapping[str, str]
) -> list[PipelineStatusInfo]:
    """An ``ORPHANED`` row for each of ``orphans`` (``orphaned_instances``: instance -> stage or
    template), saying why and which run removes it."""
    templates = pipeline.list_templates()
    return [
        PipelineStatusInfo(
            name=instance,
            status=PipelineStatus.ORPHANED,
            reason=(
                f"{ORPHANED_REASON_PREFIX}: {expansion.orphan_reason(pipeline, stage)}; the next "
                + (f"run that expands '{stage}'" if stage in templates else f"run of '{stage}'")
                + " removes its lock and outputs"
            ),
            upstream_stale=[],
        )
        for instance, stage in orphans.items()
    ]


def get_pipeline_status(  # noqa: PLR0913 - the walk's options beside the status's
    stages: list[str] | None,
    single_stage: bool,
    all_stages: dict[str, RegistryStageInfo],
    pipeline: registry.PipelineLike,
    allow_missing: bool = False,
    graph: nx.DiGraph[str] | None = None,
    *,
    known: Mapping[str, StageExplanation] | None = None,
    remote: run_cache.RemoteRef | None = None,
    walked: WalkResult | None = None,
    pull_current: bool = False,
) -> tuple[list[PipelineStatusInfo], DiGraph[str]]:
    """The status of each stage of ``stages``' execution order; ``known``, ``remote`` and
    ``walked`` as ``get_pipeline_explanations`` takes them."""
    _t = metrics.start()
    try:
        with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
            if graph is None:
                graph = engine_graph.build_graph(all_stages)
            stage_graph = engine_graph.get_stage_dag(graph)
            execution_order = engine_graph.get_execution_order(
                stage_graph, stages, single_stage=single_stage
            )

            if not execution_order:
                return [], stage_graph

            explanations_by_name = _explanations_for(
                execution_order,
                all_stages,
                pipeline,
                force=False,
                allow_missing=allow_missing,
                known=known,
                remote=remote,
                walked=walked,
                stage_dag=stage_graph,
                single_stage=single_stage,
                targets=stages,
                pull_current=pull_current,
            )
            explanations = [explanations_by_name[name] for name in execution_order]
            return _explanations_to_status(explanations), stage_graph
    finally:
        metrics.end("status.get_pipeline_status", _t)


def _explanations_to_status(explanations: list[StageExplanation]) -> list[PipelineStatusInfo]:
    """Convert enriched explanations to PipelineStatusInfo list."""
    rows = list[PipelineStatusInfo]()
    for exp in explanations:
        row = PipelineStatusInfo(
            name=exp["stage_name"],
            status=PipelineStatus.STALE if exp["will_run"] else PipelineStatus.CACHED,
            reason=exp["reason"],
            upstream_stale=exp["upstream_stale"],
        )
        if "outcome" in exp:
            row["outcome"] = exp["outcome"]
        if "run_key" in exp:
            row["run_key"] = exp["run_key"]
        if "recovery" in exp:
            row["recovery"] = exp["recovery"]
        if "source" in exp:
            # Last, under --remote-run-cache alone, so a status without it prints what it printed
            # before
            row["source"] = exp["source"]
        rows.append(row)
    return rows


def get_tracked_files_status(
    project_root: pathlib.Path,
    on_progress: Callable[[int, int], None] | None = None,
    *,
    skip: track.PvtSkip | None = None,
    warned: set[str] | None = None,
) -> list[TrackedFileInfo]:
    """Get status for all tracked files.

    Args:
        project_root: Project root directory.
        on_progress: Optional callback called with (completed, total) after each file.
        skip: Leaves a .pvt out of the tracked files (``track.discover_pvt_files``): a stage's
            own member of its output (``member_skip.own_member_skip``).
        warned: The warnings about ``.pvt`` files this command already printed, shared with the
            remote count's discovery (``track.discover_pvt_files``).
    """
    tracked = track.discover_pvt_files(project_root, skip=skip, warned=warned)
    total = len(tracked)
    results = list[TrackedFileInfo]()

    # Look hashes up read-only and save what was read once, best-effort, so a hash cache that
    # cannot be opened or written never fails status; a damaged one still does. Both
    # directories are located, not created: the save makes the state directory #503's resolver
    # chose only when it has a hash to save.
    cache_dir = config.locate_cache_dir() / "files"
    state_dir = config.locate_state_dir()
    pending = list[tuple[pathlib.Path, os.stat_result, str]]()
    with state_mod.open_readonly(state_dir, create=False) as state_db:
        for i, (abs_path_str, track_data) in enumerate(sorted(tracked.items()), 1):
            path = pathlib.Path(abs_path_str)
            rel_path = str(path.relative_to(project_root))

            # A file compares by its hash and executable bit, a `.pvt` without the bit reading as
            # not executable (``track.pvt_to_hash_info``); a directory by its listing's hash
            try:
                current = hash_and_bit(
                    worker.hash_output(path, state_db, cache_dir=cache_dir, pending=pending)[0]
                )
            except FileNotFoundError:
                results.append(
                    TrackedFileInfo(
                        path=rel_path, status=TrackedFileStatus.MISSING, size=track_data["size"]
                    )
                )
                if on_progress is not None:
                    on_progress(i, total)
                continue

            results.append(
                TrackedFileInfo(
                    path=rel_path,
                    status=(
                        TrackedFileStatus.MODIFIED
                        if current != hash_and_bit(track.pvt_to_hash_info(track_data))
                        else TrackedFileStatus.CLEAN
                    ),
                    size=track_data["size"],
                )
            )
            if on_progress is not None:
                on_progress(i, total)

    state_mod.save_file_hashes(state_dir, pending, create=True)

    return results


def get_remote_status(
    remote_name: str | None,
    cache_dir: pathlib.Path,
    count_pull: Callable[[protocol.RemoteStorage, str, set[str]], int],
) -> RemoteSyncInfo:
    """Get remote sync status: ``push_count`` objects an untargeted ``pivot push`` uploads
    (``compare_status``), and ``pull_count`` objects an untargeted ``pivot pull`` downloads, as
    ``count_pull`` counts them given the remote opened, its resolved name and the objects its
    listing holds that the cache lacks (``compare_status``'s ``remote_only``).

    Raises:
        RemoteNotConfiguredError: If no remotes are configured
        RemoteNotFoundError: If specified remote doesn't exist
        RemoteConnectionError: If connection to remote fails
    """
    remotes = remote_config.list_remotes()
    if not remotes:
        raise exceptions.RemoteNotConfiguredError("No remotes configured")

    remote_storage, resolved_name = transfer.create_remote_from_name(remote_name)
    url = display.redact_url_credentials(remote_config.get_remote_url(resolved_name))
    local_hashes = transfer.get_local_cache_hashes(cache_dir)

    with state_mod.StateDB(config.locate_state_dir()) as state_db:
        transfer.check_remote_url(state_db, resolved_name, remote_storage)
        status = asyncio.run(
            transfer.compare_status(local_hashes, remote_storage, state_db, resolved_name)
        )

    return RemoteSyncInfo(
        name=resolved_name,
        url=url,
        push_count=len(status["local_only"]),
        pull_count=count_pull(remote_storage, resolved_name, status["remote_only"]),
    )


def _pluralize(count: int, singular: str) -> str:
    """Return singular or plural form based on count."""
    return singular if count == 1 else f"{singular}s"


def find_orphaned_lock_files(
    all_stages: dict[str, RegistryStageInfo],
    pipeline: registry.PipelineLike,
    orphans: Mapping[str, str],
    expanded: Collection[str],
) -> list[str]:
    """Find lock and listing files in the registered stages' state dirs that belong to no
    registered stage, output or input.

    A lock and listings of a stage the pipeline no longer registers are its files, whatever its
    name, with two exceptions. Files of ``orphans`` (``orphaned_instances``, for the same
    targets) have an ``orphaned_status`` row instead. Files of a template not in ``expanded``
    are not known to be orphaned unless their lock names another stage in ``instance_of``: its
    listing was not current, so a future expansion decides which instances stay, and a lock
    without the field (every lock written before locks recorded it) proves nothing either way.
    Once a template is expanded, its registered instances and ``orphans`` account for every
    file to hide; a dropped key that the run's targets do not reach is reported here.
    """
    templates = {name: pipeline.get_template(name)["info"] for name in pipeline.list_templates()}
    default_state_dir = config.locate_state_dir()
    state_dirs = {default_state_dir} | {
        registry.get_stage_state_dir(stage_info, default_state_dir)
        for stage_info in all_stages.values()
    }
    store = _make_workspace_store(pipeline)
    registered_stages = dict[pathlib.Path, set[str]]()
    registered_listings = set[pathlib.Path]()
    for stage_name, stage_info in all_stages.items():
        stages_dir = explain.stages_dir(stage_info, default_state_dir)
        registered_stages.setdefault(stages_dir, set[str]()).add(stage_name)
        registered_listings.update(
            listing.output_listing_path(stages_dir, out.identity) for out in stage_info["outs"]
        )
        for ref in stage_info["deps"].values():
            if ref.tag is ArtifactTag.INPUT:
                registered_listings.add(
                    listing.input_listing_path(stages_dir, store.input_relpath(ref))
                )
    hidden = dict(orphans)
    for instance in expansion.instance_files(
        (info for name, info in templates.items() if name not in expanded),
        default_state_dir=default_state_dir,
    ):
        template = instance.rpartition("@")[0]
        if instance in all_stages or instance in hidden:
            continue
        stages_dir = explain.stages_dir(templates[template], default_state_dir)
        try:
            lock_data = lock.StageLock(instance, stages_dir).read(warn_old_format=False)
        except OSError:
            lock_data = None
        if (
            lock_data is None
            or "instance_of" not in lock_data
            or lock_data["instance_of"] == template
        ):
            hidden[instance] = template
    for instance, stage in hidden.items():
        # Its lock and restart proof are a registered stage's; its listings are left out below
        info = templates[stage] if stage in templates else all_stages[stage]
        stages_dir = explain.stages_dir(info, default_state_dir)
        registered_stages.setdefault(stages_dir, set[str]()).add(instance)
    orphaned = set[str]()
    for state_dir in state_dirs:
        stages_dir = lock.get_stages_dir(state_dir)
        orphaned.update(
            lock.find_orphaned_locks(
                stages_dir, registered_stages.get(stages_dir, set[str]()), registered_listings
            )
        )
    return sorted(entry for entry in orphaned if entry.split("=", 1)[0] not in hidden)


def get_suggestions(
    stale_count: int,
    modified_count: int,
    push_count: int,
    pull_count: int,
    orphan_count: int = 0,
    missing_outputs_count: int = 0,
    missing_reads_count: int = 0,
    remote_configured: bool = False,
    orphaned_instances: int = 0,
    pull_command: str = "pivot pull",
) -> list[str]:
    """What to run next, each pull suggestion naming ``pull_command``: the pull that covers
    what status counted (``pivot pull --all`` when status loaded every pipeline, or found
    none)."""
    suggestions = list[str]()

    # A clone whose locks are current but whose outputs are absent: pulling restores them
    # without recomputing, so it comes before the repro suggestion.
    if missing_outputs_count > 0 and remote_configured:
        suggestions.append(
            f"Run `{pull_command}` to restore outputs of {missing_outputs_count} "
            + f"{_pluralize(missing_outputs_count, 'stage')} from the remote"
        )

    # Objects stages read by hash, missing from the cache: pulling fetches them, and the
    # stages are then current without running.
    if missing_reads_count > 0 and remote_configured:
        suggestions.append(
            f"Run `{pull_command}` to fetch the objects {missing_reads_count} "
            + f"{_pluralize(missing_reads_count, 'stage')} read by hash from the remote"
        )

    if stale_count > 0:
        suggestions.append(
            f"Run `pivot repro` to execute {stale_count} stale {_pluralize(stale_count, 'stage')}"
        )

    if modified_count > 0:
        suggestions.append(
            f"Run `pivot track` to update {modified_count} modified {_pluralize(modified_count, 'file')}"
        )

    if push_count > 0:
        suggestions.append(
            f"Run `pivot push` to upload {push_count} {_pluralize(push_count, 'file')}"
        )

    if pull_count > 0:
        suggestions.append(
            f"Run `{pull_command}` to download {pull_count} {_pluralize(pull_count, 'file')}"
        )

    if orphan_count > 0:
        suggestions.append(
            f"{orphan_count} orphaned lock or listing {_pluralize(orphan_count, 'file')} from "
            + "renamed/removed stages. Old outputs may still exist on disk."
        )

    if orphaned_instances > 0:
        suggestions.append(
            f"Run `pivot repro` to remove {orphaned_instances} orphaned "
            + f"{_pluralize(orphaned_instances, 'instance')} of mapped stages"
        )

    return suggestions


async def _check_imports_batch(
    import_pvts: dict[str, track.PvtData],
    project_root: pathlib.Path,
) -> list[ImportStatusInfo]:
    tasks = list[tuple[str, pathlib.Path, track.PvtData]]()
    for data_path, pvt_data in sorted(import_pvts.items()):
        try:
            rel_path = str(pathlib.Path(data_path).relative_to(project_root))
        except ValueError:
            rel_path = data_path
        tasks.append((rel_path, track.get_pvt_path(pathlib.Path(data_path)), pvt_data))

    checks = await asyncio.gather(
        *[import_artifact.check_for_update(pvt_path, pvt_data) for _, pvt_path, pvt_data in tasks],
        return_exceptions=True,
    )

    results = list[ImportStatusInfo]()
    for (rel_path, _, _), check_or_exc in zip(tasks, checks, strict=True):
        if isinstance(check_or_exc, Exception):
            error = display.redact_url_credentials(exceptions.describe_error(check_or_exc))
            logger.warning(
                "Failed to check import %s: %s",
                display.escape_control(rel_path),
                display.escape_control(error),
            )
            results.append(
                ImportStatusInfo(
                    path=rel_path,
                    status=ImportCheckStatus.ERROR,
                    current_rev=None,
                    latest_rev=None,
                    error=error,
                )
            )
        else:
            check = cast("import_artifact.UpdateCheck", check_or_exc)
            if check["available"]:
                results.append(
                    ImportStatusInfo(
                        path=rel_path,
                        status=ImportCheckStatus.UPDATE_AVAILABLE,
                        current_rev=check["current_rev"][:8],
                        latest_rev=check["latest_rev"][:8],
                        error=None,
                    )
                )
            else:
                results.append(
                    ImportStatusInfo(
                        path=rel_path,
                        status=ImportCheckStatus.UP_TO_DATE,
                        current_rev=None,
                        latest_rev=None,
                        error=None,
                    )
                )
    return results


def get_import_status(
    project_root: pathlib.Path, *, skip: track.PvtSkip | None = None
) -> list[ImportStatusInfo]:
    """Check update status for all imported artifacts concurrently (``skip``: as
    ``get_tracked_files_status``)."""
    import_pvts = track.discover_import_pvt_files(project_root, skip=skip)
    if not import_pvts:
        return []
    return asyncio.run(_check_imports_batch(import_pvts, project_root))
