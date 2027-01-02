"""What a run would do to each stage, without running or restoring anything: the walk of a
plan's execution order through each stage's step (``decision_inputs.Step``), which the run's
settle shares, expanding each mapped stage it reaches as the run does (``walk_plan``), and the
status, tracked-file, remote and import reports built on it."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import enum
import functools
import os
import pathlib
import threading
from typing import TYPE_CHECKING, NamedTuple, cast, override

import pygtrie

from pivot import (
    config,
    decision_inputs,
    display,
    exceptions,
    expansion,
    explain,
    fingerprint,
    import_artifact,
    metrics,
    names,
    parameters,
    project,
    read_warnings,
    reads,
    registry,
    run_history,
    skip,
    stage_code,
    undeclared,
)
from pivot import orphans as orphans_mod
from pivot import state_dir as state_dir_mod
from pivot.engine import graph as engine_graph
from pivot.engine import start
from pivot.executor import settle
from pivot.remote import batch, keys, protocol, run_cache
from pivot.remote import config as remote_config
from pivot.remote import sync as transfer
from pivot.storage import cache, disk, listing, lock, naming, path_forms, track
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.storage import workspace as workspace_mod
from pivot.types import (
    ArtifactIdentity,
    ArtifactTag,
    DeferredWrites,
    FileHashEntry,
    ImportCheckStatus,
    ImportStatusInfo,
    LockData,
    PipelineStatus,
    PipelineStatusInfo,
    Recovery,
    RemoteSyncInfo,
    StageDecision,
    StageExplanation,
    TrackedFileInfo,
    TrackedFileStatus,
    TransferResult,
    hash_and_bit,
    is_dir_hash,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping

    import networkx as nx

    from pivot.registry import RegistryStageInfo
    from pivot.storage.track import PvtData
    from pivot.types import DecisionOutcome, RemoteHashes, StageResult

logger = read_warnings.holdable_logger(__name__)


NOT_EXPANDED_REASON_PREFIX = "Not yet expanded"
"""Reason prefix for a mapped stage (``Pipeline.map``) whose producer is not current."""

ORPHANED_REASON_PREFIX = "Orphaned"
"""Reason prefix for an instance of a mapped stage whose key left its producer's listing, or
one a stage keeps from when it was mapped."""


def _tracked_trie(tracked_files: Iterable[str]) -> pygtrie.Trie[str]:
    """A trie of the tracked paths ``tracked_files`` (absolute normalized), each keyed by its
    ``Path.parts`` to the path itself."""
    return pygtrie.Trie((pathlib.Path(path).parts, path) for path in tracked_files)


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
    """The project's workspace store, as the run's (``engine.engine``'s ``StoreSpec``): its
    located cache and its configured checkout modes, which a foreseen restore checks out by."""
    return store_mod.WorkspaceStore(
        project_root=project.get_project_root(),
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
        cache_dir=config.locate_cache_dir() / "files",
        checkout_modes=config.get_checkout_mode_order(),
    )


class PoolStart(enum.Enum):
    """``WalkResult.pool_start_state`` of a walk whose caller does not ask for it (``walk_plan``'s
    ``pool_start``), and of such a state itself. Unlike None, which says the walk sends no stage
    to a worker, it says nothing of the pool start, so the pool's start check refuses to read it
    (``cli.helpers.refuse_as_the_pool_start``)."""

    NOT_KEPT = "not kept"


class WalkResult(NamedTuple):
    """What a walk decided (``walk_plan``, ``walk_run_cache``), by stage."""

    explanations: dict[str, StageExplanation]
    """Each stage's own explanation, before its upstream is counted; a stage the walk calls
    cached carries ``source``."""
    restored_locks: dict[str, LockData]
    """Each stage resolved from a row (local or remote): the lock a restore of it writes
    (``decision_inputs.restored_lock_data``)."""
    listings: dict[str, listing.DirListing]
    """Each listing read from the remote during the walk that the run's read of a row leaves in
    the cache, by directory hash (the walk's row lookup gives them): one a row's check
    took is checked against that row's record; a reader checks one against its own record
    before it uses it (``listing.read_downloaded``)."""
    misses: dict[str, run_cache.RowMiss]
    """Each stage whose remote row restores nothing for a cause other than there being no row
    (``run_cache.lookup_row``), with that miss."""
    hits: dict[str, run_cache.RowHit]
    """Each stage resolved from the remote's row: that row as read, at its run key, with every
    object it names, each of which the remote held (``run_cache.lookup_row``)."""
    locks: dict[str, LockData | None]
    """Each stage's lock as its step read it: None for none, and for one a stage that waits on a
    producer could not read."""
    mapped: expansion.Expansion
    """The mapped stages the walk reached: each it expanded, with its instances and the keys of
    its source, and why each other is not expanded (``walk_plan``)."""
    unknown: list[str]
    """Each instance the plan's targets name whose key no file of its mapped stage's source has,
    of a mapped stage the walk reached with its producer current."""
    errors: dict[str, Exception]
    """Each stage whose step failed (``decision_inputs.Step.run``), with its error, which the run
    fails it with whatever outcome its explanation keeps: the walk takes it as not current
    (``current``)."""
    unprepared: set[str]
    """Each stage of ``errors`` whose step failed preparing it (``stage_code.prepare``): its
    fingerprint cannot be computed."""
    effects: dict[str, StageEffects]
    """Each stage's effects on what a later stage reads, as the walk models them
    (``StageEffects``): what the run's read of its remote row puts into the cache, the remote
    index entries a restore from it records once its step succeeds, and each directory its
    restore makes writable; and each mapped stage's, what its expansion's removal of instances
    no plan holds deletes and the write bits it sets."""
    remote_reads: RemoteReads | None
    """The walk's reads of its remote (``RemoteReads``): the remote's answer to each question its
    row, size and byte reads asked, and whether a read found the remote unreachable, which a
    later walk of the command takes on; None for a walk that read no remote."""
    removed: dict[str, str]
    """Each instance no plan holds that the run's removals remove, as the walk decided them
    (``orphans.orphan_removal``), mapped to its mapped stage or the stage no longer mapped
    that keeps it: the one list every report of a removal names (``removed_instances``)."""
    stores: lock.ForeseenStores
    """The walk's stores once it ends (``settle.Foresight.lock_stores``): its model of the cache
    as the run's downloads and reads of locks leave it, each listing a lock an older pivot wrote
    holds inline among it, and its view of the workspace as the run's writes leave it
    (``workspace``). A command's own reads of locks after its walk take them, so they write
    nothing in the cache and find those listings (``pivot verify``)."""
    held_back: set[str]
    """Each mapped stage the walk reached and left unexpanded that the run never expands: it
    reads the output of a stage or mapped stage the run fails or blocks (``fails``), so the run
    blocks it (``_Walk._blocked``)."""
    unrestored: workspace_mod.Foreseen
    """The walk's view of the workspace before any restore of a stage: the start's
    (``start.Start.foresight``), then each removal of an instance no plan holds this walk
    foresees, before any stage and at each expansion (``_Walk._removal``), in the run's order.
    ``pivot verify`` reads each stage's outputs through it, so an output the stage's own restore
    brings back is missing there."""
    pool_start_state: WalkResult | PoolStart | None
    """The walk's state where the run starts its worker pool, once the settle of the first stage
    it sends to a worker (``skip.runs_in_a_worker``) ran: what a run whose pool refuses to start
    there (``cli.helpers.refuse_as_the_pool_start``) leaves. Its explanations are those of the
    stages decided by then that the run takes as current, the pool-start stage's left out, as
    the run does not run it; its locks, restored locks, listings and errors are every one the
    walk holds then, that stage's lock and error among them; its mapped stages are those
    expanded or left unexpanded by then, and its removals those made by then. Its stores are the
    walk's view there (the start's writes, each removal before any stage and the writes of each
    settle and expansion up to that stage, in the run's order) beside a copy of its model of the
    cache, which the downloads of later rows do not join. A reader judges each stage it holds no
    explanation of by its lock as it stands there. None where the walk sends no stage to a
    worker; ``PoolStart.NOT_KEPT`` for a walk whose caller does not ask for it (``walk_plan``'s
    ``pool_start``), and for that state's own."""

    @property
    def workspace(self) -> workspace_mod.Foreseen:
        """The walk's view of the workspace as the run's writes leave it once the walk ends
        (``settle.Foresight.workspace``): each entry the run's removals and restores delete,
        those of a removal that fails partway included, and each write bit they set."""
        return self.stores.view

    def current(self, explanation: StageExplanation) -> bool:
        """Whether the run takes the stage ``explanation`` explains, as this walk decided it, as
        current: it would not run it, and its step did not fail (``errors``), which fails it in
        the run whatever outcome its explanation keeps. Every view counts a stage the run does
        not take as current where it counts a stage that cannot run."""
        return not explanation["will_run"] and explanation["stage_name"] not in self.errors

    def fails(self, name: str) -> bool:
        """Whether the run fails stage or mapped stage ``name``, as this walk decided it, or
        blocks it behind one it fails: a stage ``cannot_run``, or whose step failed
        (``errors``), or that waits on one the run fails or blocks; a mapped stage the steps
        refuse, or one held back (``held_back``)."""
        mapped = self.mapped
        seen = set[str]()
        pending = [name]
        while pending:
            stage = pending.pop()
            if stage in seen:
                continue
            seen.add(stage)
            if stage in mapped["refused"] or stage in self.held_back or stage in self.errors:
                return True
            explanation = self.explanations.get(stage)
            if explanation is None or "outcome" not in explanation:
                continue
            if explanation["outcome"] == "cannot_run":
                return True
            if explanation["outcome"] == "waits" and "waits_on" in explanation:
                pending.extend(explanation["waits_on"])
        return False

    def decided_lock(self, name: str) -> LockData | None:
        """Stage ``name``'s lock as this walk decided it: the one a restore of the row that
        resolves it writes (``restored_locks``), else the one its step read (``locks``)."""
        return self.restored_locks.get(name, self.locks.get(name))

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
        command to take as ``known`` (``walk_run_cache``, as ``pivot pull`` walks again once it
        fetched the listings it lacked): each stage this walk decided by its lock, a local row or
        the remote's row (its explanation carries ``source``), and each whose remote row it read
        and could not use (``misses``), with its explanation, lock, hit, miss and restored lock,
        the listing of each directory that lock records, its effects on later stages
        (``effects``, which the later walk applies to its own model where it reaches the stage,
        as the run has them from there on), and its error where its step failed after its
        decision (``errors``); nothing of any other stage. Such a failed stage keeps its
        ``source`` and no hit (its step failed before the walk kept one), and stays not current
        (``current``): no reader takes a hit of a stage it does not take as current.
        A walk keys a stage, reads its row and calls it cached only with every dependency hash
        known, so these decisions hold; the later walk decides again each stage a missing listing
        left stale, and each stage below one. An unreachable miss is kept, so the later walk reads
        no more rows from that remote. A stage whose row read found no row is not kept
        (``misses`` leaves out ``no_row``): the later walk keys it again and, at the same key,
        finds no row by the remote's answer to that read (``RemoteReads.answers``), logging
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
            {name: lock_data for name, lock_data in self.locks.items() if name in kept},
            expansion.empty_expansion(),
            [],
            {name: error for name, error in self.errors.items() if name in kept},
            set[str](),
            {name: effects for name, effects in self.effects.items() if name in kept},
            self.remote_reads,
            dict(self.removed),
            self.stores,
            set[str](),
            self.unrestored,
            self.pool_start_state,
        )


def no_walk() -> WalkResult:
    """A walk that decided nothing."""
    return WalkResult(
        {},
        {},
        {},
        {},
        {},
        {},
        expansion.empty_expansion(),
        [],
        {},
        set[str](),
        {},
        None,
        {},
        lock.ForeseenStores.empty(None),
        set[str](),
        workspace_mod.Foreseen.empty(),
        None,
    )


def _failed_explanation(stage_name: str, decision: skip.Decision) -> StageExplanation:
    """The explanation of a stage whose step failed (``decision_inputs.Step.run``, whose
    ``decision`` names it), and a warning that says so, which the walk holds back where its
    ``shown`` does not show that stage (``_Walk._warnings_of``)."""
    logger.warning(
        display.compose(
            "Failed to get explanation for {stage}: {message}",
            stage=stage_name,
            message=decision.reason,
        )
    )
    return decision.explanation


class TemplateDecision(NamedTuple):
    """The outcome of a mapped stage a walk leaves unexpanded (``template_decision``)."""

    outcome: DecisionOutcome
    reason: str
    waits_on: list[str]


def template_decision(result: expansion.Expansion, template: str) -> TemplateDecision:
    """The one outcome of mapped stage ``template``, which ``result`` leaves unexpanded
    (``_template_outcome``), waiting on the stages ``result`` names (``expansion.Expansion``'s
    ``waits_on``) where it waits, on none where the run fails it. It has no run key."""
    outcome, why = _template_outcome(result, template)
    return TemplateDecision(
        outcome, why, result["waits_on"][template] if outcome == "waits" else []
    )


def _template_outcome(result: expansion.Expansion, template: str) -> tuple[DecisionOutcome, str]:
    """The outcome and reason of mapped stage ``template``, which ``result`` leaves unexpanded:
    ``cannot_run``, with the refusal itself as its reason, for one ``result`` refuses, which a
    run fails; else ``waits``, with what it waits for after the not-expanded prefix."""
    why = result["not_expanded"][template]
    if template in result["refused"]:
        return "cannot_run", why
    return "waits", display.compose("{prefix}: {why}", prefix=NOT_EXPANDED_REASON_PREFIX, why=why)


def _row_listings(
    hit: run_cache.RowHit,
    downloaded: Mapping[str, listing.DirListing],
    published: cache.Published,
) -> dict[str, listing.DirListing]:
    """The listing of each directory ``hit`` names, by hash: the one its read downloaded, in
    ``downloaded``, else the cache's as an earlier download leaves it (``published``), which that
    read found; one the cache does not give is left out."""
    listings = dict[str, listing.DirListing]()
    for output in hit.entry["output_hashes"]:
        record = run_history.entry_to_output_hash(output)
        if record is None or not is_dir_hash(record):
            continue
        members = downloaded.get(record["hash"])
        if members is None:
            try:
                members = listing.read(
                    None,
                    record,
                    published.cache_dir,
                    view=disk.DISK,
                    recorded_by=listing.RUN_CACHE_ROW_RECORDS,
                    published=published,
                )
            except (exceptions.ListingMissingError, exceptions.CorruptListingError):
                continue
        listings[record["hash"]] = members
    return listings


class StageEffects(NamedTuple):
    """What the run's settle of one stage leaves for the stages after it, as a walk models it:
    what the run's read of the stage's remote row and its read of the stage's lock put into the
    cache and the remote index entries a restore from that row records once its step succeeds
    (``_WalkRows``, ``_Walk._stores_of``), and its share of the walk's view of the workspace: each
    directory its restore makes writable, and, for a mapped stage, the workspace paths its
    expansion's removal of instances no plan holds deletes (``workspace``). A later walk of the
    command given this walk's kept stages applies a kept stage's where it reaches that stage
    (``_apply``), as the run has them from there on."""

    objects: list[str]
    """Each object the read downloads into the cache, as the walk's row lookup reports it, a
    miss's too."""
    listings: dict[str, listing.DirListing]
    """The listing of each directory such a read takes, by hash: one it downloaded, or, for a
    hit, one the cache gave (``_row_listings``); and each listing a lock an older pivot wrote
    holds inline, which the run's read of the stage's lock stores (``lock.ForeseenStores``)."""
    indexed: list[RemoteHashes]
    """The remote index entries the run's coordinator records for the stage's restore from the
    row, once its step succeeded (the row reader's ``fetched_writes``)."""
    workspace: workspace_mod.Effects
    """What the stage's writes leave in the workspace for the rest of the run, as the walk's
    view records it while the walk foresees them (``workspace.Foreseen.recording``)."""


def _effects_of(effects: dict[str, StageEffects], stage_name: str) -> StageEffects:
    """Stage ``stage_name``'s modeled effects in ``effects`` (``WalkResult.effects``), recorded
    from now on: the one place a walk makes them."""
    found = effects.get(stage_name)
    if found is None:
        found = StageEffects([], {}, [], workspace_mod.Effects.none())
        effects[stage_name] = found
    return found


def _publish(published: cache.Published, effects: StageEffects) -> None:
    """Put into ``published`` what the row read, the lock read and the restore put into the cache
    (``effects``)."""
    published.add_row(effects.objects, effects.listings)
    for entries in effects.indexed:
        published.add_index(entries)


def _apply(foresight: settle.Foresight, effects: StageEffects) -> None:
    """Apply a stage's ``effects`` an earlier walk modeled to this walk's model, the cache's and
    the workspace's, where this walk reaches that stage."""
    _publish(foresight.published, effects)
    foresight.workspace.apply(effects.workspace)


class RowAnswers:
    """The remote's answer to each request the row reads of one command send it
    (``protocol.RowSource``), for the walks that read their rows through it (``_WalkRows``): each
    walk checks each row it reads against its own model of the cache and view of the workspace
    (``run_cache.lookup_row``), so what a row finds and what the run's read of it downloads are
    that walk's own, and the remote is asked each request once. A request an earlier read sent is
    answered as the remote answered it then, a failed one by raising its error again: a row read
    by its stage and run key; a check of which objects the remote holds, or which a download can
    read, by that question and the request's sorted hashes, since the remote answers a check
    whole (one failed HEAD fails it) and by a strategy its size picks (a HEAD each below
    ``batch.BULK_EXISTS_LIST_THRESHOLD``, a listing from there up); a listing read by each
    listing, whose bytes or failed result its own read gave, and a read that failed before any
    listing came by the request's sorted hashes. Each listing's bytes are kept for the whole
    command, with no bound on their size. Any other request goes to the remote ``opened`` opens,
    the one remote it answers for, until a read of the command finds that remote unreachable
    (``unreachable``): from then on a check or listing read no earlier read sent raises
    ``RemoteUnreachableError`` and sends nothing, as the run sends that remote nothing more."""

    def __init__(
        self, opened: Callable[[], protocol.RemoteStorage], unreachable: threading.Event
    ) -> None:
        self._opened: Callable[[], protocol.RemoteStorage] = opened
        self._unreachable: threading.Event = unreachable
        # Each row's bytes, None for no row, or the error its read raised, by stage and run key
        self._rows: dict[tuple[str, str], bytes | None | exceptions.RemoteError] = {}
        # Each check's answer, or the error it raised, by question and the request's sorted hashes
        self._holds: dict[tuple[str, ...], dict[str, bool] | exceptions.RemoteError] = {}
        self._readable: dict[tuple[str, ...], dict[str, batch.Held] | exceptions.RemoteError] = {}
        # Each listing's bytes or its read's failed result, and the error of each request that
        # failed before any listing came, by the request's sorted hashes
        self._listings: dict[str, bytes | TransferResult] = {}
        self._unread: dict[tuple[str, ...], exceptions.RemoteError] = {}

    def asked_row(self, stage_name: str, run_key: str) -> bool:
        """Whether a read asked the remote for the row of ``stage_name`` at ``run_key``."""
        return (stage_name, run_key) in self._rows

    async def get_run_cache_body(self, stage_name: str, run_key: str) -> bytes | None:
        key = (stage_name, run_key)
        if key not in self._rows:
            try:
                self._rows[key] = await self._opened().get_run_cache_body(stage_name, run_key)
            except exceptions.RemoteError as error:
                self._rows[key] = error
        body = self._rows[key]
        if isinstance(body, exceptions.RemoteError):
            raise body
        return body

    async def bulk_exists(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> dict[str, bool]:
        return await self._checked(
            self._holds,
            hashes,
            lambda: self._opened().bulk_exists(hashes, concurrency=concurrency),
        )

    async def bulk_readable(
        self, hashes: list[str], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> dict[str, batch.Held]:
        return await self._checked(
            self._readable,
            hashes,
            lambda: self._opened().bulk_readable(hashes, concurrency=concurrency),
        )

    async def read_batch[T](
        self, readings: Mapping[str, keys.Reading[T]], concurrency: int = batch.DEFAULT_CONCURRENCY
    ) -> tuple[list[TransferResult], dict[str, T]]:
        """Each listing of ``readings`` read as the remote gave it to the first read that asked:
        its bytes, given to its reading whole, or its read's failed result."""
        request = tuple(sorted(readings))
        failed = self._unread.get(request)
        if failed is not None:
            raise failed
        asked = [content_hash for content_hash in readings if content_hash not in self._listings]
        if asked:
            self._refuse_unreachable()
            try:
                done, read = await self._opened().read_batch(
                    {content_hash: keys.BytesReading() for content_hash in asked},
                    concurrency=concurrency,
                )
            except exceptions.RemoteError as error:
                self._unread[request] = error
                raise
            by_hash = {result["hash"]: result for result in done}
            for content_hash in asked:
                self._listings[content_hash] = (
                    read[content_hash] if content_hash in read else by_hash[content_hash]
                )
        results = list[TransferResult]()
        given = dict[str, T]()
        for content_hash, reading in readings.items():
            answer = self._listings[content_hash]
            if isinstance(answer, bytes):
                reading.start()
                reading.received(answer)
                given[content_hash] = reading.result()
                results.append(TransferResult(hash=content_hash, success=True))
            else:
                results.append(answer)
        return results, given

    async def _checked[A](
        self,
        answers: dict[tuple[str, ...], A | exceptions.RemoteError],
        hashes: list[str],
        ask: Callable[[], Awaitable[A]],
    ) -> A:
        """The answer to the check of ``hashes``: the one ``answers`` keeps for the same request,
        else the remote's (``ask``), kept there; a failed request's error is raised."""
        request = tuple(sorted(hashes))
        if request not in answers:
            self._refuse_unreachable()
            try:
                answers[request] = await ask()
            except exceptions.RemoteError as error:
                answers[request] = error
        answer = answers[request]
        if isinstance(answer, exceptions.RemoteError):
            raise answer
        return answer

    def _refuse_unreachable(self) -> None:
        """Raise, sending nothing, once a read of the command found the remote unreachable."""
        if self._unreachable.is_set():
            raise exceptions.RemoteUnreachableError(
                "a read of this command found the remote unreachable; nothing more is sent to it"
            )


class RemoteReads(NamedTuple):
    """A walk's reads of its remote, which a later walk of the command takes on
    (``WalkResult.remote_reads``): the remote's answers to the questions its row reads
    (``answers``), its size read and its byte read asked, so the command asks the remote each
    question once. They answer for this remote alone: a later walk takes them on only where it
    reads the same remote (``_walk``). It holds no row reader."""

    remote: run_cache.RemoteRef
    opened: Callable[[], protocol.RemoteStorage]
    """The remote, opened once."""
    jobs: int
    unreachable: threading.Event
    """Set once a row read found the remote unreachable, as the run's row read finds it, or a
    size or byte read, reads only a prediction makes, found it so (``_read_failed``): no row a
    read of the command did not ask for, no size or bytes, and no check or listing read no read
    sent (``RowAnswers``) are read after that."""
    sizes: dict[str, int | None]
    """Each object the size read asked for, with its size, None for one the remote lacks or a
    read that failed."""
    contents: dict[str, bytes | None]
    """Each object the byte read asked for, with its bytes, None for a read that failed."""
    answers: RowAnswers
    """The remote's answer to each request a row read sent it (``_WalkRows``)."""

    @classmethod
    def of(cls, remote: run_cache.RemoteRef, jobs: int) -> RemoteReads:
        """The reads of ``remote``, ``jobs`` requests at once, before any read."""
        opened = functools.cache(functools.partial(protocol.open_remote, remote.url))
        unreachable = threading.Event()
        return cls(remote, opened, jobs, unreachable, {}, {}, RowAnswers(opened, unreachable))


def _read_failed(
    remote_reads: RemoteReads,
    failed: str,
    cause: exceptions.RemoteError | Iterable[TransferResult],
) -> None:
    """Name the remote's failed size or byte read ``failed`` once. A read whose ``cause``, the
    error it raised or the results of its transfers, found the remote unreachable, by the rule
    the run classifies its own read's failure by (``run_cache.unreachable``, which
    ``run_cache.request_miss`` and ``run_cache.transfer_miss`` share), sets the flag the row
    reader shares, so the walk reads that remote no more, as the run reads no row after such a
    failure. Any other failure is that object's alone, as the run takes the same object's
    failure as that row's ``error`` miss: the remote stays readable."""
    failure = (
        f"Remote '{remote_reads.remote.name}' "
        + f"({display.redact_url_credentials(remote_reads.remote.url)}): {failed}."
    )
    causes = [cause] if isinstance(cause, exceptions.RemoteError) else cause
    if any(run_cache.unreachable(found) for found in causes):
        remote_reads.unreachable.set()
        failure += " Pivot reads no more run-cache rows from this remote in this run."
    logger.warning("%s", failure)


def _object_sizes(remote_reads: RemoteReads, hashes: list[str]) -> dict[str, int | None]:
    """Read each object's size once, each object's answer its own: an object whose read failed is
    left unsized, and the others keep their sizes. Each failed object is named once with its
    failed result's error, as a failed download's is worded (``_read_failed``), until a failure
    finds the remote unreachable; from then on, in this batch too, a failed object is left
    unsized unnamed, so the remote is named once, as the run reads no row of it after its first
    such failure. A size batch that fails before it asks for any object leaves each object it
    asked for unsized and is named once. Either way every row hit the walk found stays."""
    sizes = remote_reads.sizes
    asked = [content_hash for content_hash in hashes if content_hash not in sizes]
    if asked and not remote_reads.unreachable.is_set():
        storage = remote_reads.opened()
        jobs = remote_reads.jobs
        try:
            # A caller of ``stage_decisions`` can hold a running event loop on this thread
            results, found = reads.run_async(lambda: storage.object_sizes(asked, jobs))
        except exceptions.RemoteError as error:
            sizes.update(dict.fromkeys(asked))
            _read_failed(
                remote_reads,
                f"could not read object sizes: {exceptions.describe_error(error)}",
                error,
            )
        else:
            failed = {result["hash"]: result for result in results if not result["success"]}
            for content_hash in asked:
                sizes[content_hash] = found.get(content_hash)
                result = failed.get(content_hash)
                if result is not None and not remote_reads.unreachable.is_set():
                    assert "error" in result, "a failed request names its error (batch._failed)"
                    _read_failed(
                        remote_reads,
                        f"could not read the size of object {content_hash}: {result['error']}",
                        [result],
                    )
    return {content_hash: sizes.get(content_hash) for content_hash in hashes}


def _object_bytes(remote_reads: RemoteReads, key: str) -> bytes | None:
    """The bytes of the object ``key``, which a row read downloads in the run, read from the
    remote into memory once per command (``cache.Published.object_bytes``); None for a read that
    fails, which is named once (``_read_failed``)."""
    contents = remote_reads.contents
    if key in contents:
        return contents[key]
    if remote_reads.unreachable.is_set():
        return None
    storage = remote_reads.opened()
    try:
        # A caller of ``stage_decisions`` can hold a running event loop on this thread
        results, read = reads.run_async(
            lambda: storage.read_batch({key: keys.BytesReading()}, concurrency=1)
        )
    except exceptions.RemoteError as error:
        detail = exceptions.describe_error(error)
        cause: exceptions.RemoteError | list[TransferResult] = error
    else:
        if key in read:
            contents[key] = read[key]
            return read[key]
        failed = next((result for result in results if not result["success"]), None)
        detail = failed["error"] if failed is not None and "error" in failed else "no bytes came"
        cause = results
    contents[key] = None
    _read_failed(remote_reads, f"could not read object {key}: {detail}", cause)
    return None


class _WalkRows(settle.RowReads):
    """A walk's reads of its stages' rows on its remote (``run_cache.lookup_row``), which download
    nothing into the cache and give the stage's result no miss line. Each read checks the row
    against this walk's own model of the cache (``published``) and view of the workspace
    (``prediction``), taking the remote's answers from the command's record of them
    (``RemoteReads.answers``), so the command sends the remote each request once. A miss other
    than no row is named by the first walk of the command that reads that row, as the run that
    walk predicts names it; a later walk of the command (``walk_run_cache``'s ``known``) reads the
    row through its own model and names nothing of it, whatever it finds. The walk reads no row
    after the first of its reads that finds the remote unreachable, as the run reads none after
    one, and none no read of the command asked for once any read found the remote unreachable.
    Of the walk's model of the cache it writes what its rows bring: each row it reads puts there
    what the run's read of that row downloads into the cache, a miss's too, and the remote index
    entries a restore from a row records once the stage's step succeeds (``applied``), as the
    run's coordinator applies them;
    each stage's are kept in its ``StageEffects`` for a later walk of the command. The model's
    other writers are the walk's reads of locks an older pivot wrote, which store the listings
    such a lock holds inline (``lock.ForeseenStores``), and a later walk's application of a kept
    stage's effects (``_apply``). With ``prediction``, a prediction of the run (``walk_plan``), each
    read foresees the downloads the run's read makes into the cache, and names the miss a
    download there meets as the run names it; the stage-only walk (``walk_run_cache``) does not:
    a pull fetches the rows it finds, and its own download names a failure."""

    def __init__(  # noqa: PLR0913 - the command's reads and the cache beside what the walk keeps
        self,
        remote_reads: RemoteReads,
        cache_dir: pathlib.Path,
        *,
        jobs: int,
        listings: dict[str, listing.DirListing],
        effects: dict[str, StageEffects],
        published: cache.Published,
        prediction: workspace_mod.Foreseen | None,
    ) -> None:
        # This walk's own finding, from an answer it takes in its order: the command's can come
        # from a row this walk reaches after others
        super().__init__(remote_reads.remote, threading.Event())
        self._reads: RemoteReads = remote_reads
        self._cache_dir: pathlib.Path = cache_dir
        self._jobs: int = jobs
        # Each directory listing the cache lacks that a row names, read for the walk
        # (``WalkResult.listings``)
        self._listings: dict[str, listing.DirListing] = listings
        self._effects: dict[str, StageEffects] = effects
        self._published: cache.Published = published
        self._prediction: workspace_mod.Foreseen | None = prediction

    @override
    def row(
        self, stage: skip.DecisionStage, run_key: str
    ) -> tuple[run_cache.RowHit | run_cache.RowMiss | None, list[str]]:
        if (
            not self._reads.answers.asked_row(stage.name, run_key)
            and self._reads.unreachable.is_set()
        ):
            return None, []
        return super().row(stage, run_key)

    @override
    def _fetch(
        self, stage: skip.DecisionStage, run_key: str
    ) -> tuple[run_cache.RowHit | run_cache.RowMiss, list[str]]:
        """The row of ``stage`` at ``run_key`` as the run's read of it finds it at this point of
        this walk's run, checked against this walk's model of the cache and view of the workspace
        (``run_cache.lookup_row``), and each object that read downloads into the cache, which the
        model takes. A miss other than no row is named where no read of the command asked for the
        row before; one that finds the remote unreachable ends every read of a row the command did
        not ask for."""
        listings = dict[str, listing.DirListing]()
        landed = list[str]()
        answers = self._reads.answers
        first = not answers.asked_row(stage.name, run_key)
        # A caller of ``stage_decisions`` can hold a running event loop on this thread
        found = reads.run_async(
            lambda: run_cache.lookup_row(
                answers,
                stage.name,
                run_key,
                stage.outs,
                self._cache_dir,
                published=self._published,
                jobs=self._jobs,
                listings=listings,
                downloaded=landed,
                prediction=self._prediction,
            )
        )
        if isinstance(found, run_cache.RowMiss) and found.kind != "no_row":
            if first:
                failure = run_cache.describe_miss(stage.name, self._remote, run_key, found)
                logger.warning("%s", failure)
            if found.kind == "unreachable":
                self._reads.unreachable.set()
        self._listings.update(listings)
        read = (
            listings
            if isinstance(found, run_cache.RowMiss)
            else _row_listings(found, listings, self._published)
        )
        effects = _effects_of(self._effects, stage.name)
        effects.objects.extend(landed)
        effects.listings.update(read)
        self._published.add_row(landed, read)
        return found, landed

    def applied(self, stage_name: str, result: StageResult) -> None:
        """Put into the walk's model of the cache the remote index entries the run's coordinator
        records for ``stage_name``'s result, which it applies only for a stage that succeeds
        (``engine._deferred_writes_to_apply``)."""
        writes = result["deferred_writes"] if "deferred_writes" in result else DeferredWrites()
        effects = self._effects.get(stage_name)
        if "remote_hashes" not in writes or effects is None:
            return
        for entries in writes["remote_hashes"]:
            effects.indexed.append(entries)
            self._published.add_index(entries)

    @override
    def miss_line(self, stage_name: str, decision: skip.Decision) -> str | None:
        return None

    @property
    @override
    def found_unreachable(self) -> bool:
        return False


@dataclasses.dataclass(slots=True)
class _Walk:
    """One walk's state (``walk_plan``, ``walk_run_cache``)."""

    pipeline: registry.PipelineLike
    # Each stage the walk may decide, by name; the instances an expansion adds join it
    stages: dict[str, RegistryStageInfo]
    # The mapped stages of the order, which the walk expands when it reaches them
    templates: set[str]
    # The bipartite graph of the stages and mapped stages, which an expansion extends
    graph: nx.DiGraph[str]
    stage_dag: nx.DiGraph[str]
    store: store_mod.WorkspaceStore
    # Decides what a stage used without declaring it too; None where the walk does not ask
    asker: undeclared.Asker | None
    project_root: pathlib.Path
    overrides: parameters.ParamsOverrides | None
    default_state_dir: pathlib.Path
    # The run start's refusal before any stage (``start.Start.refusal``: the state-directory
    # check's, or the tracked files' restore's), which refuses every stage and mapped stage the
    # walk reaches, as the run refuses before any stage
    refusal: exceptions.PivotError | OSError | None
    checks: expansion.InstanceChecks | None
    no_commit: bool
    # Whether the run removes the instances no plan holds, at each expansion among them
    # (``start.Start.removes``)
    removes: bool
    # The committed locks as the steps read them, as a waiting consumer reads its producers'
    # output hashes
    lock_producers: decision_inputs.Producers
    # The decided result of each producer the run takes as current: its committed lock, or the
    # lock a restore of the row that resolves it writes (``WalkResult.restored_locks``), kept as
    # stages resolve (``_keep``)
    producers: decision_inputs.Producers
    force: bool
    tracked: explain.TrackedFiles
    rows: _WalkRows | None  # where the steps read the remote's rows; None for no remote
    # What the walk's reads and foreseen writes read beside the disk (``settle.foresee_stage``)
    foresight: settle.Foresight
    # The view before any restore of a stage, which each removal of an instance joins
    # (``WalkResult.unrestored``)
    unrestored: workspace_mod.Foreseen
    result: WalkResult
    not_current: set[str]
    entries: list[tuple[pathlib.Path, list[FileHashEntry]]]
    state_dbs: decision_inputs.StateDBs
    single_stage: bool
    targets: Collection[str] | None
    pull_current: bool
    # Held around each stage's fingerprint alone, where given (``engine.Engine.fingerprinting``)
    fingerprinting: threading.Lock | None
    # What an earlier walk of the command modeled of each stage's effects that this walk keeps
    # (``known``), applied to this walk's model where it reaches that stage, as the run has them
    # from there on
    carried: dict[str, StageEffects]
    # Whether the walk gives the warnings logged while it decides a stage or mapped stage, by
    # name, holding back the others' (``_warnings_of``); None gives every one
    shown: Callable[[str], bool] | None
    # The stages and mapped stages left to decide, in the run's order: the plan's, then each
    # expansion's instances behind every one already in it (``expand``)
    pending: collections.deque[str]
    # ``WalkResult.pool_start_state``: None until the first stage the walk sends to a worker
    # settled, ``PoolStart.NOT_KEPT`` for a walk whose caller does not ask for it
    pool_start_state: WalkResult | PoolStart | None
    # Each source directory's keys, read once so chained mapped stages expand over the same keys
    keys_by_source: dict[ArtifactIdentity, list[tuple[str, str]]] = dataclasses.field(
        default_factory=dict[ArtifactIdentity, list[tuple[str, str]]]
    )
    # Each mapped stage the walk reached and left waiting that the run can still expand, with
    # the workspace paths its existing instances hold (``orphans.instance_paths``): the run
    # expands it once it stops waiting, and that expansion's removal can delete them before a
    # later stage settles; none where the run removes nothing (``removes``)
    waiting: dict[str, pygtrie.Trie[str]] = dataclasses.field(
        default_factory=dict[str, "pygtrie.Trie[str]"]
    )

    def decide(self, stage_name: str) -> None:
        """Decide after the direct producers, keeping hashes from every resolved row; a mapped
        stage expands (``expand``). Its warnings are given or held back (``_warnings_of``)."""
        with self._warnings_of(stage_name):
            if stage_name in self.templates:
                self.expand(stage_name)
            else:
                self._settle(stage_name)

    @contextlib.contextmanager
    def _warnings_of(self, name: str) -> Iterator[None]:
        """Give the warnings logged inside the block, which decides stage or mapped stage
        ``name``, where ``shown`` shows that one, else hold them back in this context
        (``read_warnings.held_back_in_context``)."""
        if self.shown is None or self.shown(name):
            yield
            return
        with read_warnings.held_back_in_context():
            yield

    def _settle(self, stage_name: str) -> None:
        """Decide stage ``stage_name`` as the run's settle does, once its direct producers are
        decided."""
        carried = self.carried.pop(stage_name, None)
        if carried is not None:
            _apply(self.foresight, carried)
        selected = set(self.stage_dag.successors(stage_name))
        if self.single_stage:
            # ``pivot run`` takes a producer's result only for a stage it names, decided before
            # this one; no targets name every stage
            selected &= self.result.explanations.keys()
            if self.targets is not None:
                selected &= set(self.targets)
        waits_on = [
            name
            for name in self.stage_dag.successors(stage_name)
            if name in selected and name in self.not_current
        ]
        explanation = self.result.explanations.get(stage_name)
        if explanation is None:
            info = self.stages[stage_name]
            state_dir = registry.get_stage_state_dir(info, self.default_state_dir)
            step = decision_inputs.Step(
                stage_name,
                store=self.store,
                state_dir=state_dir,
                project_root=self.project_root,
                force=self.force,
                asker=self.asker,
            )
            with self._stores_of(stage_name):
                explanation = step.run(
                    functools.partial(self._decide, step, info, selected, waits_on),
                    functools.partial(self._failed, stage_name),
                )
            self.entries.append((state_dir, step.file_hash_entries))
            self.result.explanations[stage_name] = explanation
        assert "outcome" in explanation, "the walk reuses only stage decisions"
        if self.pool_start_state is None and skip.runs_in_a_worker(explanation["outcome"]):
            self.pool_start_state = self._state_at_pool_start(stage_name)
        current = self._current(stage_name)
        self._keep(stage_name, current=current)
        if not current:
            self.not_current.add(stage_name)

    def _state_at_pool_start(self, stage_name: str) -> WalkResult:
        """``WalkResult.pool_start_state`` once ``stage_name``, the first stage the walk sends to
        a worker, settled. The view and the model of the cache are copies, since the walk's later
        settles and row reads change both."""
        result = self.result
        reached = result.mapped
        mapped = expansion.Expansion(
            expanded=dict(reached["expanded"]),
            listed=dict(reached["listed"]),
            not_expanded=dict(reached["not_expanded"]),
            listings=dict(reached["listings"]),
            refused=set(reached["refused"]),
            waits_on=dict(reached["waits_on"]),
        )
        return no_walk()._replace(
            explanations={
                name: explanation
                for name, explanation in result.explanations.items()
                if name != stage_name and self._current(name)
            },
            restored_locks=dict(result.restored_locks),
            listings=dict(result.listings),
            locks=dict(result.locks),
            errors=dict(result.errors),
            held_back=set(result.held_back),
            mapped=mapped,
            removed=dict(result.removed),
            stores=lock.ForeseenStores(
                self.foresight.published.copy(), self.foresight.workspace.copy()
            ),
            pool_start_state=PoolStart.NOT_KEPT,
        )

    def _failed(
        self, stage_name: str, decision: skip.Decision, error: Exception
    ) -> StageExplanation:
        """The explanation of a stage whose step failed with ``error`` (``_failed_explanation``),
        keeping the error as the stage's (``WalkResult.errors``)."""
        self.result.errors[stage_name] = error
        return _failed_explanation(stage_name, decision)

    def _current(self, stage_name: str) -> bool:
        """Whether the run takes the stage ``stage_name``, as the walk decided it, as current
        (``WalkResult.current``), or, with ``pull_current``, a pull brings it up to date."""
        explanation = self.result.explanations[stage_name]
        return self.result.current(explanation) or (
            self.pull_current
            and "outcome" in explanation
            and explanation["outcome"] == "run"
            and "recovery" in explanation
            and explanation["recovery"] in (Recovery.PULL_OUTPUTS, Recovery.PULL_READS)
        )

    def _keep(self, stage_name: str, *, current: bool) -> None:
        """Keep what the consumers of stage ``stage_name`` take of it, as the walk decided it: its
        committed lock, for a consumer that waits on it (``lock_producers``), and, where the run
        takes it as ``current``, its decided result (``decision_inputs.decided_result``), as the
        run's settle keeps one only for a stage it caches."""
        stages_dir = explain.stages_dir(self.stages[stage_name], self.default_state_dir)
        lock_data = self.result.locks.get(stage_name)
        committed = decision_inputs.decided_result(lock_data)
        if committed is not None:
            self.lock_producers.record(stage_name, committed, stages_dir)
        if not current:
            return
        produced = decision_inputs.decided_result(
            lock_data, row_lock=self.result.restored_locks.get(stage_name)
        )
        if produced is not None:
            self.producers.record(stage_name, produced, stages_dir)

    def expand(self, name: str) -> None:
        """Expand mapped stage ``name`` as the run does when it reaches it, through the run's
        own steps (``expansion.plan_reached``, ``expansion.add_instances``) over the plan's
        checks, once its producer is current in this walk, from the producer's lock as the walk
        decided it: the row's lock where a row restores it, else its lock; no older lock is read.
        Then the run's removal of the instances no plan holds (``_remove_orphans``). The
        instances it adds join the walk's order behind every stage and mapped stage already in
        it (``pending``), as the run schedules them (``engine.scheduler.Scheduler.extend``): every
        mapped stage the run's start pass reaches expands, and removes, before any of their
        instances settles. A mapped stage over one that is not expanded
        (``expansion.upstream_reason``), whose producer is not current, or that reads the output
        of a stage the run fails or blocks (``_blocked``), which the run blocks, is not expanded:
        it waits on the producer of each dependency it declares that is not current, a mapped
        stage it is mapped over that is not expanded among them, in the order it declares them,
        its reason naming each (``_waits_reason``). One the run blocks is held back
        (``WalkResult.held_back``); the paths the existing instances of any other mapped stage
        left waiting hold join ``waiting``. One the steps refuse fails with the run's reason,
        removing nothing, and where the run's start refuses before any stage
        (``start.Start.refusal``), every mapped stage fails with that refusal."""
        mapped = self.result.mapped
        if self.refusal is not None:
            mapped["not_expanded"][name] = decision_inputs.failed_reason(self.refusal)
            mapped["refused"].add(name)
            return
        assert self.checks is not None, "a walk that reaches a mapped stage has the plan's checks"
        template = self.pipeline.get_template(name)
        source = template["source"]
        producer = source.producer
        decided = self.result.explanations.get(producer)
        blocked = self._blocked(name)
        if (
            expansion.upstream_reason(template, mapped["expanded"]) is not None
            or decided is None
            or not self._current(producer)
            or blocked
        ):
            waits_on = self._waits_on(template)
            mapped["not_expanded"][name] = display.join(
                "; ", (self._waits_reason(read) for read in waits_on)
            )
            mapped["waits_on"][name] = waits_on
            if blocked:
                self.result.held_back.add(name)
            elif self.removes:
                files_dir = self.store.cache_dir
                assert files_dir is not None, "a walk that reaches a mapped stage has a cache"
                self.waiting[name] = orphans_mod.instance_paths(
                    template,
                    project_root=self.project_root,
                    default_state_dir=self.default_state_dir,
                    cache_dir=files_dir,
                    foresee=self.foresight.lock_stores().copy(),
                )
            return
        lock_data = self.result.decided_lock(producer)
        reached = expansion.plan_reached(
            template,
            functools.partial(self._source_keys, source, lock_data),
            keys_by_source=self.keys_by_source,
            checks=self.checks,
            foresee=self.foresight.lock_stores(),
        )
        self.result.unknown.extend(reached.unknown)
        added = expansion.add_instances(self.pipeline, name, reached.planned)
        if isinstance(added, str):
            mapped["not_expanded"][name] = added
            mapped["refused"].add(name)
            return
        assert reached.keys is not None, "an expansion read its source's keys"
        mapped["expanded"][name] = added
        mapped["listed"][name] = expansion.listed_instances(name, reached.keys)
        self._remove_orphans(
            template,
            mapped["listed"][name],
            functools.partial(self._source_keys, source, lock_data),
        )
        infos = {instance: self.pipeline.get_stage(instance) for instance in added}
        self.stages.update(infos)
        engine_graph.add_stages(self.graph, infos)
        self.stage_dag = engine_graph.get_stage_dag(self.graph)
        self.pending.extend(added)

    def _blocked(self, name: str) -> bool:
        """Whether a stage or mapped stage whose output mapped stage ``name`` reads
        (``stage_dag``: its producer, each mapped stage it is mapped over, the producer of each
        input its instances share) is one the run fails or blocks (``WalkResult.fails``): the
        run then blocks ``name`` behind it, and never expands ``name``."""
        return any(self.result.fails(read) for read in self.stage_dag.successors(name))

    def _waits_on(self, template: registry.MapTemplate) -> list[str]:
        """The stages and mapped stages that mapped stage ``template``, left unexpanded, waits
        on, as the walk decided them (``expansion.Expansion``'s ``waits_on``): the producer of
        each dependency it declares that the run has not taken as current, in the order it
        declares them, a mapped stage it is mapped over that is not expanded among them."""
        expanded = self.result.mapped["expanded"]
        reads = set(self.stage_dag.successors(template["info"]["name"]))
        return list(
            dict.fromkeys(
                read
                for ref in template["info"]["deps"].values()
                if (read := ref.identity.producer) in reads
                and read not in expanded
                and (read not in self.result.explanations or not self._current(read))
            )
        )

    def _waits_reason(self, name: str) -> str:
        """Why a mapped stage waits on stage or mapped stage ``name``, whose output it reads, as
        the walk decided it: ``expansion.UPSTREAM_NOT_EXPANDED_REASON`` for a mapped stage left
        unexpanded, else ``expansion.waits_reason`` with that stage's reason
        (``expansion.NOT_RUN`` for one the walk did not decide)."""
        if name in self.result.mapped["not_expanded"]:
            return expansion.UPSTREAM_NOT_EXPANDED_REASON.format(name)
        explanation = self.result.explanations.get(name)
        return expansion.waits_reason(
            name, expansion.NOT_RUN if explanation is None else explanation["reason"] or "stale"
        )

    def _source_keys(
        self, source: ArtifactIdentity, lock_data: LockData | None
    ) -> list[tuple[str, str]]:
        """The keys of directory output ``source`` by its producer's lock ``lock_data``, as the
        walk decided that producer (``expansion.source_keys``: the listing a row's lock records,
        read by the walk or from the cache; else the committed listing or the cache's, the cache
        as the run's downloads so far leave it, ``cache.Published``, also past a committed
        listing the read refuses; under ``--no-commit``, the workspace's where neither holds
        it), each read through the walk's view."""
        found = expansion.source_keys(
            source,
            self.stages[source.producer],
            lock_data,
            default_state_dir=self.default_state_dir,
            cache_dir=self.store.cache_dir,
            published=self.foresight.published,
            resolved=self.result.resolved_listing,
            workspace=self.store if self.no_commit else None,
            view=self.foresight.workspace,
        )
        if isinstance(found.keys, exceptions.PivotError):
            raise found.keys
        return found.keys

    def _remove_orphans(
        self,
        template: registry.MapTemplate,
        planned: list[str],
        current: Callable[[], list[tuple[str, str]]],
    ) -> None:
        """The run's removal of the instances of ``template`` no plan holds once it expands over
        ``planned`` (``orphans.orphans_to_remove``, the producer's READ foreseen), reading the
        producer's listing again as ``current`` reads it, the producer's lock as the walk decided
        it, each instance by ``_removal``; none where the run removes nothing (``removes``)."""
        files_dir = self.store.cache_dir
        assert files_dir is not None, "a walk that expands a mapped stage has a cache"
        info = template["info"]
        name = info["name"]
        with orphans_mod.orphans_to_remove(
            template,
            self.stages[template["source"].producer],
            planned,
            current,
            writes=orphans_mod.RemovalWrites(self.store, foresight=self.foresight),
            removes=self.removes,
            project_root=self.project_root,
            default_state_dir=self.default_state_dir,
            cache_dir=files_dir,
        ) as orphaned:
            for instance in orphaned:
                self._removal(info, instance, orphans_mod.KEY_LEFT_THE_PLAN, name, name)

    def remove_old_instances(self, old: Mapping[str, str]) -> None:
        """The run's removal, before any stage, of each instance of ``old``
        (``start.Start.old_instances``: each instance a stage of the plan keeps from when it was
        mapped, with that stage; none where the run commits nothing), each by ``_removal``."""
        for instance, stage in old.items():
            with self._warnings_of(stage):
                self._removal(
                    self.stages[stage], instance, orphans_mod.no_longer_mapped(stage), stage, None
                )

    def _removal(
        self,
        info: RegistryStageInfo,
        instance: str,
        why: str,
        owner: str,
        template: str | None,
    ) -> None:
        """The run's removal of ``instance``, an instance of ``info``'s stage no plan holds, as
        the shared decision and writes give it (``orphans.orphan_removal``), each write foreseen
        through the walk's view (``orphans.RemovalWrites`` with the walk's ``settle.Foresight``),
        each ``*.pvt`` read as the run's downloads so far leave the cache, writing nothing: each
        entry it deletes and each write bit it sets join the view as the walk foresees them, kept,
        as the run keeps them, whatever it meets next, and join the effects of mapped stage
        ``template``, the one that removes it, where given (``_recording``), and the view before
        any restore of a stage (``WalkResult.unrestored``). Where the run removes it, it joins
        ``WalkResult.removed``, with ``owner``, its mapped stage or stage."""
        files_dir = self.store.cache_dir
        assert files_dir is not None, "a walk that removes an instance has a cache"
        writes = orphans_mod.RemovalWrites(self.store, foresight=self.foresight)
        removed = workspace_mod.Effects.none()
        try:
            with self._recording(template), self.foresight.workspace.recording(removed):
                removal = orphans_mod.orphan_removal(
                    info,
                    instance,
                    why,
                    writes=writes,
                    project_root=self.project_root,
                    cache_dir=files_dir,
                    default_state_dir=self.default_state_dir,
                    published=self.foresight.published,
                )
        finally:
            self.unrestored.apply(removed)
        if removal is not None:
            self.result.removed[instance] = owner

    def _recording(self, stage_name: str | None) -> contextlib.AbstractContextManager[None]:
        """Record each path removed and each write bit set in the walk's view inside the block
        in the effects of ``stage_name``, where given (``StageEffects.workspace``), whatever the
        block raises, as the run keeps what its writes did: the one place a stage's workspace
        effects are taken."""
        if stage_name is None:
            return contextlib.nullcontext()
        return self.foresight.workspace.recording(
            _effects_of(self.result.effects, stage_name).workspace
        )

    @contextlib.contextmanager
    def _stores_of(self, stage_name: str) -> Iterator[None]:
        """Record in the effects of ``stage_name`` (``StageEffects.listings``) each listing its
        step's lock reads store in the walk's model of the cache (``lock.recording_stores``),
        whether or not the model held it, whatever the block raises: for a later walk that keeps
        the stage's decision, and for a reader of the stage's listings (``expand_current``)."""
        stored = dict[str, listing.DirListing]()
        try:
            with lock.recording_stores(stored):
                yield
        finally:
            if stored:
                _effects_of(self.result.effects, stage_name).listings.update(stored)

    def _decide(
        self,
        step: decision_inputs.Step,
        info: RegistryStageInfo,
        selected: set[str],
        waits_on: list[str],
    ) -> StageExplanation:
        """The run's settle of the stage with its writes foreseen (``settle.foresee_stage``); for
        a stage that waits on producers, which the run settles only once they are current, its
        step opened with no state directory made and decided on the committed locks of those
        producers (``lock_producers``), a preparation that fails deciding it ``waits``. A stage
        that reads a path a mapped stage left waiting may remove waits on that one too
        (``_waiting_over``): the run's removal when it expands can delete the path first."""
        if self.refusal is not None:
            raise self.refusal
        waits_on = [*waits_on, *self._waiting_over(info)]
        if not waits_on:
            with self._recording(step.name):
                decision, decided, result = settle.foresee_stage(
                    step,
                    functools.partial(self._prepare_kept, info),
                    store=self.store,
                    producers=self.producers,
                    selected=selected,
                    resolved=self.result.resolved_listing,
                    state_dbs=self.state_dbs,
                    tracked=self.tracked,
                    rows=self.rows,
                    foresight=self.foresight,
                    no_commit=self.no_commit,
                )
            self._record(step.name, decision, decided)
            # The step succeeded: the run's coordinator applies its result's writes
            if self.rows is not None and result is not None:
                self.rows.applied(step.name, result)
            return decision.explanation
        try:
            prepared = self._prepare(info)
        except Exception:  # noqa: BLE001 - the run prepares it only once its producers are current
            return skip.unprepared_waits(step.name, waits_on, force=self.force).explanation
        opened = settle.open_step(
            step,
            None,
            lambda: prepared,
            self.producers,
            selected=selected,
            resolved=self.result.resolved_listing,
            published=self.foresight.published,
            view=self.foresight.workspace,
        )
        stage = opened.prepared.stage
        waiting_deps = [ref for ref in stage.deps.values() if ref.identity.producer in waits_on]
        lock_hashes = self.lock_producers.hashes(
            waiting_deps,
            opened.unreadable,
            published=self.foresight.published,
            view=self.foresight.workspace,
        )
        decided = step.decide(
            stage,
            functools.partial(self.state_dbs.read, step.state_dir),
            waits_on=waits_on,
            recovering=[
                name
                for name in waits_on
                if name in self.result.explanations and "recovery" in self.result.explanations[name]
            ],
            known=opened.known,
            lock_known={ref.identity: lock_hashes.get(ref.identity) for ref in waiting_deps},
            unreadable_listings=opened.unreadable,
            tracked=self.tracked,
            remote=None if self.rows is None else self.rows.row,
            published=self.foresight.published,
            foresee=self.foresight.lock_stores(),
        )
        self._record(step.name, decided.decision, decided)
        return decided.decision.explanation

    def _waiting_over(self, info: RegistryStageInfo) -> list[str]:
        """Each mapped stage of ``waiting`` whose existing instances hold a path stage ``info``
        reads: one of them is, lies inside or holds a dependency, by its path or its resolution
        through the walk's view (``path_forms.overlapping``), as the instances' paths are held."""
        if not any(self.waiting.values()):
            return []
        read = [
            path_forms.forms(
                self.foresight.workspace, project.normalize_path(self.store.checkout(ref))
            )
            for ref in info["deps"].values()
        ]
        return [
            template
            for template, held in self.waiting.items()
            if any(path_forms.overlapping(held, *forms) is not None for forms in read)
        ]

    def _prepare(self, info: RegistryStageInfo) -> stage_code.Prepared:
        """The stage ``info`` registers, prepared as the run prepares it, holding
        ``fingerprinting`` (``stage_code.prepare_held``), through the walk's view, which answers
        each code file a restore of the run writes before the stage
        (``state_dir.View.restored``), and its model of the cache the run's downloads leave, from
        which a module lookup reads an archive a download publishes."""
        return stage_code.prepare_held(
            self.fingerprinting,
            self.pipeline,
            info,
            overrides=self.overrides,
            project_root=self.project_root,
            foresee=self.foresight.lock_stores(),
        )

    def _prepare_kept(self, info: RegistryStageInfo) -> stage_code.Prepared:
        """``_prepare``, keeping a stage whose preparation fails as one
        (``WalkResult.unprepared``)."""
        try:
            return self._prepare(info)
        except Exception:
            self.result.unprepared.add(info["name"])
            raise

    def _record(
        self,
        stage_name: str,
        decision: skip.Decision,
        decided: decision_inputs.Decided | None,
    ) -> None:
        """Keep what stage ``stage_name`` was decided on, ``decided`` (none where it was refused
        before its lock was read): its lock, and ``decision``'s row and remote miss."""
        row = decision.row
        if decided is not None:
            self.result.locks[stage_name] = decided.lock_data
        if decision.miss is not None:
            self.result.misses[stage_name] = decision.miss
        if row is not None:
            self.result.restored_locks[stage_name] = row.lock_data
            if row.hit is not None:
                self.result.hits[stage_name] = row.hit


class _WalkInputs(NamedTuple):
    """What a walk decides with, beside its order (``_walk``)."""

    stages: dict[str, RegistryStageInfo]
    templates: set[str]
    graph: nx.DiGraph[str]
    stage_dag: nx.DiGraph[str]
    overrides: parameters.ParamsOverrides | None
    checks: expansion.InstanceChecks | None
    no_commit: bool
    # ``start.Start.removes``; False for the stage-only walk, which expands nothing
    removes: bool
    tracked: Mapping[str, PvtData] | None
    # The start's one foresight (``start.Start.foresight``), from which the walk's model of the
    # cache and view of the workspace start, and through whose view each directory of
    # ``tracked`` is read, as the start finds it, or the stage-only walk's, an untargeted
    # checkout's restores applied (``walk_run_cache``); None where the start made none
    foresight: lock.ForeseenStores | None
    # What the restores of the missing tracked files leave before any stage reads them, which
    # the walk's reads find as the run's do, where ``foresight`` is None: the plan's, which its
    # start's foresight holds already otherwise (``core.MissingTrackedFiles.effects``)
    restorable: workspace_mod.Effects | None
    # The plan's refusal before any stage, which refuses every stage before it reads anything
    # (``start.Start.refusal``)
    refusal: exceptions.PivotError | OSError | None
    # The caches whose links the run's registration refuses this process
    # (``start.Start.links_refused``, empty where the plan refuses); None, the stage-only walk,
    # which no start plans, reads them itself (``naming.register_refuses_links``)
    links_refused: Mapping[str, str] | None
    # Each instance a stage of the plan keeps from when it was mapped, with that stage, which the
    # run removes before any stage (``start.Start.old_instances``); none for the stage-only walk
    old_instances: Mapping[str, str]
    # Whether a stage that used something it does not declare is decided by that too
    # (``undeclared.Asker``), as a run decides it: not for ``pivot commit``, and not for the
    # stage-only walk, whose commands decide what the lock files say
    asks_undeclared: bool


def _walk(  # noqa: PLR0913 - the walk's inputs beside the run's options
    pipeline: registry.PipelineLike,
    order: list[str],
    inputs: _WalkInputs,
    remote: run_cache.RemoteRef | None,
    *,
    force: bool,
    allow_missing: bool,
    known: WalkResult | None,
    jobs: int,
    foresee_downloads: bool,
    single_stage: bool,
    targets: Collection[str] | None,
    pull_current: bool,
    writes: bool,
    pool_start: bool,
    fingerprinting: threading.Lock | None = None,
    shown: Callable[[str], bool] | None = None,
) -> WalkResult:
    """Walk ``order`` (``walk_plan``, ``walk_run_cache``); ``foresee_downloads`` gives
    ``_WalkRows`` the walk's view as its ``prediction``, ``pool_start`` is ``walk_plan``'s and
    ``shown`` is ``_Walk.shown``."""
    with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
        if inputs.refusal is None:
            store = _make_workspace_store(pipeline)
            default_state_dir = config.locate_state_dir()
        else:
            # The refusal can be that the config cannot be read, and no stage reads anything:
            # nothing is located through the config
            root = project.get_project_root()
            store = store_mod.WorkspaceStore(
                project_root=root,
                pipeline_name=pipeline.name,
                input_bindings=pipeline.input_bindings,
            )
            default_state_dir = state_dir_mod.resolved_state_dir(
                root, state_dir_mod.resolution_for(root)
            )
        restorable = inputs.restorable
        tracked_files = None if inputs.tracked is None else dict(inputs.tracked)
        # A later walk of the command takes on the reads of the same remote of the walk ``known``
        # settled: its row, size and byte reads' answers, and an unreachable finding, after which
        # no other row of it is read
        earlier = None if known is None else known.remote_reads
        remote_reads = (
            earlier
            if earlier is not None and (remote is None or earlier.remote == remote)
            else None
            if remote is None
            else RemoteReads.of(remote, jobs)
        )
        published = cache.Published(
            store.cache_dir,
            read_sizes=None
            if remote_reads is None
            else functools.partial(_object_sizes, remote_reads),
            read_object=None
            if remote_reads is None
            else functools.partial(_object_bytes, remote_reads),
        )
        result = (
            no_walk()._replace(remote_reads=remote_reads)
            if known is None
            else WalkResult(
                dict(known.explanations),
                dict(known.restored_locks),
                dict(known.listings),
                dict(known.misses),
                dict(known.hits),
                dict(known.locks),
                expansion.empty_expansion(),
                [],
                dict(known.errors),
                set(known.unprepared),
                dict(known.effects),
                remote_reads,
                dict(known.removed),
                lock.ForeseenStores.empty(None),
                set[str](),
                workspace_mod.Foreseen.empty(),
                None,
            )
        )
        read_listings: explain.ReadListings = {}
        state_dbs = decision_inputs.StateDBs()
        if inputs.foresight is None:
            view = workspace_mod.Foreseen.empty()
            if restorable is not None:
                view.apply(restorable)
        else:
            view = inputs.foresight.view.copy()
            published.add_row(
                inputs.foresight.published.objects, inputs.foresight.published.listings
            )
        walk = _Walk(
            pipeline=pipeline,
            stages=dict(inputs.stages),
            templates=inputs.templates,
            graph=inputs.graph,
            stage_dag=inputs.stage_dag,
            store=store,
            asker=undeclared.asker(project.get_project_root(), store, pipeline)
            if inputs.asks_undeclared and inputs.refusal is None
            else None,
            project_root=project.get_project_root(),
            overrides=inputs.overrides,
            default_state_dir=default_state_dir,
            refusal=inputs.refusal,
            checks=inputs.checks,
            no_commit=inputs.no_commit,
            removes=inputs.removes,
            lock_producers=decision_inputs.Producers(store.cache_dir, read=read_listings),
            producers=decision_inputs.Producers(store.cache_dir, read=read_listings),
            force=force,
            tracked=explain.TrackedFiles(
                allow_missing=allow_missing,
                files=tracked_files,
                trie=None if tracked_files is None else _tracked_trie(tracked_files),
                start=lock.view_of(inputs.foresight),
            ),
            rows=None
            if remote is None or remote_reads is None or store.cache_dir is None
            else _WalkRows(
                remote_reads,
                store.cache_dir,
                jobs=jobs,
                listings=result.listings,
                effects=result.effects,
                published=published,
                prediction=view if foresee_downloads else None,
            ),
            foresight=settle.Foresight(
                published,
                cache.ForeseenRestores(
                    inputs.links_refused
                    if inputs.links_refused is not None
                    else naming.register_refuses_links(
                        lambda: (default_state_dir, config.locate_cache_dir()),
                        project.get_project_root(),
                        config.get_checkout_mode_order(),
                    ),
                    view,
                    default_state_dir,
                ),
            ),
            unrestored=view.copy(),
            result=result,
            not_current=set[str](),
            entries=[],
            state_dbs=state_dbs,
            single_stage=single_stage,
            targets=targets,
            pull_current=pull_current,
            fingerprinting=fingerprinting,
            carried={} if known is None else dict(known.effects),
            shown=shown,
            pending=collections.deque(order),
            pool_start_state=None if pool_start else PoolStart.NOT_KEPT,
        )
        try:
            walk.remove_old_instances(inputs.old_instances)
            while walk.pending:
                walk.decide(walk.pending.popleft())
        finally:
            state_dbs.close()
        if writes:
            _save_file_hashes(walk.entries)
        templates = pipeline.list_templates()
        mapped = result.mapped
        return result._replace(
            mapped=expansion.Expansion(
                expanded={t: mapped["expanded"][t] for t in templates if t in mapped["expanded"]},
                listed={t: mapped["listed"][t] for t in templates if t in mapped["listed"]},
                not_expanded={
                    t: mapped["not_expanded"][t] for t in templates if t in mapped["not_expanded"]
                },
                listings={},
                refused=mapped["refused"],
                waits_on={t: mapped["waits_on"][t] for t in templates if t in mapped["waits_on"]},
            ),
            stores=walk.foresight.lock_stores(),
            unrestored=walk.unrestored,
            pool_start_state=walk.pool_start_state,
        )


def walk_plan(  # noqa: PLR0913 - the plan beside the run's options
    pipeline: registry.PipelineLike,
    plan: start.Start,
    remote: run_cache.RemoteRef | None,
    *,
    force: bool,
    writes: bool,
    allow_missing: bool = False,
    single_stage: bool = False,
    targets: Collection[str] | None = None,
    pull_current: bool = False,
    fingerprinting: threading.Lock | None = None,
    shown: Callable[[str], bool] | None = None,
    pool_start: bool = False,
    asks_undeclared: bool = True,
) -> WalkResult:
    """Decide what a run of ``plan`` does to each stage of its execution order, in that order,
    without running or restoring anything: ``start.plan``'s, which each prediction of the run
    takes, or ``start.decision_plan``'s, for the surfaces that take no refusal. Each stage takes
    the run's settle's own sequence with each of its writes foreseen (``settle.foresee_stage``),
    with the plan's params overrides, reading local rows and, with ``remote``, that remote's rows,
    each read foreseeing the downloads the run's read makes into the cache (``_WalkRows``);
    each dependency takes the hash of its producer's decided result before the disk's
    (``decision_inputs.decided_result``: its lock where it skips, the row's lock where a row
    restores it). Each mapped stage expands where the walk reaches it (``_Walk.expand``), its
    instances joining ``plan.graph`` as the run's graph, and its instances are decided behind
    every stage and mapped stage already in the walk's order, as the run schedules them. The
    run's removals of instances no plan holds, the plan's old instances before any stage
    (``start.Start.old_instances``) and each expansion's after it, are taken as the run makes
    them where the plan removes any (``start.Start.removes``), writing nothing
    (``orphans.orphan_removal``), and each stage after them reads its dependencies without the
    paths they delete (``settle.Foresight.workspace``).

    One readonly database serves each state directory, opened by the first stage that reads it.
    A stage whose lock cannot be read, whose state directory cannot be made, or whose fingerprint
    cannot be computed is cannot_run with that error, and the stages below it wait on it, as a
    run fails that stage alone; a stage waiting on a producer meets none of these and waits, as
    the run reaches each once that producer is current (``skip.unprepared_waits`` where its
    fingerprint fails). A stage whose step fails after its decision returned keeps that
    decision's outcome, source and run key with the error as its reason
    (``decision_inputs.failed_decision``), and the stages below it wait on it too: the run fails
    it whatever its outcome. Every stage is cannot_run with the plan's refusal
    (``start.Start.refusal``) where the run refuses before any stage. Each missing
    tracked file the plan's ``--checkout-missing`` restore brings back (``Start.found``), and
    under ``allow_missing`` every tracked file (``Start.tracked``), counts as present with its
    ``.pvt``'s hash, however the stage reads it (``explain.dependency_hashes``).

    ``single_stage`` decides as ``pivot run`` naming ``targets``, every stage where there are
    none: a stage waits on each named producer decided before it that is not current, and reads
    each other dependency from the workspace as the walk's earlier writes leave it, a restore
    among them. ``pull_current`` takes a stage a pull recovers as current, for verify's own
    batched remote-object check. ``writes`` saves the file hashes the walk read; a prediction of
    a run passes False and writes nothing.
    ``fingerprinting``, where given, is held around each stage's fingerprint alone
    (``engine.Engine.fingerprinting``). ``shown``, where given, says of each stage and mapped
    stage whether the walk gives the warnings logged while it decides that one, holding back
    the others' (``_Walk.shown``). ``asks_undeclared`` is ``_WalkInputs.asks_undeclared``, and
    ``pool_start`` keeps the walk's state where the run starts
    its worker pool (``WalkResult.pool_start_state``), for a caller that checks that start
    (``cli.helpers.refuse_as_the_pool_start``); without it, that state is
    ``PoolStart.NOT_KEPT``."""
    _t = metrics.start()
    try:
        with fingerprint.fingerprint_pass():
            templates = set(plan.run_templates)
            return _walk(
                pipeline,
                plan.execution_order,
                _WalkInputs(
                    stages={
                        name: info for name, info in plan.stages.items() if name not in templates
                    },
                    templates=templates,
                    graph=plan.graph,
                    stage_dag=plan.stage_dag,
                    overrides=plan.overrides,
                    checks=plan.checks,
                    no_commit=plan.no_commit,
                    removes=plan.removes,
                    tracked=plan.tracked,
                    foresight=plan.foresight,
                    restorable=plan.found.effects,
                    refusal=plan.refusal,
                    links_refused=plan.links_refused,
                    old_instances=plan.old_instances,
                    asks_undeclared=asks_undeclared,
                ),
                remote,
                force=force,
                allow_missing=allow_missing,
                known=None,
                jobs=batch.DEFAULT_CONCURRENCY,
                foresee_downloads=True,
                single_stage=single_stage,
                targets=targets,
                pull_current=pull_current,
                writes=writes,
                pool_start=pool_start,
                fingerprinting=fingerprinting,
                shown=shown,
            )
    finally:
        metrics.end("status.walk_plan", _t)


def walk_run_cache(  # noqa: PLR0913 - the walk's options
    order: list[str],
    all_stages: dict[str, RegistryStageInfo],
    pipeline: registry.PipelineLike,
    remote: run_cache.RemoteRef | None,
    *,
    stage_dag: nx.DiGraph[str],
    force: bool,
    known: WalkResult | None,
    jobs: int = batch.DEFAULT_CONCURRENCY,
    restorable: workspace_mod.Effects | None = None,
    writes: bool = True,
) -> WalkResult:
    """``walk_plan``'s walk of ``order``, stages only, for the commands that list or move stages
    (``expand_current``) and the stages with no lock that ``pivot pull`` reads rows for, with
    ``params.yaml`` read here and the stages sharing one fingerprint pass. A stage whose
    fingerprint cannot be computed is ``cannot_run`` with that error, as the run fails it alone.
    ``known``, what an earlier walk of the same command settled (``WalkResult.settled``), keeps
    those decisions. ``restorable`` is what the restores of the missing tracked files leave:
    the entries they write, which count as present (``walk_plan``), each symlink with the real
    path it names, and the directories they make writable, which the stages' restores start
    from; the walk's view starts from it, and ``params.yaml`` is read through it, as a restore
    of it leaves it. ``writes`` saves the file hashes the walk read.
    """
    _t = metrics.start()
    try:
        view = workspace_mod.Foreseen.empty()
        if restorable is not None:
            view.apply(restorable)
        foresight = lock.ForeseenStores(cache.Published(config.locate_cache_dir() / "files"), view)
        with fingerprint.fingerprint_pass():
            return _walk(
                pipeline,
                order,
                _WalkInputs(
                    stages=all_stages,
                    templates=set[str](),
                    graph=engine_graph.build_graph({}),
                    stage_dag=stage_dag,
                    # A value a stage's params class rejects, a mapped stage's or one instance's
                    # included, makes each stage that reads it cannot_run (``skip.decide``), not
                    # the whole walk an error
                    overrides=parameters.load_params_yaml(
                        pipeline, validate_values=False, foresee=foresight
                    ),
                    checks=None,
                    no_commit=False,
                    removes=False,
                    tracked=None,
                    foresight=foresight,
                    restorable=None,
                    refusal=None,
                    links_refused=None,
                    old_instances={},
                    asks_undeclared=False,
                ),
                remote,
                force=force,
                allow_missing=False,
                known=known,
                jobs=jobs,
                foresee_downloads=False,
                single_stage=False,
                targets=None,
                pull_current=False,
                writes=writes,
                pool_start=False,
            )
    finally:
        metrics.end("status.walk_run_cache", _t)


def shown_order(
    pipeline: registry.PipelineLike,
    walked: WalkResult,
    targets: list[str] | None,
    *,
    single_stage: bool = False,
) -> list[str]:
    """The stages a walk decided and the mapped stages it left unexpanded, in the order the run's
    graph code gives them (``engine.graph.get_execution_order``): over every stage, each
    instance of the mapped stages it expanded after them, in the order the pipeline expands
    them, and every mapped stage it did not expand; for ``targets`` (None for every stage), the
    walk's own. A stage the walk never reached, as one a leave-out run leaves out, is not shown.
    With ``single_stage`` and targets, the targets in the walk's order, which is the run's (each
    after the targets it reads from)."""
    if single_stage and targets is not None:
        return list(walked.explanations)
    templates = pipeline.list_templates()
    expanded = walked.mapped["expanded"]
    graph_stages = {
        name: pipeline.get_stage(name)
        for name in pipeline.list_stages()
        if registry.template_of(name, templates) is None
    }
    for template in expansion.mapped_order(pipeline):
        graph_stages.update(
            {instance: pipeline.get_stage(instance) for instance in expanded.get(template, [])}
        )
    graph_stages.update(
        {name: pipeline.get_template(name)["info"] for name in templates if name not in expanded}
    )
    stage_dag = engine_graph.get_stage_dag(engine_graph.build_graph(graph_stages))
    names = None
    if targets is not None:
        names = [name for name in walked.explanations if name in graph_stages]
        names.extend(name for name in walked.mapped["not_expanded"] if name not in names)
    reached = walked.explanations.keys() | walked.mapped["not_expanded"].keys()
    return [
        name
        for name in engine_graph.get_execution_order(stage_dag, names, single_stage=False)
        if name in reached
    ]


def pullable_stages(stages: Iterable[tuple[str, Recovery | None, list[str]]]) -> set[str]:
    """The stages, of (name, recovery, stale upstream stages) in execution order with their
    upstream counted, that ``pivot pull`` brings up to date without recomputing anything.

    A stage is pullable when it has a recovery (``Recovery``: pull restores its outputs, fetches
    an object it reads by hash, or brings its stale upstream stages up to date) and every stale
    upstream stage is itself pullable. In a plain clone the downstream stages are stale only
    because their upstream's outputs are missing too, and pull restores all of them; a stage
    downstream of one that must recompute is recomputed by repro. ``expand_current`` counts them
    current only under its ``pullable``.
    """
    pullable = set[str]()
    for name, recovery, upstream_stale in stages:
        if recovery is not None and pullable.issuperset(upstream_stale):
            pullable.add(name)
    return pullable


def expand_current(  # noqa: PLR0913 - the expansion's options and the walk's remote
    pipeline: registry.PipelineLike,
    remote: run_cache.RemoteRef | None = None,
    *,
    force: bool = False,
    fetched: Mapping[str, listing.DirListing] | None = None,
    known: WalkResult | None = None,
    jobs: int = batch.DEFAULT_CONCURRENCY,
    pullable: bool = False,
    restorable: workspace_mod.Effects | None = None,
    listing_errors: dict[ArtifactIdentity, OSError] | None = None,
    writes: bool = True,
) -> tuple[expansion.Expansion, WalkResult]:
    """Expand each mapped stage (``Pipeline.map``) of ``pipeline`` whose producer is current,
    for the commands that list or move stages rather than predict a run (``pivot dag``,
    ``list``, ``params``, ``checkout``, the output path targets of ``pivot repro``, the targets
    of ``pivot pull``, ``fetch`` and ``push``) (``expansion.expand_current``, which takes a
    listing the cache lacks from ``fetched``).

    The producers and the stages above them are decided by the stage-only walk
    (``walk_run_cache``), with ``remote``'s rows when given (``jobs`` requests at once): a
    producer is current when its step did not fail and the walk would not run it, and, with
    ``pullable`` and a remote configured, when it and its stale upstream stages are pullable
    (``pullable_stages``, by each explanation's ``recovery``): its lock matches, and pull
    restores what it lacks. A producer resolved from a row expands from the lock a restore of it
    writes, with the listings the walk read from the remote; one whose lock an older pivot wrote,
    from the listings that lock holds inline, which the walk's read of it kept in its model of
    the cache (``StageEffects.listings``) where the run's read stores them. Every template whose
    producer is not current stays unexpanded, naming what it waits for, and one whose producer
    cannot be prepared (``WalkResult.unprepared``) is refused with the producer's error.
    ``known``, what an earlier walk of the same command settled
    (``WalkResult.settled``), keeps those decisions: a pull that expands again once it fetched
    the listings the first expansion lacked reads none of those rows again and asks an
    unreachable remote no more. ``restorable``, which only checkout passes, is what the
    restores of the missing tracked files its restore brings back leave (``walk_run_cache``'s),
    and ``listing_errors`` is ``expansion.expand_current``'s;
    ``writes`` is ``walk_run_cache``'s.
    Returns the expansion and the walk."""
    pipeline.reset_expansions()
    templates = pipeline.list_templates()
    if not templates:
        return expansion.empty_expansion(), no_walk()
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
            if order:
                walked = walk_run_cache(
                    order,
                    all_stages,
                    pipeline,
                    remote,
                    stage_dag=stage_graph,
                    force=force,
                    known=known,
                    jobs=jobs,
                    restorable=restorable,
                    writes=writes,
                )
            enriched = [walked.explanations[name] for name in order]
            current = {exp["stage_name"] for exp in enriched if walked.current(exp)}
            if pullable and remote_config.list_remotes():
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
            unfingerprinted = {
                name: decision_inputs.failed_reason(walked.errors[name])
                for name in order
                if name in producers and name in walked.unprepared
            }
            locks = {name: walked.decided_lock(name) for name in sorted(producers & current)}
            result = expansion.expand_current(
                pipeline,
                locks,
                waiting,
                default_state_dir=config.locate_state_dir(),
                cache_dir=config.locate_cache_dir() / "files",
                fetched={
                    **{
                        directory_hash: members
                        for name in locks
                        if name in walked.effects
                        for directory_hash, members in walked.effects[name].listings.items()
                    },
                    **(fetched or {}),
                },
                resolved=walked.resolved_listing,
                listing_errors=listing_errors,
                unfingerprinted=unfingerprinted,
            )
            return result, walked
    finally:
        metrics.end("status.expand_current", _t)


def decision_targets(
    pipeline: registry.PipelineLike, targets: list[str] | None, *, single_stage: bool
) -> list[str] | None:
    """``targets`` resolved as every command resolves them (``names.resolve_targets``;
    ``expansion.single_stage_targets`` with ``single_stage``).

    Raises:
        StageNotFoundError: A target names nothing, or more than one.
    """
    if targets is None:
        return None
    if single_stage:
        return expansion.single_stage_targets(pipeline, targets)
    return names.resolve_targets(
        targets, dict.fromkeys(pipeline.list_stages()), pipeline.list_templates()
    )


def walk_decisions(  # noqa: PLR0913 - the targets beside the plan's and the walk's options
    pipeline: registry.PipelineLike,
    targets: list[str] | None,
    resolved: list[str] | None,
    remote: run_cache.RemoteRef | None,
    *,
    single_stage: bool,
    force: bool,
    allow_missing: bool = False,
    pull_current: bool = False,
    fingerprinting: threading.Lock | None = None,
    options: start.PredictedRunOptions = start.STATUS_OPTIONS,
    shown: Callable[[str], bool] | None = None,
    pool_start: bool = False,
) -> tuple[start.Start, WalkResult]:
    """The plan that refuses nothing (``start.decision_plan``) of ``resolved``, ``targets`` as
    ``decision_targets`` resolves them, and its walk (``walk_plan``), for the surfaces that
    start no run: ``pivot status``, ``stage_decisions``, the RPC ``explain``, ``pivot verify``
    and the expansion of ``pivot commit``. The walk saves the file hashes it read, as these
    commands do; ``shown`` and ``pool_start`` are ``walk_plan``'s. ``fingerprinting``, where
    given, is held around the fingerprints alone (``engine.Engine.fingerprinting``). ``options``
    are those of the run the RPC ``explain`` predicts (a one-shot run's alone, for leave-out mode
    and the restore; a session's, which is never a run given targets), and ``pivot commit``'s,
    which removes nothing and runs no stage: the plan commits nothing, is in leave-out mode or a
    watch or serve session's run, foresees, without a write, the ``--checkout-missing`` restore
    of the missing tracked files, keeps an uncached incremental output, removes no instance, or
    checks no instance's outputs, where they say so; without ``refuses_unknown``, an instance
    target whose key no file of its mapped stage's source has raises nothing: the walk fails that
    mapped stage with the run's reason (``expansion.plan_instances``), as the run of those targets
    fails it.

    Raises:
        StageNotFoundError: With ``refuses_unknown``, naming each target as given, an instance
            of a mapped stage that expands without it.
    """
    plan = start.decision_plan(
        pipeline,
        resolved,
        single_stage=single_stage,
        force=force,
        allow_missing=allow_missing,
        options=options,
    )
    walked = walk_plan(
        pipeline,
        plan,
        remote,
        force=force,
        writes=True,
        allow_missing=allow_missing,
        single_stage=single_stage,
        targets=resolved,
        pull_current=pull_current,
        fingerprinting=fingerprinting,
        shown=shown,
        pool_start=pool_start,
        asks_undeclared=not options.committing,
    )
    if options.refuses_unknown and targets is not None and resolved is not None and walked.unknown:
        unknown = [
            target for target, name in zip(targets, resolved, strict=True) if name in walked.unknown
        ]
        raise exceptions.StageNotFoundError(
            unknown, available_stages=[*pipeline.list_stages(), *pipeline.list_templates()]
        )
    return plan, walked


def stage_decisions(
    pipeline: registry.PipelineLike,
    targets: list[str] | None,
    *,
    single_stage: bool,
    force: bool,
    remote_run_cache: bool | None,
) -> list[StageDecision]:
    """The public API's decisions, including unexpanded templates at their graph positions:
    ``walk_decisions``, each mapped stage expanding where the walk reaches it, in the order
    ``shown_order`` gives. ``targets`` are resolved first (``decision_targets``), then the
    state-directory check is taken (``state_dir.start_refusal``), and then the remote whose rows
    the walk reads (``run_cache.configured_remote``; none with ``single_stage``, and none where
    the check refuses, which names every stage cannot_run before it reads anything, the config
    that cannot be read included).

    Raises:
        StageNotFoundError: A target names nothing, or more than one; else, naming each target
            as given, an instance of a mapped stage that expands without it.
    """
    resolved = decision_targets(pipeline, targets, single_stage=single_stage)
    refused = state_dir_mod.start_refusal(project.get_project_root()) is not None
    remote = None if single_stage or refused else run_cache.configured_remote(remote_run_cache)
    if targets == []:
        return []
    _, walked = walk_decisions(
        pipeline, targets, resolved, remote, single_stage=single_stage, force=force
    )
    rows = list[StageDecision]()
    for name in shown_order(pipeline, walked, resolved, single_stage=single_stage):
        if name not in walked.mapped["not_expanded"]:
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
        decided = template_decision(walked.mapped, name)
        rows.append(
            StageDecision(
                stage=name,
                outcome=decided.outcome,
                source=None,
                reason=decided.reason,
                run_key=None,
                waits_on=decided.waits_on,
            )
        )
    return rows


def shown_explanation(
    walked: WalkResult, stage: str, remote: run_cache.RemoteRef | None
) -> StageExplanation:
    """``stage``'s explanation as the walk decided it, a copy, as every surface shows it: its
    ``will_run`` says the run does not take the stage as current (``WalkResult.current``), so a
    stage whose step failed will run, or fail, as one that cannot run, whatever outcome, run key
    and source it keeps; with no ``remote`` it names no row's source, which a command shows only
    with ``--remote-run-cache``."""
    explanation = walked.explanations[stage].copy()
    explanation["will_run"] = not walked.current(explanation)
    if remote is None:
        explanation.pop("source", None)
    return explanation


def explanations_shown(
    pipeline: registry.PipelineLike,
    walked: WalkResult,
    targets: list[str] | None,
    remote: run_cache.RemoteRef | None,
    *,
    single_stage: bool = False,
) -> list[StageExplanation]:
    """The explanation of each stage the walk decided, in ``shown_order``, as
    ``shown_explanation`` shows it."""
    return [
        shown_explanation(walked, name, remote)
        for name in shown_order(pipeline, walked, targets, single_stage=single_stage)
        if name not in walked.mapped["not_expanded"]
    ]


def not_expanded_status(
    result: expansion.Expansion, templates: Iterable[str] | None = None
) -> list[PipelineStatusInfo]:
    """A ``NOT_EXPANDED`` row for each template ``result`` left unexpanded, of ``templates``
    (None: every one), in the order ``result`` holds them, with its outcome and reason
    (``_template_outcome``), read without ``waits_on``, which ``expansion.expand_current`` names
    none of, and no run key."""
    wanted = None if templates is None else set(templates)
    rows = list[PipelineStatusInfo]()
    for name in result["not_expanded"]:
        if wanted is not None and name not in wanted:
            continue
        outcome, why = _template_outcome(result, name)
        rows.append(
            PipelineStatusInfo(
                name=name,
                status=PipelineStatus.NOT_EXPANDED,
                reason=why,
                upstream_stale=[],
                outcome=outcome,
                run_key=None,
            )
        )
    return rows


def removed_instances(pipeline: registry.PipelineLike, walked: WalkResult) -> dict[str, str]:
    """Each instance no plan holds that the run ``walked`` models removes
    (``WalkResult.removed``), mapped to its mapped stage or stage, as every report of a removal
    names it (``pivot status``' orphan rows, the dry run's ``would_remove``): the templates'
    first, in the order the pipeline holds them, each one's sorted, then the stages', sorted."""
    templates = pipeline.list_templates()
    found = dict[str, str]()
    for template in templates:
        found.update(sorted((i, o) for i, o in walked.removed.items() if o == template))
    found.update(sorted((i, o) for i, o in walked.removed.items() if o not in templates))
    return found


def orphaned_status(
    pipeline: registry.PipelineLike, orphans: Mapping[str, str]
) -> list[PipelineStatusInfo]:
    """An ``ORPHANED`` row for each of ``orphans`` (``removed_instances``: instance -> stage or
    template), saying why and which run removes it."""
    templates = pipeline.list_templates()
    return [
        PipelineStatusInfo(
            name=instance,
            status=PipelineStatus.ORPHANED,
            reason=(
                f"{ORPHANED_REASON_PREFIX}: {orphans_mod.orphan_reason(pipeline, stage)}; "
                + "the next "
                + (f"run that expands '{stage}'" if stage in templates else f"run of '{stage}'")
                + " removes its lock and outputs"
            ),
            upstream_stale=[],
        )
        for instance, stage in orphans.items()
    ]


def explanations_to_status(explanations: list[StageExplanation]) -> list[PipelineStatusInfo]:
    """The status row of each shown explanation (``shown_explanation``): stale where it will run
    (``will_run``), whatever outcome, run key and source it keeps; else cached."""
    rows = list[PipelineStatusInfo]()
    for exp in explanations:
        stale = exp["will_run"]
        row = PipelineStatusInfo(
            name=exp["stage_name"],
            status=PipelineStatus.STALE if stale else PipelineStatus.CACHED,
            reason=exp["reason"],
            upstream_stale=exp["upstream_stale"],
        )
        if "outcome" in exp:
            row["outcome"] = exp["outcome"]
        if "run_key" in exp:
            row["run_key"] = exp["run_key"]
        if "recovery" in exp:
            row["recovery"] = exp["recovery"]
        if "unknown" in exp:
            row["unknown"] = exp["unknown"]
        if "excused" in exp:
            row["excused"] = exp["excused"]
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
    refuse_unreadable: bool = False,
    view: state_dir_mod.View,
    published: cache.Published | None,
) -> list[TrackedFileInfo]:
    """Get status for all tracked files.

    Args:
        project_root: Project root directory.
        on_progress: Optional callback called with (completed, total) after each file.
        skip: Leaves a .pvt out of the tracked files (``track.discover_pvt_files``): a stage's
            own member of its output (``member_skip.own_member_skip``).
        refuse_unreadable: Raise the read's error for a tracked path that cannot be read
            (``track.UNREADABLE_ERRORS``), as `pivot status --tracked-only`, which reports on
            the tracked paths alone, does. Otherwise it is listed unreadable, with the warning
            the run's pre-flight gives (``track.unreadable_tracked``), and only a stage that
            reads it is ``cannot_run``.
        view: How the tracked paths, their `.pvt` files and listings are read: the start's
            view, which reads the disk as it stands before any write.
        published: The cache model those reads take a listing from (the start's).
    """
    tracked = track.discover_pvt_files(project_root, skip=skip, view=view, published=published)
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
            # A file compares by its hash and executable bit, a `.pvt` without the bit reading as
            # not executable (``track.pvt_to_hash_info``); a directory by its listing's hash.
            try:
                current = track.hash_tracked(
                    path,
                    state_db,
                    cache_dir=cache_dir,
                    pending=pending,
                    view=view,
                    published=published,
                )
            except FileNotFoundError:
                found = TrackedFileStatus.MISSING
            except track.UNREADABLE_ERRORS as error:
                if refuse_unreadable:
                    raise
                logger.warning(track.unreadable_tracked(abs_path_str, error))
                found = TrackedFileStatus.UNREADABLE
            else:
                found = (
                    TrackedFileStatus.MODIFIED
                    if current != hash_and_bit(track.pvt_to_hash_info(track_data))
                    else TrackedFileStatus.CLEAN
                )
            results.append(
                TrackedFileInfo(
                    path=str(path.relative_to(project_root)), status=found, size=track_data["size"]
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


def _producer_keys(
    template: registry.MapTemplate,
    all_stages: Mapping[str, RegistryStageInfo],
    decided: WalkResult | None,
    stores: lock.ForeseenStores,
    *,
    default_state_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
) -> set[str] | None:
    """The keys of mapped stage ``template``'s source by its producer's lock as the run of the
    targets leaves it, read through ``stores``: for a producer the walk of that run (``decided``)
    takes as current, the lock it decided (``WalkResult.decided_lock``); for any other, the lock
    as it stands there, which the run does not write: one it did not reach, one it fails or
    blocks behind a failure (``WalkResult.fails``), every producer of a run refused at its start,
    which no walk decides, and, of a run whose pool refuses to start, each producer the walk had
    not settled as current by then (``WalkResult.pool_start_state``). A mapped stage mapped over
    another one's instances has that one's source, a registered stage's directory (``compose``'s
    ``map_source``), so its keys are read the same way. Each read names nothing: the walk names
    what it reads of a producer it shows, and the run of the targets reads no other. None where
    nothing proves which keys that run leaves: the run may still run the producer (decided
    ``run``, or waiting on none it fails or blocks), whose new listing no read before the run
    knows; or the lock or its listing is missing or cannot be read."""
    source = template["source"]
    producer = source.producer
    info = all_stages.get(producer)
    if info is None:
        return None
    current = None
    if decided is not None and producer in decided.explanations:
        if decided.current(decided.explanations[producer]):
            current = decided
        elif not decided.fails(producer):
            return None
    try:
        if current is not None:
            lock_data = current.decided_lock(producer)
            resolved = current.resolved_listing
        else:
            lock_data = expansion.stage_lock(info, default_state_dir).read_through(
                stores.view, published=stores.published, warn_old_format=False, warn=False
            )
            resolved = None
        if lock_data is None:
            return None
        found = expansion.source_keys(
            source,
            info,
            lock_data,
            default_state_dir=default_state_dir,
            cache_dir=cache_dir,
            published=stores.published,
            resolved=resolved,
            workspace=None,
            view=stores.view,
            on_stale=listing.OnStale.QUIET,
        )
    except (exceptions.PivotError, OSError):
        return None
    if isinstance(found.keys, exceptions.PivotError):
        return None
    return {key for key, _ in found.keys}


def find_orphaned_lock_files(
    pipeline: registry.PipelineLike, decided: WalkResult | None
) -> list[str]:
    """Find lock and listing files in the registered stages' state dirs that belong to no
    registered stage, output or input, as the run of the targets leaves them, which ``decided``
    gives: the walk of that run, or the walk's state where its pool refuses to start
    (``WalkResult.pool_start_state``); None where it refuses before any stage, so it leaves every
    file as it stands. Each file is read through the stores of that walk (``WalkResult.stores``;
    the stores before any write, ``lock.ForeseenStores.empty``, for None): through its view, so a
    file its removals unlink is gone, those of a removal that fails partway included, and one its
    restores write stands, also behind a user's link; and a lock a restore leaves through its
    model of the cache.

    The registered stages are the pipeline's own and the instances of each mapped stage that run
    expands (``WalkResult.mapped``); an instance the walk registered for a run that does not
    expand its mapped stage is none. A lock and listings of a stage the pipeline no longer
    registers are its files, whatever its name, with two exceptions. Files of an instance that
    run removes (``removed_instances``) have an ``orphaned_status`` row instead. An instance of
    a template that run does not expand, whose lock names that template, is judged by its key in
    the template's source, by the producer's lock as that run leaves it (``_producer_keys``): a
    key the listing holds keeps the instance, and a key it lacks makes its files a removed
    stage's; where nothing proves which keys that run leaves, the instance is kept. A lock that
    names no template (every lock written before locks recorded it), or that cannot be read,
    proves nothing either way, and keeps its instance too. Such an instance's lock is read
    without a word: the run reads it only in an expansion's removal of its instances, which the
    walk makes and names (``_Walk._remove_orphans``, and ``orphans.instance_paths`` for a mapped
    stage it leaves waiting). Once a template is expanded, the instances of every key its
    listing holds (``Expansion``'s ``listed``, those an instance target left out included) and
    the removed instances account for every file to hide; a dropped key that the run's targets
    do not reach is reported here.
    """
    store = _make_workspace_store(pipeline)
    if decided is None:
        stores = lock.ForeseenStores.empty(store.cache_dir)
        orphans = dict[str, str]()
        result = expansion.empty_expansion()
    else:
        stores = decided.stores
        orphans = removed_instances(pipeline, decided)
        result = decided.mapped
    view = stores.view
    templates = {name: pipeline.get_template(name)["info"] for name in pipeline.list_templates()}
    unexpanded = {
        instance
        for name in templates
        if name not in result["expanded"]
        for instance in pipeline.instances_of(name)
    }
    all_stages = {
        name: pipeline.get_stage(name) for name in pipeline.list_stages() if name not in unexpanded
    }
    default_state_dir = config.locate_state_dir()
    state_dirs = {default_state_dir} | {
        registry.get_stage_state_dir(stage_info, default_state_dir)
        for stage_info in all_stages.values()
    }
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
    for template, instances in result["listed"].items():
        hidden.update({instance: template for instance in instances if instance not in hidden})
    keys_by_template = dict[str, set[str] | None]()
    for instance in orphans_mod.instance_files(
        (info for name, info in templates.items() if name not in result["expanded"]),
        default_state_dir=default_state_dir,
        view=view,
    ):
        template, _, key = instance.rpartition("@")
        if instance in all_stages or instance in hidden:
            continue
        stages_dir = explain.stages_dir(templates[template], default_state_dir)
        try:
            lock_data = lock.StageLock(instance, stages_dir).read_through(
                view, published=stores.published, warn_old_format=False, warn=False
            )
        except OSError:
            lock_data = None
        if lock_data is None or "instance_of" not in lock_data:
            hidden[instance] = template
            continue
        if lock_data["instance_of"] != template:
            continue
        if template not in keys_by_template:
            keys_by_template[template] = _producer_keys(
                pipeline.get_template(template),
                all_stages,
                decided,
                stores,
                default_state_dir=default_state_dir,
                cache_dir=store.cache_dir,
            )
        listed = keys_by_template[template]
        if listed is None or key in listed:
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
                stages_dir,
                registered_stages.get(stages_dir, set[str]()),
                view,
                registered_listings,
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
    project_root: pathlib.Path,
    *,
    skip: track.PvtSkip | None = None,
    view: state_dir_mod.View,
    published: cache.Published | None,
) -> list[ImportStatusInfo]:
    """Check update status for all imported artifacts concurrently (``skip``, ``view`` and
    ``published``: as ``get_tracked_files_status``)."""
    import_pvts = track.discover_import_pvt_files(
        project_root, skip=skip, view=view, published=published
    )
    if not import_pvts:
        return []
    return asyncio.run(_check_imports_batch(import_pvts, project_root))
