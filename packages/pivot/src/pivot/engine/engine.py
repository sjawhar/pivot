from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import contextvars
import functools
import importlib
import itertools
import linecache
import logging
import os
import pathlib
import queue
import threading
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import anyio
import anyio.from_thread
import anyio.lowlevel
import anyio.to_thread

from pivot import (
    config,
    decision_inputs,
    display,
    exceptions,
    expansion,
    fingerprint,
    ignore,
    orphans,
    parameters,
    project,
    registry,
    resources,
    run_history,
    skip,
    stage_code,
    types,
    undeclared,
)
from pivot import state_dir as state_dir_mod
from pivot.config import io as config_io
from pivot.engine import agent_rpc
from pivot.engine import graph as engine_graph
from pivot.engine import scheduler as engine_scheduler
from pivot.engine import snapshot as engine_snapshot
from pivot.engine import start as start_mod
from pivot.engine import watch as engine_watch
from pivot.engine import worker_pool as worker_pool_mod
from pivot.engine.types import (
    CodeOrConfigChanged,
    DataArtifactChanged,
    EngineDiagnostic,
    EngineState,
    EngineStateChanged,
    EventSink,
    EventSource,
    InputEvent,
    InstancesRemoved,
    LogLine,
    OutputChangeSummary,
    OutputEvent,
    PipelineReloaded,
    RunReply,
    RunRequested,
    SinkState,
    SinkStateChanged,
    StageCompleted,
    StageExecutionState,
    StagesExpanded,
    StageStarted,
    StageStateChanged,
)
from pivot.executor import core as executor_core
from pivot.executor import settle, worker
from pivot.remote import prompts, protocol, run_cache
from pivot.storage import artifact_lock, cache, disk, lock, run_writes
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import (
    ArtifactTag,
    CompletionType,
    OnError,
    OutputMessage,
    OutputMessageKind,
    StageResult,
    StageStatus,
    ensure_completion_type,
)

if TYPE_CHECKING:
    import multiprocessing as mp
    from collections.abc import AsyncGenerator, Callable, Collection, Iterable, Mapping

    import networkx as nx
    from anyio.abc import ObjectSendStream, TaskGroup, TaskStatus
    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream

    from pivot.registry import RegistryStageInfo

__all__ = ["Engine"]

_logger = logging.getLogger(__name__)

# Names the engine's "Pipeline invalid" log records with the error they report
# (``extra={"pivot_condition": (PIPELINE_ERROR_CONDITION, error)}``), so a TUI session can leave
# out the records of an error a later reload fixed.
PIPELINE_ERROR_CONDITION = "pipeline_error"

# Process-lifetime sequence counter for OutputEvent.seq monotonicity across Engine instances
_seq_counter = itertools.count(1)

# Channel buffer sizes for backpressure
_INPUT_BUFFER_SIZE = 32
_OUTPUT_BUFFER_SIZE = 64
_SINK_FAILURE_THRESHOLD = 5
_SINK_QUEUE_SIZE = 1024
_SINK_HANDLE_TIMEOUT_S = 5.0
_SINK_BACKOFF_BASE_S = 1.0
_SINK_BACKOFF_MAX_S = 1800.0
_SINK_SHUTDOWN_GRACE_S = 0.05
# The longest one pass of the run's main loop waits for a worker's result or a settle's progress
# (``Engine._wait_for_progress``)
_PROGRESS_POLL_S = 0.1


class _RunState(Enum):
    """Internal state machine for run lifecycle."""

    IDLE = "idle"
    RUNNING = "running"
    CANCELLING = "cancelling"


class PredictedRun(NamedTuple):
    """The run the RPC ``explain`` predicts (``RunPrediction.predicted``)."""

    targets: list[str] | None
    """The stages it takes, resolved: None for every stage, none where a reload left a targeted
    session with no target."""
    request: RunRequested
    """Its run options."""
    options: start_mod.PredictedRunOptions
    """``RunPrediction.options``."""


class RerunStages(NamedTuple):
    """The stages a session's reload reruns (``Engine.rerun_stages``)."""

    stages: list[str]
    """The stages, templates and instances it runs, by name, as its request names them; none
    where a targeted session has no target left."""
    gone: list[str]
    """Where a targeted session has no target left, each of its targets with why it is gone,
    which the reload logs; else none."""


class _RerunScope(NamedTuple):
    """What names the stages a session's reload reruns (``Engine.rerun_stages``), read from the
    engine on its event loop (``Engine._rerun_scope``), so that the naming, which reads the disk
    (``stages``), can run in another thread."""

    all_stages: dict[str, RegistryStageInfo]
    """Every stage and template of the pipeline, and no instance."""
    templates: list[str]
    """The pipeline's templates."""
    store: Callable[[], store_mod.WorkspaceStore] | None
    """Makes the store the stages' inputs are checked through, where the rerun leaves out the
    stages a missing input breaks (across all pipelines with keep-going); else None."""
    targets: list[str] | None
    """A targeted session's targets with the stages of each ``pipeline.py`` it names; None for
    a session of every stage."""
    current: list[str]
    """Those of ``targets`` the pipeline still holds (``Engine._current_targets``)."""

    def stages(self) -> RerunStages:
        """The stages the rerun takes: every one, or the targets the pipeline still holds. With
        ``store``, the stages a missing dependency breaks are left out, as the disk holds their
        inputs now (``engine.graph.get_runnable_stages``), unless that leaves none, when every
        stage stays, and so is each target whose stage is left out."""
        stages = list(self.all_stages)
        left_out = dict[str, exceptions.DependencyNotFoundError]()
        if self.store is not None:
            runnable = engine_graph.get_runnable_stages(
                self.all_stages,
                self.store(),
                view=disk.DISK,
                all_pipelines=True,
                on_error=OnError.KEEP_GOING,
            )
            left_out = runnable.left_out
            stages = list(runnable.stages or self.all_stages)
        if self.targets is None:
            return RerunStages(stages, [])
        schedulable = set(stages)
        kept = [
            name
            for name in self.current
            if registry.run_target(name, self.templates) in schedulable
        ]
        if kept:
            return RerunStages(kept, [])
        gone = list[str]()
        for name in self.targets:
            cause = left_out.get(registry.run_target(name, self.templates))
            reason = cause.format_user_message() if cause else "no longer in the pipeline"
            gone.append(display.compose("{name}: {reason}", name=name, reason=reason))
        return RerunStages([], gone)


class RunPrediction(NamedTuple):
    """The run the RPC ``explain`` predicts, as the engine's state names it on its event loop
    (``Engine.run_prediction``); ``predicted`` names it whole, reading the disk and no state of
    the engine, so it can run in the RPC's worker thread."""

    request: RunRequested
    """Its run options: a one-shot engine's request, or the session's, whose stages ``rerun``
    names."""
    options: start_mod.PredictedRunOptions
    """What a decision plan predicts the run with: ``request``'s options; leave-out mode where
    the run's start is in it (``engine.graph.is_leave_out_mode``: a one-shot run across every
    pipeline that keeps going, never a session's rerun, whose stages are chosen before it runs,
    ``Engine.rerun_stages``); and ``watching`` for each run of an engine with a file watcher."""
    rerun: _RerunScope | None
    """What names a session rerun's stages (``_RerunScope.stages``); None for a one-shot
    engine's run, which ``request`` names."""

    def predicted(self) -> PredictedRun:
        """The run: a one-shot engine's, as its request took it, else the session's rerun of
        the stages ``rerun`` names now, as its request names them."""
        if self.rerun is None:
            return PredictedRun(self.request["stages"] or None, self.request, self.options)
        stages = self.rerun.stages().stages
        request = self.request.copy()
        request["stages"] = stages
        return PredictedRun(stages, request, self.options)


class _PendingStage(NamedTuple):
    stage_name: str
    call: executor_core.StageCall
    decision: skip.Decision  # the decision that sent the stage to the worker


class _AheadState(Enum):
    """Where a stage settled ahead of its start stands (``_Ahead``)."""

    SETTLING = "settling"
    """Its settle is under way and it has not started."""
    WAITING_ON_LOCK = "waiting_on_lock"
    """As ``SETTLING``, and the settle found an artifact lock not free: its start announces
    WAITING_ON_LOCK, which a stage settling in its turn holds from that first wait until its
    settle returns."""
    SETTLED = "settled"
    """Its settle returned and sent it to run: it waits for its turn (``_start_followers``,
    ``_start_ready_pass``)."""
    STARTED = "started"
    DROPPED = "dropped"
    """The run starts no more stages (fail-fast, a cancel), so it never starts."""


class _Leader(Enum):
    """How far the running stage a stage settled ahead follows (``_Ahead.after``) has ended."""

    RUNNING = "running"
    ENDING = "ending"
    """Its result is being taken (``Engine._collect``): no other stage takes its place before
    its follower (``Engine._follower_waits``)."""
    ENDED = "ended"
    """Its result has taken its path: its follower may start (``Engine._start_followers``)."""


@dataclass(slots=True)
class _Ahead:
    """A ready stage settling, or settled to run, while every worker is busy
    (``Engine._settle_ahead``). Until it starts, the stage is, to the scheduler, to its events
    and to the run's records, a ready stage that no settle has reached: what its settle decided
    waits for its start, and a stage that never starts lets its artifact locks go and keeps none
    of the hashes its settle read unless its settle was stopped, which saves them as a stopped
    settle in its turn does."""

    # The running stage whose worker and resources the stage takes once that stage's result has
    # taken its path (``Engine._collect``), unless another place and the stage's resources are
    # free before (``Engine._start_ready_pass``)
    after: str
    state: _AheadState = _AheadState.SETTLING
    leader: _Leader = _Leader.RUNNING
    # Set once the stage is started or dropped
    turn: anyio.Event = field(default_factory=anyio.Event)
    # When the settle began, and how long it took once it returned: until a worker takes the
    # stage, its duration counts its settle and leaves out only the wait between its settle's
    # end and its start (``Engine._start_ahead_stage``)
    began: float = field(default_factory=time.perf_counter)
    settled_for: float = 0.0

    @property
    def started(self) -> bool:
        return self.state is _AheadState.STARTED

    @property
    def pending(self) -> bool:
        """Whether the stage may still start: neither started nor dropped."""
        return self.state not in (_AheadState.STARTED, _AheadState.DROPPED)

    @property
    def settling(self) -> bool:
        """Whether its settle is under way and it has not started."""
        return self.state in (_AheadState.SETTLING, _AheadState.WAITING_ON_LOCK)


@dataclass(slots=True)
class _OutputSummaryRead:
    """A completing stage's output summary (``Engine._compute_output_summary``), read on a task
    of its own once the completion's writes are applied, so that the read runs beside the rest of
    the completion; the completion event waits for it (``Engine._handle_stage_completion``)."""

    done: anyio.Event = field(default_factory=anyio.Event)
    summary: list[OutputChangeSummary] | None = None
    # What the read raised and does not catch, which the completion raises
    error: BaseException | None = None


@dataclass(slots=True)
class _SinkRuntime:
    sink: EventSink
    sink_id: str
    send: MemoryObjectSendStream[OutputEvent]
    recv: MemoryObjectReceiveStream[OutputEvent]
    failures: int = 0
    enabled: bool = True
    backoff_s: float = _SINK_BACKOFF_BASE_S
    disabled_until: float | None = None
    disabled_event: anyio.Event = field(default_factory=anyio.Event)


_WatchOutputSignature = tuple[int, int, int, int, int] | None  # cache.file_hash_fields


@dataclass(slots=True)
class _WatchOutputSnapshot:
    """Filesystem state of an output after pivot completed its write."""

    is_directory: bool
    entries: dict[pathlib.Path, _WatchOutputSignature]


@dataclass(frozen=True, slots=True)
class _MissingDependencyRun:
    """A watch run a missing input stopped, and both forms of where it could appear."""

    request: RunRequested
    # Absolute paths from pipeline inputs; empty when only a stage output is missing
    input_paths: frozenset[pathlib.Path]
    # ``realpath`` forms of ``input_paths``, resolving the input's existing symlink prefix
    resolved_input_paths: frozenset[pathlib.Path]

    def awaits(self, path: pathlib.Path) -> bool:
        """Whether either form of ``path`` is a missing input or contains one."""
        resolved_path = pathlib.Path(os.path.realpath(path))
        return any(
            missing.is_relative_to(path) or missing.is_relative_to(resolved_path)
            for missing in itertools.chain(self.input_paths, self.resolved_input_paths)
        )


@dataclass(frozen=True, slots=True)
class _WaitingRequest:
    """A request the engine holds until its run starts, with where its ``run_id`` came from."""

    request: RunRequested
    # Whether the engine made ``run_id`` for the request of a run a restart cancelled (made
    # then, before the restart's, so its replay never sorts after the restart). Every other id
    # is one a reply named.
    made_for_cancelled_run: bool = False

    @property
    def named_id(self) -> str | None:
        """The request's id when a reply named it, else None. Such an id wins every merge
        (``_merge_run_requests``) and gets an end when a reload empties its request
        (``Engine._end_unrun_request``)."""
        return None if self.made_for_cancelled_run else self.request["run_id"]


@dataclass(slots=True)
class _MapRun:
    """One run's templates (``Pipeline.map``) and what adding their instances needs.

    A template is a node of the run's schedule with no resources. When its upstream stages
    have finished, its producer among them, the engine reads the producer's recorded listing of
    the directory and adds the instances ``expansion.plan_instances`` plans over ``checks``, or
    the template fails with its reason. ``stage_order``, ``all_stages`` and ``committed_before``
    are the run's own records, which each expansion extends.
    """

    templates: set[str]
    # Each source directory's (key, file key) pairs, read once per run so chained templates
    # expand over the same keys; the engine's own record, kept after the run
    # (``Engine.expansion_keys``)
    keys: dict[types.ArtifactIdentity, list[tuple[str, str]]]
    # The run's checks, which ``expansion.plan_instances`` plans each template's instances over
    checks: expansion.InstanceChecks
    stage_order: list[str]
    all_stages: dict[str, RegistryStageInfo]
    committed_before: dict[pathlib.Path, tuple[int, int, int] | None]
    capacities: dict[str, int]
    store: store_mod.WorkspaceStore
    cache_dir: pathlib.Path
    default_state_dir: pathlib.Path
    project_root: pathlib.Path
    no_commit: bool
    # Whether the run starts no stage after its first failure, a template's included
    # (``OnError.FAIL``)
    fail_fast: bool


@dataclass(frozen=True, slots=True)
class _RunPush:
    """The pushes of one run (`pivot repro --push`): the remote storage each stage the run
    finishes is pushed to, opened once, and the run's push task group, whose pushes ``limiter``
    bounds to ``run_cache.push_slots``' stages at once, each with its ``jobs`` requests at once,
    so the run's requests at once stay within ``remote.jobs``. ``stop`` tells the group that no
    push starts any more; ``finished`` is set once its last push has ended."""

    storage: protocol.RemoteStorage
    tasks: TaskGroup
    limiter: anyio.CapacityLimiter
    jobs: int
    # The cache's object root, where each pushed object is read
    objects_root: pathlib.Path
    no_commit: bool
    stop: anyio.Event
    finished: anyio.Event


@dataclass(slots=True)
class _RunScope:
    """What one run's start passes, settle tasks and result path share
    (``Engine._orchestrate_execution``)."""

    tasks: TaskGroup  # the run's task group: each settle task, and the workers' output drain
    cache_dir: pathlib.Path
    overrides: parameters.ParamsOverrides
    store_spec: store_mod.StoreSpec
    force: bool
    no_commit: bool
    on_error: OnError
    run_id: str
    project_root: pathlib.Path
    state_dir: pathlib.Path  # the run's default state directory
    pickle_trials: executor_core.PickleTrials
    # Tells what a result used without declaring it and has changed; None with the setting off
    asker: undeclared.Asker | None
    # The threads of the run's settles, settles ahead among them (``Engine._settle_ahead``): as
    # many as the worker count, so a settle that waits for an artifact lock takes none of the
    # threads the run's other work (its waits for results, its output drain, its saves) takes from
    # anyio's default limiter
    settle_limiter: anyio.CapacityLimiter
    results: dict[str, executor_core.ExecutionSummary] = field(
        default_factory=dict[str, executor_core.ExecutionSummary]
    )
    start_times: dict[str, float] = field(default_factory=dict[str, float])
    durations: dict[str, float] = field(default_factory=dict[str, float])
    # The state database of each state directory the settles read and the results write,
    # opened once for the run
    state_dbs: decision_inputs.StateDBs = field(default_factory=decision_inputs.StateDBs)
    # Each finished stage's decided result, which the settles of the stages that read its outputs
    # take their dependency hashes from (``decided_results``)
    producers: decision_inputs.Producers | None = None
    # The output queue and shutdown event of the drain the run's pool start started, if one did
    drain: tuple[mp.Queue[OutputMessage], threading.Event] | None = None

    def decided_results(self) -> decision_inputs.Producers:
        """The run's record of each finished stage's decided result (``producers``)."""
        if self.producers is None:
            self.producers = decision_inputs.Producers(
                store_mod.store_from_spec(self.store_spec).cache_dir
            )
        return self.producers

    def close(self) -> None:
        """Close every StateDB the run opened."""
        self.state_dbs.close()


# The states of a stage that ``Engine.active_stages`` lists as running, and as pending
_RUNNING_STATES = frozenset(
    {
        StageExecutionState.PREPARING,
        StageExecutionState.WAITING_ON_LOCK,
        StageExecutionState.RUNNING,
    }
)
_PENDING_STATES = frozenset(
    {StageExecutionState.PENDING, StageExecutionState.BLOCKED, StageExecutionState.READY}
)


@dataclass(slots=True)
class _RunRecord:
    """A run whose schedule is built, as ``Engine.active_stages`` reads it.

    The scheduler keeps a run's states after the run ends, until the next run builds its
    schedule, and it keeps a stage that this run blocked in state ``BLOCKED`` after the stage's
    ``stage_completed``. The record says which run the states belong to, and which stages have
    their result.
    """

    # The run's id: the record is the running run's only while this is ``_current_run_id``
    run_id: str | None
    # The run's templates (``Pipeline.map``), nodes of its schedule that are no stage; kept here
    # because the run clears ``_map_run`` before it ends
    templates: frozenset[str]
    # Each stage that has a ``stage_completed`` in this run: ran, cached, failed, blocked or
    # cancelled
    completed: set[str] = field(default_factory=set[str])


def _file_identity(path: pathlib.Path) -> tuple[int, int, int] | None:
    """``path``'s (inode, mtime, size), or None when it cannot be stat'ed: absent, or under a
    directory this user cannot search, a file in a directory's place, a symbolic link loop, or
    a path holding a NUL byte (``ValueError``). The stage whose lock it is fails on its own read
    of it."""
    try:
        info = path.stat()
    except (OSError, ValueError):
        return None
    return (info.st_ino, info.st_mtime_ns, info.st_size)


def _same_options(first: RunRequested, second: RunRequested) -> bool:
    """Whether two requests run their stages the same way, so that one run can serve both: every
    field but what to run (the stages, ``force``, ``single_stage``) and ``reason`` is equal."""
    return (
        first["parallel"] == second["parallel"]
        and first["max_workers"] == second["max_workers"]
        and first["resource_capacity"] == second["resource_capacity"]
        and first["no_commit"] == second["no_commit"]
        and first["on_error"] == second["on_error"]
        and first["cache_dir"] == second["cache_dir"]
        and first["allow_uncached_incremental"] == second["allow_uncached_incremental"]
        and first["checkout_missing"] == second["checkout_missing"]
        and first["remote_run_cache"] == second["remote_run_cache"]
        and first["push"] == second["push"]
    )


def _joins(queued: _WaitingRequest, request: _WaitingRequest) -> bool:
    """Whether ``request`` merges into ``queued``: their options match (``_same_options``),
    and not both wait under an id a reply named. ``Engine.set_on_error`` can make the options of two
    such requests equal, and a merge would make the two runs that the replies named one."""
    return _same_options(queued.request, request.request) and (
        queued.named_id is None or request.named_id is None
    )


def _merge_run_requests(earlier: _WaitingRequest, later: _WaitingRequest) -> _WaitingRequest:
    """One request that runs everything ``earlier`` and ``later`` would run, for two requests
    with the same options (``_same_options``): requests whose options differ run apart.

    A restart replays this instead of ``later`` alone, so it never narrows what was going to
    run: the stages are the union (no list or an empty list, all stages, wins), the merged
    run is forced if either was, and dependencies are resolved unless both ran single
    stages. The reason and the options come from ``later``, the newest request.

    The id is the one a reply named (``_WaitingRequest.named_id``) when either request has
    one, so the run it names runs both requests; else ``earlier``'s id, else ``later``'s,
    each with where it came from. Two ids a reply named never meet here: ``_joins`` keeps
    their requests apart. Each request is answered when the engine first takes it, so the
    merge carries no reply stream.
    """
    old, new = earlier.request, later.request
    stages = (
        None
        if not old["stages"] or not new["stages"]
        else list(dict.fromkeys([*old["stages"], *new["stages"]]))
    )
    id_from = later if later.named_id is not None or not old["run_id"] else earlier
    merged = RunRequested(
        type="run_requested",
        stages=stages,
        force=old["force"] or new["force"],
        reason=new["reason"],
        single_stage=old["single_stage"] and new["single_stage"],
        parallel=new["parallel"],
        max_workers=new["max_workers"],
        resource_capacity=new["resource_capacity"],
        no_commit=new["no_commit"],
        on_error=new["on_error"],
        cache_dir=new["cache_dir"],
        allow_uncached_incremental=new["allow_uncached_incremental"],
        checkout_missing=new["checkout_missing"],
        remote_run_cache=new["remote_run_cache"],
        push=new["push"],
        run_id=id_from.request["run_id"],
        reply=None,
    )
    return _WaitingRequest(merged, made_for_cancelled_run=id_from.made_for_cancelled_run)


def _made_in_an_earlier_second(run_id: str | None, other: str | None) -> bool:
    """Whether run id ``run_id`` carries an earlier time than run id ``other``, to the second
    (``run_history.run_id_time``); False when either is None or carries no time."""
    made = None if run_id is None else run_history.run_id_time(run_id)
    other_made = None if other is None else run_history.run_id_time(other)
    return made is not None and other_made is not None and made < other_made


def _with_on_error(request: RunRequested, mode: OnError) -> RunRequested:
    """``request`` with error mode ``mode`` (``Engine.set_on_error``)."""
    changed = request.copy()
    changed["on_error"] = mode
    return changed


async def _answer_run_request(reply: ObjectSendStream[RunReply], answer: RunReply) -> None:
    """Send a run request's one answer on its reply stream, then close the stream. A client that
    left before the answer (its receiver closed) loses it, and its request still starts or joins
    its run."""
    with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
        await reply.send(answer)
    await reply.aclose()


async def _run_in_daemon_thread[T](func: Callable[[], T]) -> T:
    """Run ``func`` on a new daemon thread and wait for its result; cancelling abandons it.

    anyio's worker threads are not daemon threads when the event loop runs on the main thread,
    so interpreter shutdown joins any still running. This is for work the process must not wait
    for when it exits, such as importing an edited pipeline.py that may never return.
    """
    token = anyio.lowlevel.current_token()
    done = anyio.Event()
    results = list[T]()
    failures = list[BaseException]()
    context = contextvars.copy_context()

    def _target() -> None:
        try:
            results.append(context.run(func))
        except BaseException as exc:  # re-raised in the waiting task
            failures.append(exc)
        # Once the event loop has finished or is closing (RunFinishedError, or "Event loop is
        # closed" in the race between the two), nobody waits for the result
        with contextlib.suppress(RuntimeError):
            anyio.from_thread.run_sync(done.set, token=token)

    threading.Thread(target=_target, name="pivot reload", daemon=True).start()
    await done.wait()
    if failures:
        raise failures[0]
    return results[0]


def _deferred_writes_to_apply(
    result: StageResult, *, no_commit: bool
) -> tuple[types.DeferredWrites | None, list[types.FileHashEntry]]:
    """Return a finished stage's StateDB writes and the file hashes to save best-effort.

    Only RAN/CACHED stages persist. A normal run persists its whole deferred dict, file hashes
    included, in the one ``apply_deferred_writes`` transaction. Under ``--no-commit`` only the
    ``nocommit:`` record, the remote index entries for what the run's reads fetched, and a
    run-cache row restored from the remote (run id ``run_history.REMOTE_RUN_ID``) are
    authoritative: the remote holds those whether or not the run is committed. The file hashes
    are returned for the best-effort ``state.save_file_hashes``, as are those of a result that
    holds nothing but file hashes (a stage the coordinator's settle skipped or restored on its
    lock) and those of a failed stage: a hash-cache save never fails a stage.
    """
    if "deferred_writes" not in result:
        return None, []
    deferred = result["deferred_writes"]
    file_hash_entries = deferred["file_hash_entries"] if "file_hash_entries" in deferred else []
    if result["status"] not in (StageStatus.RAN, StageStatus.CACHED):
        return None, file_hash_entries
    if deferred.keys() <= {"file_hash_entries"}:
        return None, file_hash_entries
    if not no_commit:
        return deferred, []
    writes = types.DeferredWrites()
    if "no_commit_record" in deferred:
        writes["no_commit_record"] = deferred["no_commit_record"]
    if "remote_hashes" in deferred:
        writes["remote_hashes"] = deferred["remote_hashes"]
    if (
        "run_cache_input_hash" in deferred
        and "run_cache_entry" in deferred
        and run_history.is_remote_row(deferred["run_cache_entry"])
    ):
        writes["run_cache_input_hash"] = deferred["run_cache_input_hash"]
        writes["run_cache_entry"] = deferred["run_cache_entry"]
    return writes or None, file_hash_entries


def _keep_used(
    asker: undeclared.Asker | None,
    writes: types.DeferredWrites,
    state_db: state_mod.StateDB,
    object_root: pathlib.Path,
) -> None:
    """Take the record of what a stage's run used out of ``writes`` and keep it in the cache
    (``undeclared.Asker.keep``). ``asker`` is None with the setting off, where none is kept."""
    if asker is not None:
        asker.settle(writes, state_db)
    use = writes.pop("undeclared_use")
    if asker is not None:
        asker.keep(object_root, use, state_db, writes.setdefault("file_hash_entries", []))


def _split_project_writes(
    writes: types.DeferredWrites, stage_state_dir: pathlib.Path, project_state_dir: pathlib.Path
) -> tuple[types.DeferredWrites, types.DeferredWrites | None]:
    """Split off the remote index entries for what a stage's reads, or its restore from a remote
    run-cache row, fetched when the stage keeps its records outside the project's state directory
    (a pipeline included from another root): the remote index lives in the project's, where
    ``reads.unavailable`` reads it. Returns the writes for the stage's state directory and those
    for the project's, or None."""
    if "remote_hashes" not in writes or stage_state_dir == project_state_dir:
        return writes, None
    stage_writes = writes.copy()
    return stage_writes, types.DeferredWrites(remote_hashes=stage_writes.pop("remote_hashes"))


def _read_map_keys(
    source: types.ArtifactIdentity,
    map_run: _MapRun,
    decided: decision_inputs.Producers,
    *,
    stop: threading.Event | None = None,
) -> list[tuple[str, str]]:
    """The (key, file key) of each file of directory output ``source``, whose producer has
    finished in this run, through the key reader the prediction walk takes too
    (``expansion.source_keys``), by the producer's current lock: its decided result's
    (``decided``, ``_RunScope.decided_results``) where it skipped or was restored, a row's lock
    included; for a producer that ran, the lock its run just wrote, read from disk, as its
    worker wrote that lock in its own process and its result carries none.

    A ``--no-commit`` run writes no lock, listing or cache object, so a producer that ran gives
    the directory it left in the workspace, hashed as recording a listing hashes it
    (``expansion.workspace_keys``). The read holds READ on the directory, the lock every stage
    reading it as a dependency takes, so another pivot run cannot rewrite it mid-walk. Once
    ``stop``, the run's, is set, a wait for that lock ends with ``exceptions.RunStopped``, as a
    settle's waits for its artifact locks end.

    Raises:
        ListingMissingError: The lock records no listing that the committed file or the cache
            holds, or (``--no-commit``) the directory is missing.
        CorruptListingError: That listing cannot be used.
        PipelineConfigError: A file's key cannot name a stage, or two files share a key.
        OSError: The producer's lock, or the cache's listing object, cannot be looked up.
        RunStopped: ``stop`` was set while the read waited for READ on the directory.
    """
    producer = map_run.all_stages[source.producer]
    files_dir = map_run.cache_dir / "files"
    default_state_dir = map_run.default_state_dir
    lock_data = decided.locks.get(source.producer)
    if lock_data is None and not map_run.no_commit:
        lock_data = expansion.stage_lock(producer, default_state_dir).read(
            cache_dir=files_dir, foresee=None
        )
    with contextlib.ExitStack() as held:
        if map_run.no_commit:
            output = next(out for out in producer["outs"] if out.identity == source)
            lock_dir = registry.get_stage_state_dir(producer, default_state_dir) / "locks"
            requests = artifact_lock.expand_lock_requests(
                {"source": output}, [], map_run.project_root
            )
            held.enter_context(
                artifact_lock.LocalFlockLockService(lock_dir).acquire_many(requests, stop=stop)
            )
        found = expansion.source_keys(
            source,
            producer,
            lock_data,
            default_state_dir=default_state_dir,
            cache_dir=files_dir,
            published=cache.Published(files_dir),
            resolved=None,
            workspace=map_run.store if map_run.no_commit else None,
            view=disk.DISK,
        )
    if isinstance(found.keys, exceptions.PivotError):
        raise found.keys
    return found.keys


def _remove_orphan(
    info: RegistryStageInfo,
    instance: str,
    why: str,
    *,
    writes: orphans.RemovalWrites,
    project_root: pathlib.Path,
    files_dir: pathlib.Path,
    default_state_dir: pathlib.Path,
) -> bool:
    """Remove ``instance``, an instance of ``info``'s stage that no plan holds, by the decision
    and the writes each prediction takes too (``orphans.orphan_removal``: ``why`` says which
    kind, for the warning), each write made through ``writes``, the run's; return whether it
    went. Once the run's stop is set, the wait for WRITE on its outputs ends with
    ``exceptions.RunStopped``, which passes, and the instance stays."""
    removal = orphans.orphan_removal(
        info,
        instance,
        why,
        writes=writes,
        project_root=project_root,
        cache_dir=files_dir,
        default_state_dir=default_state_dir,
        published=cache.Published(files_dir),
    )
    return removal is not None


def _remove_orphans(
    template: registry.MapTemplate,
    keys: list[tuple[str, str]],
    map_run: _MapRun,
    *,
    stop: threading.Event | None = None,
) -> list[str]:
    """Remove each instance of ``template`` the expansion over ``keys``, the listing this run
    expanded it from, removes (``orphans.orphans_to_remove``, ``_remove_orphan``), holding READ
    on its producer's directory (``orphans.RemovalWrites.hold``) from the read of the producer's
    listing as it stands now (``orphans.current_keys``) until every removal ends; return those
    removed, sorted. Once ``stop``, the run's, is set, a wait for that lock or for one removal's
    ends the removals (``exceptions.RunStopped``): those made before it are returned, and the
    rest stay for a later run.
    """
    name = template["info"]["name"]
    default_state_dir = map_run.default_state_dir
    files_dir = map_run.cache_dir / "files"
    source = template["source"]
    producer = map_run.all_stages[source.producer]
    removed = list[str]()
    writes = orphans.RemovalWrites(map_run.store, stop=stop, foresight=None)
    try:
        with orphans.orphans_to_remove(
            template,
            producer,
            expansion.listed_instances(name, keys),
            functools.partial(
                orphans.current_keys,
                source,
                producer,
                default_state_dir=default_state_dir,
                cache_dir=files_dir,
            ),
            writes=writes,
            removes=not map_run.no_commit,
            project_root=map_run.project_root,
            default_state_dir=default_state_dir,
            cache_dir=files_dir,
        ) as orphaned:
            for instance in orphaned:
                try:
                    gone = _remove_orphan(
                        template["info"],
                        instance,
                        orphans.KEY_LEFT_THE_PLAN,
                        writes=writes,
                        project_root=map_run.project_root,
                        files_dir=files_dir,
                        default_state_dir=default_state_dir,
                    )
                except exceptions.RunStopped:
                    break
                if gone:
                    removed.append(instance)
    except exceptions.RunStopped:
        return []
    return removed


def _remove_old_instances(
    old: Mapping[str, str],
    stages: Mapping[str, RegistryStageInfo],
    *,
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
    files_dir: pathlib.Path,
    default_state_dir: pathlib.Path,
    stop: threading.Event | None = None,
) -> dict[str, list[str]]:
    """Remove each instance of ``old`` (``start.Start.old_instances``: each instance a stage of
    the run keeps from when it was mapped, with that stage of ``stages``, none where the run
    commits nothing; ``_remove_orphan``); return those removed by stage, each sorted. Once
    ``stop``, the run's, is set, a removal's wait for its lock ends the removals
    (``exceptions.RunStopped``): those made before it are returned, and the rest stay for a later
    run."""
    removed = dict[str, list[str]]()
    writes = orphans.RemovalWrites(store, stop=stop, foresight=None)
    for instance, stage in old.items():
        try:
            gone = _remove_orphan(
                stages[stage],
                instance,
                orphans.no_longer_mapped(stage),
                writes=writes,
                project_root=project_root,
                files_dir=files_dir,
                default_state_dir=default_state_dir,
            )
        except exceptions.RunStopped:
            break
        if gone:
            removed.setdefault(stage, []).append(instance)
    return removed


def _first_failed(results: dict[str, executor_core.ExecutionSummary]) -> str:
    """The first stage of ``results`` that failed."""
    return next(
        (name for name, result in results.items() if result["status"] == StageStatus.FAILED),
        "unknown",
    )


def _failed_upstream(
    graph: nx.DiGraph[str] | None, stage: str, results: dict[str, executor_core.ExecutionSummary]
) -> str | None:
    """The failure a blocked ``stage`` reports: the nearest stage above it in bipartite graph
    ``graph`` that failed in ``results``; None when none did (a stage fail-fast blocked)."""
    if graph is None:
        return None
    seen = {stage}
    pending = collections.deque([stage])
    while pending:
        for name in engine_graph.get_upstream_stages(graph, pending.popleft()):
            if name in seen:
                continue
            if name in results and results[name]["status"] == StageStatus.FAILED:
                return name
            seen.add(name)
            pending.append(name)
    return None


@contextlib.asynccontextmanager
async def _run_task_group() -> AsyncGenerator[TaskGroup]:
    """The run's task group, inside one fingerprint pass (``fingerprint.fingerprint_pass``): each
    settle of the run copies this context, so the run's stages share that pass's memo, and the
    next run, a watch session's rerun after an edit included, starts a pass of its own, which
    reads each source again. A lone error its body or one of its tasks raises leaves it as
    itself, not in an ``ExceptionGroup``, as an error raised before any task started would: a
    caller catches a fingerprint's ``PivotError`` or a ``HiddenDependencyError`` by its type."""
    try:
        with fingerprint.fingerprint_pass():
            async with anyio.create_task_group() as tasks:
                yield tasks
    except BaseExceptionGroup as group:
        if len(group.exceptions) == 1:
            raise group.exceptions[0] from None
        raise


class Engine:
    """Async coordinator for pipeline execution using anyio.

    Only code on the event loop that runs ``run()`` changes the run state, the requests that
    wait and the session's options: the engine's own tasks, and synchronous methods that other
    tasks of that loop call (the RPC handler's queries, ``set_on_error``), which do not await,
    so each runs whole between two awaits of the engine's tasks. ``_emit_lock`` orders the
    engine's own emits on the output stream: the events of one emit reach it together.
    """

    _pipeline: registry.PipelineLike | None
    _all_pipelines: bool
    _state: EngineState
    _sources: list[EventSource]
    _sinks: list[EventSink]
    _event_buffer: agent_rpc.EventBuffer
    _input_send: MemoryObjectSendStream[InputEvent] | None
    _input_recv: MemoryObjectReceiveStream[InputEvent] | None
    _output_send: MemoryObjectSendStream[OutputEvent] | None
    _output_recv: MemoryObjectReceiveStream[OutputEvent] | None
    _sink_runtimes: list[_SinkRuntime] | None

    # Orchestration state
    _graph: nx.DiGraph[str] | None
    _watch_coordinator: engine_watch.WatchCoordinator | None
    _watch_output_stats: dict[pathlib.Path, _WatchOutputSnapshot]
    _ignore_filter: ignore.IgnoreFilter | None
    _scheduler: engine_scheduler.Scheduler
    _cancel_event: anyio.Event
    _stage_indices: dict[str, tuple[int, int]]
    _deferred_events: dict[str, list[InputEvent]]
    # Execution orchestration state
    _futures: dict[concurrent.futures.Future[StageResult], _PendingStage]
    _worker_pool: worker_pool_mod.WorkerPool | None
    _effective_max_workers: int
    _worker_idle_timeout_s: float | None
    _exit_on_completion: bool
    # Workers the run's first submission starts: the run's resource width
    # (Scheduler.resource_width). Zero once that submission is made.
    _first_submission_workers: int
    # The running run's settle tasks (``_settle_and_dispatch``): the started stages still
    # settling (a stage settled ahead counts once it starts, ``_ahead``), an event a settle task
    # sets once it has announced a stage it dispatched and once it ends (``_notify_progress``;
    # the main loop renews it), and the artifact locks each stage sent to a worker holds until
    # it ends. A worker's failure keeps the decision that sent the stage to it
    # (``_PendingStage.decision``).
    _settling: set[str]
    _settled: anyio.Event
    _held_artifact_locks: dict[str, artifact_lock.LockHandle]
    # Each ready stage settling, or settled to run, ahead of its start while every worker is
    # busy (``_settle_ahead``), in the order those settles started
    _ahead: dict[str, _Ahead]
    # The state directory and the file hashes each started stage's settle read that its result
    # does not carry (``settle.Settled.file_hash_entries``; a stage settled ahead has them here
    # only once it starts): a stage sent to run has its worker match them first
    # (``worker.WorkerStageInfo.known_file_hashes``), the stage's completion saves them with its
    # writes and drops them once the write that holds them has run (``_complete_stage``), and the
    # run's end saves those still here before it lets go of the locks stages still hold
    _unsaved_file_hashes: dict[str, tuple[pathlib.Path, list[types.FileHashEntry]]]
    # The wake-up of the main loop's thread wait in progress (``_wait_for_progress``), which
    # ``_notify_progress`` resolves on the event loop; None while no such wait runs
    _wake: concurrent.futures.Future[None] | None
    # Held while the pool starts, so two settles that reach `run` together start one pool; the
    # run's first refusal of that start is kept here, and no start is tried again in the run
    _pool_lock: anyio.Lock
    _pool_refusal: exceptions.HiddenDependencyError | None
    # Held by the one start pass that runs (``_start_ready_stages``); a start asked for meanwhile
    # sets ``_start_again``, and the pass that holds it passes again
    _start_lock: anyio.Lock
    _start_again: bool
    # Set once a settle of the running run finds its remote unreachable: no settle reads it after
    _remote_unreachable: threading.Event
    # Set once the running run is cancelled, or ends: a settle's waits for its locks, its read of
    # a remote row, and the waits for an artifact lock of a template's expansion and of a removal
    # of instances no plan holds end (``exceptions.RunStopped``), so the run never waits on them
    _settle_stop: threading.Event
    # What the running run's start passes, settle tasks and result path share
    _run_scope: _RunScope | None
    # Held by each thread that fingerprints a stage while the engine serves (``fingerprinting``)
    _fingerprinting: threading.Lock

    # Run state machine (Task 10/11)
    _run_state: _RunState
    _run_task_group: TaskGroup | None
    # Requests made since the running run began, oldest first: one request for each set of run
    # options (``_same_options``), each replayed in its own run once the run before it ends. A
    # request whose id a reply named keeps it, and two such requests never merge (``_joins``)
    _restart_pending: list[_WaitingRequest]
    # The request of the run in progress, with no id and no reply stream: a restart that cancels
    # the run replays its stages too, and a missing input holds it back
    _running_request: RunRequested | None
    # The request of the running or latest run, which the RPC ``explain`` of a one-shot engine
    # predicts (``run_prediction``)
    _latest_request: RunRequested | None
    # The request of a run a restart cancelled, merged into the restart only when it replays;
    # an explicit cancel clears it, so that run's own stages stay cancelled
    _cancelled_request: _WaitingRequest | None
    # New run requests wait from reload entry until its re-run starts.
    _runs_held: bool
    _reload_pending: set[str] | None
    _idle_condition: anyio.Condition
    # Held by each emit while it sends to the output stream, so that the events of one emit, as
    # the two of a request's end (``_send_run_end``), reach it with no stage event and no other
    # ``engine_state_changed`` event between them (a sink-state change, which the dispatcher
    # sends without this lock, may come between)
    _emit_lock: anyio.Lock
    # Ids of library requests taken during a run, after their stages were removed
    # (``_handle_waiting_request``). Their ends wait for that run's ``idle`` or the engine's end.
    _held_run_ends: list[str]

    # The session's run options: RPC runs and the runs the engine starts itself (a watched
    # change, a reload) take them (``session_request``); a request's own options never change
    # them
    _session_parallel: bool
    _session_max_workers: int | None
    _session_resource_capacity: dict[str, int]
    _session_no_commit: bool
    _session_on_error: OnError

    # Track whether run() has completed to prevent re-use
    _run_completed: bool

    # Event signaling dispatcher has finished draining
    _dispatch_complete: anyio.Event

    # Set once a watched engine's startup fingerprint snapshot has finished
    _startup_fingerprinted: anyio.Event
    # Why the pipeline is invalid: set by the startup snapshot, a rejected reload, or a watch run
    # that a missing input leaves with no stage to run; cleared by the next good reload, or by
    # the first run that missing inputs no longer stop. While set, no stage runs (RPC run, data
    # change, or startup).
    _pipeline_error: str | None
    # The watch run a missing input stopped. While set, a data change checks the dependencies
    # again instead of being dropped, and runs this run's stages too.
    _missing_dependency_run: _MissingDependencyRun | None
    # Set while no code reload is in flight; replaced by a fresh Event when one starts
    _reload_done: anyio.Event
    # The running run's templates, or None when it has none
    _map_run: _MapRun | None
    # The remote whose run-cache rows the running run's stages read, or None: the run's own
    # (``RunRequested.remote_run_cache``) until a stage finds it unreachable, then None for the
    # rest of that run (``_name_unreachable_remote``)
    _run_remote_run_cache: run_cache.RemoteRef | None
    # The running run's pushes (`pivot repro --push`), or None when it pushes nothing
    _run_push: _RunPush | None
    # Each stage the running or latest run pushed or counted, with what its push did
    # (``push_outcomes``); emptied when a run starts
    _push_outcomes: dict[str, run_cache.RowPush]
    # The run in progress, or the latest one, once its schedule is built (``active_stages``)
    _run_record: _RunRecord | None
    # Each source directory's (key, file key) pairs that the running or latest run read to
    # expand its templates (Pipeline.map); emptied when a run starts
    _expansion_keys: dict[types.ArtifactIdentity, list[tuple[str, str]]]
    # Why the running or latest run failed each template it could not expand; emptied when a
    # run starts
    _expansion_failures: dict[str, str]
    # Each target, as given, that the running or latest run left out for a missing input, with
    # that input's error (``left_out_targets``); emptied when a run starts
    _left_out_targets: dict[str, exceptions.DependencyNotFoundError]
    # RPC calls reading the registry in a worker thread (``reading_registry``), and an event set
    # while none does: no run start or expansion changes the registry under them
    _registry_readers: int
    _registry_unread: anyio.Event

    _pipeline_files: list[pathlib.Path]
    _session_targets: list[str] | None
    _pipeline_file_stages: set[str]

    def __init__(
        self,
        *,
        pipeline: registry.PipelineLike | None = None,
        all_pipelines: bool = False,
        pipeline_files: list[pathlib.Path] | None = None,
        targets: list[str] | None = None,
        parallel: bool = True,
        max_workers: int | None = None,
        resource_capacity: dict[str, int] | None = None,
        no_commit: bool = False,
        on_error: OnError = OnError.FAIL,
    ) -> None:
        """Initialize the async engine in IDLE state.

        ``pipeline_files`` are the pipeline.py files a command named as targets beside the
        discovered pipeline (``pivot repro extra/pipeline.py``). A watch session loads them
        again beside every reload, so its targets stay in the pipeline it re-runs.

        ``targets`` are the stages the command named, resolved (None: every stage). A watch
        reload re-runs them, and each named file's stages as the file holds them then.

        ``parallel``, ``max_workers``, ``resource_capacity``, ``no_commit`` and ``on_error`` are
        the session's run options: its startup run, its RPC runs and the runs the engine starts
        itself take them. A watch, serve or TUI command passes ``resource_capacity``,
        ``no_commit`` and ``on_error`` from its command line; no command line sets ``parallel``
        or ``max_workers``, which keep their defaults there.
        """
        self._pipeline = pipeline
        self._all_pipelines = all_pipelines
        self._pipeline_files = list(pipeline_files or [])
        self._session_targets = list(targets) if targets else None
        self._pipeline_file_stages = set[str]()
        self._state = EngineState.IDLE
        self._sources = list[EventSource]()
        self._sinks = list[EventSink]()
        self._event_buffer = agent_rpc.EventBuffer(max_events=1000)

        # Channels created on __aenter__
        self._input_send = None
        self._input_recv = None
        self._output_send = None
        self._output_recv = None
        self._sink_runtimes = None

        # Orchestration state
        self._graph = None
        self._watch_coordinator = None
        self._watch_output_stats = dict[pathlib.Path, _WatchOutputSnapshot]()
        self._ignore_filter = None
        self._scheduler = engine_scheduler.Scheduler()
        self._cancel_event = anyio.Event()
        self._stage_indices = dict[str, tuple[int, int]]()
        self._deferred_events = collections.defaultdict(list)

        self._futures = dict[concurrent.futures.Future[StageResult], _PendingStage]()
        self._worker_pool = None
        self._effective_max_workers = 1
        self._worker_idle_timeout_s = None
        self._exit_on_completion = True
        self._first_submission_workers = 0
        self._settling = set[str]()
        self._settled = anyio.Event()
        self._held_artifact_locks = dict[str, artifact_lock.LockHandle]()
        self._ahead = dict[str, _Ahead]()
        self._unsaved_file_hashes = dict[str, tuple[pathlib.Path, list[types.FileHashEntry]]]()
        self._wake = None
        self._pool_lock = anyio.Lock()
        self._pool_refusal = None
        self._start_lock = anyio.Lock(fast_acquire=True)
        self._start_again = False
        self._remote_unreachable = threading.Event()
        self._settle_stop = threading.Event()
        self._run_scope = None
        self._fingerprinting = threading.Lock()

        # Run state machine (Task 10/11)
        self._run_state = _RunState.IDLE
        self._run_task_group = None
        self._restart_pending = list[_WaitingRequest]()
        self._running_request = None
        self._latest_request = None
        self._cancelled_request = None
        self._runs_held = False
        self._reload_pending = None
        self._idle_condition = anyio.Condition()
        self._emit_lock = anyio.Lock(fast_acquire=True)
        self._held_run_ends = list[str]()

        # Current run_id for stamping events (Task 12)
        self._current_run_id: str | None = None

        self._session_parallel = parallel
        self._session_max_workers = max_workers
        self._session_resource_capacity = dict(resource_capacity or {})
        self._session_no_commit = no_commit
        self._session_on_error = on_error
        self._current_overrides: parameters.ParamsOverrides | None = None

        # Track whether run() has completed to prevent re-use
        self._run_completed = False

        # Event signaling dispatcher has finished draining (recreated each run())
        self._dispatch_complete = anyio.Event()

        self._startup_fingerprinted = anyio.Event()
        self._pipeline_error = None
        self._missing_dependency_run = None
        self._reload_done = anyio.Event()
        self._reload_done.set()
        self._map_run = None
        self._run_remote_run_cache = None
        self._run_push = None
        self._push_outcomes = dict[str, run_cache.RowPush]()
        self._run_record = None
        self._expansion_keys = dict[types.ArtifactIdentity, list[tuple[str, str]]]()
        self._expansion_failures = dict[str, str]()
        self._left_out_targets = dict[str, exceptions.DependencyNotFoundError]()
        self._registry_readers = 0
        self._registry_unread = anyio.Event()
        self._registry_unread.set()

    @property
    def state(self) -> EngineState:
        """Current engine state."""
        return self._state

    @property
    def pipeline_error(self) -> str | None:
        """Why the loaded pipeline cannot run, or None when it can."""
        return self._pipeline_error

    @property
    def is_starting(self) -> bool:
        """Whether a watched engine is still taking its startup fingerprint snapshot."""
        return self._watches_filesystem() and not self._startup_fingerprinted.is_set()

    @property
    def is_reloading(self) -> bool:
        """Whether a code reload is in flight: import, fingerprints, then the re-run's start."""
        return not self._reload_done.is_set()

    def session_request(
        self, stages: list[str] | None, *, force: bool, reason: str
    ) -> RunRequested:
        """A request to run ``stages`` (None: all) with the session's run options, as RPC runs
        and the runs the engine starts itself are made. It leaves its error mode to the session
        (None): the engine gives it the session's mode when it takes the request
        (``_handle_waiting_request``), so a ``set_on_error`` accepted before then reaches it."""
        return RunRequested(
            type="run_requested",
            stages=stages,
            force=force,
            reason=reason,
            single_stage=False,
            parallel=self._session_parallel,
            max_workers=self._session_max_workers,
            resource_capacity=dict(self._session_resource_capacity),
            no_commit=self._session_no_commit,
            on_error=None,
            cache_dir=None,
            allow_uncached_incremental=False,
            checkout_missing=False,
            # A watch or serve session reads no remote run-cache rows and pushes nothing
            # (`pivot repro` refuses both options there)
            remote_run_cache=None,
            push=None,
            run_id=None,
            reply=None,
        )

    def set_on_error(self, mode: OnError) -> None:
        """Set the session's error mode, which each request that leaves its mode to the session
        (``session_request``) takes when the engine takes it, an RPC ``run`` still in the
        engine's input stream included, and the mode of each request that waits to run: each
        queued restart, the request of a cancelled run that waits to replay, the request a
        missing input holds, and the kept copy of the running run's request, which a restart's
        cancel or a missing input holds back. A request with a mode of its own that the engine
        takes later keeps that mode. The run in progress keeps the mode it started with. It
        merges no two waiting requests itself and changes no id; two that it leaves with the
        same options can merge when the first replays, unless replies named both (``_joins``),
        so each id a reply named still names its run.
        """
        self._session_on_error = mode
        self._restart_pending = [
            replace(queued, request=_with_on_error(queued.request, mode))
            for queued in self._restart_pending
        ]
        cancelled = self._cancelled_request
        if cancelled is not None:
            self._cancelled_request = replace(
                cancelled, request=_with_on_error(cancelled.request, mode)
            )
        if self._running_request is not None:
            self._running_request = _with_on_error(self._running_request, mode)
        missing = self._missing_dependency_run
        if missing is not None:
            self._missing_dependency_run = replace(
                missing, request=_with_on_error(missing.request, mode)
            )

    def active_stages(self) -> tuple[list[str], list[str]]:
        """The stages of the run in progress that have no result yet, as ``(running, pending)``,
        each in the schedule's order (``Scheduler.stage_states``): ``running`` holds those that
        prepare, wait on an artifact lock or run, ``pending`` those that are pending, blocked or
        ready. A template (``Pipeline.map``) is in neither; an instance it added is listed by its
        state. Both are empty while no run is in progress, and until the run in progress builds
        its schedule: the scheduler still holds an earlier run's states then."""
        running, pending = list[str](), list[str]()
        record = self._run_record
        if (
            self._state != EngineState.ACTIVE
            or record is None
            or record.run_id != self._current_run_id
        ):
            return running, pending
        for name, state in self._scheduler.stage_states.items():
            if name in record.templates or name in record.completed:
                continue
            if state in _RUNNING_STATES:
                running.append(name)
            elif state in _PENDING_STATES:
                pending.append(name)
        return running, pending

    def expansion_keys(self, template: str) -> frozenset[str] | None:
        """The keys of the files of template ``template``'s source directory (``Pipeline.map``)
        that the running or latest run read to expand it, which name each instance it can have;
        None when no run has read them since that run started."""
        source = self._require_pipeline().get_template(template)["source"]
        keys = self._expansion_keys.get(source)
        return None if keys is None else frozenset(key for key, _ in keys)

    def expansion_failure(self, template: str) -> str | None:
        """Why the running or latest run failed template ``template`` (``Pipeline.map``) when it
        could not add its instances; None when no run has failed it since that run started."""
        return self._expansion_failures.get(template)

    @property
    def left_out_targets(self) -> dict[str, exceptions.DependencyNotFoundError]:
        """Each target, as given, that the running or latest run left out for a missing input
        of its stage or of a stage upstream of it, with that input's error: a run across all
        pipelines that keeps going past failures, outside a watch or serve session, runs its
        other targets instead of stopping (``repro --all --keep-going``). Emptied when a run
        starts (returns a copy)."""
        return dict(self._left_out_targets)

    @property
    def push_outcomes(self) -> dict[str, run_cache.RowPush]:
        """Each stage the running or latest run pushed (`pivot repro --push`), with what its push
        did (``run_cache.RowPush``), and each one it ran or restored under ``--no-commit``,
        counted ``not_committed``. Emptied when a run starts (returns a copy)."""
        return dict(self._push_outcomes)

    @contextlib.asynccontextmanager
    async def reading_registry(self) -> AsyncGenerator[None]:
        """Hold off every change to the registry while the caller reads it in a worker thread:
        a run start removing the instances (``reset_expansions``) and an expansion adding them
        wait until the block ends."""
        if self._registry_readers == 0:
            self._registry_unread = anyio.Event()
        self._registry_readers += 1
        try:
            yield
        finally:
            self._registry_readers -= 1
            if self._registry_readers == 0:
                self._registry_unread.set()

    async def _wait_for_registry_readers(self) -> None:
        """Wait until no caller reads the registry in a worker thread (``reading_registry``)."""
        while self._registry_readers:
            await self._registry_unread.wait()

    @property
    def fingerprinting(self) -> threading.Lock:
        """The lock held by each thread that fingerprints this engine's stages beside the event
        loop: a run's settle (``stage_code.prepare_held``, whose wait ends when the run stops),
        the watched startup snapshot (``_fingerprint_watched_stages``), and the RPC
        ``explain``'s walk and ``commit`` (``engine.stage_queries``, ``agent_rpc``) around each
        fingerprint alone, which can run at once with a run's settles.
        The walk fingerprints on a copy of the registry that shares every stage's entry
        (``registry.StageRegistry.copy``), and ``StageRegistry.ensure_fingerprint`` writes an
        entry's manifest and its source evidence as separate keys once each is computed, so two
        threads fingerprinting one entry at once can leave one's manifest beside the other's
        evidence: a manifest of older source that evidence of the current source calls
        reusable."""
        return self._fingerprinting

    @property
    def sources(self) -> list[EventSource]:
        """Registered async event sources (returns a copy)."""
        return list(self._sources)

    @property
    def sinks(self) -> list[EventSink]:
        """Registered async event sinks (returns a copy)."""
        return list(self._sinks)

    def add_source(self, source: EventSource) -> None:
        """Register an async event source."""
        self._sources.append(source)

    def add_sink(self, sink: EventSink) -> None:
        """Register an async event sink."""
        self._sinks.append(sink)

    async def __aenter__(self) -> Self:
        """Set up memory channels for event flow."""
        self._input_send, self._input_recv = anyio.create_memory_object_stream[InputEvent](
            _INPUT_BUFFER_SIZE
        )
        self._output_send, self._output_recv = anyio.create_memory_object_stream[OutputEvent](
            _OUTPUT_BUFFER_SIZE
        )
        return self

    async def __aexit__(self, *_exc: object) -> None:
        """Close all sinks and channels.

        Closes send channels first to signal receivers, then receive channels.
        This ordering prevents ClosedResourceError in iterating tasks.
        """
        if self._worker_pool is not None:
            worker_pool = self._worker_pool
            self._worker_pool = None
            try:
                with anyio.CancelScope(shield=True):
                    shutdown = (
                        worker_pool.hard_cancel
                        if _exc and _exc[0] is not None
                        else worker_pool.shutdown
                    )
                    await anyio.to_thread.run_sync(shutdown)
            except (OSError, BrokenPipeError) as exc:
                _logger.debug("WorkerPool shutdown failed (may already be dead): %s", exc)

        # Close send channels first to signal end-of-stream to receivers
        if self._input_send:
            await self._input_send.aclose()
        if self._output_send:
            await self._output_send.aclose()

        # Close sinks after output_send is closed (no more events will be dispatched)
        for sink in self._sinks:
            try:
                await sink.close()
            except Exception:
                _logger.exception("Error closing sink %s", sink)

        # Close receive channels last (they may still be iterating)
        if self._input_recv:
            await self._input_recv.aclose()
        if self._output_recv:
            await self._output_recv.aclose()

    async def emit(self, event: OutputEvent) -> None:
        """Emit an output event to all sinks, stamped with the id of the run in progress (``""``
        between runs).

        Silently drops events if the output channel is closed (during shutdown).
        """
        run_id = self._current_run_id or ""
        async with self._emit_lock:
            await self._send_stamped(event, run_id)

    async def _emit_idle(self, run_id: str) -> None:
        """Emit ``engine_state_changed`` with state ``idle`` stamped with ``run_id``, the id of
        the run that ended (``""`` for none), then the held ends of library requests taken while
        a run was in progress (``_send_held_run_ends``). No stage event and no other
        ``engine_state_changed`` event comes among them. The caller reads the id as the run ends,
        before any yield: a run that starts while this waits for ``_emit_lock`` or sends sets
        ``_current_run_id`` to its own id."""
        async with self._emit_lock:
            await self._send_stamped(
                EngineStateChanged(type="engine_state_changed", state=EngineState.IDLE), run_id
            )
            await self._send_held_run_ends()

    async def _send_held_run_ends(self) -> None:
        """Send the held ends of library requests taken with their own ids after their stages
        were removed (``_end_unrun_request``), oldest first. The caller holds ``_emit_lock``."""
        held, self._held_run_ends = self._held_run_ends, list[str]()
        for run_id in held:
            await self._send_run_end(run_id)

    async def _send_run_end(self, run_id: str) -> None:
        """Send the end of a request dropped before its run started (``_end_unrun_request``):
        ``engine_state_changed`` with state ``active``, then with state ``idle``, both stamped
        with ``run_id`` whatever run is in progress. The caller holds ``_emit_lock``, so no stage
        event and no other ``engine_state_changed`` event comes between them. Changes neither the
        engine's state nor its run."""
        for state in (EngineState.ACTIVE, EngineState.IDLE):
            await self._send_stamped(
                EngineStateChanged(type="engine_state_changed", state=state), run_id
            )

    async def _send_stamped(self, event: OutputEvent, run_id: str) -> None:
        """Send ``event`` stamped with ``run_id`` to the output stream; the caller holds
        ``_emit_lock``. Drops it if the output channel is closed (during shutdown)."""
        if self._output_send:
            with contextlib.suppress(anyio.ClosedResourceError):
                event["seq"] = self._next_seq()
                event["run_id"] = run_id
                await self._output_send.send(event)

    def _next_seq(self) -> int:
        return next(_seq_counter)

    async def run(self, *, exit_on_completion: bool = True) -> None:
        """Run the async engine with registered sources and sinks.

        Args:
            exit_on_completion: If True, exit after all sources have emitted
                and no more stages are running (one-shot mode). If False,
                continue running until cancelled (watch mode).

        Raises:
            RuntimeError: If run() has already completed on this Engine instance.
                Engine instances cannot be reused after run() returns.
        """
        if self._run_completed:
            msg = (
                "Engine.run() has already completed. Engine instances cannot be reused - "
                "create a new Engine for each run."
            )
            raise RuntimeError(msg)
        if self._input_send is None or self._input_recv is None:
            raise RuntimeError("Engine must be used as async context manager")
        if self._output_send is None or self._output_recv is None:
            raise RuntimeError("Engine must be used as async context manager")

        # Create fresh dispatch completion event (Events can only be set once)
        self._dispatch_complete = anyio.Event()
        self._worker_idle_timeout_s = (
            executor_core.ONE_SHOT_WORKER_IDLE_TIMEOUT_S if exit_on_completion else None
        )
        self._exit_on_completion = exit_on_completion

        async with anyio.create_task_group() as tg:
            self._run_task_group = tg

            # The RPC server needs no fingerprints, so it listens while the startup snapshot
            # runs: clients connect at once, `run` is refused with "Engine is starting" until the
            # snapshot finishes, and queries that fingerprint wait for it. Every other source,
            # the startup run and the file watcher included, starts after the snapshot.
            for source in self._sources:
                if isinstance(source, agent_rpc.AgentRpcSource):
                    tg.start_soon(self._run_source_with_cleanup, source, self._input_send.clone())

            if self._watches_filesystem():
                try:
                    await self._fingerprint_watched_stages()
                finally:
                    self._startup_fingerprinted.set()

            for source in self._sources:
                if not isinstance(source, agent_rpc.AgentRpcSource):
                    tg.start_soon(self._run_source_with_cleanup, source, self._input_send.clone())

            # Start sink dispatcher
            tg.start_soon(self._dispatch_outputs)

            # Process input events.
            # In exit_on_completion mode, we also need to wait for background
            # execution tasks to finish. We interleave checking for new events
            # and checking for idle state using move_on_after to avoid blocking.
            if exit_on_completion:
                saw_run = False
                while True:
                    result: tuple[str, InputEvent | None] = await self._receive_input_or_idle(
                        wait_for_idle=saw_run
                    )  # type: ignore[reportAttributeAccessIssue] - pyright false positive
                    kind, event = result
                    if kind == "idle":
                        break
                    if kind == "eos":
                        if not self._is_idle():
                            await self._wait_for_idle()
                        break

                    if event is None:
                        continue
                    await self._handle_input_event(event)
                    if not self._is_idle():
                        saw_run = True

                    if saw_run and self._is_idle():
                        break
            else:
                async for event in self._input_recv:
                    await self._handle_input_event(event)

            # Library requests whose ends waited for a run that never reached its ``idle`` get
            # their ends, after each emit in flight. Then close output channel to signal
            # end-of-stream to dispatcher. This lets it drain remaining events before we cancel.
            async with self._emit_lock:
                await self._send_held_run_ends()
            if self._output_send:
                await self._output_send.aclose()

            # Wait for dispatcher to finish draining all buffered events.
            # The dispatcher sets _dispatch_complete when it exits (after the
            # async for loop ends due to channel closure).
            # Use a timeout to prevent infinite hang if dispatcher gets stuck.
            timed_out = True
            with anyio.move_on_after(5.0):
                await self._dispatch_complete.wait()
                timed_out = False
            if timed_out:
                _logger.warning(
                    "Dispatcher drain timed out after 5s — events may have been dropped"
                )

            # Cancel remaining tasks (sources and possibly stuck dispatcher)
            tg.cancel_scope.cancel()

        # Mark as completed to prevent re-use (channels are closed, state is inconsistent)
        # This applies regardless of exit_on_completion since channels are always closed
        self._run_completed = True

    async def _run_source_with_cleanup(
        self,
        source: EventSource,
        send: MemoryObjectSendStream[InputEvent],
    ) -> None:
        """Run a source and ensure its channel is closed on exit.

        This ensures the cloned send channel is properly closed whether the
        source returns normally, raises an exception, or is cancelled.
        """
        try:
            await source.run(send)
        finally:
            await send.aclose()

    async def _emit_sink_state(self, event: SinkStateChanged) -> None:
        event["seq"] = self._next_seq()
        event["run_id"] = self._current_run_id or ""
        # Through the output stream, so the sinks get it in seq order; it may come between the two
        # events of a dropped request's end (``_send_run_end``), which is no stage event and no
        # other ``engine_state_changed`` event. It takes no ``_emit_lock``: the dispatcher, which
        # drains the stream, emits it.
        if self._output_send:
            try:
                self._output_send.send_nowait(event)
                return
            except (anyio.ClosedResourceError, anyio.WouldBlock):
                pass
        if not self._sink_runtimes:
            return
        for runtime in self._sink_runtimes:
            if not runtime.enabled:
                continue
            try:
                runtime.send.send_nowait(event)
            except anyio.WouldBlock:
                continue
            except anyio.ClosedResourceError:
                # Best-effort direct delivery during shutdown; failures are logged
                # but not recorded (no disable tracking needed when shutting down)
                try:
                    with anyio.fail_after(_SINK_HANDLE_TIMEOUT_S):
                        await runtime.sink.handle(event)
                except Exception:
                    _logger.exception("Error dispatching sink state to sink %s", runtime.sink)

    async def _record_sink_failure(self, runtime: _SinkRuntime, reason: str) -> None:
        runtime.failures += 1
        if runtime.failures < _SINK_FAILURE_THRESHOLD:
            return
        if not runtime.enabled:
            return
        runtime.enabled = False
        runtime.disabled_until = anyio.current_time() + runtime.backoff_s
        await runtime.send.aclose()
        runtime.disabled_event.set()
        await self._emit_sink_state(
            SinkStateChanged(
                type="sink_state_changed",
                sink_id=runtime.sink_id,
                state=SinkState.DISABLED,
                reason=reason,
                failure_count=runtime.failures,
                backoff_s=runtime.backoff_s,
            )
        )

    async def _reenable_sink(self, runtime: _SinkRuntime, stop_event: anyio.Event) -> None:
        if runtime.disabled_until is None:
            return
        delay = max(0.0, runtime.disabled_until - anyio.current_time())
        if delay > 0:
            with anyio.move_on_after(delay):
                await stop_event.wait()
            if stop_event.is_set():
                return
        if stop_event.is_set():
            return
        send, recv = anyio.create_memory_object_stream[OutputEvent](_SINK_QUEUE_SIZE)
        runtime.send = send
        runtime.recv = recv
        runtime.enabled = True
        runtime.failures = 0
        runtime.backoff_s = _SINK_BACKOFF_BASE_S
        runtime.disabled_until = None
        await self._emit_sink_state(
            SinkStateChanged(
                type="sink_state_changed",
                sink_id=runtime.sink_id,
                state=SinkState.ENABLED,
                reason="backoff_elapsed",
                failure_count=runtime.failures,
                backoff_s=None,
            )
        )

    async def _supervise_sink_reenable(
        self,
        runtime: _SinkRuntime,
        tg: TaskGroup,
        stop_event: anyio.Event,
    ) -> None:
        while not stop_event.is_set():
            await runtime.disabled_event.wait()
            if stop_event.is_set():
                return
            if runtime.enabled or runtime.disabled_until is None:
                runtime.disabled_event = anyio.Event()
                continue
            await self._reenable_sink(runtime, stop_event)
            runtime.disabled_event = anyio.Event()
            if stop_event.is_set():
                return
            if runtime.enabled:
                tg.start_soon(self._run_sink_task, runtime)

    async def _dispatch_outputs(self) -> None:
        """Dispatch output events to all sinks via per-sink bounded queues.

        Each sink gets a dedicated long-lived task that reads from its own
        bounded queue (_SINK_QUEUE_SIZE items). This ensures:
        1. Strict per-sink ordering (events processed sequentially per sink)
        2. Slow sinks don't block fast sinks until their buffer fills
        3. Backpressure: engine records failures when any sink queue is full

        Assumes run() has validated that channels are initialized.
        Errors in individual sinks are logged but don't stop event dispatch.
        Sets _dispatch_complete when finished draining events.
        """
        assert self._output_recv is not None  # Validated by run()
        stop_event = anyio.Event()
        try:
            async with anyio.create_task_group() as tg:
                sink_runtimes: list[_SinkRuntime] = []
                for sink in self._sinks:
                    send, recv = anyio.create_memory_object_stream[OutputEvent](_SINK_QUEUE_SIZE)
                    runtime = _SinkRuntime(
                        sink=sink,
                        sink_id=type(sink).__name__,
                        send=send,
                        recv=recv,
                        backoff_s=_SINK_BACKOFF_BASE_S,
                    )
                    sink_runtimes.append(runtime)
                    tg.start_soon(self._run_sink_task, runtime)
                    tg.start_soon(self._supervise_sink_reenable, runtime, tg, stop_event)

                self._sink_runtimes = sink_runtimes

                async for event in self._output_recv:
                    for runtime in sink_runtimes:
                        if not runtime.enabled:
                            continue
                        try:
                            runtime.send.send_nowait(event)
                        except anyio.WouldBlock:
                            await self._record_sink_failure(runtime, reason="queue_full")
                        except anyio.ClosedResourceError:
                            continue

                grace_deadline = anyio.current_time() + _SINK_SHUTDOWN_GRACE_S
                if any(
                    not runtime.enabled
                    and runtime.disabled_until is not None
                    and runtime.disabled_until <= grace_deadline
                    for runtime in sink_runtimes
                ):
                    while any(not runtime.enabled for runtime in sink_runtimes):
                        if anyio.current_time() >= grace_deadline:
                            break
                        await anyio.sleep(0.01)

                stop_event.set()
                for runtime in sink_runtimes:
                    runtime.disabled_event.set()
                # Close all send channels when output stream ends
                for runtime in sink_runtimes:
                    if runtime.enabled:
                        await runtime.send.aclose()
        finally:
            self._sink_runtimes = None
            self._dispatch_complete.set()

    async def _run_sink_task(self, runtime: _SinkRuntime) -> None:
        """Process events for a single sink from its dedicated queue.

        Runs until the send side is closed. Errors in the sink are logged
        but don't stop processing subsequent events.
        """
        async for event in runtime.recv:
            if not runtime.enabled:
                continue
            try:
                with anyio.fail_after(_SINK_HANDLE_TIMEOUT_S):
                    await runtime.sink.handle(event)
            except TimeoutError:
                _logger.warning("Sink %s timed out handling event", runtime.sink)
                await self._record_sink_failure(runtime, reason="timeout")
            except Exception:
                _logger.exception("Error dispatching event to sink %s", runtime.sink)
                await self._record_sink_failure(runtime, reason="exception")

    async def _handle_input_event(self, event: InputEvent) -> None:
        """Process a single input event."""
        match event["type"]:
            case "run_requested":
                await self._handle_run_requested(event)
            case "cancel_requested":
                # An explicit cancel: the run's own stages do not replay with a queued restart
                self._cancelled_request = None
                await self._handle_cancel_requested()
            case "data_artifact_changed":
                await self._handle_data_artifact_changed(event)
            case "code_or_config_changed":
                await self._handle_code_or_config_changed(event)

    async def _handle_run_requested(
        self, event: RunRequested, *, recover_missing: bool = False
    ) -> None:
        """``_handle_waiting_request`` for ``event``: a run request from the input stream, a
        watched change's run (``_execute_affected_stages``) or the replay of a run a missing
        input stopped (``_handle_data_artifact_changed``, with ``recover_missing``)."""
        await self._handle_waiting_request(_WaitingRequest(event), recover_missing=recover_missing)

    async def _handle_waiting_request(
        self, waiting: _WaitingRequest, *, recover_missing: bool = False
    ) -> None:
        """Start, queue or refuse ``waiting``'s request (``_route_run_request``): a new request,
        or a replay of a request the engine held, which keeps where its id came from.

        A request that leaves its error mode to the session (``session_request``) takes the
        session's mode here, when the engine takes it, so a ``set_on_error`` accepted while the
        request waited in the input stream reaches it; a request with its own mode keeps it.
        Each request the engine keeps, queues, merges or runs carries a mode, which
        ``set_on_error`` rewrites while the request waits.

        A request that carries a reply stream (an RPC ``run`` with ``return_run_id``) is answered
        here, once, whichever path it took (``_answer_run_request``): with the id of the run it
        starts, of the queued run it joins or of the waiting request it merges with, with the
        pipeline error when the engine refuses it, or with its stages when a reload removed each
        of them. The engine keeps each request without its reply stream, so a replay answers
        nothing.

        A watched engine, the only one that reloads, first drops the stages the loaded pipeline
        no longer has (``_drop_removed_stages``): a reload can remove a stage after the server
        checked a ``run``, while the request waits in the input stream. The request then runs the
        stages left. With none left the engine starts no run: it drops the request, ends the id
        a reply named for it (``_end_unrun_request``), and answers a client that waits for an id
        with the request's stages. So no run reaches ``_orchestrate_execution`` with a stage the
        pipeline lacks, whose ``StageNotFoundError`` would end the engine. An engine with no
        file watcher never reloads, so it routes each request as it comes, and a run of a stage
        its pipeline never had fails with that error, as a one-shot caller expects.
        ``recover_missing`` is only set after a filesystem event was admitted as a
        missing-input recovery.
        """
        reply = waiting.request["reply"]
        request = waiting.request.copy()
        request["reply"] = None
        if request["on_error"] is None:
            request["on_error"] = self._session_on_error
        waiting = replace(waiting, request=request)
        kept = self._drop_removed_stages(waiting) if self._watches_filesystem() else waiting
        if kept is None:
            _logger.info(
                "Run request dropped: a reload removed each stage it names: %r", request["stages"]
            )
            await self._end_unrun_request(waiting)
            answer = RunReply(run_id=None, error=None, removed_stages=request["stages"])
        else:
            answer = await self._route_run_request(
                kept, wants_id=reply is not None, recover_missing=recover_missing
            )
        if reply is not None:
            assert answer is not None, "each path answers a request whose client waits"
            await _answer_run_request(reply, answer)

    async def _route_run_request(
        self, waiting: _WaitingRequest, *, wants_id: bool, recover_missing: bool
    ) -> RunReply | None:
        """Start the run of ``waiting``'s request in a non-blocking execution task, queue it or
        refuse it, and return its answer: the pipeline error when the engine refuses it, else the
        id of the run it starts or, when its client waits for an id (``wants_id``), of the queued
        run it joins. A queued request whose client does not wait gets None. The request carries
        no reply stream.

        If already running, coalesces into a restart: cancels the current run and queues the new
        event, replayed once that run ends. Queued requests with the same options
        (``_same_options``) merge into one replay, which the cancelled run's request joins;
        requests whose options differ run one after another, the oldest first. The cancelled
        run's request, merged or alone, goes after each waiting request whose id carries an
        earlier second than the id it runs under (``_queue_cancelled_request``), else first.
        When a reload was deferred to that run's end, its re-run runs first, with the queued
        restart of its options folded in, and the others replay after it. While a run is
        cancelling or a reload holds runs, the event joins the queue. An explicit cancel,
        before or after, keeps the cancelled run's stages out of the replay.

        Only a request whose client waits for an id gets its id when it is queued
        (``_name_queued``), as does the request of a run a restart cancels, whose id is made
        before the restart's; every other request gets its id when its run starts, and a run's
        id names no later run.
        """
        if self._runs_held:
            index = self._queue_restart(waiting)
            return (
                RunReply(run_id=self._name_queued(index), error=None, removed_stages=None)
                if wants_id
                else None
            )

        if self._pipeline_error is not None:
            missing = self._missing_dependency_run
            if missing is None or not recover_missing:
                _logger.debug("Pipeline invalid - ignoring run request until it is fixed")
                return RunReply(run_id=None, error=self._pipeline_error, removed_stages=None)
            waiting = _merge_run_requests(_WaitingRequest(missing.request), waiting)

        if self._run_state == _RunState.RUNNING:
            # Coalesce: hold the cancelled run's request apart, queued only at replay, under an
            # id made now, before the restart's, so its replay never sorts after the restart
            assert self._running_request is not None
            cancelled = self._running_request.copy()
            cancelled["run_id"] = run_history.generate_run_id()
            self._cancelled_request = _WaitingRequest(cancelled, made_for_cancelled_run=True)
            index = self._queue_restart(waiting)
            answer = (
                RunReply(run_id=self._name_queued(index), error=None, removed_stages=None)
                if wants_id
                else None
            )
            await self._handle_cancel_requested()
            return answer

        if self._run_state == _RunState.CANCELLING:
            # Wait for the stopping run and join the restarts queued behind it
            index = self._queue_restart(waiting)
            return (
                RunReply(run_id=self._name_queued(index), error=None, removed_stages=None)
                if wants_id
                else None
            )

        self._queue_cancelled_request()
        pending = self._take_queued(waiting)
        if pending is not None:
            # A reload's re-run or a missing-input recovery takes the first waiting request of
            # its options too, wherever that request is in the queue.
            kept = self._drop_removed_stages(pending)
            if kept is None:
                await self._end_unrun_request(pending)
            else:
                waiting = _merge_run_requests(kept, waiting)

        # The run spends its id: the copy kept for a replay (a restart's cancel, a missing
        # input) has none
        run_id = waiting.request["run_id"] or run_history.generate_run_id()
        running = waiting.request.copy()
        running["run_id"] = None
        self._run_state = _RunState.RUNNING
        self._running_request = running
        self._latest_request = running

        # Clear cancel event before starting new execution
        self._cancel_event = anyio.Event()  # Reset by creating new event

        # Reset stage indices for this run
        self._stage_indices.clear()

        # Set run_id before ACTIVE event so it's stamped on all run events
        self._current_run_id = run_id

        # Emit state transition: IDLE -> ACTIVE
        self._state = EngineState.ACTIVE
        await self.emit(EngineStateChanged(type="engine_state_changed", state=EngineState.ACTIVE))

        assert self._run_task_group is not None
        self._run_task_group.start_soon(self._run_execution_task, running)
        return RunReply(run_id=run_id, error=None, removed_stages=None)

    async def _run_execution_task(self, event: RunRequested) -> None:
        """Execute a run in a background task within the run task group.

        Handles ACTIVE→IDLE transitions, restart coalescing, and deferred reloads. The run
        holds a state-directory record unless an invocation already holds one. It starts with
        the directories the pipeline resolved when it loaded, which its stages' locks are
        recorded in, so a library caller's run keeps its locks, its run manifest and every
        cache entry it produces in one directory, whatever a stage of the run, or the caller
        since the load, writes to ``core.state_dir``.
        """
        try:
            on_error = event["on_error"]
            assert on_error is not None, "_handle_waiting_request gives each request a mode"
            pipeline_state_dirs = (
                None if self._pipeline is None else self._pipeline.resolved_state_dirs
            )
            with state_dir_mod.entry_invocation(pipeline_state_dirs):
                self._require_pipeline()

                await self._orchestrate_execution(
                    stages=event["stages"],
                    force=event["force"],
                    single_stage=event["single_stage"],
                    parallel=event["parallel"],
                    max_workers=event["max_workers"],
                    resource_capacity=event["resource_capacity"],
                    no_commit=event["no_commit"],
                    on_error=on_error,
                    cache_dir=event["cache_dir"],
                    allow_uncached_incremental=event["allow_uncached_incremental"],
                    checkout_missing=event["checkout_missing"],
                    remote_run_cache=event["remote_run_cache"],
                    push=event["push"],
                )
        except exceptions.HiddenDependencyError as exc:
            if self._exit_on_completion:
                raise
            _logger.error("%s", exc)
        finally:
            self._running_request = None
            replays = (
                self._reload_pending is not None
                or bool(self._restart_pending)
                or self._cancelled_request is not None
            )
            # The run's state and its id are cleared together, with no yield between. A run
            # that starts at a later yield uses its own id, which this end neither stamps on its
            # ``idle`` nor clears. The ``idle`` carries the ended run's id when nothing waits to
            # replay, and none when something does.
            # ``_emit_idle`` takes a free ``_emit_lock`` without yielding (``fast_acquire``) and
            # queues for a held one in order, so the ``idle`` goes out before a new run's
            # ``active``. Its sends yield, and so does the condition's entry, which comes after
            # the ``idle``.
            ended = "" if replays else (self._current_run_id or "")
            self._run_state = _RunState.IDLE
            self._state = EngineState.IDLE
            self._current_run_id = None

            # With nothing waiting this replays nothing and does not yield, so no run can start
            # before this run's ``idle``.
            # Process deferred reload before restart (reload may change stage list)
            reload_pending = self._reload_pending
            if reload_pending is not None:
                self._reload_pending = None
                reload_paths = sorted(reload_pending)
                # Its batches' data files were handled as data changes when they arrived
                await self._handle_code_or_config_changed(
                    CodeOrConfigChanged(
                        type="code_or_config_changed", paths=reload_paths, data_paths=[]
                    )
                )
            await self._replay_restarts()

            if self._is_idle():
                await self._emit_idle(ended)
                async with self._idle_condition:
                    self._idle_condition.notify_all()

    def _queue_restart(self, request: _WaitingRequest) -> int:
        """Queue ``request`` to replay once the runs before it end, merged into the first queued
        request it joins (``_joins``), if there is one. Returns the index in the queue of the
        request it ends in, which ``_name_queued`` names for a request whose client waits for an
        id."""
        for index, queued in enumerate(self._restart_pending):
            if _joins(queued, request):
                self._restart_pending[index] = _merge_run_requests(queued, request)
                return index
        self._restart_pending.append(request)
        return len(self._restart_pending) - 1

    def _name_queued(self, index: int) -> str:
        """The id of the queued request at ``index`` (``_queue_restart``), for a request whose
        client waits for its id and that ended in it: that request's id when a reply named it
        already, else a new id, which the queued request takes."""
        queued = self._restart_pending[index]
        run_id = queued.named_id
        if run_id is not None:
            return run_id
        run_id = run_history.generate_run_id()
        named = queued.request.copy()
        named["run_id"] = run_id
        self._restart_pending[index] = _WaitingRequest(named)
        return run_id

    def _take_queued(self, request: _WaitingRequest) -> _WaitingRequest | None:
        """Remove and return the first queued request that ``request`` joins (``_joins``), if
        there is one."""
        for index, queued in enumerate(self._restart_pending):
            if _joins(queued, request):
                return self._restart_pending.pop(index)
        return None

    def _queue_cancelled_request(self) -> None:
        """Queue the cancelled run's request to replay, merged with the first queued request it
        joins (``_joins``), if there is one. It goes right after the last waiting request whose
        id, a reply's or another cancelled run's, carries an earlier second than the id it runs
        under, or first when none does. So a request that waits under an id starts no later than
        one that waits under a later id, unless one of two things happens. A run that starts
        while requests wait takes the first waiting request of its options with it, wherever that
        request sits, and runs under its id (``_take_queued`` in ``_route_run_request``): a
        reload's re-run or a missing-input recovery. Or a library caller's request with
        options of its own waits: a ``set_on_error`` can give it the session's options, or it can
        carry a reply stream of its own, and a request whose client waits for an id can then join
        a waiting request that no reply named at that request's earlier place, under a new id
        (``_queue_restart``, ``_name_queued``). A waiting request with no id gets its id when its
        run starts, so it can start before a request that waits under an earlier id. A run is
        cancelled only for a restart, so its request replays at the run's end
        (``_run_execution_task``) even when a reload removed every stage of the restarts that
        cancelled it. Its own id, which no reply named, needs no end when a reload empties it.

        The cancelled run's request is held apart until now so an explicit cancel made after the
        restart was queued can still drop it. A deferred reload can remove its stages before it
        is queued here. Both it and its merge with a queued request lose the stages the loaded
        pipeline no longer has, so none of those stages reaches a run.
        """
        cancelled = self._cancelled_request
        self._cancelled_request = None
        if cancelled is None:
            return
        cancelled = self._drop_removed_stages(cancelled)
        if cancelled is None:
            return
        queued = self._take_queued(cancelled)
        request = cancelled
        if queued is not None:
            merged = self._drop_removed_stages(_merge_run_requests(cancelled, queued))
            assert merged is not None, "the cancelled run's request keeps a stage"
            request = merged
        position = 0
        for index, waiting in enumerate(self._restart_pending):
            if _made_in_an_earlier_second(waiting.request["run_id"], request.request["run_id"]):
                position = index + 1
        self._restart_pending.insert(position, request)

    async def _replay_restarts(self) -> None:
        """Replay the first request that waits when no run runs, after the cancelled run's
        request is queued (``_queue_cancelled_request``); the others wait for the replay to end.
        While the pipeline is invalid (a missing input, a rejected reload) they wait for the run
        or reload that fixes it."""
        if self._run_state == _RunState.IDLE and self._pipeline_error is None:
            self._queue_cancelled_request()
            if self._restart_pending:
                await self._handle_waiting_request(self._restart_pending.pop(0))

    async def _drop_removed_stages_from_queue(self) -> None:
        """Take the stages a reload removed out of every request queued to replay; drop a
        request left with none, and end the id a reply named for it (``_end_unrun_request``).
        The queue changes before the first await, so requests taken while emptied ids end see
        only the retained requests. The cancelled run's request stays apart, so an explicit
        cancel can still drop it, and loses them when it is queued
        (``_queue_cancelled_request``)."""
        kept_requests = list[_WaitingRequest]()
        emptied = list[_WaitingRequest]()
        for request in self._restart_pending:
            kept = self._drop_removed_stages(request)
            if kept is None:
                emptied.append(request)
            else:
                kept_requests.append(kept)
        self._restart_pending = kept_requests
        for request in emptied:
            await self._end_unrun_request(request)

    async def _end_unrun_request(self, request: _WaitingRequest) -> None:
        """End a request dropped before its run started because a reload removed every stage it
        names. An id a reply named gets ``engine_state_changed`` with state ``active``, then
        with state ``idle``, both carrying the id. No stage event and no other
        ``engine_state_changed`` event comes between them (``_send_run_end``), so a client that
        waits on it sees its end.
        A library request carrying its own id can reach here while a run is in progress
        (``_handle_waiting_request``). Its end waits for the next ``idle`` or for the engine's
        end (``_held_run_ends``), so a client waiting on the running run sees that run's end
        first. While no run is in progress the end goes out at once.
        The engine's own state and run stay as they are. An id no reply named (a cancelled run's
        request) or no id needs no end."""
        run_id = request.named_id
        if run_id is None:
            return
        if self._run_state != _RunState.IDLE:
            self._held_run_ends.append(run_id)
            return
        async with self._emit_lock:
            await self._send_run_end(run_id)

    def rerun_stages(self) -> RerunStages:
        """The stages the session's reload reruns (``_reload_and_rerun``), of the pipeline as a
        reload leaves it, every stage and template and no instance: every one, or a targeted
        session's targets, an instance target as given, and the stages of each ``pipeline.py``
        it names, that the pipeline still holds (``_current_targets``). Across all pipelines
        with keep-going, the stages a missing dependency breaks are left out, as the disk holds
        their inputs now (``engine.graph.get_runnable_stages``), unless that leaves none, when
        every stage stays, and so is each target whose stage is left out; any other run checks
        dependencies when it starts. The RPC ``explain`` of a session predicts the run of these
        (``run_prediction``)."""
        return self._rerun_scope().stages()

    def _rerun_scope(self) -> _RerunScope:
        """What names the stages the session's reload reruns (``rerun_stages``), read from the
        engine: the pipeline's stages and templates, no instance, whether the rerun checks their
        inputs, and the session's targets."""
        pipeline = self._require_pipeline()
        templates = pipeline.list_templates()
        instances = {name for template in templates for name in pipeline.instances_of(template)}
        all_stages = {
            name: info for name, info in self._get_graph_stages().items() if name not in instances
        }
        store = None
        if engine_graph.skips_missing_dependencies(
            all_pipelines=self._all_pipelines, on_error=self._session_on_error
        ):
            store = functools.partial(
                store_mod.WorkspaceStore,
                project_root=project.get_project_root(),
                pipeline_name=pipeline.name,
                input_bindings=pipeline.input_bindings,
            )
        if self._session_targets is None:
            return _RerunScope(all_stages, templates, store, None, [])
        targets = list(dict.fromkeys([*self._session_targets, *sorted(self._pipeline_file_stages)]))
        return _RerunScope(all_stages, templates, store, targets, self._current_targets(targets))

    def run_prediction(self) -> RunPrediction:
        """The run the RPC ``explain`` predicts (``engine.stage_queries``), as this engine's
        state names it: in a one-shot engine (``run(exit_on_completion=True)``, as ``pivot repro
        --tui`` runs one), the run it runs or ran, as it took it (``_latest_request``: that
        command's targets and options), in leave-out mode where that run's start is
        (``engine.graph.is_leave_out_mode``); else, and before such an engine takes its run, the
        session's rerun of the stages a reload reruns (``_rerun_scope``), with the session's run
        options and error mode. Either is a watch or serve session's run where this engine
        watches the filesystem, as each run it starts then is (``PredictedRunOptions.session_run``).
        It reads the state the event loop writes, so it runs there; ``RunPrediction.predicted``
        names the rerun's stages from the disk, off the loop."""
        watching = self._watches_filesystem()
        latest = self._latest_request
        if self._exit_on_completion and latest is not None:
            request = latest
            on_error = latest["on_error"]
            assert on_error is not None, "_handle_waiting_request gives each request a mode"
            leave_out = engine_graph.is_leave_out_mode(
                all_pipelines=self._all_pipelines, on_error=on_error, watching=watching
            )
            rerun = None
        else:
            request = self.session_request(None, force=False, reason="explain")
            request["on_error"] = self._session_on_error
            leave_out = False
            rerun = self._rerun_scope()
        options = start_mod.PredictedRunOptions(
            no_commit=request["no_commit"],
            leave_out=leave_out,
            checkout_missing=request["checkout_missing"],
            allow_uncached_incremental=request["allow_uncached_incremental"],
            session_run=watching,
        )
        return RunPrediction(request, options, rerun)

    def _current_targets(self, names: list[str]) -> list[str]:
        """The names of ``names`` the loaded pipeline still holds, in their order.

        A stage stays, and so does a template (``Pipeline.map``) the pipeline holds and an
        instance of one, which the run reaches through its template.
        """
        pipeline = self._require_pipeline()
        templates = pipeline.list_templates()
        current = {*pipeline.list_stages(), *templates}
        return [
            name
            for name in names
            if name in current or registry.template_of(name, templates) is not None
        ]

    def _drop_removed_stages(self, waiting: _WaitingRequest) -> _WaitingRequest | None:
        """``waiting`` without stages a reload removed since it was made; None if none remain
        (``_current_targets``). No list and an empty list both mean every stage, so such a
        request keeps all; an empty list left after the drop would mean every stage too, so a
        request that named stages and is left with none is dropped. Where its id came from stays
        unchanged.
        """
        request = waiting.request
        if not request["stages"]:
            return waiting
        stages = self._current_targets(request["stages"])
        if not stages:
            return None
        kept = request.copy()
        kept["stages"] = stages
        return replace(waiting, request=kept)

    def _has_pending_work(self) -> bool:
        """A deferred reload, or requests waiting to replay while the pipeline is valid; those a
        missing input holds wait for the run that finds it."""
        return (
            bool(self._restart_pending) and self._pipeline_error is None
        ) or self._reload_pending is not None

    def _is_idle(self) -> bool:
        """Check if engine is idle (no pending work)."""
        return self._run_state == _RunState.IDLE and not self._has_pending_work()

    async def _wait_for_idle(self) -> None:
        async with self._idle_condition:
            while not self._is_idle():
                await self._idle_condition.wait()

    async def _receive_input_or_idle(self, *, wait_for_idle: bool) -> tuple[str, InputEvent | None]:
        if self._input_recv is None:
            raise RuntimeError("Input channel not initialized")
        input_recv = self._input_recv

        kind = "event"
        event: InputEvent | None = None

        async with anyio.create_task_group() as tg:

            async def _recv() -> None:
                nonlocal kind, event
                try:
                    event = await input_recv.receive()
                    kind = "event"
                except anyio.EndOfStream:
                    kind = "eos"
                finally:
                    tg.cancel_scope.cancel()

            async def _idle() -> None:
                nonlocal kind
                await self._wait_for_idle()
                kind = "idle"
                tg.cancel_scope.cancel()

            tg.start_soon(_recv)
            if wait_for_idle:
                tg.start_soon(_idle)

        return kind, event

    # =========================================================================
    # Pipeline Access
    # =========================================================================

    def _require_pipeline(self) -> registry.PipelineLike:
        """Get the pipeline, raising RuntimeError if not set."""
        if self._pipeline is None:
            raise RuntimeError(
                "Engine requires a Pipeline. Pass pipeline= to Engine() constructor."
            )
        return self._pipeline

    def _list_stages(self) -> list[str]:
        """List registered stage names from pipeline."""
        return self._require_pipeline().list_stages()

    def _get_stage(self, name: str) -> RegistryStageInfo:
        """Get stage info from pipeline."""
        return self._require_pipeline().get_stage(name)

    def _get_all_stages(self) -> dict[str, RegistryStageInfo]:
        """Get all stages as a dict from pipeline."""
        pipeline = self._require_pipeline()
        return {name: pipeline.get_stage(name) for name in pipeline.list_stages()}

    def _get_graph_stages(self) -> dict[str, RegistryStageInfo]:
        """Every stage and every template (``Pipeline.map``), as a run's graph holds them."""
        pipeline = self._require_pipeline()
        return {
            **self._get_all_stages(),
            **{name: pipeline.get_template(name)["info"] for name in pipeline.list_templates()},
        }

    # =========================================================================
    # Stage State Management
    # =========================================================================

    async def _set_stage_state(self, stage: str, new_state: StageExecutionState) -> None:
        """Update stage execution state and emit event."""
        old_state, changed = self._scheduler.set_state(stage, new_state)
        if not changed:
            return

        await self.emit(
            StageStateChanged(
                type="stage_state_changed",
                stage=stage,
                state=new_state,
                previous_state=old_state,
            )
        )

    def _get_stage_state(self, stage: str) -> StageExecutionState:
        """Get current execution state for a stage."""
        return self._scheduler.get_state(stage)

    def _get_stage_index(self, stage_name: str) -> tuple[int, int]:
        """Get (1-based index, total count) for a stage. A template (``Pipeline.map``) is a node
        of the schedule but no stage: it counts in neither, and its own index is 0."""
        templates = self._map_run.templates if self._map_run is not None else set[str]()
        stage_keys = [name for name in self._scheduler.stage_states if name not in templates]
        total_stages = len(stage_keys)
        if stage_name in templates:
            return 0, total_stages
        try:
            stage_index = stage_keys.index(stage_name) + 1
        except ValueError:
            _logger.warning("Stage %s not found in stage_states during index lookup", stage_name)
            return 0, total_stages
        return stage_index, total_stages

    # =========================================================================
    # Execution Orchestration
    # =========================================================================

    async def _orchestrate_execution(
        self,
        stages: list[str] | None,
        force: bool,
        single_stage: bool,
        parallel: bool,
        max_workers: int | None,
        resource_capacity: dict[str, int],
        no_commit: bool,
        on_error: OnError,
        cache_dir: pathlib.Path | None,
        allow_uncached_incremental: bool = False,
        checkout_missing: bool = False,
        remote_run_cache: run_cache.RemoteRef | None = None,
        push: run_cache.RemoteRef | None = None,
    ) -> dict[str, executor_core.ExecutionSummary]:
        """Orchestrate parallel stage execution with the async event loop. Each ready stage is
        settled in the coordinator (``settle.settle_stage``), whose decision reads its run-cache
        row from ``remote_run_cache`` (None: none) when it has no lock that matches and no local
        row, until a settle finds that remote unreachable; only a stage that must run goes to a
        worker. Each stage the run finishes is pushed to ``push`` (None: none) as soon as its
        writes are applied, and the run waits for its pushes before it writes its history."""
        import datetime

        self._left_out_targets = dict[str, exceptions.DependencyNotFoundError]()
        self._push_outcomes = dict[str, run_cache.RowPush]()

        # Record start time for run history
        started_at = datetime.datetime.now(datetime.UTC).isoformat()

        if cache_dir is None:
            cache_dir = config.locate_cache_dir()
        project_root = project.get_project_root()
        pipeline = self._pipeline
        if pipeline is None:
            raise exceptions.PipelineNotFoundError("No active pipeline registered.")
        # Each run expands its templates afresh (Pipeline.map): no expansion, no key a run read
        # and no failed expansion is kept from a run to the next, so the stages are the
        # pipeline's own until a producer is current. The start removes every instance
        # (``start.plan``), so it waits for a thread reading the registry
        await self._wait_for_registry_readers()
        # Locks an earlier run in this record wrote are ordered by the run records again
        lock.clear_locks_written()
        self._expansion_keys.clear()
        self._expansion_failures.clear()

        inputs_met = False

        def _inputs_met() -> None:
            nonlocal inputs_met
            inputs_met = True

        async def _end_the_wait_for_inputs() -> None:
            # The inputs the waiting run lacked are there: it runs; keep-going may still skip
            # broken stages
            if inputs_met and self._missing_dependency_run is not None:
                self._missing_dependency_run = None
                self._pipeline_error = None
                await self._emit_pipeline_error(None)

        # The checks before any stage, which each prediction of this run makes read-only. A
        # watch or serve session invalidates its pipeline where the state it loaded no longer
        # matches (it reloads, `_reload_and_rerun`), where an input is missing (it replays the
        # run when one appears, `_handle_waiting_request`) and where a resource request or
        # params.yaml refuses (an edit the watcher has not reported yet).
        try:
            started = start_mod.plan(
                pipeline,
                stages,
                single_stage=single_stage,
                force=force,
                on_error=on_error,
                all_pipelines=self._all_pipelines,
                allow_uncached_incremental=allow_uncached_incremental,
                checkout_missing=checkout_missing,
                resource_capacity=resource_capacity,
                cpu_capacity=executor_core.configured_worker_count(max_workers) if parallel else 1,
                cache_dir=cache_dir,
                writes=True,
                watching=self._watches_filesystem(),
                fingerprinting=self._fingerprinting,
                awaiting_inputs=self._missing_dependency_run is not None,
                on_inputs_met=_inputs_met,
                no_commit=no_commit,
            )
        except start_mod.StartInvalid as invalid:
            await _end_the_wait_for_inputs()
            if invalid.dep_errors is not None:
                if self._running_request is None:
                    raise RuntimeError(
                        "A watch run stopped by a missing input has no run request"
                    ) from invalid
                input_paths = frozenset(
                    err.input_path for err in invalid.dep_errors if err.input_path is not None
                )
                self._missing_dependency_run = _MissingDependencyRun(
                    request=self._running_request,
                    input_paths=input_paths,
                    resolved_input_paths=frozenset(
                        pathlib.Path(os.path.realpath(path)) for path in input_paths
                    ),
                )
            await self._invalidate_pipeline([invalid.message])
            return {}
        except BaseException:
            await _end_the_wait_for_inputs()
            raise
        await _end_the_wait_for_inputs()
        # The start made the state directory and its database (``state.open_state_database``)
        default_state_dir = config.locate_state_dir()

        self._left_out_targets = started.left_out_targets
        self._graph = started.graph
        targets = started.targets
        execution_order = started.execution_order
        if not execution_order:
            return {}
        templates = pipeline.list_templates()
        run_templates = started.run_templates
        stage_order = started.stage_order
        all_stages = {name: info for name, info in started.stages.items() if name not in templates}
        store = started.store
        capacities = started.capacities
        stage_resources = started.stage_resources

        # The pool never needs more workers than stages that can run at once, but the cpu
        # resource capacity is the configured worker count, whatever this run schedules. A run
        # that expands templates adds stages whose number it cannot know yet, and a pool cannot
        # grow mid-run, so it may hold the configured count; workers still start as stages need
        # them (executor_core.submit).
        cpu_capacity = executor_core.configured_worker_count(max_workers) if parallel else 1
        effective_max_workers = (
            1
            if not parallel
            else cpu_capacity
            if run_templates
            else engine_graph.get_width(started.stage_dag, stage_order, limit=cpu_capacity)
        )
        overrides = started.overrides
        checkout_modes = config.get_checkout_mode_order()
        self._current_overrides = overrides

        # Get project paths for worker info.
        project_root = project.get_project_root()
        run_id = self._current_run_id or run_history.generate_run_id()
        self._current_run_id = run_id  # May already be set by _route_run_request

        # Initialize orchestration state after every stage request has been validated.
        await self._initialize_orchestration(
            execution_order,
            effective_max_workers,
            stage_resources=stage_resources,
            resource_capacity=capacities,
            templates=run_templates,
        )

        # Each ready stage is settled in the coordinator (``_settle_and_dispatch``); the worker
        # pool starts the first time a settle sends a stage to run (``_ensure_worker_pool``), so a
        # run whose every stage is cached starts none.

        # Track results, start times, and actual durations
        results: dict[str, executor_core.ExecutionSummary] = {}
        stage_start_times: dict[str, float] = {}
        stage_durations: dict[str, float] = {}
        # This run's trial pickles of the modules sent with its stages (`PickleTrials`)
        pickle_trials: executor_core.PickleTrials = {}
        # The state database of each state directory the run's settles read and its results write
        state_dbs = decision_inputs.StateDBs()

        # The lock and listing files as they stand before this run, so the run names each one
        # it writes that git ignores, whatever path wrote it (a run, a run-cache restore).
        committed_before = self._committed_files(stage_order, all_stages, project_root)
        self._map_run = (
            _MapRun(
                templates=set(run_templates),
                keys=self._expansion_keys,
                checks=started.checks,
                stage_order=stage_order,
                all_stages=all_stages,
                committed_before=committed_before,
                capacities=capacities,
                store=store,
                cache_dir=cache_dir,
                default_state_dir=default_state_dir,
                project_root=project_root,
                no_commit=no_commit,
                fail_fast=on_error == OnError.FAIL,
            )
            if run_templates
            else None
        )
        self._run_remote_run_cache = remote_run_cache
        run_push = await self._start_pushes(push, cache_dir, no_commit=no_commit)
        self._run_push = run_push
        # This run settles anew: no stage settles, ahead or in its turn, or holds artifact locks
        # yet, no wait of the main loop is in progress, no settle found the remote unreachable,
        # the run has not stopped, and no start of the pool was refused
        self._settling.clear()
        self._ahead.clear()
        self._held_artifact_locks.clear()
        self._unsaved_file_hashes.clear()
        self._wake = None
        self._start_again = False
        self._pool_refusal = None
        self._remote_unreachable = threading.Event()
        self._settle_stop = threading.Event()
        store_spec = store_mod.StoreSpec(
            cache_dir=str(cache_dir / "files"),
            project_root=str(project_root),
            pipeline_name=pipeline.name,
            input_bindings=pipeline.input_bindings,
            checkout_modes=checkout_modes,
        )

        try:
            # The run remembers the directories it makes from here on (``config.make_dirs``),
            # none of an earlier run's: inside the try, so that however the run ends, its finally
            # stops that (``config.stop_remembering_made_dirs``)
            config.forget_made_dirs()
            # The run's task group holds every settle task, the reads of output summaries and
            # the workers' output drain. The main loop runs while a stage settles, ahead of its
            # start or in its turn, runs, or a start pass is under way: a settle ahead under way
            # when fail-fast lands still ends before the run's stop flag is set, as it decides. A
            # cancellation of the group sets the run's stop flag (``_stop_when_cancelled``).
            async with _run_task_group() as tasks:
                scope = _RunScope(
                    tasks=tasks,
                    cache_dir=cache_dir,
                    overrides=overrides,
                    store_spec=store_spec,
                    force=force,
                    no_commit=no_commit,
                    on_error=on_error,
                    run_id=run_id,
                    project_root=project_root,
                    state_dir=default_state_dir,
                    pickle_trials=pickle_trials,
                    asker=undeclared.asker(
                        project_root, store_mod.store_from_spec(store_spec), pipeline
                    ),
                    settle_limiter=anyio.CapacityLimiter(self._effective_max_workers),
                    results=results,
                    start_times=stage_start_times,
                    durations=stage_durations,
                    state_dbs=state_dbs,
                )
                self._run_scope = scope
                run_over = anyio.Event()
                tasks.start_soon(self._stop_when_cancelled, run_over)
                try:
                    # The instances a stage of the run keeps from when it was mapped go before any
                    # stage starts (none where the run commits nothing, ``start.plan``)
                    if started.old_instances:
                        removed = await anyio.to_thread.run_sync(
                            lambda: _remove_old_instances(
                                started.old_instances,
                                all_stages,
                                store=store,
                                project_root=project_root,
                                files_dir=cache_dir / "files",
                                default_state_dir=default_state_dir,
                                stop=self._settle_stop,
                            )
                        )
                        for stage, instances in removed.items():
                            await self.emit(
                                InstancesRemoved(
                                    type="instances_removed", stage=stage, removed=instances
                                )
                            )
                    await self._start_ready_stages(scope)
                    while (
                        self._futures or self._settling or self._ahead or self._start_lock.locked()
                    ):
                        if (
                            self._futures
                            and self._worker_pool is not None
                            and self._worker_pool.in_run
                        ):
                            self._worker_pool.run_due_keepalives()
                        for future in await self._wait_for_progress():
                            await self._collect(future, scope)

                        # Check error mode
                        if on_error == OnError.FAIL:
                            await self._apply_fail_fast(results, run_id)

                        # Start more stages if slots available
                        await self._start_ready_stages(scope)

                    # Diagnostic: log stages not in results after main loop
                    missing_by_state: dict[str, list[str]] = {}
                    for name, state in self._scheduler.stage_states.items():
                        if name not in results:
                            missing_by_state.setdefault(state.name, []).append(name)
                    if missing_by_state:
                        for state_name, names in missing_by_state.items():
                            _logger.debug(
                                "Stages not in results (state=%s): %s",
                                state_name,
                                names[:10] if len(names) > 10 else names,
                            )

                    # Handle any blocked stages not yet processed
                    for name, state in self._scheduler.stage_states.items():
                        if state == StageExecutionState.BLOCKED and name not in results:
                            failed_upstream = _failed_upstream(
                                self._graph, name, results
                            ) or _first_failed(results)
                            await self._emit_terminal_stage(
                                name,
                                StageStatus.BLOCKED,
                                f"upstream '{failed_upstream}' failed",
                                results,
                                run_id=run_id,
                            )
                finally:
                    # The task group waits for each settle task, and a settle's thread may wait
                    # for an artifact lock or a remote row with no end: a run that ends cancelled
                    # or on an error stops it first. A run that ends otherwise has no settle left.
                    self._settle_stop.set()
                    run_over.set()
                    # The shutdown event and the sentinel tell the output drain to stop once the
                    # queue is idle; the sentinel wakes a waiting read. Cancellation abandons only
                    # its blocking read.
                    if scope.drain is not None:
                        output_queue, shutdown_event = scope.drain
                        shutdown_event.set()
                        try:
                            output_queue.put_nowait(None)
                        except (OSError, queue.Full, BrokenPipeError) as exc:
                            _logger.debug(
                                "Sentinel send failed (will rely on shutdown_event): %s", exc
                            )

            if self._cancel_event.is_set():
                await self._finalize_cancelled_stages(results, run_id)
        finally:
            # Let go of every artifact lock a stage still holds, close StateDBs, then release
            # this run's output queue after its drain exits. A worker writes under the locks its
            # settle took (``artifact_locks_held``), so a run that ends with a stage still running
            # (its task group cancelled, as a serve stop or a TUI quit does) stops its workers
            # first: no worker writes once its locks are let go.
            with anyio.CancelScope(shield=True):
                if self._worker_pool is not None and any(
                    not future.done() for future in self._futures
                ):
                    try:
                        await anyio.to_thread.run_sync(self._worker_pool.hard_cancel)
                    except OSError as exc:
                        _logger.debug("Stopping the workers failed (may already be dead): %s", exc)
                if self._unsaved_file_hashes:
                    await anyio.to_thread.run_sync(self._save_unsaved_file_hashes)
                for handle in self._held_artifact_locks.values():
                    handle.release()
                self._held_artifact_locks.clear()
                state_dbs.close()

            self._run_scope = None
            if self._worker_pool is not None and self._worker_pool.in_run:
                self._worker_pool.end_run()
            self._map_run = None
            self._run_remote_run_cache = None
            self._run_push = None
            if run_push is not None:
                # No push starts after this; those running go on
                run_push.stop.set()
            try:
                # A push must read the run's current lock before its per-run record is cleared.
                if run_push is not None:
                    await run_push.finished.wait()
            finally:
                lock.clear_locks_written()
                config.stop_remembering_made_dirs()

        # A one-shot command reports a refused start of the pool once, as its Error, with no
        # stage line, once every settle has ended (``_meet_pool_refusal``).
        refusal = self._pool_refusal
        if refusal is not None and self._exit_on_completion:
            raise refusal

        # Write run history after execution completes. The record's order holds each instance
        # the run added (stage_order grows with every expansion), and no template; its targets
        # are the run's as given.
        ended_at = datetime.datetime.now(datetime.UTC).isoformat()
        targeted_stages = targets if targets else stage_order
        retention = config.get_run_history_retention()

        self._write_run_history(
            run_id=run_id,
            results=results,
            stage_durations=stage_durations,
            targeted_stages=targeted_stages,
            execution_order=stage_order,
            started_at=started_at,
            ended_at=ended_at,
            retention=retention,
            state_dir=default_state_dir,
        )
        self._warn_ignored_committed_files(committed_before, project_root)
        if refusal is not None:
            # A session's stages that needed a worker failed with the refusal; the session logs
            # it once (``_run_execution_task``)
            raise refusal
        return results

    def _wait_for_futures_snapshot(
        self, futures: Iterable[concurrent.futures.Future[Any]], timeout: float
    ) -> None:
        """Wait, on a worker thread, until one of ``futures`` is done or ``timeout`` ends. They
        are a copy of the stage futures, which the event loop changes meanwhile, and the wait's
        wake-up (``_wake``), so their results differ in type (``Any``)."""
        concurrent.futures.wait(
            futures,
            timeout=timeout,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )

    async def _apply_fail_fast(
        self, results: dict[str, executor_core.ExecutionSummary], run_id: str
    ) -> None:
        """Once a stage of the run has failed, start no stage (``OnError.FAIL``): block each
        one not started, a stage settled ahead to run among them (``_drop_ahead``), reporting the
        failure above it, or the first failure of the run. A stage whose settle ahead is under
        way stays ready, as a settle in its turn under way goes on: once it returns, the stage
        completes as such a settle does, or is blocked here (``_take_turn``)."""
        first_failed = next(
            (
                name
                for name, state in self._scheduler.stage_states.items()
                if state == StageExecutionState.COMPLETED
                and name in results
                and results[name]["status"] == StageStatus.FAILED
            ),
            None,
        )
        if first_failed is None:
            return
        blocked = self._scheduler.apply_fail_fast(
            keep={name for name, ahead in self._ahead.items() if ahead.settling}
        )
        self._drop_ahead()
        for name, old_state in blocked:
            await self.emit(
                StageStateChanged(
                    type="stage_state_changed",
                    stage=name,
                    state=StageExecutionState.BLOCKED,
                    previous_state=old_state,
                )
            )
        # Emit terminal events for blocked stages not yet in results
        for name, state in self._scheduler.stage_states.items():
            if state == StageExecutionState.BLOCKED and name not in results:
                failed_upstream = _failed_upstream(self._graph, name, results) or first_failed
                await self._emit_terminal_stage(
                    name,
                    StageStatus.BLOCKED,
                    f"upstream '{failed_upstream}' failed",
                    results,
                    run_id=run_id,
                )

    async def _drain_output_queue(
        self,
        output_queue: mp.Queue[OutputMessage],
        shutdown_event: threading.Event,
    ) -> None:
        """Drain worker messages in order until the stopped queue is idle.

        Only queue reads run in a worker thread. Forwarding belongs to this task, so no
        from-thread coroutine can outlive the run's task group during cancellation.
        """
        saw_shutdown = False
        while True:
            if shutdown_event.is_set():
                saw_shutdown = True

            try:
                msg = await anyio.to_thread.run_sync(
                    output_queue.get,
                    True,
                    0.2 if saw_shutdown else 1.0,
                    abandon_on_cancel=True,
                )
            except queue.Empty:
                if saw_shutdown:
                    break
                continue
            except (EOFError, OSError):
                break

            if msg is None:
                saw_shutdown = True
                continue

            if msg["kind"] == OutputMessageKind.STATE:
                if msg["state"] == "waiting_on_lock":
                    new_state = StageExecutionState.WAITING_ON_LOCK
                elif msg["state"] == "running":
                    new_state = StageExecutionState.RUNNING
                else:
                    continue
                # Late queue messages must not rewind a stage that has already completed.
                current = self._scheduler.get_state(msg["stage"])
                if current >= new_state:
                    continue
                await self._set_stage_state(msg["stage"], new_state)
                continue

            await self.emit(
                LogLine(
                    type="log_line",
                    stage=msg["stage"],
                    line=msg["line"],
                    is_stderr=msg["is_stderr"],
                ),
            )

    async def _initialize_orchestration(
        self,
        execution_order: list[str],
        max_workers: int,
        *,
        stage_resources: dict[str, dict[str, int]] | None = None,
        resource_capacity: dict[str, int] | None = None,
        templates: Collection[str] = (),
    ) -> None:
        """Initialize orchestration state for a new execution: the run's schedule, and the record
        of the run that ``active_stages`` reads from then on, with the run's ``templates``
        (``Pipeline.map``)."""
        self._futures.clear()
        self._deferred_events.clear()

        if stage_resources is None:
            stage_resources = {name: {"cpu": 1} for name in execution_order}
        if resource_capacity is None:
            resource_capacity = {"cpu": max_workers}
        self._scheduler.initialize(
            execution_order,
            self._graph,
            stage_resources=stage_resources,
            resource_capacity=resource_capacity,
        )
        # The scheduler holds this run's states from here on
        self._run_record = _RunRecord(run_id=self._current_run_id, templates=frozenset(templates))
        self._effective_max_workers = max_workers
        self._first_submission_workers = self._scheduler.resource_width(limit=max_workers)

        # Emit initial state events for all stages
        for stage_name, initial_state in self._scheduler.stage_states.items():
            await self.emit(
                StageStateChanged(
                    type="stage_state_changed",
                    stage=stage_name,
                    state=initial_state,
                    previous_state=StageExecutionState.PENDING,
                )
            )

    def _can_start_stage(self, stage_name: str) -> bool:
        """Check whether a ready stage has all requested resources available."""
        return self._scheduler.can_start(stage_name)

    async def _ensure_worker_pool(self) -> worker_pool_mod.WorkerPool | None:
        """This run's worker pool, begun the first time a settle sends a stage to run; None when
        its start was refused (``exceptions.HiddenDependencyError``). Its check of the
        children's imports runs off this event loop (``WorkerPool.start``).

        One start at a time (``_pool_lock``), so two settles that reach `run` together start one
        pool. The run's first refusal is kept before the lock is let go, and no start is tried
        again in the run. The first start that returns in the run starts the drain of the
        workers' output in the run's task group."""
        async with self._pool_lock:
            if self._pool_refusal is not None:
                return None
            if self._worker_pool is None:
                self._worker_pool = worker_pool_mod.WorkerPool()
            pool = self._worker_pool
            if not pool.in_run:
                try:
                    await pool.start(
                        max_workers=self._effective_max_workers,
                        loader_modules=registry.loader_modules(self._require_pipeline()),
                        idle_timeout_s=self._worker_idle_timeout_s,
                    )
                except exceptions.HiddenDependencyError as refusal:
                    self._pool_refusal = refusal
                    return None
            scope = self._run_scope
            if scope is not None and scope.drain is None:
                scope.drain = (pool.output_queue(), pool.shutdown_event())
                scope.tasks.start_soon(self._drain_output_queue, *scope.drain)
            return pool

    async def _cancel_unsubmitted(self, stage_name: str, scope: _RunScope) -> bool:
        """End ``stage_name``, settled to run but not submitted, as cancelled when this run
        starts no more stages: it was cancelled, or a stage failed under fail-fast
        (``_end_cancelled``)."""
        if not (self._cancel_event.is_set() or self._scheduler.stop_starting_new):
            return False
        await self._end_cancelled(stage_name, scope)
        return True

    async def _end_cancelled(self, stage_name: str, scope: _RunScope) -> None:
        """End ``stage_name``, which no worker took, as cancelled, with no decision. Its
        resources are released; the settle task lets its artifact locks go."""
        self._scheduler.release_resources(stage_name)
        await self._set_stage_state(stage_name, StageExecutionState.COMPLETED)
        await self._emit_terminal_stage(
            stage_name, StageStatus.CANCELLED, "cancelled", scope.results, run_id=scope.run_id
        )

    async def _start_ready_stages(self, scope: _RunScope) -> None:
        """Start the ready stages the worker count leaves room for, each settled in a task of its
        own (``_settle_and_dispatch``), and settle others ahead of their start while it is full
        (``_settle_ahead``). One pass runs at a time: a start asked for while a pass runs asks
        that pass to pass again, and the pass that runs passes again until a pass starts nothing
        and none was asked for."""
        if self._scheduler.stop_starting_new:
            return
        if self._start_lock.locked():
            self._start_again = True
            return
        async with self._start_lock:
            while True:
                self._start_again = False
                started = await self._start_ready_pass(scope)
                if not started and not self._start_again:
                    break

    async def _start_ready_pass(self, scope: _RunScope) -> int:
        """One pass over the ready stages (``Scheduler.ready_in_order``). It first starts each
        stage settled ahead whose leader's worker is free (``_start_followers``). It then starts
        each ready stage whose resources are free while the stages settling and running stay
        within the worker count: a stage settled ahead to run, whose leader still runs, goes to
        its worker (``_start_ahead_stage``), one whose settle ahead is under way is left to a
        later pass, and any other settles in a task of the run's task group. Once that count is
        full, it settles ready stages ahead of their start (``_settle_ahead``). A template adds
        its instances, which the pass reaches. Returns how many stages it started."""
        if self._scheduler.stop_starting_new or (
            self._pool_refusal is not None and self._exit_on_completion
        ):
            return 0
        started = await self._start_followers(scope)
        pipeline = self._require_pipeline()
        for stage_name in self._scheduler.ready_in_order():
            if self._cancel_event.is_set() or self._scheduler.stop_starting_new:
                break
            ahead = self._ahead.get(stage_name)
            # A settle ahead needs no place, and may wait long for an artifact lock: the place goes
            # to the next ready stage, and a pass after that settle returned starts its stage
            if ahead is not None and ahead.state is not _AheadState.SETTLED:
                continue
            # A stage settled ahead takes the place and the resources its leader lets go
            # (``_collect``): no other stage takes them before it starts
            if self._follower_waits():
                break
            # A full worker count admits nothing. The loop checks again before each stage, since
            # each stage the pass starts takes a place.
            if self._effective_max_workers - len(self._futures) - len(self._settling) <= 0:
                if ahead is not None:
                    continue
                leaders = self._free_leaders()
                if not leaders:
                    break
                self._settle_ahead(stage_name, leaders, pipeline, scope)
                continue
            if not self._can_start_stage(stage_name):
                continue
            # A place beside its leader's is free, and so are its resources, so it waits no longer.
            # Its settle named neither that leader nor a worker: what it decided holds here too.
            if ahead is not None:
                await self._start_ahead_stage(stage_name, ahead, scope)
                started += 1
                continue

            # A template starts no worker: it adds its instances, which this loop reaches.
            # One that fails under fail-fast stops this pass, as a failed stage stops the next.
            if self._map_run is not None and stage_name in self._map_run.templates:
                await self._expand_template(
                    stage_name, self._map_run, scope.results, scope.run_id, scope.decided_results()
                )
                # An expanded template has no result; a failed one has its failure
                if self._map_run.fail_fast and stage_name in scope.results:
                    await self._apply_fail_fast(scope.results, scope.run_id)
                    break
                continue

            # Reserve every resource, and count the stage as settling, before the first await
            self._scheduler.acquire_resources(stage_name)
            self._settling.add(stage_name)
            started += 1
            try:
                await self._set_stage_state(stage_name, StageExecutionState.PREPARING)
                request = self._settle_request(stage_name, pipeline, scope)
            except BaseException:
                self._settling.discard(stage_name)
                raise
            scope.start_times[stage_name] = time.perf_counter()
            scope.tasks.start_soon(self._settle_and_dispatch, stage_name, request, scope)
        return started

    def _settle_request(
        self, stage_name: str, pipeline: registry.PipelineLike, scope: _RunScope
    ) -> settle.SettleRequest:
        """What the settle of ``stage_name`` takes from its run (``settle.settle_stage``)."""
        stage_info = self._get_stage(stage_name)
        return settle.SettleRequest(
            prepare=functools.partial(
                stage_code.prepare_held,
                self._fingerprinting,
                pipeline,
                stage_info,
                overrides=scope.overrides,
                project_root=scope.project_root,
                foresee=None,
                stop=self._settle_stop,
            ),
            run_id=scope.run_id,
            force=scope.force,
            no_commit=scope.no_commit,
            project_root=scope.project_root,
            state_dir=registry.get_stage_state_dir(stage_info, scope.state_dir),
            store_spec=scope.store_spec,
        )

    def _follower_waits(self) -> bool:
        """Whether a stage settled ahead waits to take the place and the resources of a leader
        whose result is being taken, or was taken (``_collect``), and has not started yet."""
        return any(
            ahead.leader is not _Leader.RUNNING and ahead.pending for ahead in self._ahead.values()
        )

    def _free_leaders(self) -> list[str]:
        """The running stages, in the order they went to workers, that no stage settled ahead
        and not started yet follows. None with one worker: there each stage settles in its turn,
        after the one before it ended, as each prediction of the run takes them
        (``settle.StepWrites``)."""
        if self._effective_max_workers <= 1:
            return []
        followed = {ahead.after for ahead in self._ahead.values() if ahead.pending}
        return [
            pending.stage_name
            for pending in self._futures.values()
            if pending.stage_name not in followed
        ]

    def _settle_ahead(
        self,
        stage_name: str,
        leaders: list[str],
        pipeline: registry.PipelineLike,
        scope: _RunScope,
    ) -> None:
        """Settle ready ``stage_name`` ahead of its start, in a settle task of the run's task group,
        for the first of ``leaders`` whose resources hold all of its own: once that stage's result
        has taken its path (``_collect``), ``stage_name`` takes its worker and the resources it let
        go (``_start_followers``). Where its settle has returned and another place and its resources
        are free before, it starts there (``_start_ready_pass``). So a stage settled ahead, which
        may hold artifact locks, waits at most for a stage that runs, which waits for no lock, never
        for a place or a resource a settle holds; and at most one stage settles ahead for each
        running stage. A template, which takes no worker, and a stage no leader's resources hold are
        left to a later pass."""
        if self._map_run is not None and stage_name in self._map_run.templates:
            return
        wanted = self._scheduler.stage_resources[stage_name]
        leader = next(
            (
                leader
                for leader in leaders
                if all(
                    self._scheduler.stage_resources[leader].get(resource, 0) >= amount
                    for resource, amount in wanted.items()
                )
            ),
            None,
        )
        if leader is None:
            return
        request = self._settle_request(stage_name, pipeline, scope)
        ahead = _Ahead(after=leader)
        self._ahead[stage_name] = ahead
        scope.tasks.start_soon(self._settle_and_dispatch, stage_name, request, scope, ahead)

    async def _start_followers(self, scope: _RunScope) -> int:
        """Start each stage settled ahead whose leader's result has taken its path, in the order
        those settles started, unless the run starts no more stages; returns how many."""
        started = 0
        for stage_name, ahead in list(self._ahead.items()):
            if ahead.leader is not _Leader.ENDED or not ahead.pending:
                continue
            if self._cancel_event.is_set() or self._scheduler.stop_starting_new:
                break
            await self._start_ahead_stage(stage_name, ahead, scope)
            started += 1
        return started

    async def _start_ahead_stage(self, stage_name: str, ahead: _Ahead, scope: _RunScope) -> None:
        """Start ``stage_name``, settled ahead, as the start pass starts a ready stage: its
        resources reserved, the stage counted as settling and its start time taken before the
        first await, then announced PREPARING, and WAITING_ON_LOCK where its settle, still under
        way, found an artifact lock not free (``_AheadState.WAITING_ON_LOCK``). Until a worker
        takes it, its duration counts its settle's elapsed time and leaves out only the wait
        between the settle's end and this start; once a worker takes it, it counts from that
        submission (``_dispatch``), as for a stage settled in its turn. Its settle task then
        does what the settle decided.

        A stage started where its settle returned a cached result while its leader still runs
        holds its resources and a place past the run's capacity until its completion lets them
        go: that only keeps other stages from starting meanwhile, and it runs nothing on a
        worker."""
        now = time.perf_counter()
        settled_for = now - ahead.began if ahead.settling else ahead.settled_for
        waiting = ahead.state is _AheadState.WAITING_ON_LOCK
        ahead.state = _AheadState.STARTED
        self._scheduler.acquire_resources(stage_name)
        self._settling.add(stage_name)
        scope.start_times[stage_name] = now - settled_for
        await self._set_stage_state(stage_name, StageExecutionState.PREPARING)
        if waiting:
            await self._set_stage_state(stage_name, StageExecutionState.WAITING_ON_LOCK)
        ahead.turn.set()

    async def _take_turn(
        self, stage_name: str, ahead: _Ahead, settled: settle.Settled | None, scope: _RunScope
    ) -> bool:
        """Whether ``stage_name``, whose settle ahead returned ``settled`` (None: it raised), is
        started, so that its task does what the settle decided: at once where that needs no
        worker (a cached or failed result, an error), also once the run starts no more stages,
        as a settle in its turn does; else once the start pass starts it
        (``_start_ready_pass``). False where the run dropped it (``_drop_ahead``), or stopped
        starting stages while this settle was under way: the stage then ends as the ready stage
        it still is, blocked by fail-fast now or cancelled with the run's other ready stages."""
        if ahead.started:
            return True
        ahead.settled_for = time.perf_counter() - ahead.began
        ahead.state = _AheadState.SETTLED
        if settled is None or settled.result is not None:
            await self._start_ahead_stage(stage_name, ahead, scope)
            return True
        if self._cancel_event.is_set() or self._scheduler.stop_starting_new:
            ahead.state = _AheadState.DROPPED
            if scope.on_error == OnError.FAIL:
                await self._apply_fail_fast(scope.results, scope.run_id)
            return False
        await ahead.turn.wait()
        return ahead.started

    def _drop_ahead(self) -> None:
        """Drop each stage settled ahead to run and not started, once the run starts no more
        stages: its settle task lets its artifact locks go and keeps none of the hashes its
        settle read, and the stage ends as the ready stage it still is (``_apply_fail_fast``,
        ``_finalize_cancelled_stages``). A stage whose settle is under way is left to finish as a
        settle in its turn does (``_take_turn``)."""
        for ahead in self._ahead.values():
            if ahead.state is _AheadState.SETTLED:
                ahead.state = _AheadState.DROPPED
                ahead.turn.set()

    async def _stop_when_cancelled(self, done: anyio.Event) -> None:
        """Set the run's stop flag (``_settle_stop``) when this task, in the run's task group, is
        cancelled before ``done`` is set. The cancellation reaches this task while the main loop
        still waits for a thread no cancellation ends, such as a removal of instances no plan
        holds (``_remove_old_instances``, ``_remove_orphans``) or a template's expansion
        (``_expand_template``) waiting for an artifact lock, and the flag ends that wait."""
        try:
            await done.wait()
        except anyio.get_cancelled_exc_class():
            self._settle_stop.set()
            raise

    def _lock_waiter(
        self, stage_name: str, ahead: _Ahead | None = None
    ) -> artifact_lock.StatusCallback:
        """The status callback of ``stage_name``'s settle, which runs on a worker thread: the
        first time an artifact lock is not free, the stage is moved to WAITING_ON_LOCK
        (``_wait_on_lock``)."""
        waiting = threading.Event()

        def _waiting(_key: str, _mode: artifact_lock.LockMode, _elapsed: float) -> None:
            if waiting.is_set():
                return
            waiting.set()
            anyio.from_thread.run(self._wait_on_lock, stage_name, ahead)

        return _waiting

    async def _wait_on_lock(self, stage_name: str, ahead: _Ahead | None) -> None:
        """Move ``stage_name``, whose settle waits for an artifact lock, to WAITING_ON_LOCK. A
        stage settled ahead and not started yet stays ready: its start announces the wait
        (``_start_ahead_stage``)."""
        if ahead is not None and ahead.state is _AheadState.SETTLING:
            ahead.state = _AheadState.WAITING_ON_LOCK
            return
        await self._set_stage_state(stage_name, StageExecutionState.WAITING_ON_LOCK)

    async def _settle_and_dispatch(
        self,
        stage_name: str,
        request: settle.SettleRequest,
        scope: _RunScope,
        ahead: _Ahead | None = None,
    ) -> None:
        """Settle one ready stage in the coordinator (``settle.settle_stage``, on a worker
        thread) and do what it settled: a cached or failed result takes the path a worker's
        result takes (``_complete_stage``), and a stage that must run goes to a worker with its
        artifact locks held (``_dispatch``). A stage that finished meanwhile keeps its result.

        An error of this task before a worker took the stage fails its stage alone, with the
        error's text as its reason, and no sibling is cancelled. Once a worker took it (the run's
        record of its call, ``_submitted``), the handle is the call's, also when the stage's
        announcement is cancelled or fails: an error then ends the run, whose cleanup stops the
        workers before it lets their artifact locks go. A settle that the run's stop ended
        (``exceptions.RunStopped``) is no error: its stage ends cancelled, with no decision.
        Whatever happens, a handle no worker took is let go, the stage stops counting as
        settling, and the main loop's wait is woken (``_notify_progress``); unless the task ends
        the run, the next ready stages are started. The settle runs on one of the run's own
        threads (``_RunScope.settle_limiter``), and a credential prompt its remote read asks
        reads on a thread of its own while the run's loop goes on, where that loop runs on the
        main thread, under the run's stop (``prompts.on_the_main_loop``): the first Ctrl-C ends
        it and stops the run, and no later prompt of the run shows. A stage the settle caches
        records its decided result for the stages that read its outputs
        (``_RunScope.decided_results``), which each settle takes its dependency hashes from.

        With ``ahead``, the stage settles ahead of its start (``_settle_ahead``): what its settle
        decided, or its error, waits for that start (``_take_turn``), as do the line naming its
        remote row's miss and the lines of its row reads' library warnings
        (``_show_remote_read``). A stage that never starts ends as a ready stage no settle
        reached: no failure, miss or library line, its artifact locks let go, none of the hashes
        its settle read kept unless the run's stop ended the settle, which saves them
        (``settle.settle_stage``), and the events fail-fast or the run's cancel give a ready
        stage."""
        settled: settle.Settled | None = None
        logged = list[str]()
        try:
            try:
                with prompts.on_the_main_loop(self._settle_stop):
                    settled = await anyio.to_thread.run_sync(
                        functools.partial(
                            settle.settle_stage,
                            stage_name,
                            request,
                            scope.cache_dir,
                            remote=self._run_remote_run_cache,
                            remote_unreachable=self._remote_unreachable,
                            producers=scope.decided_results(),
                            on_lock_status=self._lock_waiter(stage_name, ahead),
                            remote_logs=logged,
                            read_dbs=scope.state_dbs,
                            stop=self._settle_stop,
                            asker=scope.asker,
                        ),
                        limiter=scope.settle_limiter,
                    )
                # Its settle's read of the remote happened, and a remote found unreachable is not
                # read again in this run, whether or not a stage settled ahead starts
                self._report_remote_read(settled)
                if ahead is not None and not await self._take_turn(
                    stage_name, ahead, settled, scope
                ):
                    return
                await self._show_remote_read(stage_name, settled, logged)
                if settled.file_hash_entries:
                    self._unsaved_file_hashes[stage_name] = (
                        request.state_dir,
                        settled.file_hash_entries,
                    )
                if self._get_stage_state(stage_name) == StageExecutionState.WAITING_ON_LOCK:
                    await self._set_stage_state(stage_name, StageExecutionState.PREPARING)
                if stage_name in scope.results:
                    return
                if settled.result is None:
                    await self._dispatch(stage_name, request, settled, scope)
                    return
                if settled.produced is not None:
                    scope.decided_results().record(
                        stage_name, settled.produced, lock.get_stages_dir(request.state_dir)
                    )
                await self._complete_stage(
                    stage_name,
                    settled.result,
                    scope.start_times.get(stage_name, time.perf_counter()),
                    scope,
                    on_lock=settled.decision.outcome in ("skip", "restore"),
                )
                if settled.result["status"] == StageStatus.FAILED and (
                    scope.on_error == OnError.FAIL
                ):
                    await self._apply_fail_fast(scope.results, scope.run_id)
            except exceptions.RunStopped:
                if ahead is not None and ahead.pending:
                    return
                if stage_name not in scope.results:
                    await self._send_remote_logs(stage_name, logged)
                    await self._end_cancelled(stage_name, scope)
            except Exception as exc:
                await anyio.lowlevel.checkpoint_if_cancelled()
                if self._submitted(stage_name):
                    raise
                if ahead is not None and not await self._take_turn(stage_name, ahead, None, scope):
                    return
                await self._fail_stage(
                    stage_name, exc, scope, None if settled is None else settled.decision
                )
        finally:
            if settled is not None and settled.held is not None and not self._submitted(stage_name):
                settled.held.release()
            self._settling.discard(stage_name)
            if ahead is not None:
                del self._ahead[stage_name]
            self._notify_progress()
        await self._start_ready_stages(scope)

    def _save_unsaved_file_hashes(self) -> None:
        """Save, best-effort, the file hashes settles read that no completion of their stage
        saved (``_unsaved_file_hashes``)."""
        for state_dir, entries in self._unsaved_file_hashes.values():
            state_mod.save_file_hashes(state_dir, entries, create=False)
        self._unsaved_file_hashes.clear()

    def _submitted(self, stage_name: str) -> bool:
        """Whether a worker took ``stage_name``'s call and its result is not collected yet: the
        run's record of the call (``_futures``), which ``_dispatch`` makes before it announces
        the stage."""
        return any(pending.stage_name == stage_name for pending in self._futures.values())

    async def _fail_stage(
        self, stage_name: str, error: Exception, scope: _RunScope, after: skip.Decision | None
    ) -> None:
        """Fail ``stage_name``, which has no result yet, for an error of its settle's task or of
        its result's path, as its step's error rule fails it (``decision_inputs.failed_decision``,
        ``after`` its last decision, None before any): FAILED, with the error's text as its
        reason. The result takes the path every result takes, and fail-fast follows it. One
        line names the stage and why; --verbose shows the traceback."""
        decision = decision_inputs.failed_decision(stage_name, error, after)
        settle.report_failure(stage_name, decision, error)
        if stage_name in scope.results:
            return
        await self._complete_stage(
            stage_name,
            decision_inputs.failed_result(decision),
            scope.start_times.get(stage_name, time.perf_counter()),
            scope,
            on_lock=False,
        )
        if scope.on_error == OnError.FAIL:
            await self._apply_fail_fast(scope.results, scope.run_id)

    async def _dispatch(
        self,
        stage_name: str,
        request: settle.SettleRequest,
        settled: settle.Settled,
        scope: _RunScope,
    ) -> None:
        """Send a stage its settle sent to run to a worker, with the decision that sent it and
        its artifact locks held (``worker.WorkerStageInfo``, made from the stage's registry entry
        and the code its decision compared, ``Settled.code``), and announce it with the decision's
        explanation. A stored refusal of the pool's start, or one this start meets, takes the
        pool-refusal path (``_meet_pool_refusal``); a run that starts no more stages cancels it.
        Once the pool takes the call, the run records it and the locks it holds (``_futures``,
        ``_held_artifact_locks``) before the announcement: the stage's completion, or the run's
        cleanup, lets the locks go. Once the stage is announced, the main loop's wait is woken
        (``_notify_progress``)."""
        decision = settled.decision
        if self._pool_refusal is not None:
            await self._meet_pool_refusal(stage_name, decision, scope)
            return
        if await self._cancel_unsubmitted(stage_name, scope):
            return
        pool = await self._ensure_worker_pool()
        if pool is None:
            await self._meet_pool_refusal(stage_name, decision, scope)
            return
        # A cancel can arrive while the pool started; no stage goes to the pool after it. A
        # cancelled task meets its cancel only at a checkpoint, which the start's threads defer
        await anyio.lowlevel.checkpoint_if_cancelled()
        if stage_name in scope.results or await self._cancel_unsubmitted(stage_name, scope):
            return
        stage_info = self._get_stage(stage_name)
        assert settled.code is not None, "a stage its settle sends to run was prepared"
        worker_info = executor_core.prepare_worker_info(
            stage_info,
            settled.code,
            scope.overrides,
            request.run_id,
            request.force,
            request.no_commit,
            request.project_root,
            default_state_dir=scope.state_dir,
            store_spec=request.store_spec,
        )
        executor_core.add_sent_submodules(worker_info, settled.code, scope.pickle_trials)
        worker_info["artifact_locks_held"] = True
        worker_info["decided"] = worker.DecidedRun(reason=decision.reason, run_key=decision.run_key)
        if settled.file_hash_entries:
            worker_info["known_file_hashes"] = settled.file_hash_entries

        active_after_parent = len(self._futures)
        prestart_limit = self._effective_max_workers - active_after_parent
        direct_consumers = self._scheduler.preview_direct_consumers(
            stage_name,
            limit=prestart_limit,
        )
        prestart_target = max(
            active_after_parent + direct_consumers, self._first_submission_workers
        )
        self._first_submission_workers = 0
        call = executor_core.StageCall()
        if scope.asker is not None:
            scope.asker.stage_starts()
        future = pool.submit(
            call,
            stage_name,
            worker_info,
            scope.cache_dir,
            pool.output_queue(),
            prestart_target=prestart_target,
        )
        self._futures[future] = _PendingStage(stage_name, call, settled.decision)
        if settled.held is not None:
            self._held_artifact_locks[stage_name] = settled.held
        pool.keep_consumers_warm(stage_name, direct_consumers)
        scope.start_times[stage_name] = time.perf_counter()

        await self._set_stage_state(stage_name, StageExecutionState.RUNNING)
        stage_index, total_stages = self._get_stage_index(stage_name)
        await self.emit(
            StageStarted(
                type="stage_started",
                stage=stage_name,
                index=stage_index,
                total=total_stages,
                run_id=scope.run_id,
                explanation=decision.explanation,
            )
        )
        self._notify_progress()

    async def _meet_pool_refusal(
        self, stage_name: str, decision: skip.Decision, scope: _RunScope
    ) -> None:
        """What a stage that must run gets once the run's pool start was refused
        (``_pool_refusal``). A one-shot command records no failure for the refusal: the stage
        only lets its resources go (its settle task, its artifact locks), and the run raises the
        refusal once every settle has ended (``_orchestrate_execution``). In a session, a stage
        with no result yet fails with the refusal's text through the path every result takes,
        and fail-fast after it."""
        refusal = self._pool_refusal
        assert refusal is not None, "a pool refusal is stored before a stage meets it"
        if self._exit_on_completion:
            self._scheduler.release_resources(stage_name)
            return
        if stage_name in scope.results:
            return
        await self._complete_stage(
            stage_name,
            StageResult(
                status=StageStatus.FAILED,
                reason=str(refusal),
                display_reason="",
                outcome=decision.outcome,
                run_key=decision.run_key,
                input_hash=None,
                output_lines=[],
            ),
            scope.start_times.get(stage_name, time.perf_counter()),
            scope,
            on_lock=False,
        )
        if scope.on_error == OnError.FAIL:
            await self._apply_fail_fast(scope.results, scope.run_id)

    def _notify_progress(self) -> None:
        """Wake the main loop's wait (``_wait_for_progress``): set ``_settled``, and resolve the
        wake-up of the thread wait in progress (``_wake``). Called on the event loop only; a
        second call before the next wait changes nothing."""
        self._settled.set()
        wake = self._wake
        if wake is not None and not wake.done():
            wake.set_result(None)

    async def _wait_for_progress(self) -> set[concurrent.futures.Future[StageResult]]:
        """One pass's wait, at most ``_PROGRESS_POLL_S``. A stage's future is collected only once
        the stage has stopped settling (``_settling``), so its start is announced before its
        result is taken. With such futures, a worker thread waits on them and on this wait's own
        wake-up (``_wake``), which a settle task resolves once it has announced a stage it
        dispatched and once it ends (``_notify_progress``); the pass then reads the current
        futures, so a stage dispatched meanwhile is collected now or waited on by the next pass.
        With none, it waits on the event loop for that notification (``_settled``). Returns the
        collectible futures done: none after a wake-up with no result ready."""
        if self._futures:
            wake = concurrent.futures.Future[None]()
            self._wake = wake
            try:
                collectible = [
                    future
                    for future, pending in self._futures.items()
                    if pending.stage_name not in self._settling
                ]
                if collectible:
                    # The thread waits on a copy: the event loop changes _futures meanwhile
                    await anyio.to_thread.run_sync(
                        lambda: self._wait_for_futures_snapshot(
                            [*collectible, wake], timeout=_PROGRESS_POLL_S
                        )
                    )
                    return {
                        future
                        for future, pending in self._futures.items()
                        if future.done() and pending.stage_name not in self._settling
                    }
            finally:
                if self._wake is wake:
                    self._wake = None
        settled = self._settled
        with anyio.move_on_after(_PROGRESS_POLL_S):
            await settled.wait()
        if settled.is_set():
            self._settled = anyio.Event()
        return set()

    async def _collect(
        self, future: concurrent.futures.Future[StageResult], scope: _RunScope
    ) -> None:
        """Take a worker's result through the path every result takes. A future that raised
        fails its stage with the error (a submission's own refusal for a pickling failure), and
        so does a note of the worker's writes that fails after a result. The stage settled ahead
        for this worker, if any, holds its place from the start, and may start once the result
        has taken its path (``_start_followers``): after its events, and once its resources are
        let go."""
        pending = self._futures.pop(future)
        stage_name = pending.stage_name
        follower = next(
            (
                ahead
                for ahead in self._ahead.values()
                if ahead.after == stage_name and ahead.pending
            ),
            None,
        )
        if follower is not None:
            follower.leader = _Leader.ENDING
        start_time = scope.start_times.get(stage_name, time.perf_counter())
        if scope.asker is not None:
            scope.asker.stage_ended()
        try:
            # Workers write in another process, including partial outputs on failure; their
            # notes cannot invalidate this coordinator's fingerprint memo before dependents
            # settle. The run notes only the stage's outputs, as a prediction models the stage's
            # writes, not the lock, cache objects or bytecode the worker also writes.
            outputs = self._get_stage(stage_name)["outs"]
            with run_writes.noting(
                scope.project_root / store_mod.relative_output_path(out) for out in outputs
            ):
                result = future.result()
        except Exception as e:
            # A service manager can SIGTERM the worker cgroup at the same time it stops pivot.
            # Let cancellation win over a late TerminatedWorkerError so a deliberate stop is not
            # logged as a stage failure.
            await anyio.lowlevel.checkpoint_if_cancelled()
            error = pending.call.refusal_for(e)
            # The traceback reported is loky's own error's, which a refusal stands in for
            decision = decision_inputs.failed_decision(stage_name, error, pending.decision)
            settle.report_failure(stage_name, decision, e)
            if self._worker_pool is not None:
                self._worker_pool.mark_workers_unverified()
            result = decision_inputs.failed_result(decision)
        else:
            if "user_code_files" in result and self._worker_pool is not None:
                self._worker_pool.record_user_code_files(result["user_code_files"])
            if result["status"] == StageStatus.RAN and "output_hashes" in result:
                scope.decided_results().record(
                    stage_name,
                    decision_inputs.ran_result(result["output_hashes"]),
                    lock.get_stages_dir(
                        registry.get_stage_state_dir(self._get_stage(stage_name), scope.state_dir)
                    ),
                )
        if "excused" in pending.decision.explanation:
            result["excused"] = pending.decision.explanation["excused"]
        try:
            await self._complete_stage(stage_name, result, start_time, scope, on_lock=False)
        except Exception as exc:
            await anyio.lowlevel.checkpoint_if_cancelled()
            await self._fail_stage(stage_name, exc, scope, pending.decision)
        if follower is not None:
            follower.leader = _Leader.ENDED

    async def _complete_stage(
        self,
        stage_name: str,
        result: StageResult,
        start_time: float,
        scope: _RunScope,
        *,
        on_lock: bool,
    ) -> None:
        """The one path a stage's result takes, a worker's or its settle's: its StateDB writes
        and file hashes (those of its settle's earlier decisions among them,
        ``_unsaved_file_hashes``), the lock it wrote recorded for the rest of the run, its record
        in the run's results, its completion (``_handle_stage_completion``: its event, its
        artifact locks and resources let go, the stages it makes ready) and its push. The writes
        come first, so no stage below it starts before they are applied. The read of the output
        summary its event carries is started once they are applied, on a task of the run's task
        group (``_read_output_summary``), so it runs from the completion's first await, its state
        change's emit, until its event needs it. ``on_lock``: a stage cached on its matching lock
        (``_queue_push``)."""
        unsaved = self._unsaved_file_hashes.get(stage_name)
        if unsaved is not None:
            result = settle.with_file_hashes(result, unsaved[1])
        writes, file_hash_entries = _deferred_writes_to_apply(result, no_commit=scope.no_commit)
        if writes is not None or file_hash_entries:
            stage_info = self._get_stage(stage_name)
            stage_state_dir = registry.get_stage_state_dir(stage_info, scope.state_dir)
            if writes is not None:
                if "undeclared_use" in writes:
                    state_db = scope.state_dbs.write(stage_state_dir)
                    # Shielded: the lock is written, and without this record a change of what its
                    # run used would go unseen. In a thread: it can read a large file.
                    with anyio.CancelScope(shield=True):
                        await anyio.to_thread.run_sync(
                            _keep_used, scope.asker, writes, state_db, scope.cache_dir / "files"
                        )
                writes, project_writes = _split_project_writes(
                    writes, stage_state_dir, scope.state_dir
                )
                scope.state_dbs.write(stage_state_dir).apply_deferred_writes(stage_name, writes)
                if not file_hash_entries:
                    # It held the settle's hashes: a failure after it must not save them again
                    self._unsaved_file_hashes.pop(stage_name, None)
                if project_writes is not None:
                    scope.state_dbs.write(scope.state_dir).apply_deferred_writes(
                        stage_name, project_writes
                    )
            if file_hash_entries:
                await anyio.to_thread.run_sync(
                    functools.partial(
                        state_mod.save_file_hashes, stage_state_dir, file_hash_entries, create=False
                    )
                )
                self._unsaved_file_hashes.pop(stage_name, None)
            if "lock_written" in result and result["lock_written"]:
                # The expansion of a mapped stage and every other read later in this run take
                # the lock this stage just wrote, before any run record names it.
                lock.record_lock_written(stage_name, stage_state_dir)
        summary = executor_core.ExecutionSummary(
            status=result["status"], reason=result["reason"], input_hash=result["input_hash"]
        )
        if "outcome" in result:
            summary["outcome"] = result["outcome"]
        if "run_key" in result:
            summary["run_key"] = result["run_key"]
        scope.results[stage_name] = summary
        output_read = None
        if result["status"] != StageStatus.FAILED:
            # The read takes the lock as the writes above leave it: the run's records and the
            # record of the lock this stage wrote order its locks in two state directories
            output_read = _OutputSummaryRead()
            scope.tasks.start_soon(
                self._read_output_summary, stage_name, scope.state_dir, output_read
            )
        scope.durations[stage_name] = await self._handle_stage_completion(
            stage_name, result, start_time, output_read, run_id=scope.run_id
        )
        self._queue_push(stage_name, result, scope.state_dir, on_lock=on_lock)

    async def _expand_template(
        self,
        name: str,
        map_run: _MapRun,
        results: dict[str, executor_core.ExecutionSummary],
        run_id: str,
        decided: decision_inputs.Producers,
    ) -> None:
        """Add template ``name``'s instances to the run (``Pipeline.map``), then complete it.

        Its upstream stages have finished, its producer among them, so the producer's directory
        holds what the producer wrote or restored, and ``decided`` its decided result
        (``_read_map_keys``). The instances are those ``expansion.plan_reached`` plans over the
        run's checks (``_MapRun.checks``), each added to the registry
        (``expansion.add_instances``, the steps each prediction's walk takes too), the run's graph
        and its schedule. The template then completes, so a template mapped over its instances can
        expand next. A refusal (a listing that cannot be read, or a lock of the producer or a
        listing lookup that raises ``OSError``, a file whose key cannot name a stage, a refusal of
        ``expansion.plan_instances``, an instance whose name or output path another stage holds)
        fails the template with the reason and adds none of its instances. A read the run's stop
        ended (``exceptions.RunStopped``, ``_read_map_keys``) ends the template cancelled, with
        none of its instances, as a settle the stop ends ends its stage. When the expansion
        succeeds, each instance whose key left the producer's listing is removed
        (``_remove_orphans``) before the new instances are scheduled, unless
        the run commits nothing; a refused expansion removes nothing.
        """
        pipeline = self._require_pipeline()
        template = pipeline.get_template(name)
        source = template["source"]
        await self._set_stage_state(name, StageExecutionState.PREPARING)
        read = functools.partial(_read_map_keys, source, map_run, decided, stop=self._settle_stop)
        try:
            reached = await anyio.to_thread.run_sync(
                functools.partial(
                    expansion.plan_reached,
                    template,
                    read,
                    keys_by_source=map_run.keys,
                    checks=map_run.checks,
                    foresee=None,
                )
            )
        except exceptions.RunStopped:
            await self._set_stage_state(name, StageExecutionState.COMPLETED)
            await self._emit_terminal_stage(
                name, StageStatus.CANCELLED, "cancelled", results, run_id=run_id
            )
            return
        if not isinstance(reached.planned, str):
            # Adding instances waits for a thread reading the registry, as a run start does
            await self._wait_for_registry_readers()
        added = expansion.add_instances(pipeline, name, reached.planned)
        if isinstance(added, str):
            _logger.error("Stage %s failed: %s", name, added)
            self._expansion_failures[name] = added
            await self._emit_terminal_stage(name, StageStatus.FAILED, added, results, run_id=run_id)
            await self._complete_template(name, failed=True, results=results, run_id=run_id)
            return

        # The instances whose key left the producer's listing go, whichever keys the run's
        # targets name
        removed = await anyio.to_thread.run_sync(
            functools.partial(
                _remove_orphans,
                template,
                map_run.keys[source],
                map_run,
                stop=self._settle_stop,
            )
        )

        infos = {stage: pipeline.get_stage(stage) for stage in added}
        map_run.all_stages.update(infos)
        map_run.stage_order.extend(added)
        map_run.committed_before.update(self._committed_files(added, infos, map_run.project_root))
        if self._graph is None:
            raise RuntimeError(f"Template {name} expanded outside a run")
        engine_graph.add_stages(self._graph, infos)
        self._watch_coordinator = None  # its output paths now miss the instances' outputs
        states = self._scheduler.extend(
            added,
            self._graph,
            stage_resources={
                stage: resources.stage_request(info, map_run.capacities)
                for stage, info in infos.items()
            },
        )
        for stage, state in states:
            await self.emit(
                StageStateChanged(
                    type="stage_state_changed",
                    stage=stage,
                    state=state,
                    previous_state=StageExecutionState.PENDING,
                )
            )
        expanded = StagesExpanded(type="stages_expanded", template=name, stages=added)
        if removed:
            expanded["removed"] = removed
        await self.emit(expanded)
        await self._complete_template(name, failed=False, results=results, run_id=run_id)
        for stage, state in states:
            if state == StageExecutionState.BLOCKED:
                failed_upstream = _failed_upstream(self._graph, stage, results) or _first_failed(
                    results
                )
                await self._emit_terminal_stage(
                    stage,
                    StageStatus.BLOCKED,
                    f"upstream '{failed_upstream}' failed",
                    results,
                    run_id=run_id,
                )

    async def _complete_template(
        self,
        name: str,
        *,
        failed: bool,
        results: dict[str, executor_core.ExecutionSummary],
        run_id: str,
    ) -> None:
        """Mark a template finished in the schedule and release what waited on it: a template
        mapped over its instances becomes ready, or blocked when this one failed."""
        await self._set_stage_state(name, StageExecutionState.COMPLETED)
        newly_ready, newly_blocked = self._scheduler.on_stage_completed(name, failed)
        await self._emit_dependents(newly_ready, newly_blocked)
        # A template that fails in the coordinator may leave no worker to wait for, so the
        # stages it blocks are reported now, not after the run's worker loop.
        for stage, _ in newly_blocked:
            await self._emit_terminal_stage(
                stage, StageStatus.BLOCKED, f"upstream '{name}' failed", results, run_id=run_id
            )

    def _report_remote_read(self, settled: settle.Settled) -> None:
        """Name a remote a settle's read of its stage's run-cache row found unreachable
        (``settle.Settled.remote_miss``), once for the run (``_name_unreachable_remote``)."""
        if settled.remote_miss is not None and settled.remote_unreachable:
            self._name_unreachable_remote(settled.remote_miss)

    async def _show_remote_read(
        self, stage_name: str, settled: settle.Settled, logged: list[str]
    ) -> None:
        """Show what a started stage's settle read of its remote run-cache row found: the line
        naming the row's miss (``settle.Settled.remote_miss``), logged at WARNING so it reaches
        stderr in every output mode, unless the read found the remote unreachable, which the run
        named (``_report_remote_read``); then the lines of the libraries' warnings its reads
        logged (``_send_remote_logs``)."""
        if settled.remote_miss is not None and not settled.remote_unreachable:
            _logger.warning("%s", settled.remote_miss)
        await self._send_remote_logs(stage_name, logged)

    async def _send_remote_logs(self, stage_name: str, lines: list[str]) -> None:
        """Send the lines of the libraries' warnings a started stage's settle read logged
        (``settle.settle_stage``'s ``remote_logs``) as lines of the stage's stderr output, the
        form a stage's worker gives the records its code logs
        (``executor.worker._queue_logging``)."""
        for line in lines:
            await self.emit(LogLine(type="log_line", stage=stage_name, line=line, is_stderr=True))

    def _name_unreachable_remote(self, line: str) -> None:
        """Stop the run's remote row reads and log the first finding at WARNING.

        The settle that found it set the run's flag (``_remote_unreachable``) as its read
        returned, so no settle of the run reads a row on this remote after it; reads already in
        flight still wait out their retries. Later findings do not log again.
        """
        if self._run_remote_run_cache is None:
            return
        self._run_remote_run_cache = None
        _logger.warning("%s", line)

    async def _start_pushes(
        self, push: run_cache.RemoteRef | None, cache_dir: pathlib.Path, *, no_commit: bool
    ) -> _RunPush | None:
        """The pushes of a run that pushes to ``push`` (None: it pushes nothing). Their task
        group runs in the engine's run task group, beside the run, so the run's own errors are
        never wrapped in it."""
        if push is None:
            return None
        if self._run_task_group is None:
            raise RuntimeError("A run that pushes runs inside Engine.run()")
        stop = anyio.Event()
        finished = anyio.Event()
        tasks: TaskGroup = await self._run_task_group.start(self._run_pushes, stop, finished)
        slots = run_cache.push_slots(config.get_remote_jobs())
        return _RunPush(
            storage=protocol.open_remote(push.url),
            tasks=tasks,
            limiter=anyio.CapacityLimiter(slots.stages),
            jobs=slots.jobs,
            objects_root=cache_dir / "files",
            no_commit=no_commit,
            stop=stop,
            finished=finished,
        )

    async def _run_pushes(
        self,
        stop: anyio.Event,
        finished: anyio.Event,
        *,
        task_status: TaskStatus[TaskGroup] = anyio.TASK_STATUS_IGNORED,
    ) -> None:
        """Hold one run's push task group open until ``stop`` is set and its pushes have ended,
        then set ``finished``."""
        try:
            async with anyio.create_task_group() as tasks:
                task_status.started(tasks)
                await stop.wait()
        finally:
            finished.set()

    def _queue_push(
        self, stage_name: str, result: StageResult, state_dir: pathlib.Path, *, on_lock: bool
    ) -> None:
        """Push a stage the running run finished (`pivot repro --push`), once its writes are
        applied, in the run's push task group, so the run goes on. Nothing of a stage that did
        not run or restore (failed, blocked, cancelled) is pushed, nor of one restored from a row
        read from the remote (its row is filed with ``run_history.REMOTE_RUN_ID``), which the
        remote holds. Under ``--no-commit`` only a stage skipped on its matching lock
        (``on_lock``) has a lock, a local row and objects to push; any other committed nothing
        and is counted ``not_committed``."""
        run_push = self._run_push
        if run_push is None or result["status"] not in (StageStatus.RAN, StageStatus.CACHED):
            return
        if (
            "deferred_writes" in result
            and "run_cache_entry" in result["deferred_writes"]
            and run_history.is_remote_row(result["deferred_writes"]["run_cache_entry"])
        ):
            return
        if run_push.no_commit and not on_lock:
            self._push_outcomes[stage_name] = run_cache.RowPush("not_committed", 0, "")
            return
        stage_info = self._get_stage(stage_name)
        run_push.tasks.start_soon(
            self._push_stage,
            run_push,
            stage_name,
            stage_info,
            registry.get_stage_state_dir(stage_info, state_dir),
        )

    async def _push_stage(
        self,
        run_push: _RunPush,
        stage_name: str,
        stage_info: RegistryStageInfo,
        stage_state_dir: pathlib.Path,
    ) -> None:
        """Push one stage's objects and row as `pivot push --remote-run-cache` does
        (``run_cache.stage_row``, ``run_cache.push_stage``) and keep what the push did for
        ``push_outcomes``. A failure is logged at ERROR as it happens; it is no stage failure,
        so no stage is blocked by it."""
        async with run_push.limiter:
            try:
                row = await anyio.to_thread.run_sync(
                    functools.partial(
                        run_cache.stage_row,
                        stage_name,
                        list(stage_info["deps"].values()),
                        stage_info["outs"],
                        stage_state_dir,
                        run_push.objects_root,
                    )
                )
                if row is None:
                    return
                pushed = await run_cache.push_stage(
                    run_push.storage, run_push.objects_root, stage_name, row, jobs=run_push.jobs
                )
            except Exception as e:  # noqa: BLE001 - any failure is this stage's push's alone
                pushed = run_cache.RowPush(
                    "failed",
                    0,
                    run_cache.safe_detail(exceptions.describe_error(e)),
                )
        self._push_outcomes[stage_name] = pushed
        if pushed.outcome == "failed":
            _logger.error("Run-cache push failed for %s: %s", stage_name, pushed.detail)
        elif pushed.outcome == "unreadable":
            _logger.warning("Run-cache push of %s: %s", stage_name, pushed.detail)

    async def _compute_output_summary(
        self,
        stage_name: str,
        state_dir: pathlib.Path,
    ) -> list[OutputChangeSummary] | None:
        """Compute output summary from the stage's lock file after execution.

        Reads the lock file (just written by the worker) to get output hashes.
        Returns None if computation fails (should never block event emission).
        """

        def _compute() -> list[OutputChangeSummary]:
            stage_info = self._get_stage(stage_name)
            stage_state_dir = registry.get_stage_state_dir(stage_info, state_dir)
            stages_dir = lock.get_stages_dir(stage_state_dir)
            stage_lock = lock.StageLock(stage_name, stages_dir)
            lock_data = stage_lock.read(foresee=None)

            summary = list[OutputChangeSummary]()
            new_hashes = dict[types.ArtifactIdentity, str]()
            if lock_data is not None and "output_hashes" in lock_data:
                for identity, hash_info in lock_data["output_hashes"].items():
                    new_hashes[identity] = hash_info["hash"]

            for out in stage_info["outs"]:
                match out.tag:
                    case ArtifactTag.METRIC:
                        output_type = "metric"
                    case ArtifactTag.PLOT:
                        output_type = "plot"
                    case _:
                        output_type = "out"
                # change_type is None because we don't have old hashes at this point
                summary.append(
                    OutputChangeSummary(
                        identity=out.identity,
                        change_type=None,
                        output_type=output_type,
                        old_hash=None,
                        new_hash=new_hashes.get(out.identity),
                    )
                )

            return summary

        try:
            return await anyio.to_thread.run_sync(_compute)
        except Exception:
            _logger.debug("Failed to compute output summary for %s", stage_name, exc_info=True)
            return None

    async def _read_output_summary(
        self, stage_name: str, state_dir: pathlib.Path, read: _OutputSummaryRead
    ) -> None:
        """Read ``stage_name``'s output summary into ``read`` (``_compute_output_summary``), and
        set ``read.done`` however the read ends. An error the read does not catch is kept for
        the completion, which raises it where it awaits the summary
        (``_handle_stage_completion``)."""
        try:
            read.summary = await self._compute_output_summary(stage_name, state_dir)
        except anyio.get_cancelled_exc_class():
            raise
        except BaseException as error:  # noqa: BLE001 - the completion raises it (_handle_stage_completion)
            read.error = error
        finally:
            read.done.set()

    async def _handle_stage_completion(
        self,
        stage_name: str,
        result: StageResult,
        start_time: float,
        output_read: _OutputSummaryRead | None = None,
        run_id: str = "",
    ) -> float:
        """Handle a stage completing execution. Returns duration in milliseconds.

        The artifact locks a stage sent to a worker held are let go first, and its completion
        event carries the outcome and run key of its decision when its result has them, and the
        output summary ``output_read`` reads (None: no summary)."""
        duration_ms = (time.perf_counter() - start_time) * 1000
        held = self._held_artifact_locks.pop(stage_name, None)
        if held is not None:
            held.release()
        # Stop keeping this stage's consumer workers warm; from here they are ordinary idle
        # workers that the consumers reuse or the idle timeout reclaims.
        if self._worker_pool is not None:
            self._worker_pool.release_consumers(stage_name)
        # Record completed output state before replaying deferred file events.
        self._record_watch_output_stats(stage_name)
        await self._set_stage_state(stage_name, StageExecutionState.COMPLETED)

        output_summary: list[OutputChangeSummary] | None = None
        if output_read is not None:
            await output_read.done.wait()
            if output_read.error is not None:
                raise output_read.error
            output_summary = output_read.summary

        # Emit StageCompleted event
        stage_index, total_stages = self._get_stage_index(stage_name)
        completed = StageCompleted(
            type="stage_completed",
            stage=stage_name,
            status=result["status"],
            reason=result["reason"],
            duration_ms=duration_ms,
            index=stage_index,
            total=total_stages,
            run_id=run_id,
            input_hash=result["input_hash"],
            output_summary=output_summary,
        )
        if "display_reason" in result:
            completed["display_reason"] = result["display_reason"]
        if "outcome" in result:
            completed["outcome"] = result["outcome"]
        if "run_key" in result:
            completed["run_key"] = result["run_key"]
        if "excused" in result:
            completed["excused"] = result["excused"]
        await self._emit_stage_completed(completed)

        # Release scheduler-held resources before downstream stages are considered.
        try:
            self._scheduler.release_resources(stage_name)
        except ValueError:
            _logger.error("Resource underflow releasing permits for stage %s", stage_name)

        failed = result["status"] == StageStatus.FAILED
        newly_ready, newly_blocked = self._scheduler.on_stage_completed(stage_name, failed)
        await self._emit_dependents(newly_ready, newly_blocked)

        # Process any deferred events for this stage
        await self._process_deferred_events(stage_name)

        return duration_ms

    async def _emit_dependents(
        self,
        newly_ready: list[str],
        newly_blocked: list[tuple[str, StageExecutionState]],
    ) -> None:
        """Emit the state changes a completion caused downstream."""
        # Emit events for newly ready stages (PENDING → READY)
        for ready_name in newly_ready:
            await self.emit(
                StageStateChanged(
                    type="stage_state_changed",
                    stage=ready_name,
                    state=StageExecutionState.READY,
                    previous_state=StageExecutionState.PENDING,
                )
            )

        # Emit events for newly blocked stages
        for blocked_name, old_state in newly_blocked:
            await self.emit(
                StageStateChanged(
                    type="stage_state_changed",
                    stage=blocked_name,
                    state=StageExecutionState.BLOCKED,
                    previous_state=old_state,
                )
            )

    async def _finalize_cancelled_stages(
        self,
        results: dict[str, executor_core.ExecutionSummary],
        run_id: str,
    ) -> None:
        """Mark every ready or pending stage cancelled exactly once."""
        for stage_name, old_state in self._scheduler.apply_cancel():
            await self.emit(
                StageStateChanged(
                    type="stage_state_changed",
                    stage=stage_name,
                    state=StageExecutionState.COMPLETED,
                    previous_state=old_state,
                )
            )
            await self._emit_terminal_stage(
                stage_name,
                StageStatus.CANCELLED,
                "cancelled",
                results,
                run_id=run_id,
            )

    async def _emit_terminal_stage(
        self,
        stage_name: str,
        status: CompletionType,
        reason: str,
        results: dict[str, executor_core.ExecutionSummary],
        run_id: str = "",
    ) -> None:
        """Record and emit a non-executed stage completion (cached/blocked/cancelled)."""
        results[stage_name] = executor_core.ExecutionSummary(
            status=status,
            reason=reason,
            input_hash=None,
        )
        stage_index, total_stages = self._get_stage_index(stage_name)
        await self._emit_stage_completed(
            StageCompleted(
                type="stage_completed",
                stage=stage_name,
                status=status,
                reason=reason,
                duration_ms=0.0,
                index=stage_index,
                total=total_stages,
                run_id=run_id,
                input_hash=None,
                output_summary=None,
            )
        )

    async def _emit_stage_completed(self, completed: StageCompleted) -> None:
        """Emit ``completed``, a stage's result in this run, and record that the stage has it:
        the scheduler keeps a stage this run blocked in state ``BLOCKED`` after its result
        (``active_stages``)."""
        if self._run_record is not None:
            self._run_record.completed.add(completed["stage"])
        await self.emit(completed)

    def _write_run_history(
        self,
        run_id: str,
        results: dict[str, executor_core.ExecutionSummary],
        stage_durations: dict[str, float],
        targeted_stages: list[str],
        execution_order: list[str],
        started_at: str,
        ended_at: str,
        retention: int,
        state_dir: pathlib.Path,
    ) -> None:
        """Write the run manifest to the state directory this run used.

        The run decided that directory before its first stage, and a ``--watch`` session can
        outlive an edit of ``core.state_dir``, so the manifest of a finished run is never sent
        to a directory the next run would use.
        """
        stages_records = dict[str, run_history.StageRunRecord]()
        for name, summary in results.items():
            input_hash = summary["input_hash"]
            duration_ms = int(stage_durations.get(name, 0))

            stages_records[name] = run_history.StageRunRecord(
                input_hash=input_hash,
                status=ensure_completion_type(summary["status"]),
                reason=summary["reason"],
                duration_ms=duration_ms,
            )

        manifest = run_history.RunManifest(
            run_id=run_id,
            started_at=started_at,
            ended_at=ended_at,
            targeted_stages=targeted_stages,
            execution_order=execution_order,
            stages=stages_records,
        )

        with state_mod.StateDB(state_dir) as state_db:
            state_db.write_run(manifest)
            state_db.prune_runs(retention)

    def _committed_files(
        self,
        stage_names: list[str],
        all_stages: dict[str, RegistryStageInfo],
        project_root: pathlib.Path,
    ) -> dict[pathlib.Path, tuple[int, int, int] | None]:
        """The lock, listing and restart-proof files ``stage_names`` record, each with its
        (inode, mtime, size), or None when absent. Each is written by an atomic replace, so a
        file whose stat changes was written. Empty outside a git repository, where git ignores
        nothing."""
        from pivot import git
        from pivot.storage import listing

        if not git.in_repository(project_root):
            return {}
        default_state_dir = config.locate_state_dir()
        pipeline = self._require_pipeline()
        store = store_mod.WorkspaceStore(
            project_root=project_root,
            pipeline_name=pipeline.name,
            input_bindings=pipeline.input_bindings,
        )
        files = dict[pathlib.Path, tuple[int, int, int] | None]()
        for name in stage_names:
            stage_info = all_stages.get(name)
            if stage_info is None:
                continue
            stages_dir = lock.get_stages_dir(
                registry.get_stage_state_dir(stage_info, default_state_dir)
            )
            candidates = [lock.StageLock(name, stages_dir).path]
            candidates.extend(
                listing.output_listing_path(stages_dir, out.identity) for out in stage_info["outs"]
            )
            if any(out.tag is types.ArtifactTag.INCREMENTAL for out in stage_info["outs"]):
                candidates.append(lock.restart_proof_path(stages_dir, name))
            candidates.extend(
                listing.input_listing_path(stages_dir, store.input_relpath(ref))
                for ref in stage_info["deps"].values()
                if ref.tag is types.ArtifactTag.INPUT
            )
            for path in candidates:
                files[path] = _file_identity(path)
        return files

    def _warn_ignored_committed_files(
        self,
        before: dict[pathlib.Path, tuple[int, int, int] | None],
        project_root: pathlib.Path,
    ) -> None:
        """Warn once per run when git ignores a lock or listing file this run wrote: one of
        ``before`` whose stat changed (``_committed_files``).

        A project made before ``pivot init`` wrote ``!/**`` into the stages directory's
        ``.gitignore`` can hide them under a root pattern such as ``lib/`` or ``build/``.
        """
        from pivot import git

        written = [
            path
            for path, identity in before.items()
            if (now := _file_identity(path)) is not None and now != identity
        ]
        ignored = git.ignored_paths(project_root, sorted(written))
        if ignored:
            _logger.warning(
                "git ignores %s, which pivot just wrote and which must be committed: add "
                + "`!/**` to the .gitignore in Pivot's stages directory and make sure no "
                + "other pattern ignores .pivot itself, or `git add -f` them",
                ", ".join(project.to_relative_path(path, project_root) for path in ignored),
            )

    # =========================================================================
    # Event Handlers
    # =========================================================================

    async def _handle_cancel_requested(self) -> None:
        """Handle cancel with explicit state machine.

        IDLE → no-op (nothing to cancel).
        RUNNING → transition to CANCELLING, set cancel event, drop the settles ahead of their
        stages' start (``_drop_ahead``), stop the settles' waits, stop accepting.
        CANCELLING → no-op (already cancelling, avoid duplicate work).
        """
        if self._run_state == _RunState.CANCELLING:
            return
        if self._run_state == _RunState.IDLE:
            return
        self._run_state = _RunState.CANCELLING
        self._cancel_event.set()
        self._drop_ahead()
        self._settle_stop.set()
        if self._worker_pool is not None:
            self._worker_pool.stop_accepting()

    def _watches_filesystem(self) -> bool:
        """Return whether this engine has a filesystem event source."""
        from pivot.engine.sources import FilesystemSource

        return any(isinstance(source, FilesystemSource) for source in self._sources)

    async def wait_for_fingerprints(self) -> None:
        """Wait until neither the startup snapshot nor a code reload is fingerprinting stages.

        RPC queries that fingerprint stages wait here, so no stage is fingerprinted on two
        threads at once. Returns at once for an engine without a filesystem source, which
        takes no snapshot and never reloads.
        """
        if self._watches_filesystem():
            await self._startup_fingerprinted.wait()
        while self.is_reloading:
            await self._reload_done.wait()

    async def _fingerprint_watched_stages(self) -> None:
        """Fingerprint every stage before a watched engine starts its watcher and startup run.

        A code reload diffs the edited pipeline against these cached fingerprints; computing
        the old ones after the edit would read the edited source and report nothing modified.
        Each stage is fingerprinted in a worker thread so the RPC server keeps answering and a
        stop ends the snapshot between two stages, and nothing else fingerprints until this
        returns (see ``wait_for_fingerprints``), so the startup run's skip check reuses the
        cached values.

        The snapshot is ``engine.snapshot.snapshot_errors``, stage by stage: a stage that fails to
        fingerprint, or a ``params.yaml`` that fails a check a run makes before any stage starts,
        makes the pipeline invalid, as a ``pipeline.py`` syntax error does on reload: the errors
        are logged and no run starts until an edit reloads a valid pipeline. A value a stage's
        params class rejects, a mapped stage's or one instance's included, is no such error: as
        in a run, each stage that reads it alone decides ``cannot_run``.
        """
        pipeline = self._pipeline
        if pipeline is None:
            return
        errors = list[str]()
        # Each worker thread copies this context, so the stages share one fingerprint pass.
        with fingerprint.fingerprint_pass():
            for stage_name in pipeline.list_stages():
                error = await anyio.to_thread.run_sync(
                    engine_snapshot.snapshot_error, pipeline, stage_name, self._fingerprinting
                )
                if error is not None:
                    errors.append(display.text_of(error))
        params = engine_snapshot.params_error(pipeline, foresee=None)
        if params is not None:
            errors.append(display.text_of(params))
        if errors:
            await self._invalidate_pipeline(errors)

    async def _invalidate_pipeline(self, errors: list[str]) -> None:
        """Mark the loaded pipeline invalid: log and report ``errors``; nothing runs until a fix."""
        self._pipeline_error = display.join("\n", errors)
        condition = {"pivot_condition": (PIPELINE_ERROR_CONDITION, self._pipeline_error)}
        for error in errors:
            _logger.warning(
                display.compose("Pipeline invalid: {error}", error=error), extra=condition
            )
        _logger.error("Pipeline invalid - waiting for fix", extra=condition)
        await self._emit_pipeline_error(self._pipeline_error)

    async def _emit_pipeline_error(self, message: str | None) -> None:
        """Report why the pipeline is invalid, or None once it is valid again without a reload.

        The stage list stays the loaded pipeline's.
        """
        stages = self._pipeline.list_stages() if self._pipeline is not None else list[str]()
        await self.emit(
            PipelineReloaded(
                type="pipeline_reloaded",
                stages=stages,
                stages_added=list[str](),
                stages_removed=list[str](),
                stages_modified=list[str](),
                error=message,
            )
        )

    def _snapshot_watch_output(self, path: pathlib.Path) -> _WatchOutputSnapshot:
        """Capture every currently visible path in one output's filesystem tree."""
        entries = dict[pathlib.Path, _WatchOutputSignature]()

        def _record(entry: pathlib.Path) -> None:
            try:
                stat = entry.stat()
            except FileNotFoundError:
                entries[entry] = None
                return
            entries[entry] = cache.file_hash_fields(stat)

        _record(path)
        is_directory = path.is_dir()
        if is_directory:
            for child in path.rglob("*"):
                _record(child)
        return _WatchOutputSnapshot(is_directory=is_directory, entries=entries)

    def _record_watch_output_stats(self, stage_name: str) -> None:
        """Remember output filesystem state written by a completed watched stage."""
        if not self._watches_filesystem():
            return
        coordinator = self._get_watch_coordinator()
        if coordinator is None:
            return
        for path, identity in coordinator.artifact_paths.items():
            if engine_graph.get_producer(coordinator.graph, identity) == stage_name:
                self._watch_output_stats[path] = self._snapshot_watch_output(path)

    def _is_own_watch_output_write(
        self, path: pathlib.Path, verdicts: dict[pathlib.Path, bool]
    ) -> bool:
        """Return whether a changed output still matches the engine's own write.

        The deepest recorded root that is the path itself, or a directory output holding it,
        decides. ``verdicts`` memoizes each root's answer for one event batch, so a batch of K
        files in one directory output snapshots and compares that directory once.
        """
        changed_path = project.normalize_path(path)
        for root in (changed_path, *changed_path.parents):
            recorded = self._watch_output_stats.get(root)
            if recorded is None or (root != changed_path and not recorded.is_directory):
                continue
            if root not in verdicts:
                verdicts[root] = self._snapshot_watch_output(root) == recorded
            return verdicts[root]
        return False

    async def _handle_data_artifact_changed(self, event: DataArtifactChanged) -> None:
        """Handle data artifact changes by running affected stages."""
        if self.is_reloading:
            # Only a reload deferred to the end of a run overlaps the input loop; if it succeeds,
            # the re-run it starts checks every stage against the inputs as they are now.
            _logger.debug(
                "Data changed during a reload - handled by its re-run if the reload succeeds"
            )
            return
        paths = [pathlib.Path(path) for path in event["paths"]]
        filtered_paths = list[pathlib.Path]()
        deferred_paths = list[tuple[str, pathlib.Path]]()
        own_write_verdicts = dict[pathlib.Path, bool]()

        for path in paths:
            if self._should_filter_path(path):
                coordinator = self._get_watch_coordinator()
                producer = coordinator.get_producer(path) if coordinator is not None else None
                if producer is not None:
                    deferred_paths.append((producer, path))
                    continue
            if self._is_own_watch_output_write(path, own_write_verdicts):
                continue
            filtered_paths.append(path)

        for producer, path in deferred_paths:
            self._defer_event_for_stage(
                producer,
                DataArtifactChanged(type="data_artifact_changed", paths=[str(path)]),
            )

        if not filtered_paths:
            return

        missing = self._missing_dependency_run
        if missing is not None and any(
            missing.awaits(project.normalize_path(path)) for path in filtered_paths
        ):
            # A missing input that arrives inside a new directory is reported as the directory
            # alone, which maps to no stage.
            _logger.info("Data changed where a missing input belongs - checking again")
            await self._handle_run_requested(missing.request, recover_missing=True)
            return

        coordinator = self._get_watch_coordinator()
        if coordinator is None:
            return
        impact = coordinator.get_change_impact(filtered_paths)
        affected = impact["stages"]
        if not affected:
            return

        _logger.info(
            "Data changed: %d file(s) affect %d stage(s)",
            impact["affecting_path_count"],
            len(affected),
        )
        await self._execute_affected_stages(affected)

    async def _handle_code_or_config_changed(self, event: CodeOrConfigChanged) -> None:
        """Handle code/config changes by reloading registry and re-running.

        If a run is active, defers the reload until the current run completes, and handles the
        data files the same watch batch changed as a data change. Otherwise the reload runs
        first: when it starts a re-run of every stage, that re-run checks those files, so they
        start nothing of their own; in a session started with targets the re-run covers only
        them, so the files are handled as a data change once it has started; when it starts
        none, they are handled as a data change once it ends, as a separate data event would
        be. Reloads run one at a time: an edit that arrives while a reload deferred to the end
        of a run is still in flight waits for it, then reloads again.
        """
        while True:
            if self._run_state in (_RunState.RUNNING, _RunState.CANCELLING):
                _logger.info("Code/config changed while running - deferring reload")
                if self._reload_pending is None:
                    self._reload_pending = set(event["paths"])
                else:
                    self._reload_pending.update(event["paths"])
                if event["data_paths"]:
                    await self._handle_data_artifact_changed(
                        DataArtifactChanged(type="data_artifact_changed", paths=event["data_paths"])
                    )
                return
            if not self.is_reloading:
                break
            await self._reload_done.wait()

        self._reload_done = anyio.Event()
        try:
            reran = await self._reload_and_rerun()
        finally:
            self._reload_done.set()
        await self._replay_restarts()
        if not event["data_paths"]:
            return
        if reran and self._session_targets is None:
            _logger.debug("Data changed with the code - the reload's re-run covers the change")
            return
        await self._handle_data_artifact_changed(
            DataArtifactChanged(type="data_artifact_changed", paths=event["data_paths"])
        )

    async def _reload_and_rerun(self) -> bool:
        """Reload the edited pipeline off the event loop, then re-run the stages a reload reruns
        (``rerun_stages``): every stage, or the targets the session was started with.

        New requests wait in the restart queue while the reload holds runs. The hold is released
        before its re-run starts and on every exit. After a rejected reload, requests wait for a
        fix.

        Returns whether a re-run started: none does when the edit leaves the pipeline invalid,
        when it has no stages, or when a session started with targets has none of them left
        (logged with each target's reason).
        """
        self._runs_held = True
        try:
            _logger.info("Code/config changed - reloading pipeline")

            # Invalidate caches
            self._invalidate_caches()
            # Reload registry - returns the old stages on success, the error message on failure
            reload_result = await self._reload_registry()
            # Before any other await and before the re-run starts: queued requests lose the
            # stages the reload removed, and a request left with none ends its named id. The
            # cancelled run's request stays apart until it is queued, when it loses them too
            # (``_queue_cancelled_request``). A rejected reload keeps the old pipeline, so
            # nothing changes then.
            await self._drop_removed_stages_from_queue()

            if isinstance(reload_result, str):
                _logger.error(
                    "Pipeline invalid - waiting for fix",
                    extra={"pivot_condition": (PIPELINE_ERROR_CONDITION, reload_result)},
                )
                await self._emit_pipeline_error(reload_result)
                return False
            old_stages = reload_result

            # Emit reload event
            await self._emit_reload_event(old_stages)

            # Flush manifest cache so cached manifests survive the reload
            fingerprint.flush_manifest_cache()

            # The reloaded pipeline holds no expansion: each template (Pipeline.map) is a stage of
            # the graph and of the re-run, which expands it, as the first run did
            all_stages = self._get_graph_stages()
            # Hot-reload: build the graph without checking dependencies, which may be missing while
            # the user edits
            self._graph = engine_graph.build_graph(all_stages)

            # Update watch paths if we have a FilesystemSource.
            from pivot.engine.sources import FilesystemSource

            coordinator = self._get_watch_coordinator()
            if coordinator is not None:
                watch_paths = engine_watch.get_watch_paths(
                    project.get_project_root(),
                    coordinator.artifact_paths,
                )
                for source in self._sources:
                    if isinstance(source, FilesystemSource):
                        source.set_watch_paths(watch_paths)

            rerun = self.rerun_stages()
            stages = rerun.stages
            if rerun.gone:
                _logger.info(
                    "No target of this watch session is left after the reload (%s)",
                    display.join("; ", rerun.gone),
                )
            templates = self._require_pipeline().list_templates()

            if stages:
                # Restart the worker pool with the re-run's width of fresh workers so the next run
                # picks up reloaded code and starts its stages together. Run in thread to avoid
                # blocking the event loop during process kill/spawn.
                # A failed restart leaves the pool without an executor, so the re-run's start()
                # creates new workers; the failure is logged rather than ending the session.
                coordinator = self._get_watch_coordinator()
                if coordinator is not None and coordinator.should_restart_workers(
                    parallel=self._session_parallel
                ):
                    width = engine_graph.get_width(
                        engine_graph.get_stage_dag(self._graph),
                        [registry.run_target(name, templates) for name in stages],
                        limit=executor_core.configured_worker_count(self._session_max_workers),
                    )
                    if self._worker_pool is None:
                        self._worker_pool = worker_pool_mod.WorkerPool()
                    worker_pool = self._worker_pool
                    try:
                        await anyio.to_thread.run_sync(
                            lambda: worker_pool.restart(
                                max_workers=width,
                                loader_modules=registry.loader_modules(self._require_pipeline()),
                            )
                        )
                        _logger.info("Worker pool restarted for code reload")
                    except exceptions.HiddenDependencyError as exc:
                        _logger.warning("Failed to restart worker pool: %s", exc)
                    except Exception:
                        _logger.warning(
                            "Failed to restart worker pool - the next run starts new workers",
                            exc_info=True,
                        )

                # The pruned queue lets the re-run reach RUNNING without yielding after this clear.
                self._runs_held = False
                await self._execute_affected_stages(stages)
                return True
            return False
        finally:
            self._runs_held = False

    async def _execute_affected_stages(self, stages: list[str]) -> None:
        """Run ``stages`` for a watched change or a reload, with the session's run options,
        through _handle_run_requested, which manages the run state machine."""
        await self._handle_run_requested(
            self.session_request(stages, force=False, reason="watch:affected")
        )

    def _get_watch_coordinator(self) -> engine_watch.WatchCoordinator | None:
        """Lazily build watch planning from the current pipeline and graph. The graph holds each
        template (``Pipeline.map``) as a run's does, so a change to an input a template reads
        runs the template, which expands again (``_get_graph_stages``)."""
        if self._pipeline is None:
            return None
        if self._graph is None:
            self._graph = engine_graph.build_graph(self._get_graph_stages())

        if self._watch_coordinator is None or self._watch_coordinator.graph is not self._graph:
            pipeline = self._require_pipeline()
            store = store_mod.WorkspaceStore(
                project_root=project.get_project_root(),
                pipeline_name=pipeline.name,
                input_bindings=pipeline.input_bindings,
                ignore_filter=self._get_ignore_filter(),
            )
            self._watch_coordinator = engine_watch.WatchCoordinator(
                self._graph,
                engine_watch.build_artifact_paths(self._get_graph_stages(), store),
                store,
            )
        return self._watch_coordinator

    def _get_ignore_filter(self) -> ignore.IgnoreFilter:
        """The project's ``.pivotignore`` filter, one for this engine: its skip checks, its
        explanations and its watch planning all read the file through it, and it reloads the
        file when its mtime changes."""
        if self._ignore_filter is None:
            self._ignore_filter = ignore.IgnoreFilter(project.get_project_root())
        return self._ignore_filter

    def _should_filter_path(self, path: pathlib.Path) -> bool:
        """Check if path should be filtered (output of executing stage)."""
        coordinator = self._get_watch_coordinator()
        if coordinator is None:
            return False
        return coordinator.should_filter_path(path, get_stage_state=self._watch_state)

    def _watch_state(self, stage_name: str) -> StageExecutionState:
        """``stage_name``'s state as the watch filter reads it: PREPARING for a stage whose
        settle ahead of its start is under way, as for a stage settling in its turn, since
        either settle can restore its outputs (``_settle_ahead``)."""
        ahead = self._ahead.get(stage_name)
        if ahead is not None and ahead.settling:
            return StageExecutionState.PREPARING
        return self._get_stage_state(stage_name)

    def _defer_event_for_stage(self, stage: str, event: InputEvent) -> None:
        """Defer an event until the stage completes."""
        self._deferred_events[stage].append(event)

    _DEFERRED_MAX_ITERATIONS: int = 100

    async def _process_deferred_events(self, stage: str) -> None:
        """Process deferred events for a completed stage, draining until empty.

        If event handlers defer new events for the same stage during processing,
        those are picked up in subsequent iterations. A max-iterations guard
        prevents infinite loops — on trip, remaining events are dropped and a
        diagnostic event is emitted.
        """
        for _ in range(self._DEFERRED_MAX_ITERATIONS):
            events = self._deferred_events.pop(stage, [])
            if not events:
                return
            for event in events:
                try:
                    await self._handle_input_event(event)
                except Exception:
                    _logger.exception(
                        "Error processing deferred event for stage %s: %s", stage, event
                    )

        # Guard tripped — drop remaining events and emit diagnostic
        remaining = self._deferred_events.pop(stage, [])
        remaining_count = len(remaining)
        message = (
            f"Deferred event loop for stage '{stage}' hit max iterations "
            f"({self._DEFERRED_MAX_ITERATIONS})"
        )
        detail = f"Dropped {remaining_count} remaining event(s)" if remaining_count else ""
        _logger.error("%s. %s", message, detail)
        await self.emit(
            EngineDiagnostic(
                type="engine_diagnostic",
                message=message,
                detail=detail,
            )
        )

    # =========================================================================
    # Registry Reload
    # =========================================================================

    def _invalidate_caches(self) -> None:
        """Invalidate all caches when code changes."""
        linecache.clearcache()
        importlib.invalidate_caches()
        self._graph = None
        self._watch_coordinator = None
        self._watch_output_stats.clear()
        if self._pipeline is not None:
            self._pipeline.invalidate_dag_cache()

    async def _reload_registry(self) -> dict[str, RegistryStageInfo] | str:
        """Reload configuration and re-import the pipeline definition.

        Returns the old pipeline's stages if reload succeeded, or the error message if the
        pipeline is invalid: configuration is refused, it fails to load, its stage graph holds a
        cycle, one of its stages fails to fingerprint, or ``params.yaml`` fails its checks against
        it. On refusal the last loaded pipeline stays loaded but is marked invalid, so nothing runs
        until a good reload. The new fingerprints stay cached for the reload event's diff. The
        caller should emit the reload event using the returned stages.

        Config reads, then the import, the cycle check, fingerprints and ``params.yaml`` checks
        run in daemon threads, so the RPC server keeps answering and an exit never waits for a
        read or import that hangs; the pipeline swap happens here, on the event loop.
        """
        old_pipeline = self._pipeline
        old_stages = old_pipeline.snapshot() if old_pipeline else {}
        # A good reload re-runs every stage with the session's options, or in a session started
        # with targets only those targets, and a rejected one waits for its own fix. A re-run of
        # every stage covers the run a missing input stopped when their options match, so only a
        # run with other options waits to replay after it. A targeted re-run covers none of a
        # stopped run's other stages, so that run waits too: with the session's options it
        # joins the re-run's request (``_take_queued``), with others it replays after it. The
        # re-run's request takes the session's error mode when the engine takes it.
        missing = self._missing_dependency_run
        rerun = _with_on_error(
            self.session_request(None, force=False, reason="reload"), self._session_on_error
        )
        if missing is not None and (
            self._session_targets is not None or not _same_options(missing.request, rerun)
        ):
            self._queue_restart(_WaitingRequest(missing.request))
        self._missing_dependency_run = None
        root = project.get_project_root()
        config_error: str | None = None
        try:
            await _run_in_daemon_thread(config_io.reload_config)
        except exceptions.ConfigError as e:
            config_error = display.text_of(e)
        # reload_config installs the accepted producing directory before user imports.
        # Keep completed manifest candidates; cache lookups validate their source evidence.
        if config_error is not None:
            return self._reject_reload(old_pipeline, [config_error])
        try:
            new_pipeline, errors, file_stages = await _run_in_daemon_thread(
                lambda: self._load_pipeline(root)
            )
        except Exception as e:
            return self._reject_reload(old_pipeline, [display.text_of(e)])
        if new_pipeline is None:
            return self._reject_reload(old_pipeline, ["No pipeline found during reload"])
        if errors:
            return self._reject_reload(old_pipeline, errors)

        self._pipeline = new_pipeline
        self._pipeline_error = None
        self._pipeline_file_stages = file_stages
        return old_stages

    def _load_pipeline(
        self, root: pathlib.Path
    ) -> tuple[registry.PipelineLike | None, list[str], set[str]]:
        """Re-import the project's pipeline, check its stage graph for a cycle, fingerprint every
        stage and check ``params.yaml``.

        Runs in a daemon thread. All of a reload's ``sys.modules`` changes happen in this one
        call, on one thread: discovery's import session drops the project modules the previous
        load imported, then imports the edited ones. A pipeline.py the command named as a
        target (``_pipeline_files``) is loaded again beside the discovered one and included, so
        the session keeps the stages it was given to run. Returns the new pipeline, or None if
        the project defines none, the errors that make it invalid, and the stages and mapped
        stages the named files hold now. A cycle is the reload's error here, as a syntax error
        is: the session waits for a fix, where a cycle at its start (``start.plan``) ends it.
        """
        from pivot import discovery

        file_stages = set[str]()
        new_pipeline = discovery.discover_pipeline(root, all_pipelines=self._all_pipelines)
        if new_pipeline is None:
            return None, list[str](), file_stages
        errors = list[str]()
        for path in self._pipeline_files:
            try:
                named = discovery.load_pipeline_from_path(path, beside_discovered=True, strict=True)
            except (discovery.DiscoveryError, exceptions.PivotError) as exc:
                errors.append(
                    display.compose("{path}: {error}", path=path, error=display.text_of(exc))
                )
                continue
            if named is None:
                continue
            file_stages.update(named.list_stages())
            file_stages.update(named.list_templates())
            if named is not new_pipeline:
                try:
                    new_pipeline.include(named)
                except exceptions.PivotError as exc:
                    errors.append(
                        display.compose("{path}: {error}", path=path, error=display.text_of(exc))
                    )
        graph_stages = {
            **{name: new_pipeline.get_stage(name) for name in new_pipeline.list_stages()},
            **{
                name: new_pipeline.get_template(name)["info"]
                for name in new_pipeline.list_templates()
            },
        }
        try:
            engine_graph.build_graph(graph_stages)
        except exceptions.CyclicGraphError as exc:
            errors.append(display.text_of(exc))
        # The new pipeline is no other thread's yet, so no lock is held around its fingerprints
        errors.extend(
            display.text_of(error)
            for error in engine_snapshot.snapshot_errors(new_pipeline, None, foresee=None)
        )
        return new_pipeline, errors, file_stages

    def _reject_reload(self, old_pipeline: registry.PipelineLike | None, errors: list[str]) -> str:
        """Keep the last loaded pipeline but mark it invalid; return the error message."""
        self._pipeline = old_pipeline
        self._pipeline_error = display.join("\n", errors)
        condition = {"pivot_condition": (PIPELINE_ERROR_CONDITION, self._pipeline_error)}
        for error in errors:
            _logger.warning(
                display.compose("Pipeline invalid: {error}", error=error), extra=condition
            )
        return self._pipeline_error

    async def _emit_reload_event(self, old_stages: dict[str, RegistryStageInfo]) -> None:
        """Emit PipelineReloaded event with diff information.

        Old fingerprints are the ones cached before the edit (see
        ``_fingerprint_watched_stages``); recomputing them now would read the edited source.
        A stage without a cached old fingerprint counts as modified.
        """
        new_stage_names = self._list_stages()
        new_stages_set = set(new_stage_names)
        old_stage_names = set(old_stages.keys())

        added = sorted(new_stages_set - old_stage_names)
        removed = sorted(old_stage_names - new_stages_set)

        # ``_reload_registry`` fingerprinted every new stage: shared ones are compared now, and
        # all of them are the baseline the next reload compares against.
        pipeline = self._require_pipeline()
        modified = list[str]()
        for stage_name in sorted(old_stage_names & new_stages_set):
            old_fp = old_stages[stage_name]["fingerprint"]
            if old_fp is None or old_fp != pipeline.ensure_fingerprint(stage_name):
                modified.append(stage_name)

        await self.emit(
            PipelineReloaded(
                type="pipeline_reloaded",
                stages=new_stage_names,
                stages_added=added,
                stages_removed=removed,
                stages_modified=modified,
                error=None,
            )
        )
