from __future__ import annotations

from enum import Enum, IntEnum
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

if TYPE_CHECKING:
    import pathlib

    from anyio.abc import ObjectSendStream
    from anyio.streams.memory import MemoryObjectSendStream

    from pivot.remote.run_cache import RemoteRef
    from pivot.types import (
        ArtifactIdentity,
        CompletionType,
        DecisionOutcome,
        OnError,
        StageExplanation,
    )

__all__ = [
    "StageExecutionState",
    "NodeType",
    "EngineState",
    # Input events
    "DataArtifactChanged",
    "CodeOrConfigChanged",
    "RunRequested",
    "RunReply",
    "CancelRequested",
    "InputEvent",
    # Output events
    "EngineStateChanged",
    "PipelineReloaded",
    "StagesExpanded",
    "InstancesRemoved",
    "OutputChangeSummary",
    "StageStarted",
    "StageCompleted",
    "StageStateChanged",
    "LogLine",
    "SinkState",
    "SinkStateChanged",
    "EngineDiagnostic",
    "OutputEvent",
    # Protocols
    "EventSource",
    "EventSink",
]


class StageExecutionState(IntEnum):
    """Execution state of a single stage.

    States progress forward (with exception of re-triggering after completion).
    IntEnum enables ordered comparisons: state >= PREPARING means execution began.
    """

    PENDING = 0  # Not yet considered
    BLOCKED = 1  # Waiting for upstream stages
    READY = 2  # Can run, waiting for worker
    PREPARING = 3  # Pivot clearing outputs
    WAITING_ON_LOCK = 4  # Waiting for artifact lock
    RUNNING = 5  # Stage function executing
    COMPLETED = 6  # Terminal (ran/cached/blocked/cancelled/failed)


class NodeType(Enum):
    """Node type in the bipartite artifact-stage graph."""

    ARTIFACT = "artifact"
    STAGE = "stage"


class EngineState(Enum):
    """Top-level engine state."""

    IDLE = "idle"  # Not started
    ACTIVE = "active"  # Processing events and executing


# =============================================================================
# Input Events (triggers)
# =============================================================================


class DataArtifactChanged(TypedDict):
    """Dep/Out files changed on disk."""

    type: Literal["data_artifact_changed"]
    paths: list[str]


class CodeOrConfigChanged(TypedDict):
    """Python files or pipeline.py changed.

    ``data_paths`` are the other files the same watch batch changed. It is empty when the
    engine replays reloads it deferred during a run, whose batches' data files it already
    handled.
    """

    type: Literal["code_or_config_changed"]
    paths: list[str]
    data_paths: list[str]


class RunRequested(TypedDict):
    """Explicit run request from CLI, RPC, or agent.

    All fields are required. Callers must provide all fields with their
    default values when creating events.
    """

    type: Literal["run_requested"]
    stages: list[str] | None  # None or [] = all stages
    force: bool
    reason: str  # "cli", "agent:{run_id}", "watch:initial"
    single_stage: bool
    parallel: bool
    max_workers: int | None
    resource_capacity: dict[str, int]
    no_commit: bool
    # The error mode, or None: the session's (``Engine.session_request``), which the engine
    # gives the request when it takes it from its input stream, so a ``set_on_error`` accepted
    # before then reaches it. Each request the engine keeps, queues or runs carries a mode.
    on_error: OnError | None
    cache_dir: pathlib.Path | None
    allow_uncached_incremental: bool
    checkout_missing: bool
    # The remote whose run-cache rows the run reads (`pivot repro --remote-run-cache`), or None
    remote_run_cache: RemoteRef | None
    # The remote the run pushes each stage it finishes to (`pivot repro --push`), or None
    push: RemoteRef | None
    # The id the run of this request runs under, once one is set while the request waits: the
    # one the engine named on its reply stream, or the one it made for the request of a run a
    # restart cancelled. None until then: the engine makes the id when the run starts.
    run_id: str | None
    # Where the engine sends its one answer to this request (``RunReply``), or None: an RPC
    # ``run`` with ``return_run_id: true`` carries one. The stream needs room for that answer.
    reply: ObjectSendStream[RunReply] | None


class RunReply(TypedDict):
    """The engine's one answer to a run request that carries a reply stream: the id of the run
    that runs it, the one it starts or the queued one it joins, or why the engine refused it.
    Exactly one of the three is not None."""

    run_id: str | None
    # The pipeline error when the engine refuses the request because the pipeline is invalid
    error: str | None
    # The stages the request names when a reload removed each of them after the server checked
    # them, before the engine took the request: the engine starts no run for it
    removed_stages: list[str] | None


class CancelRequested(TypedDict):
    """Stop scheduling new stages, let running ones complete."""

    type: Literal["cancel_requested"]


InputEvent = DataArtifactChanged | CodeOrConfigChanged | RunRequested | CancelRequested


# =============================================================================
# Output Events (notifications)
#
# seq and run_id are NotRequired to allow construction without them (e.g. in tests,
# or from code outside Engine). Engine.emit() always stamps both fields at runtime,
# so they are guaranteed present on any event that flows through the engine.
# =============================================================================


class EngineStateChanged(TypedDict):
    """Engine transitioned to a new state."""

    type: Literal["engine_state_changed"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    state: EngineState


class PipelineReloaded(TypedDict):
    """The pipeline was reloaded, or became invalid or valid again; ``error`` says why it is invalid."""

    type: Literal["pipeline_reloaded"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    stages: list[str]  # All stages in topological order
    stages_added: list[str]
    stages_removed: list[str]
    stages_modified: list[str]
    error: str | None


class StagesExpanded(TypedDict):
    """A run added a template's instances (``Pipeline.map``): one stage per file of the
    directory it is mapped over, ``<template>@<key>``, in key order. ``removed`` names each
    instance whose key left that directory's listing and which the run removed (its lock,
    listings and outputs), sorted; absent when it removed none."""

    type: Literal["stages_expanded"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    template: str
    stages: list[str]
    removed: NotRequired[list[str]]


class InstancesRemoved(TypedDict):
    """A run removed the instances a stage of it keeps from when it was mapped
    (``Pipeline.map``), now that the pipeline registers the stage with no map: each
    ``<stage>@<key>``, its lock, listings and outputs, sorted. It comes before any stage of the
    run starts."""

    type: Literal["instances_removed"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    stage: str
    removed: list[str]


class StageStarted(TypedDict):
    """A stage began executing."""

    type: Literal["stage_started"]
    seq: NotRequired[int]
    stage: str
    index: int
    total: int
    run_id: NotRequired[str]
    explanation: NotRequired[StageExplanation | None]


class OutputChangeSummary(TypedDict):
    """Summary of output changes for a single output artifact."""

    identity: ArtifactIdentity
    change_type: str | None  # "added", "modified", "removed", "unchanged", or None if unknown
    output_type: str  # "out", "metric", "plot"
    old_hash: str | None
    new_hash: str | None


class StageCompleted(TypedDict):
    """A stage finished (ran, cached, blocked, cancelled, or failed)."""

    type: Literal["stage_completed"]
    # StageResult's display_reason: what the console prints in place of `reason`.
    display_reason: NotRequired[str]
    seq: NotRequired[int]
    stage: str
    status: CompletionType
    reason: str
    # The outcome and run key of the stage's decision (``skip.decide``); absent for a stage no
    # decision reached (blocked, cancelled, a mapped stage's failed expansion)
    outcome: NotRequired[DecisionOutcome]
    run_key: NotRequired[str | None]
    excused: NotRequired[list[str]]  # as `StageExplanation.excused`
    duration_ms: float
    index: int
    total: int
    run_id: NotRequired[str]
    input_hash: str | None
    output_summary: NotRequired[list[OutputChangeSummary] | None]


class LogLine(TypedDict):
    """A line of output from a running stage."""

    type: Literal["log_line"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    stage: str
    line: str
    is_stderr: bool


class StageStateChanged(TypedDict):
    """Emitted when a stage's execution state changes."""

    type: Literal["stage_state_changed"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    stage: str
    state: StageExecutionState
    previous_state: StageExecutionState


class SinkState(Enum):
    """Sink supervision state."""

    ENABLED = "enabled"
    DISABLED = "disabled"


class SinkStateChanged(TypedDict):
    """Emitted when a sink is disabled or re-enabled by supervision."""

    type: Literal["sink_state_changed"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    sink_id: str
    state: SinkState
    reason: str
    failure_count: int
    backoff_s: float | None


class EngineDiagnostic(TypedDict):
    """Engine-level diagnostic for non-fatal operational issues.

    Emitted when the engine detects an anomaly that doesn't warrant stopping
    execution but should be visible to operators (e.g., deferred event loop
    guard tripped, unexpected state transitions).
    """

    type: Literal["engine_diagnostic"]
    seq: NotRequired[int]
    run_id: NotRequired[str]
    message: str
    detail: str


OutputEvent = (
    EngineStateChanged
    | PipelineReloaded
    | StagesExpanded
    | InstancesRemoved
    | StageStarted
    | StageCompleted
    | StageStateChanged
    | LogLine
    | SinkStateChanged
    | EngineDiagnostic
)


# =============================================================================
# Protocols
# =============================================================================


class EventSource(Protocol):
    """Protocol for async event sources that push events to the engine."""

    async def run(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        """Run the source, pushing events to the send channel.

        The source should run until cancelled via task group cancellation.
        """
        ...


class EventSink(Protocol):
    """Protocol for async event sinks that receive engine output."""

    async def handle(self, event: OutputEvent) -> None:
        """Handle a single output event. Should complete quickly.

        Events are dispatched to each sink via a dedicated bounded queue
        (1024 items), preserving per-sink ordering. Slow sinks do not block
        other sinks; if a sink's queue fills or it raises repeated exceptions
        or times out, it is automatically disabled by the supervision system
        and re-enabled after an exponential backoff.
        """
        ...

    async def close(self) -> None:
        """Clean up resources when engine shuts down."""
        ...
