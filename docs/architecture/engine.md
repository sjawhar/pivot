# Engine Architecture

The Engine is Pivot's central coordinator for all execution paths. It provides a unified event-driven architecture that eliminates divergent code paths between batch and watch modes.

## Overview

```
                          ┌──────────────────────────┐
                          │          Engine          │
                          │  (async coordinator)     │
    ┌─────────────────────┤  Input channel           │
    │                     │        │                 │
    ▼                     │        ▼                 │───────────────┐
┌──────────────┐          │  Event processor         │               │
│ Event Sources│──submit──▶  + Scheduler             │               ▼
│              │          │  + WatchCoordinator      │        ┌──────────────┐
│ Filesystem   │          │        │                 │        │ Event Sinks  │
│ OneShot      │          │        ▼                 │──emit──▶ (supervised) │
│ Agent RPC    │          │    WorkerPool            │        └──────────────┘
└──────────────┘          └──────────────────────────┘
```

## Key Components

### Engine States

The Engine has two states:

| State | Description |
|-------|-------------|
| `IDLE` | Not executing stages |
| `ACTIVE` | Processing events and executing stages |

### Stage Execution States

Each stage has its own execution state, enabling parallel execution tracking:

```python
class StageExecutionState(IntEnum):
    PENDING = 0      # Not yet considered (waiting for upstream)
    BLOCKED = 1      # Upstream failed, cannot run
    READY = 2        # Can run, waiting for worker slot
    PREPARING = 3    # Engine clearing outputs
    WAITING_ON_LOCK = 4  # Worker waiting for artifact locks
    RUNNING = 5      # Stage function executing
    COMPLETED = 6    # Terminal (ran/cached/blocked/cancelled/failed)
```

The IntEnum ordering enables comparisons like `state >= PREPARING` for output filtering.

### Event Sources

Sources push input events via memory channels (`MemoryObjectSendStream[InputEvent]`):

| Source | Events | Use Case |
|--------|--------|----------|
| `FilesystemSource` | `DataArtifactChanged`, `CodeOrConfigChanged` | Watch mode |
| `OneShotSource` | `RunRequested` | Batch mode |
| `AgentRpcSource` | `RunRequested`, `CancelRequested` | Agent RPC control |

For RPC control (agent integration), use `AgentRpcSource` which converts JSON-RPC commands into input events and delegates query methods to an `AgentRpcHandler`.

### Event Sinks

Sinks consume output events via `sink.handle()`:

| Sink | Output | Use Case |
|------|--------|----------|
| `StaticConsoleSink` | Rich terminal (buffered) | Pipe/CI — buffers completions, prints a sorted report when each run ends |
| `LiveConsoleSink` | Rich terminal (live) | TTY — live progress bar with running/completed counts for the current run; log records print above it |
| `ResultCollectorSink` | Dict collection | Programmatic result access |
| `JsonlSink` | JSONL records | `--jsonl` output for machine consumption |
| `EventBuffer` | Ring buffer of the last 1,000 events | Agent RPC polling (`events_since`), at most 1 MiB in each reply |

The CLI chooses between `StaticConsoleSink` and `LiveConsoleSink` automatically based on whether stdout is a TTY. The TUI is **not** a sink — it is a separate package (`pivot-tui`) that connects as a JSON-RPC client. See [TUI Architecture](tui.md).

Both console sinks treat each `engine_state_changed` event as a run boundary: they print the finished run's report and reset their counters, so every watch-mode run reports only its own stages.

When a mapped stage's template (`pipeline.map`) expands, both console sinks print one line at once, such as `demo/cut: expanded into 3 stages`, which names the instances the expansion removed because their key left the producer's listing (`demo/cut: expanded into 2 stages; removed demo/cut@b, whose key left the plan`). They print no line per instance there: each instance appears in the run's report like any stage, and consecutive cached instances collapse into one line as other skips do.

A run that removes the instances a stage keeps from when it was mapped, now that the stage has no `pipeline.map`, prints one line for that stage before any stage starts: `demo/count: no longer mapped; removed demo/count@a, demo/count@b`.

Sinks are supervised by the Engine: each sink receives events via its own bounded
queue. Slow or failing sinks are temporarily disabled and re-enabled after
exponential backoff, emitting `SinkStateChanged` events.

## Bipartite Graph

The Engine maintains a bipartite graph with artifact and stage nodes:

```
[input.csv] ──▶ [preprocess] ──▶ [cleaned.csv] ──▶ [train] ──▶ [model.pkl]
 (artifact)       (stage)         (artifact)        (stage)      (artifact)
```

### Node Types

```python
class NodeType(Enum):
    ARTIFACT = "artifact"  # Files
    STAGE = "stage"        # Functions
```

### Graph Queries

| Query | Description |
|-------|-------------|
| `get_consumers(graph, path)` | Stages that depend on this artifact |
| `get_producer(graph, path)` | Stage that produces this artifact |
| `get_upstream_stages(graph, stage)` | Dependencies of a stage |
| `get_downstream_stages(graph, stage)` | Stages that depend on this one |
| `get_stage_dag(graph)` | Extract stage-only DAG |
| `get_watch_paths(graph)` | All artifact paths for watching |

## Execution Modes

Both batch and watch modes use the same `run()` method with the `exit_on_completion` parameter:

### Batch Mode (`exit_on_completion=True`)

```python
import rich.console

async with Engine(pipeline=pipeline) as engine:
    collector = ResultCollectorSink()
    engine.add_sink(collector)

    console = rich.console.Console()
    engine.add_sink(LiveConsoleSink(console=console))

    engine.add_source(OneShotSource(stages=["train"], force=True, reason="cli"))

    await engine.run(exit_on_completion=True)

    results = await collector.get_results()
```

1. Builds bipartite graph
2. Computes execution order
3. Orchestrates parallel execution
4. Exits when all requested stages complete

### Watch Mode (`exit_on_completion=False`)

```python
async with Engine(pipeline=pipeline, no_commit=True, on_error=OnError.KEEP_GOING) as engine:
    engine.add_source(FilesystemSource(watch_paths=paths))
    # The startup run takes the session's run options, as every later run does. Its request
    # leaves the error mode to the session, which the engine gives it when it takes the request
    engine.add_source(
        OneShotSource.from_request(engine.session_request(None, force=False, reason="startup"))
    )

    await engine.run(exit_on_completion=False)  # Blocks until shutdown
```

1. Starts all sources
2. Processes events from queue
3. Executes affected stages
4. Continues until `engine.shutdown()`

## Event Types

### Input Events

| Event | Trigger | Action |
|-------|---------|--------|
| `DataArtifactChanged` | File modified | Run affected stages |
| `CodeOrConfigChanged` | Python/config modified, with the same watch batch's data files | Reload registry, run all (a session started with targets runs those) |
| `RunRequested` | CLI/RPC command | Run specified stages |
| `CancelRequested` | User interrupt | Stop starting new stages |

### Output Events

| Event | When | Data |
|-------|------|------|
| `EngineStateChanged` | State transition | New state |
| `StageStarted` | Stage begins | Stage name, index |
| `StageCompleted` | Stage finishes | Status, reason, duration |
| `LogLine` | Stage output | Line, is_stderr |
| `PipelineReloaded` | Registry reload, or the pipeline becomes invalid or valid again | Stages list, added/removed/modified, error |
| `StageStateChanged` | State transition | Stage, old/new state |
| `SinkStateChanged` | Sink disabled/enabled | Backoff state |
| `EngineDiagnostic` | Non-fatal anomaly | Message, detail |

## Async Safety

The Engine uses structured concurrency with anyio:

- Only code on the event loop that runs `run()` changes the run state, the requests that wait and the session's options: the engine's own tasks, and synchronous methods that other tasks of that loop call (the RPC handler's queries, `set_on_error`), which do not await, so each runs whole between two awaits of the engine's tasks
- `_emit_lock` orders the engine's own emits on the output stream: the events of one emit reach it together
- Cancellation uses `anyio.Event`, not `threading.Event`

## Agent RPC Integration

Agent RPC control goes through an event source and a handler: `run` and `cancel` become input events, and the handler's queries and `set_on_error` call `Engine` methods from the RPC server's tasks, on the engine's event loop:

```python
from pivot.engine.agent_rpc import AgentRpcSource, AgentRpcHandler, EventBuffer

# Create handler for status/stages/metadata queries
handler = AgentRpcHandler(engine=engine, event_buffer=event_buffer)

# Add RPC source to Engine (converts JSON-RPC to events; queries handled by handler)
engine.add_source(AgentRpcSource(socket_path=socket_path, handler=handler))
# Add the sink for polling
engine.add_sink(event_buffer)
```

## Serve Mode

For headless daemon operation (`pivot repro --watch --serve`), the Engine supports RPC sources:

```python
async with Engine(pipeline=pipeline) as engine:
    event_buffer = EventBuffer()
    handler = AgentRpcHandler(engine=engine, event_buffer=event_buffer)

    engine.add_source(FilesystemSource(watch_paths=paths))
    engine.add_source(AgentRpcSource(socket_path=socket_path, handler=handler))
    engine.add_sink(event_buffer)

    await engine.run(exit_on_completion=False)
```

The session's run options (`--no-commit`, `--keep-going` or `--fail-fast`, `--resources`) go to the `Engine` constructor, once: the startup run is built from them (`OneShotSource.from_request(engine.session_request(...))`), and the runs the engine starts itself for a watched change or a reload, and RPC `run` calls, take them too. A request that `Engine.session_request` builds leaves its error mode to the session (`on_error` is None), and the engine gives it the session's mode when it takes the request from its input stream, so a `set_on_error` accepted before then reaches it: the startup run when the reply comes during the startup snapshot, and an RPC `run` still in the input stream. A run request never changes them, and requests whose options differ never merge into one run (see [Watch mode](watch.md)). Only `Engine.set_on_error`, which the RPC `set_on_error` calls, changes one of them, the error mode. The new mode reaches each request that leaves its mode to the session and that the engine takes after the change, and each request that waits to run. A request with a mode of its own that the engine takes after the change keeps that mode. The run in progress keeps its mode. A watch session whose `OneShotSource` sets options the `Engine` does not hold runs its later runs with the `Engine`'s.

### Serve Mode Components

| Component | Purpose |
|-----------|---------|
| `AgentRpcSource` | JSON-RPC 2.0 over Unix socket |
| `EventBuffer` | Ring buffer for event polling |

### Agent RPC Protocol

The `AgentRpcSource` implements JSON-RPC 2.0 over Unix socket:

**Commands** (`run` and `cancel` become input events):
- `run` - Start a run with optional stages/force, with the session's run options (`AgentRpcHandler.run_request`). With `return_run_id: true`, the reply names the id of the run (`Engine` answers through the request's `reply` stream)
- `cancel` - Request cancellation. The reply is `"accepted"`
- `set_on_error` - Set the session's error mode (`fail`/`keep_going`) through `Engine.set_on_error`. Each run that starts after the reply takes it: the runs the engine starts itself, RPC runs, a queued restart, and a request that waits to replay or for a missing input. The run in progress keeps its mode

**Queries** (handled by `AgentRpcHandler`):
- `status` - Get engine state (idle/active) and the running and pending stages of the run in progress (`Engine.active_stages`)
- `stages` - List registered stages
- `stage_info` - Get deps/outs for a stage
- `explain` - Compute a `StageExplanation`
- `events_since` - Poll buffered output events (requires `EventBuffer` sink), at most 1 MiB in each reply
- `commit` - Persist current workspace state (`pivot commit`)
- `diff_output` - Diff cached outputs for TUI panels

```json
{"jsonrpc": "2.0", "method": "run", "params": {"stages": ["train"]}, "id": 1}
{"jsonrpc": "2.0", "result": "accepted", "id": 1}
{"jsonrpc": "2.0", "method": "events_since", "params": {"version": 0}, "id": 2}
```

### Event Polling

`EventBuffer` keeps the last 1,000 events and gives polling access through `events_since(version)`:

```python
# Poll for new events
result = event_buffer.events_since(last_version)
for versioned_event in result["events"]:
    process(versioned_event["event"])
last_version = result["version"]
```

Each call returns the oldest events after `last_version` that fit in one RPC reply of at most 1 MiB, and `version` is the version of the last of them. To read all events, call it again from that version until `events` is empty. An event that alone does not fit comes shortened, or as an `engine_diagnostic` event in its place (see [Agent Server](agent-server.md#events_since)). Each event comes as a client receives it, every artifact identity in its `{producer, key}` object form (`rpc_wire.py`); the buffer keeps the engine's events unchanged.

## TUI Integration

The TUI (`pivot-tui` package) is **not** an engine sink. It runs in a separate process thread and communicates exclusively via JSON-RPC over the same Unix socket used by `AgentRpcSource`. The CLI's `run_tui_with_engine()` helper coordinates a three-thread model:

| Thread | Role |
|--------|------|
| Main | Textual TUI — signal handlers require main thread |
| Engine | `anyio.run()` with Engine + RPC socket server |
| Poller | Polls `events_since()`, posts `TuiUpdate` messages to app |

The poller thread converts engine output events into typed TUI messages (`TuiStatusMessage`, `TuiLogMessage`, etc.) and feeds them to the Textual app via `post_message()`. UI commands go from the TUI's own RPC client directly to the engine: `stages`, `commit` and `run`, `cancel` when a person confirms the quit prompt in run mode, and `set_on_error` when a person presses `g` in watch mode.

In run mode, `run_tui_with_engine()` waits for the engine thread with no time limit after the TUI exits. After a person's quit, it first stops the engine, which stops the running stages as Ctrl+C does. The command then ends as it ends on Ctrl+C, with two exceptions. When the engine failed, the command ends with the engine's error. After `q` while no stage runs, the command reports the run when the run ended before the quit landed. See [TUI Architecture](tui.md#shutdown).

For details, see [TUI Architecture](tui.md).

## Code Locations

| Component | File |
|-----------|------|
| Engine class | `packages/pivot/src/pivot/engine/engine.py` |
| Run start (the checks before the first stage, shared with each prediction) | `packages/pivot/src/pivot/engine/start.py` |
| Scheduler | `packages/pivot/src/pivot/engine/scheduler.py` |
| Watch coordinator | `packages/pivot/src/pivot/engine/watch.py` |
| Worker pool | `packages/pivot/src/pivot/engine/worker_pool.py` |
| Bipartite graph | `packages/pivot/src/pivot/engine/graph.py` |
| Event types | `packages/pivot/src/pivot/engine/types.py` |
| Event sources | `packages/pivot/src/pivot/engine/sources.py` |
| Event sinks | `packages/pivot/src/pivot/engine/sinks.py` |
| Agent RPC | `packages/pivot/src/pivot/engine/agent_rpc.py` |
| Agent RPC wire encoding | `packages/pivot/src/pivot/engine/rpc_wire.py` |
| TUI launch coordinator | `packages/pivot/src/pivot/cli/_run_common.py` |
| TUI app | `packages/pivot-tui/src/pivot_tui/run.py` |

## See Also

- [Execution Model](execution.md) - Parallel execution details
- [Watch Mode](watch.md) - Watch mode specifics
- [Code Tour](code-tour.md) - Code navigation guide
