# Watch Mode Architecture

Watch mode provides continuous pipeline monitoring and automatic re-execution when dependencies change.

## Overview

Watch mode uses the same Engine as batch mode, with a FilesystemSource for continuous event production:

```bash
pivot repro --watch
```

The Engine monitors:

- **Stage function code** - Python files (`.py`) defining stages
- **Input data files** - Files declared with `pipeline.input()`
- **Configuration files** - `pipeline.py`, `params.yaml`, `params.yml`, `.pivotignore` (`engine/sources.py` `_CONFIG_FILE_NAMES`), and the project's `.pivot/config.yaml`. Every reload reads the project's configuration again, so an edit of `core.state_dir` moves the session's later runs, and the locks they write, to the directory `pivot gc` reads. If the config read refuses a file, the reload is rejected and the session keeps its last good config until an edit fixes it. A run whose pipeline's state directory is no longer the configured one (a link the value names was re-pointed, which no edit announces) marks the pipeline invalid and runs nothing until a reload.

When changes are detected, only affected stages and their downstream dependencies re-run. A
change inside a `pipeline.input()` directory at a path the project's `.pivotignore` names affects
no stage, since the directory's hash leaves it out (`WatchCoordinator._is_ignored_input_change`,
through the engine's one `ignore.IgnoreFilter`). A change inside a stage's directory output is
never left out: a downstream stage depends on that output's whole hash.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                            ENGINE                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────────┐                                               │
│  │ FilesystemSource │  ← Watches via watchfiles (Rust-backed)       │
│  │                  │                                               │
│  │  watchfiles.awatch()                                             │
│  │       │                                                          │
│  │       ▼                                                          │
│  │  send(event)                                                     │
│  └──────────────────┘                                               │
│           │                                                          │
│           │ Input channel (anyio)                                   │
│           ▼                                                          │
│  ┌──────────────────┐                                               │
│  │ run(exit_on_completion=False)  ← Processes events until shutdown │
│  │  + WatchCoordinator policy                                       │
│  │                                                                  │
│  │  1. DataArtifactChanged → compute affected stages                │
│  │  2. CodeOrConfigChanged → reload registry, run targets/all       │
│  │  3. CancelRequested → stop starting new stages                   │
│  └──────────────────┘                                               │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Unified Architecture

The same Engine code handles both batch and watch mode:

| Mode | Entry Point | Event Source |
|------|-------------|--------------|
| Batch (`pivot repro`) | `engine.run(exit_on_completion=True)` | OneShotSource |
| Watch (`pivot repro --watch`) | `engine.run(exit_on_completion=False)` | OneShotSource (startup run) + FilesystemSource |

This unified architecture eliminates divergent code paths between batch and watch modes. Both modes use identical sink configuration, ensuring flags like `--quiet` work consistently.

Every ready stage is settled in the coordinator through `pivot.skip.decide`,
under artifact locks, before a worker is started. Settles can run concurrently;
the worker only executes a stage decided to run. Watch runs consider eligible
local run-cache rows and never read remote rows. RPC `explain` predicts with
the session's run options, so it reads no remote row either.

## Event Flow

### Startup

A watched engine fingerprints every stage before it starts any other source or handles any input event, because a later reload diffs the edited pipeline against those fingerprints. Only the RPC server starts first, so a TUI or agent connects at once. While the snapshot runs, `run` and `commit` are refused at once with error `-32004` ("Engine is starting"), and `explain`, which fingerprints its stage, waits for it. The startup run and the file watcher start after it.

### Data Artifact Changes

When a dependency file changes:

1. FilesystemSource emits `DataArtifactChanged(paths=[...])` for a batch of changes that touches no code or config file
2. WatchCoordinator computes affected stages from bipartite graph
3. Engine executes affected stages and their downstream dependencies
4. StageStarted/StageCompleted events emitted to sinks

Every run of a watch session takes the session's options, which its command line gives (`--no-commit`, `--keep-going` or `--fail-fast`, `--resources`): the startup run, each run a change or a reload starts, and each RPC `run`. An RPC `set_on_error`, which the TUI sends when you press `g`, sets the session's error mode (`Engine.set_on_error`). Each run that starts after its reply takes the new mode: the startup run when the reply comes during the startup snapshot, a run that a change or a reload starts, an RPC `run`, a queued restart, the request of a cancelled run that waits to replay, and a request that a missing input holds. The requests of the startup run and of an RPC `run` have no error mode of their own: the engine gives each one the session's mode when it takes the request. The run in progress keeps the mode that it started with. `set_on_error` merges no two waiting requests itself. Two requests that it leaves with the same options can merge when the first of them replays, unless replies named both ids, so no id that a reply named is lost. A library caller's request with options of its own runs with them, except that while it waits a `set_on_error` gives it the new mode, as it gives every waiting request.

A change that arrives while a run is in progress cancels that run and queues a restart. Queued requests with the same options merge into one restart, which covers the cancelled run's stages and theirs (all stages if any was all), so it never narrows what was going to run. Requests whose options differ never merge: each set of options replays in its own run, the cancelled run's first, then the oldest. One case is different: the cancelled run's request, alone or merged with a waiting request of its options, replays after each waiting request whose run id was made in an earlier second than the id it replays under (an RPC `run`'s id, or the id of a run cancelled before). So a request that waits under an id starts no later than a request that waits under a later id, unless one of two things happens. A run that starts while requests wait takes the first waiting request of its options with it, wherever that request is in the queue, and runs under that request's id: a reload's re-run or the run that starts when a missing input comes back. Or a library caller's request with options of its own waits: a `set_on_error` can give it the session's options, or it can ask for its id itself, and a request that asks for its id can then join a waiting request that no reply named, at that request's earlier place in the queue, under a new id. A waiting request with no id gets its id when its run starts, so it can start before a request that waits under an earlier id. A change that arrives while a run is still cancelling (a running stage has not finished) starts nothing alongside it: it joins the queued restarts. An explicit RPC `cancel`, whether it comes before or after those changes, keeps the cancelled run's own stages out of the restart, so only the changes replay. If a code reload was deferred to the end of that run, every queued restart first loses the stages the reload removed; the reload's re-run then runs first, with the restart of its options folded in, and the others, the cancelled run's included when its options differ, replay after it. A request the engine takes during a reload also waits for the re-run.

While the pipeline is invalid (a missing input, or an edit the reload rejected), queued restarts wait for the run or the reload that fixes it, then replay. A run that a missing input stopped, and whose options differ from the session's, replays after a good reload's re-run, which runs with the session's options and so does not cover it.

### Code or Config Changes

When Python files or `pipeline.py` change:

1. FilesystemSource emits `CodeOrConfigChanged(paths=[...], data_paths=[...])`, one event for the whole batch: `data_paths` holds the batch's other changed files
2. Engine clears import and graph caches, then reloads registry
3. Engine rebuilds bipartite graph and updates WatchCoordinator
4. Engine updates FilesystemSource watch paths
5. Engine re-runs every stage, or, in a session started with targets, those targets: a stage or
   an instance of a mapped stage as given, and a `pipeline.py` target as the stages and mapped
   stages that file holds after the reload. A session left with no target logs it and runs
   nothing.

The files in `data_paths` changed before the reload starts. If the reload starts a re-run of every stage, that re-run checks them and they start no run of their own: an editor that saves several buffers at once, or a checkout that changes `pipeline.py` and an input together, runs each stage once. A session started with targets re-runs only its targets, so its `data_paths` are handled as a data change once the re-run has started, and the stages they affect run as they would for a data change alone. If the reload starts no re-run, `data_paths` is handled as a data change once the reload ends: a pipeline left invalid drops it with a debug log (see below), and a valid pipeline with no stages finds no stage to run. If a run is in progress, the reload waits for that run to end, and `data_paths` is handled at once as a data change.

A reload re-imports `pipeline.py`, fingerprints every stage and checks `params.yaml` in one daemon thread, so the RPC server, the TUI's event polling and cancellation keep running. That thread does every `sys.modules` change the reload makes (dropping project modules, importing the edited ones); the event loop then swaps in the new pipeline, emits `PipelineReloaded` and starts the re-run. Until the re-run has started, `run` and `commit` are refused at once with error `-32004` ("Engine is reloading"), and `explain` waits for the new pipeline. Reloads run one at a time. Ctrl-C or SIGTERM stops watch mode at once, even while an import is slow or never returns: the engine abandons the reload thread, and interpreter shutdown does not wait for a daemon thread. Cancelling the `FilesystemSource` also sets its watcher's stop event, so the watch thread ends within one poll step instead of at its 5 s timeout.

Before importing user code, the reload accepts the new configuration and records its resolved state
directory, including a symlink's current target. A refused configuration keeps the last good config
and directory and prevents the import. Completed manifest-cache candidates stay in their producing
directory, whether buffered or persisted, even when a reload is cancelled or rejected. Cache lookups
still validate source digests and recorded evidence before reusing a candidate; a successful reload
can replace it under the same key.

A pipeline is invalid when it fails to load (a syntax error, no `pipeline` variable), a stage fails to fingerprint, or `params.yaml` fails its checks (it does not parse, a key names no stage, or a field is not one of the stage's params; a value a stage's params field rejects, a mapped stage's or one instance's included, makes each stage that reads it `cannot_run` instead), whether the startup snapshot finds it or an edit introduces it. An edit that closes a cycle in the stage graph makes the reload invalid too; a session that starts with a cycle ends with the run's error instead, as `pivot repro` refuses it. A reload's config read also marks the pipeline invalid when it refuses a file. A run marks the pipeline invalid too, without running anything, when it loads a `params.yaml` that fails a check the run still makes before any stage starts, when a stage requests more of a resource than its capacity, or when a missing input leaves it no stage to run (`Stage '<stage>' depends on input '<name>' (path <path>), which does not exist`), as when an edit adds a stage before the file it reads exists. Neither those checks nor the run's own load check the values of ordinary stages and their ordinary variants: a value one's params class rejects, at startup or after an edit, makes that stage decide `cannot_run` and start no worker, as outside watch mode, and the other stages run as the run decides them. The Engine then logs `Pipeline invalid: <error>` and `Pipeline invalid - waiting for fix`, and emits `PipelineReloaded` with `error` set and the stages of the pipeline it still holds. While the pipeline is invalid, nothing runs and nothing is committed: RPC `run` and `commit` are refused with error `-32003`, and data changes and the startup run are dropped with a debug log, unless an input is missing (below). Data edited meanwhile therefore still differs from the stage locks, so the next edit that loads a good pipeline clears the error, reloads and reruns those stages.

A missing input is fixed by creating the file. Every input lies inside the watched project root, so the watcher reports the creation as a data change, though a file that arrives inside a new directory (`mkdir -p` then a write, `mv` of a tree, `cp -r`, `tar -x`) is reported as the directory alone, which maps to no stage. While a missing input keeps the pipeline invalid, the Engine decides admission once after filtering the data-event batch: it checks the inputs again only if at least one path is the missing input or a directory that would contain it. Every other batch, including one that maps to an existing stage, is handled as when the pipeline is invalid on main: its run request is ignored. For an input reached through an existing symlink in the project, the Engine compares both the declared path and the physical path with existing symlink components resolved, so moving the input tree into either spelling's directory also checks the input. Any other change, such as the session's own output written inside the project, is handled as when the pipeline is valid. If missing inputs still leave no stage to run, the Engine reports the pipeline invalid again and runs nothing; otherwise it emits `PipelineReloaded` with `error` unset and runs the stages it can, skipping the rest with a warning. That run covers the stages of the run the missing input stopped, with the changed files' stages.

### Output Filtering

Stage outputs are filtered to prevent infinite loops. The Engine tracks stage execution state:

- Outputs of PREPARING/WAITING_ON_LOCK/RUNNING stages are filtered
- Changes are deferred and processed after COMPLETED

## JSON Output Mode

For IDE integrations and automation:

```bash
pivot repro --watch --json
```

`pivot repro` first prints a `schema_version` line, then a JsonlSink emits newline-delimited JSON events on stdout:

| Event Type | Description |
|------------|-------------|
| `schema_version` | First line (version: 4, since `instances_removed` was added) |
| `stage_start` | Stage began execution (stage, index, total) |
| `stage_complete` | Stage finished (stage, status, reason, duration_ms, index, total), with additive `outcome` and `run_key` when a decision was made. A target an embedder's `before_run` hook refused (`pivot.api`) gets one too, right after `schema_version`, with status `failed`, the hook's reason, `duration_ms` 0 and a `timestamp` instead of `index`/`total`, and no decision fields: it is not counted in the run's numbering |
| `stages_expanded` | A mapped stage's template (`pipeline.map`) added its instances to the run (template, stages: the instance names `<template>@<key>` in key order; removed, only when the expansion removed instances whose key left the producer's listing: their names, sorted). It comes before any of those instances starts; the `total` of later `stage_start`/`stage_complete` events counts them |
| `instances_removed` | A run removed the instances a stage of it keeps from when it was mapped, now that it has no `pipeline.map` (stage; removed: the instance names `<stage>@<key>`, sorted). It comes before any stage starts |
| `engine_state_changed` | The Engine became `active` or `idle` (state) |
| `pipeline_reloaded` | The pipeline was reloaded, or became invalid or valid again (stages, stages_added, stages_removed, stages_modified, error, seq, run_id). `error` is set while the pipeline is invalid and null once it is valid, including when it becomes valid again without a reload |

Note: JsonlSink renames the engine's `stage_started` and `stage_completed` to the existing `pivot repro --json` names for backwards compatibility, forwards `stages_expanded` with only its template, stages and removed, and `instances_removed` with only its stage and removed, and forwards `pipeline_reloaded` as the Engine emits it. Log lines (on stderr) and the other engine events are not emitted in JSON mode.

`outcome` is `skip`, `restore`, `run_cache`, `run`, `cannot_run` or `waits`.
`run_key` is the full 64-hex key, or null when inputs are unknown. Blocked,
cancelled and expansion-failure events have no decision fields. These additions
do not change schema version 4.

## Worker Pool Management

### Code Change Handling

When Python files change, `WorkerPool.restart()` replaces the workers, starting the reloaded
run's width of fresh workers together (see [Pool Size](execution.md#pool-size)). Across all
pipelines with `--keep-going`, or after `set_on_error` set the mode `keep_going`, the reload
re-runs only the stages a missing dependency leaves
runnable. A missing tracked file still stops the re-run: a watch session is never in leave-out
mode, so the re-run's pre-flight raises `TrackedFileMissingError` before any stage runs (see
[Missing inputs](execution.md#missing-inputs)).

**Why restart instead of hot reload?**

Hot reload via `importlib.reload()` has fundamental issues:

- **Import staleness**: Modules that import the reloaded module still have old references
- **cloudpickle caching**: May serve cached pickles with old code
- **Module-level side effects**: Re-execute on reload

The Engine performs a **full module clear** before restart:

1. Removes all project modules from `sys.modules`
2. Calls `importlib.invalidate_caches()`
3. Restarts workers with fresh Python interpreters

### Warm Workers

One watch Engine keeps its workers warm across re-runs. Before reusing those workers, Pivot
checks the user-code modules they imported and replaces the pool when a source file changed.
Code reloads also replace workers so they execute the reloaded pipeline.

## Debouncing

Changes are debounced to prevent rapid file saves from triggering multiple runs:

- **Quiet period:** Configurable via `--debounce` CLI flag or `watch.debounce` config
- **Maximum wait:** 5 seconds (prevents indefinite blocking during continuous saves)

## Error Handling

### Execution Errors

Stage failures don't stop the watch loop. Fix the error and save - the pipeline automatically re-runs.

### Invalid Pipeline Errors

Syntax errors or circular dependencies are reported and the Engine waits for a fix. The previous valid stage list remains until the error is resolved.

## Graceful Shutdown

Without `--tui`, on `Ctrl+C` at the terminal, and on a `SIGTERM` to the `pivot` command's plain watch or serve mode (once or several times, to the process or its process group), Pivot takes the same steps:

1. Each running stage's worker receives the stop. Python delivery and unwinding determine
   which handlers and cleanup run; nothing a stopped stage produced is committed (see
   [Stopping mid-stage](./execution.md#stopping-mid-stage)).
2. Pivot waits up to 10 s after it signals the workers, then kills any left with their child processes.
3. FilesystemSource stops watching
4. Resources are released

In watch TUI mode (`pivot repro --watch --tui`), quitting the TUI requests watch-engine cancellation, joins the event poller, and waits only for the CLI-owned `FilesystemSource` (`stop_and_wait()`) so its native watcher stops and closes before process finalization rather than being left to interpreter shutdown. It does not join the watch engine thread, unrelated shielded engine work, stage worker cleanup, or an uncooperative reload import thread, so quit stays prompt even if a reload import hangs or a coordinator operation waits on a lock (see [TUI Shutdown](./tui.md#shutdown)).

RPC teardown is asynchronous relative to watch-TUI return. The RPC source owns its adopted
socket claim until `AgentRpcSource.run()` finishes its real cleanup and releases it. Blocking
`commit`, `diff_output` or `explain` query workers may retain that claim after the CLI returns;
watch-TUI does not wait for them. The 2 s socket-wait backstop does not bound their work or the
source's whole teardown.

## Performance

| Operation | Latency |
|-----------|---------|
| File change detection | <50ms (watchfiles Rust layer) |
| Debounce quiet period | 300ms default |
| Worker restart | ~300ms (process spawn + imports) |
| Total code change → execution start | ~500ms |

## Limitations

- **Worker restart latency**: Code changes have ~300ms overhead for worker restart
- **Stage-level cancellation over RPC**: an RPC `cancel` lets running stages complete; only `Ctrl+C` at the terminal, a `SIGTERM` to plain watch or serve, or the death of the Pivot process, stops them mid-stage
- **Single machine**: Not designed for distributed execution

## See Also

- [Watch Mode Guide](../guides/watch-mode.md) - User guide for watch mode
- [Execution Model](./execution.md) - Batch execution architecture
