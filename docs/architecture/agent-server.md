# Agent Server

The Agent Server provides a JSON-RPC interface for external tools to interact with Pivot's watch mode.

## Overview

When running in watch mode with the TUI, Pivot starts an Agent Server that exposes pipeline operations over a Unix socket. This enables IDE integrations, external automation tools, and custom interfaces to control pipeline execution.

## Protocol

**Transport:** Unix domain socket. `pivot repro --watch --serve`, `pivot repro --watch --tui` and the one-shot `pivot repro --tui` and `pivot run --tui` all listen on `agent.sock` in the state directory (`core.state_dir`, `.pivot` by default). A socket address holds at most 108 bytes on Linux and 104 on macOS; Pivot serves a project at any depth, and a client of a deeper project connects by the state directory's path relative to the project root, `.pivot/agent.sock` in the default layout, as in the example below. The `pivot` command's serve mode stops on SIGTERM as it does on Ctrl-C, including a stop sent more than once or to its whole process group (GNU `timeout`, `systemctl stop`): it removes the socket and its worker pool's temporary directory and exits 0. A SIGKILL leaves the socket, which the next start removes. Serve takes a stop signal only if it is at its default when `pivot` starts. A signal that whatever launched `pivot` ignored (`env --ignore-signal`, `trap ''`) or gave a handler (a C program that embeds Python, an `LD_PRELOAD` library, Python startup code) belongs to that launcher, and serve leaves it alone. Serve run in-process (`pivot.cli.main()` or the Click group) changes no signal state: the caller's own handlers decide what SIGTERM does, and the caller owns shutdown.

**Protocol:** JSON-RPC 2.0

**Security:** Socket permissions `0o600` (owner-only read/write)

**Connections:** A client can keep a connection open for as long as it needs it. There is no normal receive idle timeout: the server never closes a connection because its client is silent. It closes a connection only in these three cases:

1. The client closes its end. A client process that dies closes its end too, because the kernel closes its socket.
2. A message breaks the framing: 1 MiB (1,048,576 bytes) arrives with no newline. The server sends error `-32600` "Request too large" with `"id": null`, then closes the connection.
3. The server stops. The client reads an end of stream, possibly after bytes already sent. A request the server has not answered gets no reply. With successful cleanup, a new connection queued at the stop also reads an end of stream, not a reset. Cleanup failures and the drain's limits can leave some queued connections unaccepted, as described below.

At a stop, the server ends socket waits by readiness, not cancellation. An explicit wake ends the listener's readiness wait. Shutting down each connection's socket ends a waiting receive by an end of stream. It ends a waiting send by a broken pipe. Each socket wait is shielded from the stop's cancellation. Request handling that waits on no socket remains cancellable.

Before draining queued connections, the server removes its socket pathname while the listener remains open. It checks the bound socket's device and inode with `lstat`. A replacement socket or symbolic link remains untouched. Successful removal stops new clients that connect by that pathname. A hard link to the socket, or a symbolic link to the socket after a rename, still reaches the listener.

While serving, the server keeps one separately opened `/dev/null` descriptor in reserve. It closes that reserve before accepting queued connections serially. For each accepted connection, it shuts down the socket, reads the queued bytes, then closes it. Queued clients read EOF after any bytes already sent. Startup failures and other exits also close the reserve.

Closing the reserve releases one descriptor slot and one file-table entry. Another allocation can take that capacity before an accept. If reserve allocation fails at startup, the server preserves that error and publishes no readiness.

Cleanup never raises an `OSError`. If path lookup or removal fails, cleanup logs one warning and still attempts the drain. Every drain has two limits, also after a successful removal. It accepts at most the listener's backlog plus one connection (65,537), which is the most that a queue holds when no client refills it. It checks a 0.25 s deadline between nonblocking accepts. These limits keep clients that refill the backlog through another path to the socket from extending shutdown. The deadline can also end the drain of a backlog too large to drain in 0.25 s. When a limit ends the drain while connections remain queued, cleanup logs one warning.

A pathname that cleanup cannot remove can remain after the listener closes.

If an accept still fails with `EMFILE`, `ENFILE` or another `OSError`, the drain stops without retrying. Cleanup logs at most one warning, even when more than one cleanup operation fails or a limit also ends the drain. A normal stop remains successful. An exception or cancellation already in progress remains unchanged. Only clients left unaccepted by a cleanup failure or a drain limit may receive a reset.

The server ends within 2 s of the stop. A `commit`, `diff_output` or `explain` already running in a worker thread is the exception. The server waits for that thread, then ends within 2 s of the thread's end, without sending a reply. A 2 s backstop starts only at the stop. It cancels a socket wait only if a defect left it pending. It is not an idle timeout during normal serving.

A request that the server cannot answer because of an error inside the server gets error `-32603` "Internal error" with its `id`, and the server logs the error. A line that the server cannot read as JSON gets error `-32700` "Parse error". In both cases the connection stays open (see [Error Codes](#error-codes)).

The server reads the lines of one connection one at a time, and it answers each line before it reads the next one. It serves all connections at the same time.

When the server cannot accept a connection (for example, the process has no free file descriptor: `EMFILE` or `ENFILE`), it waits 0.1 s and tries again. It logs the first failure as a warning. It logs each next failure at debug level, until an accept succeeds. The server does not stop, and its socket stays open, so it accepts the connections that come later once a file descriptor is free. The connection whose accept failed can be reset, depending on the kernel. So when a connection ends before its client gets a reply, the client connects again.

**One server for each socket:** Each command that serves the socket first takes an exclusive `flock` on the socket's lock file, `<state dir>/locks/agent.sock.lock` (for a socket at another path, `locks/<socket name>.lock` in the socket's directory), before it probes or removes anything at the socket path. It makes `locks/` and the lock file when they are missing. The server holds the lock from this check until its listener closes, its start fails, or its process dies: the kernel releases it then, SIGKILL included. Pivot never deletes the lock file. While another server holds the lock, the command exits 1 before it starts a worker or the TUI, whatever the socket path holds (also when a person removed the running server's socket), and it leaves the path as it stands. Its message names the socket path, relative to the project root when the path is inside the project: `A server already listens on .pivot/agent.sock. Stop it, or remove .pivot/agent.sock if no server runs.` The first server keeps its socket and its clients.

Where the lock cannot be made or taken, the command also exits 1 before it starts a worker or the TUI, and before it probes or removes anything: `Cannot lock .pivot/locks/agent.sock.lock for .pivot/agent.sock: <reason>.` This happens, for example, when the state directory is missing, or cannot be written while it has no `locks/`; when `locks` is not a directory, or cannot be written while it has no lock file; when the lock path is a symbolic link or not a regular file; and when the filesystem's `flock` fails, as on NFS whose lock manager does not run. The lock needs a filesystem whose `flock` works, as the artifact locks in `locks/` do.

Holding the lock, the command probes the socket with an owned nonblocking UNIX socket. A completed connect or one that would block because the listener's backlog is full makes it exit 1 with the message above. The probe waits on nothing, so a stop during startup cancels no socket wait. The probe uses the same short directory address for long paths as the listener does. When no server listens on the socket file (a stale socket, for example after a SIGKILL), the new server removes the file and starts. It also removes a regular file, a FIFO or a symbolic link at the path. A directory at the path, or a socket that refuses the connect for lack of access, also makes the command exit 1. A server of an older Pivot release takes no lock, and removing the lock file while a server runs takes away the lock's protection: a new server then finds the running server by the probe alone.

Example request:

```json
{
  "jsonrpc": "2.0",
  "method": "run",
  "params": {"stages": ["train"], "force": false},
  "id": 1
}
```

Example response:

```json
{
  "jsonrpc": "2.0",
  "result": "accepted",
  "id": 1
}
```

**Artifact identities:** every artifact identity in a response is sent as an object `{"producer": "<stage>", "key": "<output key or null>"}`. That covers `stage_info`, `explain`, and the events returned by `events_since`, including each `stage_completed.output_summary[].identity`.

**URL credentials:** each reason and error text of the events `events_since` returns (`stage_completed` `reason` and `display_reason`, `pipeline_reloaded` `error`, `engine_diagnostic` `message` and `detail`, `sink_state_changed` `reason`, and the `reason` of a `stage_started` explanation), an `explain` result's `reason`, and every error message show `***` in place of a URL's user-info (`https://user:token@host/repo.git` → `https://***@host/repo.git`). Other fields, such as the parameter values of an explanation, and a stage's own output lines (`log_line`) are sent as they are.

## Available Methods

| Method | Type | Params | Description |
|--------|------|--------|-------------|
| `run` | Command | `stages?`, `force?`, `return_run_id?` | Queue a run. The reply is `"accepted"`, or the run's id with `return_run_id: true` |
| `cancel` | Command | - | Stop the run in progress from starting new stages. The reply is `"accepted"` |
| `set_on_error` | Command | `mode` | Set the session's error mode (`"fail"` or `"keep_going"`) for each run that starts after the reply |
| `status` | Query | - | Get the engine's state and the running and pending stages of the run in progress |
| `stages` | Query | - | List the registered stages and the mapped stages' templates |
| `stage_info` | Query | `stage` | Get detailed info for a specific stage |
| `explain` | Query | `stage` | Get explanation of why a stage will run |
| `events_since` | Query | `version?` | Poll for the events after a version cursor, at most 1 MiB in each reply |
| `commit` | Query | - | Commit pending output changes |
| `diff_output` | Query | `path`, `old_hash?`, `new_hash?`, `max_rows?` | Get diff of an output file, read in the format its path's extension names (CSV, JSON or JSONL) |

### run

Queue stages for execution. The run takes the options of the session that serves the socket, as its command line gives them (`--no-commit`, `--keep-going` or `--fail-fast`, `--resources`), with the error mode that [set_on_error](#set_on_error) set, if it was called. A run that arrives while another runs cancels it, and both replay: merged into one run when their options are the same, else one after the other (see [Watch mode](watch.md)).

**Parameters:**

- `stages` (optional): List of stage names to run. If omitted, runs all stages.
- `force` (optional): If true, ignore cache and force re-execution.
- `return_run_id` (optional, default `false`): If true, the reply gives the id of the run in place of `"accepted"`.

**Returns:** without `return_run_id`, or with `false`: `"accepted"`. The server sends this reply before the engine reads the request. The engine's events report the run (`events_since`).

With `return_run_id: true`: `{"run_id": "<id>"}`. The server sends this reply when the engine takes the request. The id names the run that the request starts, or the queued run that it joins:

- When no run or reload is in progress, the request starts a run, and the reply names that run.
- When a run is in progress, the engine queues a restart for the request and cancels the run, unless the run is already cancelling. The reply names the restart.
- When a queued restart with the same options waits, the request joins it, and the reply names that restart.
- When the engine takes a request during a reload, it queues the request, and the reply names the queued run. The request joins the reload's re-run when the reload starts one with the same options, and runs after that re-run otherwise. After a rejected reload, the same holds for the re-run of the reload that fixes the pipeline. When a good reload starts no re-run, the request replays once the reload ends. When the reload removes each stage the request names, the engine drops it, and its id ends as rule 1 of [Waiting on a run](#waiting-on-a-run) says.

Every event of that run carries the id in its `run_id` field. [Waiting on a run](#waiting-on-a-run) tells how a client finds the end of the run. While the server waits for the engine, it reads no other line of that connection. A notification (no `id` member) with `return_run_id: true` gets no reply, and the server does not wait for the engine.

A run id starts with the UTC time at which the engine made it (`YYYYMMDD_HHMMSS_` and 8 hexadecimal digits). The engine makes the id of a queued request with `return_run_id: true` when it queues the request. So a run id can carry the time of its request, not the time at which its run started.

A reload can remove stages of a `run` after the server checked them and before the engine reads the request. The engine then drops those stages, and the run runs the others. When the reload removed all of them, no run starts, and a request with `return_run_id: true` gets error `-32001` (see the errors below).

**Errors:**

- `-32602` "Invalid params: return_run_id must be boolean": `return_run_id` is not a boolean (for example `"yes"`, `1` or `null`). The request does not reach the engine.
- `-32001` "Unknown stages: <stages>": a stage in `stages` is not in the pipeline when the server checks it. With `return_run_id: true`, the request also gets this error, naming all its stages, when a reload removes each of them before the engine reads the request.
- `-32003` "Pipeline invalid - waiting for fix: <error>": the pipeline is invalid when the server checks it. With `return_run_id: true`, the request also gets this error when the pipeline becomes invalid before the engine reads the request, unless a reload is in progress: the request then waits instead. If a reload removed each of its stages before the engine reads it, `-32001` takes precedence.

**Example:**

```json
// Request
{"jsonrpc": "2.0", "method": "run", "params": {"stages": ["preprocess", "train"]}, "id": 1}

// Response
{"jsonrpc": "2.0", "result": "accepted", "id": 1}

// Request
{"jsonrpc": "2.0", "method": "run", "params": {"stages": ["train"], "return_run_id": true}, "id": 2}

// Response
{"jsonrpc": "2.0", "result": {"run_id": "20261206_101500_1a2b3c4d"}, "id": 2}
```

### status

Get the engine's state and the stages of the run in progress.

**Parameters:** None

**Returns:**

- `state`: `"active"` while a run is in progress, else `"idle"`
- `running`: the stages of the run in progress that prepare, wait on an artifact lock, or run
- `pending`: the stages of the run in progress that wait to start: pending, blocked or ready

Each list keeps the order of the run's schedule. Neither list holds a stage that has its result in this run (it ran, was cached, failed, was blocked or was cancelled), or a template of `pipeline.map`. An instance that a template added is in the list of its state. While no run is in progress, both lists are empty. They are also empty from the start of a run until the run has built its schedule.

**Example:**

```json
// Request
{"jsonrpc": "2.0", "method": "status", "id": 2}

// Response
{
  "jsonrpc": "2.0",
  "result": {
    "state": "active",
    "running": ["train"],
    "pending": ["evaluate"]
  },
  "id": 2
}
```

### stages

List the registered stages, and each template of a mapped stage (`pipeline.map`) with the instances it expanded into.

**Parameters:** None

**Returns:**

- `stages`: The stage names: every stage the pipeline registered, and each instance a run has expanded so far (`<template>@<key>`). Never a template.
- `templates`: Each template's name mapped to its instances in key order (`Pipeline.instances_of`). An empty list means the template has not expanded yet, or expanded over an empty directory; the `stages_expanded` event tells the two apart. A run expands a template once the stages upstream of it finish, and each run starts with every template unexpanded.

**Example:**

```json
// Request
{"jsonrpc": "2.0", "method": "stages", "id": 3}

// Response
{
  "jsonrpc": "2.0",
  "result": {
    "stages": ["demo/plan", "demo/cut@a", "demo/cut@b"],
    "templates": {"demo/cut": ["demo/cut@a", "demo/cut@b"], "demo/report": []}
  },
  "id": 3
}
```

The TUI asks once it connects, and again after each reload, so that a template's row reads "not yet expanded" before the `stages_expanded` event arrives.

### explain

The `explain` query takes `stage` and predicts through `pivot.skip.decide`, as
`pivot status --explain` does. A decided stage or instance retains all existing
explanation fields and adds `outcome`, `run_key` and `waits_on`. The six outcomes
are `skip`, `restore`, `run_cache`, `run`, `cannot_run` and `waits`. The run key
is the full 64-hex key when inputs are known, otherwise null. `waits_on` names
direct producers that must finish first, not every stale ancestor, and, for a
stage that reads a path an existing instance of a waiting mapped stage holds,
that mapped stage.

Local rows are always considered when eligible. The query predicts with the
options of the run it predicts (below): a watch or serve session reads no remote
run-cache row, whatever `remote.run_cache` says, and a one-shot `--tui` run reads
none either; under that run's `--no-commit` the query plans a run that commits
nothing (no instance is removed, and an expansion reads its producer's keys as
that run reads them), under its `--force` one that forces every stage, under its
`--checkout-missing` one whose restore brings back each missing tracked file it
can, as `pivot repro --dry-run --checkout-missing` foresees it, and, for a
one-shot run across every pipeline with `--keep-going`, one that leaves out each
stage a missing input breaks, a reader of a missing tracked file included, and
each target whose stage it leaves out. The query restores nothing and downloads
no objects into the cache.
Where that run's start refuses before any stage at its state-directory check (no
state database there, and none can be made) or at its `--checkout-missing`
restore of the missing tracked files (one that fails outside leave-out mode),
the query answers each stage `cannot_run`, with that refusal as its reason and no
run key, as `pivot status` answers a state directory it cannot use. A
`params.yaml` the start cannot load fails the query with that error. The query
takes none of the start's other refusals, as `pivot status` takes none: the
checks of the state and source files the pipeline loaded with, of the project's
registration in the cache, of a state database this user cannot write or whose
write lock its filesystem refuses (`flock()`), of a missing input outside
leave-out mode (each stage that reads one is `cannot_run`), of a plain stage's
incremental outputs and of the resources.

The query predicts one run. In a one-shot `pivot repro --tui` it is that
command's own run, of its targets. In a watch or serve session it is the
session's rerun, the run a reload starts, of the stages that reload takes
(`Engine.rerun_stages`): every stage for an untargeted session; for a targeted
one, its targets and the stages of each `pipeline.py` it names, as the file holds
them now; none where a reload left it no target. Across every pipeline with
`--keep-going`, the reload leaves out the stages a missing input breaks before the
rerun starts, as the disk holds their inputs, unless that leaves none, when it
reruns every stage, and each target whose stage it leaves out. A reload comes only
from a watching session, whose rerun's start is not in leave-out mode: it leaves
no stage out for a missing tracked file, but refuses before any stage runs with
`TrackedFileMissingError` where any tracked file is missing. The query does not
take that refusal, one of the start's other refusals above (a missing input
outside leave-out mode): it explains the stages the reload names. Like that start,
it plans as a watching run, never as a run given targets, whatever the session
targets: it looks for no missing tracked file, and a mapped stage whose instance
would write over one expands, as `pivot status` expands it. The query walks
the stages that run takes, its targets as given, so an instance target adds that
instance alone, and explains the stage from that walk, since a stage the run
settles first can change what the stage reads, such as a directory its restore
makes writable or an instance an expansion removes. An instance target whose key
its mapped stage's source no longer holds fails that mapped stage with the run's
reason, and the query explains the mapped stage and each instance of it with that
failure. It does not predict an RPC `run` that names other stages, or a `run` with
no stages, which runs every stage. A stage outside that run, such as an instance
the run does not add, is explained by the walk of its own run, with the same
options outside leave-out mode. The walk gives the warnings logged while it
decides the stage and the stages its own run takes; of every other stage it holds
back, in its own thread, the warnings of its steps and removals, which
`pivot.status` and `pivot.orphans` log, and gives any other warning, a read's
included. It saves the file hashes it read, of every stage it walks, as `pivot
status` does.

`stage_completed` events returned by `events_since` also carry the additive
`outcome` and `run_key` fields when a stage decision was made. They are absent
on events without a decision, such as blocked, cancelled or expansion-failure
results. Execution's JSONL schema remains version 4.

### Mapped stage names in `run`, `stage_info` and `explain`

A template (`demo/cut`) and an instance (`demo/cut@a`) are names these methods take, as the CLI does. `engine/stage_queries.py` answers all three:

- `run` takes both: a run reaches an instance through its template and adds that instance alone, with its chain.
- `stage_info` of a template gives the stage as declared, its mapped dependency reading the producer's whole directory. An instance the template has expanded into gives its own info; any other instance of it is refused with what it waits for, the first of these that holds:
  - the running or latest run failed the template, or a template it is mapped over (`Engine.expansion_failure`): `'demo/cut@a' is not yet expanded: 'demo/cut' failed in the latest run: cannot expand over the files of 'demo/plan': ...`, or `'demo/build' is mapped over 'demo/cut', which failed in the latest run: ...`;
  - the run's targets named other instances of it: `'demo/cut@b' is not yet expanded: 'demo/cut' added only the instances its run's targets name`;
  - otherwise: `'demo/cut@a' is not yet expanded: 'demo/cut' adds its instances when a run finds 'demo/plan' current`.
- `explain` of a template explains each instance it expanded into: `will_run` is true when one would run, and `reason` reads `Expanded into 3 stages; would run: demo/cut@b (Input dependencies changed)` or `Expanded into 3 stages; none would run`. A template that has not expanded, or an instance not expanded, is decided afresh on an expanded copy of the pipeline, as `stage_decisions` decides it and as the session's next run expands it from the start, never from the record of a run that failed it: a template that expands is explained by its instances, and an instance it adds by its own decision; a template whose expansion is refused, or an instance of it, gets `will_run: true` and the refusal itself as its reason, as the run fails it; one that waits gets `will_run: true` and a reason starting `Not yet expanded:`, followed by what it waits for.
- Once a run has read the producer's files to expand a template (`Engine.expansion_keys`: until the next run starts), an instance whose key no file has names no stage: `stage_info` and `explain` refuse it as `pivot status` refuses its name, `Unknown stage(s): demo/cut@zzz`. Where the predicted run's own targets name such an instance, that run fails its template instead, and `explain` of the template or of any instance of it answers with that failure: `cannot_run`, its reason the run's.
- `explain` runs the shared prediction walk in a worker thread while holding `Engine.reading_registry()`: a run start's removal of the instances, and an expansion's adding them, wait until the walk has read the registry. The walk reads `params.yaml` in the thread, not from an event-loop snapshot of the overrides. The engine's state names the run the query predicts on the event loop (`Engine.run_prediction`), and the thread names a session rerun's stages from it (`RunPrediction.predicted`), so that rerun's check of the stages' inputs on disk does not block the event loop.
- `commit` reads the registry in its worker thread, so it holds `Engine.reading_registry()` while the thread runs: a run start's removal of the instances, and an expansion's adding them, wait until the commit has read every stage.

An expanded template's summary has no single stage outcome or run key.
An unexpanded template or instance carries `run_key: null` and the outcome
`stage_decisions` names: `cannot_run` with `waits_on: []` while its expansion
is refused, else `waits` with the mapped stages or producer it waits for.

### cancel

Stop the run in progress from starting new stages.

**Parameters:** None

**Returns:** `"accepted"`, also when no run is in progress.

During a run, the engine starts no new stage. Each stage that runs goes on to its end, so its outputs are in a consistent state. Each stage that is ready or pending ends with status `cancelled` and reason `"cancelled"`.

### set_on_error

Set the error mode of the session that serves the socket.

**Parameters:**

- `mode`: `"fail"`, as `--fail-fast`, or `"keep_going"`, as `--keep-going`.

**Returns:** `true`

Each run that starts after the reply takes the new mode:

- a run that a file change or a reload starts, and a run that `run` starts, also a `run` sent before the reply that the engine takes after it
- a restart that waits in the queue
- the request of a cancelled run that waits to replay
- a request that waits for a missing input

The run in progress keeps the mode that it started with. The change merges no two waiting requests, and it changes no run id. A `mode` that is not `"fail"` or `"keep_going"` gets error `-32602`.

### events_since

Poll for the events after a version.

**Parameters:**

- `version` (optional, default `0`): the version of the last event that the client read, an integer from 0 to 2^63 - 1. Another value gets error `-32602`.

**Returns:**

- `version`: the version of the last event in this reply. When the reply holds no event, the newest version.
- `events`: the oldest events after `version`, in order, each as `{"version": <n>, "event": {...}}`: the events after the kept event of that version, also when the versions wrapped from 2^63 - 1 back to 1 between them. A version that no kept event has gets the oldest kept events.

Each reply, as one line with its newline, holds at most 1,048,576 bytes (1 MiB). The bound counts bytes as the server sends them, and the server writes each character outside ASCII as `\uXXXX`. A reply holds as many whole events as fit, and at least one event when one waits. To get the next events, poll again from the reply's `version`.

When one event alone does not fit, the reply holds that event alone:

1. The server shortens the event's string values, the longest first, until the event fits. Each shortened value keeps at least its first 1,024 characters and ends with `… [<n> characters cut]`, where `<n>` is the number of characters cut. The server never shortens the event's `type` or `run_id`, and it shortens a value only when the cut makes the value shorter.
2. If the event still does not fit, the reply holds an `engine_diagnostic` event in its place, with the same version, `seq` and `run_id`. Its `message` is `Event <type> of <size> bytes left out of this reply`, where `<size>` is the size of the event's JSON text. Its `detail` is `The event did not fit in one events_since reply of at most 1048576 bytes.`

The server shortens only the copy in the reply. The console and the `--jsonl` output get each event whole.

A request `id` so long that a reply which repeats it has no room for one event gets error `-32600` "Request id too long" with `"id": null`.

## Waiting on a run

A client that sends `run` with `return_run_id: true` gets the id of its run, X. Two rules tell the client when its wait ends:

1. Run X ends at the first `engine_state_changed` event after the `engine_state_changed` event with state `active` and `run_id` X. Each id that a reply names gets these events. This includes the id of a queued request that a reload emptied. When a reload removes every stage of a queued request, the engine drops the request. It then emits `engine_state_changed` with state `active`, then with state `idle`, both with `run_id` X and with no stage event and no other `engine_state_changed` event between them.
2. After an edit of the pipeline's code, the first `pipeline_reloaded` event with an empty `run_id` (`""`) gives the result of the reload. When a run is in progress, the reload waits for the end of that run. Before that end, the run can send `pipeline_reloaded` events of its own: when an input is missing or comes back, or when a config error, a stage over its resource capacity or a bad `params.yaml` stops the run. Each `pipeline_reloaded` event of a run has the id of that run in its `run_id`. Such an event and the event of a reload can have the same `stages`, `stages_added`, `stages_removed`, `stages_modified` and `error`. When the `error` of the reload's event is set, no run starts, and the wait for the run of that edit ends with that error.

The server refuses each `run` that comes during a reload, with error `-32004`. A request accepted before the reload that the engine takes during it starts no run while the reload runs: it waits, as [run](#run) says.

Rule 2 does not hold in three cases. In these cases, a client cannot tell from the events which `pipeline_reloaded` event gives the result of its edit:

- An edit comes while the engine reloads for an earlier edit, after that reload read the code and before it sent its event. Then the first `pipeline_reloaded` event with an empty `run_id` after the edit is the result of the earlier reload, without the edit. When the `error` of that event is null, the edit gets no reload at all unless the file watcher reported it before the engine restarted the watcher (the third case), and a client cannot tell which. So make an edit only after you have the result of the edit before it.
- An edit comes before the engine watches files. The engine starts its file watcher after the startup snapshot, and the watcher reports only the changes made after it starts. So an edit made while `run` gets error `-32004` "Engine is starting" gets no reload, and neither does an edit made in the short time after the snapshot ends and before the watcher starts. When the snapshot finds the pipeline invalid, it sends a `pipeline_reloaded` event with an empty `run_id` and the snapshot's error. A client gets that event only after the snapshot ends, so after such an edit, and rule 2 takes it as the result of the edit. A `run` that no longer gets `-32004` shows only that the snapshot ended, not that the watcher started. The engine starts the watcher before it takes the startup run's request and before it delivers an event to a client. So make your first edit only after you have the first event of the session: the `engine_state_changed` event with state `active` of the startup run, or, when the pipeline is invalid, the snapshot's `pipeline_reloaded` event.
- An edit comes after the event of a reload whose `error` is null, and before the engine watches files again. After such a reload, the engine restarts its file watcher. It stops the watcher right after it sends the reload's event, so before a client can get that event. The stopped watcher drops the changes that it has not reported yet, and the new watcher reports only the changes made after it starts. So an edit made after the reload's event and before the new watcher starts gets no reload. An edit made once the new watcher runs gets its reload, and rule 2 holds for that edit. No event or reply shows when the new watcher starts. So if no `pipeline_reloaded` event with an empty `run_id` comes after an edit once no run is in progress, make the edit again: write the file again, also with the same text.

To use these rules, do these three things:

- Get the newest event version before you send `run`. Poll `events_since` from your last version until a reply holds no event: the `version` of that reply is the newest version. Then send `run`, and poll from that version. So you do not miss the `active` event of your run.
- Poll on a connection other than the one that waits for the `run` reply. While the server waits for the engine on a connection, it reads no other line of that connection.
- Check the versions. Event versions count up by one, with no gaps. The server keeps the last 1,000 events. When the first event of a reply has a version more than one above your version, you lost events, and the end of your run can be among them.

## Engine States

The `state` of a `status` reply, and the `state` of each `engine_state_changed` event, is one of two values:

| State | Description |
|-------|-------------|
| `idle` | No run is in progress |
| `active` | A run is in progress |

The engine goes to `active` when a run starts. It goes back to `idle` when no run is left to start. When a queued restart starts as soon as a run ends, the events show `active` for the restart with no `idle` between the two runs.

## Thread Safety

A `run` request that arrives during execution cancels the running run, which replays with it once it ends, merged into one run when their options are the same and one after the other when they differ (see [run](#run)). A reload deferred to the end of a run overlaps the input loop. A request the engine takes during the reload starts no run while the reload runs: it waits, as [run](#run) says. The server still refuses each `run` sent while a reload is in flight with `-32004`.

## Error Codes

| Code | Name | Description |
|------|------|-------------|
| `-32700` | Parse error | A line that the server cannot read as JSON: it is not JSON (a line that holds `NaN`, `Infinity` or `-Infinity` anywhere included: JSON has no such value), it is not UTF-8, it nests too deep, or it holds an integer of more than 4,300 digits. Nothing of the line reaches the engine, the reply has `"id": null`, and the connection stays open |
| `-32600` | Invalid request | A JSON value that is not a valid request object (see below). Also "Request too large", a message of 1 MiB with no newline, after which the server closes the connection, and "Request id too long" (see [events_since](#events_since)). The reply has `"id": null` |
| `-32601` | Method not found | Unknown RPC method |
| `-32602` | Invalid params | Method parameters invalid, for example a `return_run_id` that is not a boolean |
| `-32603` | Internal error | An error inside the server while it handles a request, for example a query that fails with an unexpected exception. The reply has the request's `id`, the server logs the error, and the connection stays open. A query that raises a Pivot error (for example a stage that fails to fingerprint) gets this code with the error's message |
| `-32001` | Stage not found | `run` names a stage the pipeline does not have (`Unknown stages: ...`). A `run` with `return_run_id: true` also gets this error, naming all its stages, when a reload removes each of them after the server's check and before the engine reads the request; no run starts for it |
| `-32003` | Pipeline invalid | `run` or `commit` refused because the watched pipeline is invalid (it fails to load, a stage fails to fingerprint, or `params.yaml` fails its checks, at startup or after an edit; a reload's config read refuses a file; or a run found a stage over its resource capacity, or an input missing that left it no stage to run); the message carries the error. Refused until an edit reloads a good pipeline, or a data change finds the missing input, so a commit never records outputs the current code did not produce. A `run` with `return_run_id: true` also gets this error when the pipeline becomes invalid before the engine reads the request, unless a reload is in progress: the request then waits instead. If a reload removed each of its stages before the engine reads it, `-32001` takes precedence |
| `-32004` | Engine starting | `run` or `commit` refused because a watched engine is fingerprinting stages: its startup snapshot ("Engine is starting") or a code reload ("Engine is reloading"). The reply is immediate; retry once the engine is ready |

**Invalid requests:** these JSON values get error `-32600` "Invalid Request" with `"id": null`, also when the value holds an `id`:

- an array, empty or not (the server takes no batch), a number, a string, `true`, `false` or `null`
- an object without `method`, without `"jsonrpc": "2.0"`, with `params` that is not an object, or with an `id` that is not a string, an integer or `null`

**Notifications:** a request object without an `id` member is a notification. It gets no reply, also when its method is unknown or its parameters are bad. A line that is not JSON is no notification: it gets `-32700`. A request whose `id` is `null` is not a notification: it gets its reply, with `"id": null`. A line that holds only white space gets no reply.

## Client Example

The socket is `<state dir>/agent.sock`, where `core.state_dir` defaults to `.pivot`. Each reply is one line that ends with a newline. Using Python
with raw sockets:

```python
import socket
import json

def call_agent(method: str, params: dict | None = None) -> dict:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect("<state dir>/agent.sock")

    request = {
        "jsonrpc": "2.0",
        "method": method,
        "params": params or {},
        "id": 1
    }

    sock.sendall(json.dumps(request).encode() + b"\n")
    with sock.makefile("rb") as reader:
        response = reader.readline().decode()
    sock.close()

    return json.loads(response)

# Trigger a run
result = call_agent("run", {"stages": ["train"], "force": True})
print(f"Run request: {result['result']}")

# Check status
status = call_agent("status")
print(f"State: {status['result']['state']}")
```

## Limitations

- **Cancellation granularity:** Cancellation takes effect between stages, not mid-stage. The currently running stage will complete before cancellation is observed.

- **One line at a time on each connection:** The server answers the lines of one connection in order. A `run` with `return_run_id: true` holds its connection until the engine takes the request, so poll on another connection while you wait.

- **Local only:** Unix sockets are local-machine only. For remote access, use SSH tunneling or a proxy.

## See Also

- [Engine Architecture](engine.md) - Execution engine architecture
- [Watch Mode](watch.md) - Watch mode and file monitoring
- [TUI Architecture](tui.md) - Terminal UI communication
