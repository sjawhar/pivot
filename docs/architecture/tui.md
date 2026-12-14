# TUI Architecture

The Terminal User Interface provides a real-time view of pipeline execution.

## Overview

Pivot's TUI is built with [Textual](https://textual.textualize.io/), an async Python TUI framework. It displays stage status, logs, and input/output changes during execution.

The TUI supports two modes:

- **Run mode:** Executes pipeline once with progress display
- **Watch mode:** Continuously monitors files and re-runs affected stages, with execution history tracking

## Communication Architecture

The running TUI app and event poller are **pure RPC clients** — they communicate with the engine exclusively via JSON-RPC 2.0 over a Unix socket. They do not import runtime modules (`engine`, `storage`, `executor`, `config`, etc.) and read no lock, cache or state file; from `pivot` they import only `pivot.types` (message schemas) and `pivot.display` (making values safe to show). The optional test helpers in `pivot_tui.testing.socket_waits` also import the stateless `pivot.unix_socket` module.

```
┌─────────────┐                  ┌──────────────────┐                  ┌──────────────────┐
│   Engine    │  JSON-RPC/Unix   │  Event Poller    │   post_message   │  TUI (Textual)   │
│   Thread    │ ◀──────────────▶ │  Thread          │ ────────────────▶│  Main Thread     │
│  (anyio)    │   socket         │  (anyio)         │                  │                  │
│             │                  │  polls events    │                  │  UI commands     │
│             │  JSON-RPC/Unix   │                  │                  │  ──────────────▶ │
│             │ ◀────────────────┼──────────────────┼──────────────────│  (own client)    │
└─────────────┘   socket         └──────────────────┘                  └──────────────────┘
```

### Three-Thread Model

The `run_tui_with_engine()` helper in `_run_common.py` coordinates three threads:

1. **Main thread**: Runs the Textual TUI (`app.run()`). Required for signal handlers. Owns its own `RpcPivotClient` connected in `on_mount()` for UI commands (`stages`, `commit`, `run`, `cancel` and `set_on_error`, see [Message Flow](#message-flow)). Before it starts the engine thread it enters `defer_console_logging()`, which attaches a filter to each root log handler that writes to stdout or stderr and wraps each handler's whole filter-and-emit cycle under the handler's own lock, then a deferral lock; the release that prints held records takes the two in that same order. A handler with its own `handle` runs under neither lock, as logging runs it: its call is counted instead, and its release takes the held records under the deferral lock and prints each with no lock held, collected on a terminal. Until `app.run()` starts, a warning or error equal to one already printed is not printed again, and other records print as usual. A warning is marked printed where it is written: once Pivot's `Handler.handle` hook (`_own_emit.handle_record`) has written the record, inside a collecting call once its final write has succeeded, the deferral marks printed the key that its own filter passed in that call, also for a write accepted before takeover that ends after it, unless an equal record is held. A failed format or write where Pivot makes the write is not marked, a flush that fails after the write still marks, and an own `emit` that returns is taken as written, also when it wrote nothing, or wrote to its stream directly and handled that write's failure itself. Two repeats remain: two calls in flight at once before the TUI starts can each print an equal warning, and a warning that a handler's own `handle` writes without `Handler.handle` is not marked printed. For a handler with its own `emit` or `handle`, the surrounding collector may still need to write and flush, and takeover below waits for that write and its flush. Before Textual redirects stderr, `start_holding()` takes all the deferral locks at once (never waiting on one while it holds another), marks the TUI started, lets every lock go and waits for the counted calls of those handlers already running to end; a call that starts later sees the TUI started and holds its record. So every passing write and its flush have completed before takeover. While the TUI runs, the handler prints nothing: the filter holds each distinct warning or error logged on any thread (same logger, level, message and exception), skipping one equal to a warning already printed, and prints them once `app.run()` returns. The engine's tracked-file and `Skipping:` warnings are among them. `Pipeline invalid` records carry the error they report; `pivot repro --watch --tui` supplies `Engine.pipeline_error` at release, which prints only a record the engine still reports. Records from `pivot_tui` describe the TUI itself and are dropped.

2. **Engine thread**: Runs `anyio.run(engine_fn)` with the pipeline engine and RPC socket server. Sets `socket_ready` after the Unix socket is listening.

3. **Poller thread**: Runs `anyio.run(poller_main)` with its own `RpcPivotClient` (separate connection). Polls `events_since()` and converts engine output events to TUI messages via `app.post_message()`.

Each thread has its own anyio event loop — socket connections are never shared across threads.

### Message Flow

1. **Engine emits events** (`stage_started`, `stage_completed`, `log_line`, `engine_state_changed`, `pipeline_reloaded`, `stages_expanded`) into an `EventBuffer` sink. The buffer is exposed via the RPC server's `events_since` method.

2. **EventPoller** (in its own thread) polls `events_since(version)` every 100ms, converts raw events to typed TUI messages (`TuiStatusMessage`, `TuiLogMessage`, `TuiWatchMessage`, `TuiReloadMessage`, `TuiExpandedMessage`), and posts them to the TUI via `app.post_message()`. Each `events_since` reply holds at most 1 MiB. The poller moves its version to each event that it reads, so its next poll gets the events that did not fit in the last reply. It ignores an `engine_diagnostic` event, so it does not show an event that a reply replaced with one (see [Agent Server](agent-server.md#events_since)).

3. **TUI commands** go directly from the TUI's main thread to the engine via its own RPC client connection:
    - `stages`, once the client connects and again after each reload that loads a good pipeline (a failed reload keeps the stage list and sends nothing)
    - `commit` on `c`, and `run` on `r` and `R`, in watch mode
    - `cancel` once, when the person confirms the quit prompt in run mode
    - `set_on_error` on `g`, in watch mode

    The TUI sends no `status` request. The poller's connection sends only `events_since`.

### Shutdown

`EventPoller.stop()` sets a `threading.Event`, callable from any thread. On the poller's own loop, its stop watcher makes the client's socket ready. A pending `events_since` call ends with an already queued reply or an end of stream. Its socket wait is not cancelled.

A stop cancels only the poller's own sleep between calls or in a retry back-off. The poller checks the stop before each post, including inside a batch. It ends within 2 s even when the engine does not answer.

Each quit path follows this sequence:

1. Stop the poller.
2. End pending calls on the app's own connection by socket readiness.
3. Wait for the app's RPC workers.
4. Disconnect.

Steps 1 to 3 share one 1.5 s exit budget. The socket calls end before Textual cancels workers at exit. Disconnect then has a separate allowance. It waits at most another 0.2 s for the call lock before closing the connection.

The app exits within 2 s of a committed quit. This bound starts at confirmation when the app asks, or at the `q` press when it does not. Time waiting for the person at a prompt counts toward no bound.

`run_tui_with_engine()` owns a second `threading.Event`, `poller_stop`. The engine thread sets it in its `finally` when the engine finishes. The main thread sets it once `app.run()` returns. The poller's connect-retry loop waits on it between attempts and stops retrying as soon as it is set. Thus, a one-shot engine can finish and remove its socket before the poller connects without leaving the poller retrying. The same event stops a connected poller.

Because `poller_stop` is always set by the time `app.run()` returns, `poller_thread.join()` waits with no timeout.

When the engine thread ends it posts `TuiShutdown(error=...)`. Run mode exits on it. Watch mode ignores a normal shutdown and keeps running until the user quits. On a pre-quit engine error, watch mode exits with return code 1, and `run_tui_with_engine()` re-raises that engine exception so the command fails; watch mode snapshots engine errors before requesting cancellation, so an error recorded later during quit's own cancellation teardown does not change the watch command's outcome.

In run mode, `q` while stages run opens the prompt "Stages are still running. Kill them and quit?". On confirmation, the TUI attempts one `cancel` request to stop new stages. It allows at most 1.0 s to send the request and get its reply, within the same 1.5 s exit budget. It then exits even if no reply came. When the person declines, the TUI sends nothing and stays open unless an engine shutdown was kept. `q` while no stage runs exits with no prompt and no request.

The app keeps an engine shutdown that arrives after run-mode `q` but before the quit is committed. This includes a shutdown while the prompt is open. If the person declines, the app exits within 2 s of the decline with that shutdown's outcome:

- A bell and return code 0 for a normal shutdown.
- Return code 1 for an error.

If the person confirms, the quit proceeds as usual.

After a confirmed quit, `PivotApp.exit_message` is "Run cancelled: <n> running stage(s) stopped." Here, `<n>` counts the stages in progress when the person confirmed.

When the `cancel` call fails, the TUI still exits. The message adds "The cancel request failed: <reason>." No reply within 1.0 s adds "The cancel request failed: no reply." This also applies when another call held the connection so the request could not be sent.

The read-only property `PivotApp.quit_requested` is true when the TUI exits on a quit. This includes a confirmed prompt and `q` while no stage runs. It stays false after a declined prompt.

The 2 s bound is for the TUI's exit, not for the command's later wait for running-stage cleanup.

In run mode (`pivot repro --tui`, `pivot run --tui`), `run_tui_with_engine()` joins the engine thread once `app.run()` returns. This wait has no time limit, so no stage runs on after the command returns. It stops the engine before this wait only after one of these events:

- A person's quit, with `exit_message` set or `quit_requested` true.
- An exception from `app.run()`.
- A `KeyboardInterrupt` while it waits.

To stop the engine, it sets its `threading.Event` `stop_engine`. The engine thread cancels
`engine_fn`, which stops running stages as on Ctrl+C (`WorkerPool.hard_cancel`). Each worker
gets SIGTERM; cleanup depends on ordinary Python delivery and unwinding within
`worker.TERMINATION_GRACE_S` (10 s) of that SIGTERM. Workers still alive at the deadline are
killed. See [Stopping mid-stage](execution.md#stopping-mid-stage).

After a confirmed quit, the command prints `exit_message` on stderr. It then raises the engine's own error if the engine failed, or else `KeyboardInterrupt`. Thus, the command ends as the same command without `--tui` ends on Ctrl+C. It never prints "No stages to run" for that run.

After `q` while no stage runs, the command reports the run if the run ended before the stop. Otherwise it raises the engine's error if the engine failed, or else `KeyboardInterrupt`.

A TUI that exits for another reason does not stop the run. It ended on `TuiShutdown`, it crashed, or it ended on its own. The command waits for the run to end.

In watch mode (`pivot repro --watch --tui`, `pivot repro --watch --serve --tui`), on every exit — whether `app.run()` returns normally or raises, or an exception occurs during startup or console-log release — `run_tui_with_engine()` sets `poller_stop` and `stop_engine` to request watch-engine cancellation, joins the poller thread if it started, and calls `FilesystemSource.stop_and_wait()` on the CLI-owned file watcher. Both waits repeat through any further `KeyboardInterrupt` so any active `watchfiles.awatch()` call returns and closes its native `RustNotify` context before process finalization rather than leaving it to interpreter shutdown; a source stopped during startup never opens a watcher later. Watch mode does not join the engine thread: unrelated shielded engine work (such as startup fingerprinting, artifact-lock waits, or worker-pool shutdown) and any abandoned reload import thread may still be running when the command returns.

Both apps use the shared `PivotHeader` to keep Textual's deferred title callbacks
from querying widgets after application shutdown or Header removal. Textual can cancel
composition after the Header has mounted but before the App mounts; its queued initial
title callbacks can then run after shutdown removes the Header's children. Initial callbacks
run on the watched App/Screen pumps, not the Header's pump, so they can also run during
Header removal after its pump and title child have stopped but before the Header detaches.
The callback checks `app.is_running`, the Header's own `is_running` and its attachment
before the lookup, with no intervening await. A missing title in an attached Header while
both pumps run still raises `NoMatches`; only Textual's existing benign `NoScreen` case
is ignored.

The Header keeps asynchronous callbacks and all four App/Screen title/subtitle watches.
Its Mount handler prevents Textual from also registering the inherited, unguarded callbacks,
then performs generic `Widget` mount initialization once, after registering those watches.
Other Header behavior and the CLI's shutdown and error handling remain unchanged.

RPC teardown is asynchronous relative to watch-TUI return. `AgentRpcSource.run()` owns the
adopted `SocketClaim` until its real cleanup finishes and releases it; the CLI wrapper's return
does not release that claim. An in-progress `commit`, `diff_output` or `explain` query worker
can keep the source and its claim alive beyond CLI return. The 2 s backstop bounds individual
socket waits, not those workers or the source's whole teardown.

Both engine and poller threads are daemon threads, killed on process exit as fallback.

## Message Types

`TuiStatusMessage`, `TuiLogMessage`, `TuiWatchMessage` and `TuiReloadMessage` are defined in `src/pivot/types.py`; `TuiExpandedMessage` and the `TuiMessage` union of all five are in `pivot_tui/types.py`:

| Message | Source | Purpose |
|---------|--------|---------|
| `TuiStatusMessage` | Coordinator | Stage lifecycle (started, completed, failed, skipped) with timing |
| `TuiLogMessage` | Worker | stdout/stderr lines from stage execution |
| `TuiWatchMessage` | Watch engine | Watch status (waiting, detecting, restarting, error) |
| `TuiReloadMessage` | Watch engine | Stage list changed after code reload, or why the edited pipeline is invalid |
| `TuiExpandedMessage` | Coordinator | A mapped stage's template (`pipeline.map`) added its instances to the run |

Key fields:

- **TuiStatusMessage**: `type`, `stage`, `index`, `total`, `status`, `reason`, `elapsed` (seconds, or `None` if still running), `run_id`
- **TuiLogMessage**: `type`, `stage`, `line`, `is_stderr`, `timestamp`
- **TuiWatchMessage**: `type`, `status` (WatchStatus enum), `message`
- **TuiReloadMessage**: `type`, `stages` (current stage names), `stages_added`, `stages_removed`, `stages_modified`, `error`. When `error` is set (a syntax error, a missing `pipeline` variable, a stage that fails to fingerprint, a `params.yaml` that fails its checks, or a run that found a stage over its resource capacity or an input missing), the app keeps its stage list, titles itself `Pipeline invalid - waiting for fix`, and shows the error on a line under the header until a message with `error` unset clears it: a good reload, or the data change that finds the missing input.
- **TuiExpandedMessage**: `type`, `template`, `stages` (the instance names `<template>@<key>`, in key order). The poller converts the engine's `stages_expanded` event into it.

## Execution History

The TUI maintains a bounded history (50 entries per stage) of past executions. Each `ExecutionHistoryEntry` captures:

- **Timestamp:** When execution started
- **Duration:** How long it took (or None if still running)
- **Status:** Completed, failed, or skipped
- **Logs:** stdout/stderr output
- **Inputs:** Stage explanation (code/params/dependency changes)
- **Outputs:** Output file changes

This enables "time-travel" viewing of past executions. Select a stage and scroll through its history to see logs and inputs/outputs from previous runs.

## UI Components

```
┌─────────────────────────────────────────────────────────────────────┐
│  pivot repro --watch                                                 │
├─────────────────────────────────────────────────────────────────────┤
│  Stages (3) ●1 ✓2                     │  train ● LIVE               │
│  ─────────────────────────────────────┼──────────────────────────────│
│  → ● train              0.5s          │  ┌─────┬───────┬────────┐   │
│    ✓ preprocess         0.2s          │  │ Logs│ Input │ Output │   │
│    ○ evaluate                         │  ├─────┴───────┴────────┘   │
│                                       │  │ [12:34:56] Epoch 1/10    │
│                                       │  │ [12:34:57] loss=0.523    │
│                                       │  │ [12:34:58] Epoch 2/10    │
│                                       │  │ [12:34:59] loss=0.412    │
│                                       │                              │
│  Watching for changes...              │                              │
└─────────────────────────────────────────────────────────────────────┘
```

| Component | Description |
|-----------|-------------|
| **Stage List** | Scrollable list with status indicators, selection (→), grouping for variants |
| **Tabbed Detail Panel** | Three tabs: Logs, Input (code/dep/param changes), Output (file changes) |
| **Status Header** | Stage counts by status (running/completed/failed) |
| **History Indicator** | Shows "● LIVE" or "Run X of Y" when viewing history |
| **Debug Panel** | Toggleable stats panel (queue throughput, memory, workers) |

### Stage Grouping

Stages with variants (e.g., `train@small`, `train@large`) are grouped under a collapsible header:

```
▼ train (2)  ●1 ✓1
  → ● train@small         0.5s
    ✓ train@large         1.2s
```

### Mapped Stages

A mapped stage (`pipeline.map`) is a template until a run expands it into one instance per file of the directory it is mapped over. The template's row shows where it is, in place of a run time:

```
▼ demo/cut (3)  ●3
    demo/cut              expanded (3) ●
    @a                    0:01 ●
    @b                    0:01 ●
    @c                    0:02 ●
```

- **`not yet expanded`**: the template has not expanded in this session, or the latest run blocked it (its producer failed): that run added no instance, so the rows of the last expansion go. The app learns which stages are templates from the `stages` RPC answer's `templates` (see [Agent Server](agent-server.md)), asked once its client connects and again after each reload.
- **`expanded (N)`**: on a `TuiExpandedMessage` the app marks the template completed, puts the instance rows right after it, numbers every row by its place in the list, and rebuilds the list. The instance names are `<template>@<key>`, so they group under the template as variants do; the group header counts the instances, not the template. A later expansion (the next watch run) replaces the last one: an instance it keeps keeps its state and history, an instance it lacks loses its row. An answer to the `stages` query that shows a template expanded before its event arrives adds the instance rows too.
- **`expansion failed`**: a refused expansion (an instance name that cannot name a stage, an output path another stage holds) reaches the app as a failed `TuiStatusMessage` for the template. The row shows the failed symbol, the rows of the last expansion go, and the reason goes to the template's Logs tab as a stderr line, since a template runs nothing of its own.

A reload's stage list holds no template, so the app keeps each template row, before the first of its instances the list holds, and the next `stages` answer sets how far the new pipeline expanded it, adds a row for a template the edit added and drops the row of one it removed.

Whenever a status arrives for a stage the list does not hold (in run mode as in watch mode: a new stage, an instance whose expansion was missed, a stage only its log lines announced), the app rebuilds the rows.

### Status Symbols

| Symbol | Meaning |
|--------|---------|
| `○` | Pending |
| `▶` | Running |
| `●` | Success (completed) |
| `↺` | Cached |
| `◇` | Blocked |
| `!` | Cancelled |
| `✗` | Failed |

### Input/Output Diff Panels

The Input and Output tabs show changes with a split-view layout:

```
┌────────────────────────┬────────────────────────┐
│ [~] func:train         │ Hash: a1b2c3 → d4e5f6  │
│ [ ] func:preprocess    │                        │
│ [+] param:batch_size   │                        │
└────────────────────────┴────────────────────────┘
```

Change indicators: `[~]` modified, `[+]` added, `[-]` removed, `[ ]` unchanged

## Text from outside the TUI

Stage names, log lines, paths, parameter values, hashes, history reasons, filters, watch messages, pipeline errors and server errors use literal text. Existing truncation, padding, parameter `repr()` and filter lower-casing still apply. Each reader uses its own route:

- **Rich:** the log panel and data-diff tables use `pivot.display.rich_text` to build `rich.text.Text` values. Rich does not parse these values for markup or emoji codes.
- **Textual:** the stage list, detail header, Input and Output panels, history screen and data-diff summary use `textual.content.Content`. `pivot_tui.markup.content` parses a template that contains only Pivot's own markup. Outside values enter through `$name` variables after that parse, so their characters cannot become markup.
- **The window title:** Textual displays titles without markup. Watch messages use `pivot.display.escape_control` alone.
  Both app headers use the shared `PivotHeader` described in [Shutdown](#shutdown).
  App and screen title/subtitle precedence remains Textual's.
- **Notifications:** dynamic messages pass `markup=False`. Server errors use `pivot.display.escape_control` with line breaks kept.
- **The pipeline-error line:** watch mode shows why a reload failed in a `Static` with markup turned off. The error uses `pivot.display.safe_message`, which keeps its line breaks, escapes every other control character and hides a URL's user-info. The plain console's log line of the same error uses `pivot.display.terminal_message` instead, which keeps only the line breaks Pivot laid out itself.

These helpers show control characters as visible `\xNN` or `\uNNNN` text.

## Keyboard Shortcuts

### Stage Navigation
| Key | Action |
|-----|--------|
| `j`/`k` or ↑/↓ | Navigate stage list (skips collapsed/filtered) |
| `/` | Filter stages by name |
| `Enter` | Toggle collapse/expand for stage group |
| `-` | Collapse all groups |
| `=` | Expand all groups |

### Tab Navigation
| Key | Action |
|-----|--------|
| `Tab`, `h`/`l`, ←/→ | Cycle through tabs (Logs → Input → Output) |
| `L` | Jump to Logs tab |
| `I` | Jump to Input tab |
| `O` | Jump to Output tab |

### Detail Panel
| Key | Action |
|-----|--------|
| `Ctrl+J`/`Ctrl+K` | Scroll detail content |
| `n`/`N` | Jump to next/previous changed item |
| `Enter` | Expand item details to full width |
| `Escape` | Collapse expanded details |

### History (Watch Mode)
| Key | Action |
|-----|--------|
| `[`/`]` | Navigate to older/newer execution |
| `H` | Open history list modal |
| `G` | Jump to live view |

### Actions
| Key | Action |
|-----|--------|
| `c` | Commit pending changes (watch mode) |
| `g` | Toggle keep-going mode (watch mode): sends `set_on_error` with the other mode, and the title starts with `[keep-going] ` once the engine accepts `keep_going` |
| `~` | Toggle debug panel |
| `?` | Show help screen |
| `Escape` | Clear filter, collapse details, or cancel |
| `q` | Quit within 2 s once committed (see [Shutdown](#shutdown)). Run mode asks first while stages run and attempts `cancel` on confirmation, allowing at most 1 s to send it and get its reply. Watch mode stops the poller, ends pending app calls, disconnects and exits with no prompt |

## Error Display

When a stage fails, the TUI shows:

1. **Stage status:** Red `✗` indicator
2. **Error in logs:** Full traceback and error message (stderr in red)
3. **Downstream impact:** Blocked stages show `⊘` indicator

```
│  ● preprocess         0.5s          │  [12:34:56] Traceback:        │
│  ✗ train              1.2s          │  [12:34:57]   File "model.py" │
│  ⊘ evaluate                         │  [12:34:58]     raise ValueError │
```

The watch engine continues monitoring. Fix the error, save the file, and the pipeline automatically re-runs.

## Performance Considerations

- **History limit:** 50 entries per stage prevents memory growth
- **Log buffering:** Large outputs are buffered and truncated in the UI
- **Reactive updates:** Textual only re-renders changed components

## See Also

- [Watch Execution Engine](watch.md) - Watch mode architecture
- [Agent Server](agent-server.md) - JSON-RPC interface
- [Execution Model](execution.md) - Stage execution details
