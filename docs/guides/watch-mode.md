# Watch Mode

Watch mode monitors your project for file changes and automatically re-runs affected stages. Combined with the interactive TUI, it gives you a live dashboard of your pipeline during development.

## Start Watching

```bash
pivot repro --watch
```

Pivot first runs the pipeline once with normal [skip detection](../concepts/caching.md), so stale stages run and cached ones are skipped (`--force` re-runs every stage on this first run). It then watches for changes. When you save a file, it re-runs only the stages affected by that change — the stage whose [dependency](../concepts/dependencies.md) changed, plus all downstream stages.

Ctrl-C or SIGTERM (a service manager's stop, sent once or several times, to the process or its
whole process group) stops `pivot repro --watch`. Running stages receive the stop subject to
ordinary Python delivery and unwinding; cleanup has at most 10 s after the worker's SIGTERM
(see [Stopping mid-stage](../architecture/execution.md#stopping-mid-stage)). Stopped results
are not committed. Pivot stops the workers, prints `Watch mode stopped.` (unless `--json` or
`--quiet` is given) and exits 0. During startup discovery, before the watch loop or engine starts
and before workers exist, SIGTERM keeps its default action and ends Pivot immediately. Run
in-process through `pivot.cli.main()`, watch adds no stop-signal handling, so the caller decides
what SIGTERM does. On the main thread, Python's `asyncio` runner temporarily handles default
SIGINT and restores it afterward.

### With the Interactive TUI

```bash
pivot repro --watch --tui
```

This opens a two-panel interface:

```
┌─────────────────────────────────────────────────────────────────────┐
│  Stages (3)                          │  train  LIVE                 │
│  ────────────────────────────────────┼──────────────────────────────│
│  → $ train              0.3s         │  ┌─────┬───────┬────────┐   │
│    $ preprocess         0.1s         │  │ Logs│ Input │ Output │   │
│    ● load_data          0.2s         │  ├─────┴───────┴────────┘   │
│                                      │  │ (cached, no logs)        │
│  Watching for changes...             │                              │
└─────────────────────────────────────────────────────────────────────┘
```

**Left panel** — stage list with status icons:

| Icon | Meaning |
|------|---------|
| `$` | Cached (skipped) |
| `●` | Completed (ran this cycle) |
| `▶` | Running |
| `✗` | Failed |
| `○` | Pending |

**Right panel** — tabbed detail view for the selected stage: logs, input diff (what changed), and output diff (what was produced).

**Keyboard shortcuts:**

| Key | Action |
|-----|--------|
| `j` / `k` | Navigate stages |
| `Tab` | Switch tabs (Logs → Input → Output) |
| `[` / `]` | Browse execution history |
| `c` | Commit pending lock file changes |
| `?` | Show all shortcuts |
| `q` | Quit |

## What Triggers a Re-Run

Watch mode reacts to **external** file changes — files you edit in your editor. It automatically ignores changes to output files produced by stages, so a stage writing `output.csv` doesn't trigger an infinite loop.

Changes that trigger re-runs:

- Editing an input file declared with `pipeline.input()`
- Editing a file inside a directory declared with `pipeline.input()` reruns that directory's
  consumer, alongside any stage that declares the file directly
- Editing through a symlinked path reruns every stage that consumes the same underlying input file
- Editing a stage's Python source code (detected by [fingerprinting](../concepts/fingerprinting.md))
- Editing parameter files
- Any reload, for a stage that takes the per-object fallback (Pivot warns "Using non-deterministic
  fallback"): its holders differ only in values and in state Pivot does not read, so its label is
  drawn at each fingerprint and every reload reruns it, even after an edit that changes nothing it
  reads; a `Pipeline.map` instance in this case reruns on every run, since each run expands it
  afresh. Each such run writes its lock with new bytes, no run-cache row from before the reload
  restores the stage (a row written since the reload, for the same inputs, can), and each row
  such a run writes for it is new; `pivot verify` fails the stage
  and every stage downstream of it, and `pivot pull` recovers nothing at or below it. A downstream
  stage whose inputs are unchanged stays cached. To end the reruns, give the holders distinct
  names, or make them differ in something Pivot reads other than their values under a shared
  key, such as their code. Pivot also takes this fallback, with the same reruns, where a holder's
  value or source is too deep to compare the holders without their values (the warning names the
  refusal; make that source or value shallower), and where a class holder chooses or computes the
  shared attribute where Pivot cannot leave its value out of its code: inside an `if`, `for`,
  `while`, `match`, `try` or `with`, through `vars()`, `locals()`, `exec`, `eval` or a function
  the class body defines and calls, or from a name the class body binds (the warning names the
  class and the attribute; write that attribute as an assignment of its own value at the top
  level of the class body)
  ([Shared value keys](../architecture/fingerprinting.md#shared-value-keys))

Changes that do **not** trigger re-runs:

- Files written by stages (output filtering)
- A file that no stage reads and that watch mode does not treat as code or configuration,
  such as a log of the watch session's own output (`pivot repro --watch > watch.log 2>&1` in
  the project root): it starts nothing, and without `--verbose` it prints nothing
- Files inside a directory declared with `pipeline.input()` that `.pivotignore` names, since
  the directory's hash leaves them out (see
  [Directory inputs and `.pivotignore`](../concepts/dependencies.md#directory-inputs-and-pivotignore))
- Files outside the watch scope
- Changes to `.pivot/` internal state

## Scope the Watch

By default, watch mode runs the entire pipeline. Target specific stages to narrow the scope:

```bash
# Watch and re-run only demo/train and its dependencies
pivot repro demo/train --watch

# Watch multiple stages
pivot repro demo/train demo/evaluate --watch
```

Only the targeted stages (and their upstream [dependencies](../concepts/dependencies.md)) are monitored and re-run.

## Debounce

Some editors trigger multiple file-save events in quick succession. The debounce delay controls how long Pivot waits after the last change before triggering a re-run:

```bash
# Longer debounce for network drives or slow editors (ms)
pivot repro --watch --debounce 1000

# Shorter debounce for fast iteration
pivot repro --watch --debounce 100
```

The default is 300ms, configurable via `pivot config set watch.debounce <ms>`.

## Display Modes

| Command | Output |
|---------|--------|
| `pivot repro --watch` | Plain text — stage status printed to terminal |
| `pivot repro --watch --tui` | Interactive TUI with panels and keyboard navigation |
| `pivot repro --watch --jsonl` | JSONL stream — one JSON object per event (for tooling) |
| `pivot repro --watch --serve --jsonl` | The same JSONL stream as `--watch --jsonl`, with the [RPC socket](#serve-mode) |
| `pivot repro --watch --show-output` | Plain text with stage stdout/stderr streamed live |

## Serve Mode

For headless environments (CI watchers, remote dev servers), serve mode runs the watch loop with a Unix socket for programmatic control:

```bash
pivot repro --watch --serve
```

This creates `<state dir>/agent.sock` — a JSON-RPC 2.0 endpoint that the TUI or external tools
can connect to for status queries and triggering runs. `core.state_dir` defaults to `.pivot`.
Ctrl-C or SIGTERM (a service manager's stop, sent once or several times, to the server or its
whole process group) shuts the `pivot` command's server down as it stops
[watch mode](#start-watching), removes the socket and exits 0. Run in-process through
`pivot.cli.main()`, serve leaves the caller's signal handlers alone, so the caller decides what
SIGTERM does.

A client can stay silent for any length of time; the server closes a connection only in the cases of the [connection rule](../architecture/agent-server.md#protocol).

One server serves the socket of a project. A server holds an exclusive `flock` on `<state dir>/locks/agent.sock.lock` from its check of the socket until its listener closes, its start fails, or its process dies, SIGKILL included. While another server holds that lock or answers on the socket, a second `pivot repro --watch --serve` in the same project exits 1 before it starts a worker, and its message names the socket. A `pivot repro --tui`, `pivot run --tui` or `pivot repro --watch --tui` in that project does the same. Each leaves the socket path as it stands, also when someone removed the first server's socket. The first server keeps its socket and its clients. When no server holds the lock and none listens on the socket, for example after a SIGKILL, the new server removes the old socket file and starts. A new server that cannot make or take the lock, for example when it cannot make `locks/` in the state directory or when the filesystem's `flock` fails, exits 1 with `Cannot lock …` before it probes or removes anything at the socket path; [Agent Server](../architecture/agent-server.md#protocol) lists the causes.

What a client can rely on:

- `run` with `"return_run_id": true` replies with the id of its run, and every event of that run carries that id in its `run_id` field. [Waiting on a run](../architecture/agent-server.md#waiting-on-a-run) tells how to find the end of the run, also after an edit that leaves `pipeline.py` broken.
- `status` names the running and pending stages of the run in progress.
- `set_on_error` sets the error mode of each run that starts after its reply, the runs that file changes start included. The run in progress keeps its mode.
- `events_since` sends at most 1 MiB in each reply. To get the next events, poll again from the reply's `version`. An event too large for one reply comes with its long text values shortened, or as an `engine_diagnostic` event in its place.
- A line that holds only white space gets no reply. Any other line that is not JSON, or not a valid JSON-RPC 2.0 request object, gets an error reply with `"id": null`. A notification (a request without an `id` member) gets no reply.

[Agent Server](../architecture/agent-server.md) describes each method.

## Error Handling

By default, watch mode stops on the first failure (`--fail-fast`). Use `--keep-going` to continue running independent stages after a failure — only downstream dependents of the failed stage are skipped:

```bash
pivot repro --watch --keep-going
```

If a stage reads an input file that does not exist yet, for example because you saved `pipeline.py` with a new stage before creating its file, watch mode logs `Pipeline invalid - waiting for fix` with the missing path, runs nothing and keeps watching. Creating the file runs the stages that were waiting for it, also when the file arrives inside a new directory (`mkdir -p`, `mv`, `cp -r` or `tar -x`). With `--all --keep-going`, a stage whose input is missing is instead skipped with a `Skipping:` warning, and the other stages run. Watch mode waits as above only when no stage is left to run. A missing tracked file (one with a `.pvt` sidecar) is different, also with `--all --keep-going`: it stops the run before any stage runs and ends watch mode with the error `The following tracked files are missing`.

If a reload's config read refuses a file, watch mode reports the file and refusal, logs `Pipeline invalid - waiting for fix`, keeps the last good config, runs nothing and keeps watching until an edit fixes the file.

Optional config files keep their normal defaults when opening them reports a missing file or
a missing or non-directory parent. Other open failures, including permission denial, I/O errors
and a symbolic-link loop, reject the reload instead of indicating absence. A read failure after
a successful open also rejects the reload.

## Tips

- **Keep stages small.** Smaller stages mean faster feedback loops — only the changed part re-runs.
- **Split data loading from processing.** Expensive data reads cached separately from the logic you're iterating on.
- **Use `--no-commit` during exploration.** Skip writing lock files while you're experimenting, then `pivot commit` when you're satisfied.
- **Keep a watch log out of input directories.** A file inside a directory declared with `pipeline.input()` is an input of that directory's consumer, so the lines the session writes to a log there rerun the consumer.

## Related

- [Fingerprinting](../concepts/fingerprinting.md) — how code change detection works
- [Caching](../concepts/caching.md) — skip detection and when stages re-run
- [Artifacts & DAG](../concepts/artifacts-and-dag.md) — how dependencies determine execution order
- [TUI Guide](./tui.md) — detailed TUI usage
