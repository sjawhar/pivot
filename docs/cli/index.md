# CLI Reference

Complete reference for all Pivot command-line commands.

## Quick Reference

| Task | Command |
|------|---------|
| Run pipeline | `pivot repro` |
| Run specific stages + deps | `pivot repro pipeline/stage1 pipeline/stage2` |
| Run single stage (no deps) | `pivot run pipeline/stage` |
| Run with live output | `pivot repro --show-output` |
| See what would run | `pivot repro -n` |
| Understand why stage runs | `pivot status --explain stage` |
| List all stages | `pivot list` |
| Show stage status | `pivot status` |
| Visualize DAG | `pivot dag` |
| Compare data files | `pivot diff data/demo/clean.jsonl` |
| Verify reproducibility | `pivot verify` |
| Import from remote repo | `pivot import REPO_URL ARTIFACT --out PATH` |
| Update imported artifacts | `pivot update` |
| Push outputs to remote | `pivot push` |
| Fetch to local cache | `pivot fetch` |
| Pull outputs from remote | `pivot pull` |
| Reset fingerprint cache | `pivot fingerprint reset` |
| Free cache space | `pivot gc --dry-run` |
| Watch for changes | `pivot repro --watch` |

---

## Global Options

All commands support:

| Option | Description |
|--------|-------------|
| `--verbose` / `-v` | Show detailed output |
| `--quiet` / `-q` | Suppress non-essential output |
| `--help` | Show help message |

**Output.** Three rules hold for every command:

- **URL credentials are hidden, with logging exceptions below.** URLs Pivot prints — an import's
  repository URL, a remote cache URL, a URL in a warning, its own log lines, native
  `logging.Formatter` output or an error — show `***` in place of their user-info:
  `https://user:token@host/repo.git` prints as `https://***@host/repo.git`. So does a URL in a
  stage's reason or an error text in `--json` and `--jsonl` output, in the reason `pivot list`
  and `pivot params` give a mapped stage not yet expanded, in the
  [agent RPC](../architecture/agent-server.md) (`events_since` events, whole or shortened, an
  `explain` result's `reason`, and error replies), and in `pivot history` and `pivot show`,
  whenever the run was
  recorded. The stored URL is unchanged, a stored run keeps its reason as it was written, and a
  URL without credentials prints byte for byte (a refused remote URL excepted, below), unless an
  `@` follows its host before the next ASCII space or `/` (as in
  `https://example.com,bob@example.com`, `https://host?x=a@b`, or a host that ends one line before
  a word holding `@`), which hides the text up to the last such `@`; a password that holds a raw
  `?` or `#` is hidden whole, and one that holds a raw `/` or space is not, as no URL grammar can
  tell it from a path or the URL's end. A refused remote URL
  shows only `<scheme>://***`, or `***` when it has no `://` or the text before it is not a
  scheme, with no bucket or prefix, whatever the reason Pivot refuses it. These remote masks
  also apply to raw config inspection. Refused remote values that are neither text nor bytes
  show only their kind in validation errors (see `config list`). An scp-like `git@host:path` is
  not a URL: the URL rule leaves it as typed, but as a remote URL or a remote name it shows as
  `***` (`***:<n>` for the name of a `remotes` entry in a raw listing). A remote name that no
  remote has, given to `--remote` or read from `default_remote` (in this project, or in the
  source repository of `pivot import`), shows as `***` in the error when it holds `@`, `:`, `/`
  or a control character, and as written otherwise:
  `pivot push --remote 's3://u:pw@bucket/x'` prints `Error: Remote '***' not found`.
  A custom log formatter's output keeps URL credentials as written. So does the collected
  terminal output of a `StreamHandler` subclass with its own `emit` or `handle`, even with a
  native formatter; on a pipe, that subclass's native formatter hides credentials as usual.
- **Control characters are escaped in plain text output.** Every text Pivot did not write itself
  — a file name or path, a command-line argument, a value read from a file (a `.pvt` file, a lock
  file, `.pivot/config.yaml`, `params.yaml`, a remote listing), or a library's error, log or
  warning message — prints each control character as visible text (`\x1b`), tab (`\x09`),
  carriage return (`\x0d`) and newline (`\x0a`) included, so one value stays on one line and a
  crafted name or message cannot restyle the terminal or inject extra lines. Pivot's own words,
  numbers, ANSI colours and authored multi-line layout (lists, `Tip:` lines, traceback frames)
  stay as written. Control characters here are C0 (U+0000 to U+001F), DEL (U+007F), C1 (U+0080 to
  U+009F), and the 11 Unicode layout characters U+202A to U+202E, U+2066 to U+2069, U+2028 and
  U+2029. A code point below 0x100 prints as `\xNN`; the others print as `\uNNNN` with lower-case
  hexadecimal digits (`\u202e` for U+202E). Stored paths (in locks, `.pvt` files and restored
  files), `--json` / `--jsonl` output, agent RPC payloads, and TUI / Rich console output keep the
  original raw value (JSON escapes control characters itself, and Rich / TUI output escapes
  controls and markup through its own renderer).
  The invoked executable's name is escaped in usage, help and `Try '... --help'` hints too.
  Its actual name, command-line arguments and generated shell completion source stay unchanged.
  Stream handlers on the process's standard output or standard error, including Python's
  `lastResort` handler, follow the rules below without changing the record or its values.
  With a native `logging.Formatter` (or Pivot's own), each outside field is escaped and the
  handler keeps its own format, prefixes and layout, on a terminal and a pipe alike.
  A custom formatter's text has every control character escaped on a terminal, its own colours,
  tabs and line breaks included, and prints as written on a pipe or a redirected file.
  The handler's terminator stays as written.
  For a `StreamHandler` subclass with its own `emit` or its own `handle`, defined on its class
  or bound on the instance, Pivot collects writes to the handler's `stream` on a terminal when a
  logger, a `logging.handlers.QueueListener` or the flush of a `logging.handlers.MemoryHandler`
  hands it a record; an own `emit` is also collected when other code calls the handler's base
  `handle`. Collection lasts for the whole call of a subclass's own `handle`, with or without an
  `emit` of its own, including writes before and after `emit`.
  The combined text appears when `emit`, or an own `handle`, returns or raises. Every control
  character is escaped except one final line feed. This escapes even a native formatter's own
  tabs and colours and a terminator tab written by `super().emit`. URL credentials in this
  collected terminal output stay as written; on a pipe, the native formatter hides them.
  While the TUI runs, a plain handler keeps the native formatting and an own `handle` is still
  collected. Any wrapper of `handle` other than Pivot's own, such as a `functools.partial`,
  counts as an own `handle`.
  A stream object that the handler's code reads from `stream` during a collecting call and keeps
  stays bound to its original stream: later writes through it collect into a collecting call of
  that same handler on that stream, and otherwise pass unchanged to that stream, even after
  `setStream`. The handler's class never changes. While a collecting call of a class's instances
  runs, and until any writes queued behind its end are written, the class's own attributes show
  Pivot's wrapper in place of its `stream` property, also on a subclass that inherits the
  property; the class's attributes are as before once that work ends.
  On a pipe or a redirected file, writes appear immediately and formatting follows the
  native or custom rule above. Four cases are outside this output rule: writes to another
  stream object, such as directly to `sys.__stderr__`; a direct call of a subclass's own
  `handle` by other code, not through a logger, a `QueueListener` or a `MemoryHandler`'s flush,
  whose base `handle` then emits as it does for a handler without an own `handle`; writes that
  a subclass's own `handle` makes to its stream after another thread replaced that stream during
  the call, with `setStream` or by assignment, which reach the terminal as written, and a
  `setStream` from another thread that lands while Pivot swaps its collector in or puts the
  stream back, which can be undone (do not swap a handler's stream from another thread while it
  logs); and a call whose stream descriptor's defining class and handler class are both
  immutable. That last call runs unchanged.
  Collection also costs a stall where a stream's `flush()` waits for another thread's write to
  it: when a thread started in a context copied during a collecting call on a terminal logs
  through the handler and then waits in that `flush()` for a third thread's write straight to the
  handler's stream, Pivot queues that write behind the waiting thread's text, so the `flush()`
  waits until it gives up, or for ever if it never does; a terminal's, a file's or a pipe's
  `flush()` never waits on another writer.
  `rich.logging.RichHandler` is not a `StreamHandler` and is not covered.
  Native Python `stack_info=True` logs keep Python's stack layout and escape each frame's
  filename, function name and source text. Their raw stack text and caller metadata stay unchanged.
  Opaque stack strings and cached exception text are escaped as outside text.
  The console command protects logs and warnings through process exit.
  Embedded invocations restore the caller's diagnostic hooks, log handlers and levels.
  File, queue, socket and in-memory handlers on other streams, and raw stage stdout and stderr,
  keep the original values. [CLI Development](../contributing/cli.md#diagnostic-messages)
  describes how Pivot applies these rules.
- **`--json` and `--jsonl` are strict JSON.** A non-finite float prints as the string
  `"Infinity"`, `"-Infinity"` or `"NaN"`, so a strict RFC 8259 parser reads every document. See
  [CI Integration](../guides/ci-integration.md#pivot-status-json).

**Errors.** A failure pivot recognizes prints its own message, often with a tip. Any other failure
prints one line: an operating-system error as its message and the path it names (for example
`Error: Permission denied: /home/me/proj/.pivot/cache/files/c9`), anything else as
`Error: Unexpected <type>: <message>`. In `run` and `repro`, a stage prints that one line under
its name only when pivot's own file operation on the files it manages failed: storing the stage's
outputs in the cache, opening the state database, reading or writing the stage's lock file,
preparing the stage's output path, and creating the output file and renaming it into place in a
format pivot writes itself (text, JSON, JSON Lines, YAML, pickle, DataFrame JSON Lines). Every
other stage failure prints its traceback, as before: one in your stage function, in a loader or
writer (pivot's own included, with any code of yours it runs), and any failure pivot did not
classify. The `--json` record keeps the stage's full reason in both cases: its last line and your
own frames are what they were, and pivot may add a frame of its own above them.
`pivot --verbose <command>` also prints the traceback, after the TUI exits for `--tui`.

The same cause therefore reads differently by output format, because a format that encodes your
value as it writes it runs your value's own code inside the write:

- **A disk that fills while the file is written** is one line for a text, YAML or DataFrame JSON
  Lines output, where pivot writes text it has already encoded. It prints the traceback for a
  JSON, JSON Lines or pickle output, where `json` and `pickle` encode your value as they write
  it, so a `__getstate__`, a `__reduce__` or a container of yours may be what failed.
- **A read-only output directory** is one line for those six formats, which pivot opens itself.
  It prints the traceback for a CSV output and a plot, where pandas and matplotlib open the path
  while running your value's code, and for a `pathlib.Path` output, whose move pivot has not
  classified.
- **A directory pivot has to create for the output** is one line for every format, including CSV
  and a plot: pivot creates it before the writer runs.

The first two rules above hold for these lines too: a credential in a path or a message is
hidden, and a control character in either is escaped, in the one line and in the traceback alike.

**Path arguments.** `pivot track`, `push`, `fetch` and `pull` read a relative path from the
current directory. `diff`, `checkout`, `repro`, `dag`, `get` and `check-ignore` read it from the
project root, so from `sub/` they take the file `data/x.csv` as `data/x.csv`, not
`../data/x.csv`. `pivot get --output` reads its path from the current directory.

An absolute path that reaches the project through a symlink outside it counts as the place it
points to in `diff`, `checkout`, `repro`, `dag`, `push`, `fetch`, `pull` and `track`. The
symlink can point to the project root, to one of its ancestors, or to a directory inside the
project: from a `link -> project` symlink, `link/data/x.csv` names `data/x.csv`. A symlink
inside the project is not followed: from `project/dlink -> data`, `dlink/x.csv` matches no
output in `diff`, `checkout`, `repro`, `dag`, `push`, `fetch` and `pull`, so give the path it
points to, `data/x.csv`. `track` tracks a file through such a symlink, with a warning that the
file is inside a symlinked directory, unless the directory really lies outside the project:
then the `.pvt` would be written outside too, where no command finds it again, so `track`
refuses ("its .pvt would be written outside the project").

`pivot get` refuses every absolute path ("Path traversal not allowed in target").
`pivot check-ignore` keeps a path under a symlink as typed, so a pattern anchored to the project
root, such as `data/*.tmp`, does not match it. Give those two the path relative to the project
root.

A path that leaves the project, including `link/../x.csv`, is refused by `checkout`, `push`,
`fetch`, `pull` and `track` (`resolves outside project root`) and matches no output in
`diff`, `repro` and `dag`.

**A `.pvt` restores its file only inside the project.** `checkout`, `pull` and
`repro --checkout-missing` discover `.pvt` tracking sidecars under the project root and restore
the file each sidecar's `path:` names. Discovery warns about unreadable sidecars and leaves them out.
An all-target checkout or `verify` refuses damaged metadata in a supported schema, naming the sidecar;
restore it from version control or use `pivot track --force <data-path>` to rebuild it from local data.
Schemas with unknown fields remain inert, so an older Pivot can still work on unrelated paths.
Scalar `.pvt` payloads also remain inert, including copies left beside an output by an interrupted
worker.
A file or directory may itself end in `.pvt`: `old.pvt.pvt` tracks `old.pvt`. When
`old.pvt.pvt` exists as a directory entry, `old.pvt` is data, not a tracking sidecar. This holds
even when its own sidecar is corrupt, unreadable, a dangling symlink or another entry kind:
discovery never parses the payload as metadata. `checkout`, `push`, `fetch` and `pull` accept
either `old.pvt` or `old.pvt.pvt`; `update` accepts both for an import. Without its own sidecar,
these commands remove one `.pvt` ending only when the remaining basename is a usable filename:
neither empty, `.` (the current directory) nor `..` (the parent directory).
`checkout`, `push`, `fetch` and `pull` refuse the literal targets `.pvt`, `..pvt` and
`...pvt` without their own sidecars. They never select the current or parent directory,
including at the project root.
`update` reads such a target as the literal record. It refuses an import whose record name
has no usable data filename, including during untargeted discovery and `--dry-run`, and names
the record. Move that record beside its data and give it the data's name plus `.pvt`.
Other valid imports still update; the refused record and its payload stay unchanged.
If appending another `.pvt` would exceed a filesystem name or path limit, a valid
tracking sidecar still resolves to the file it tracks.
Discovery still reads records named `.pvt`, `..pvt` or `...pvt` when they have no own sidecar.
It uses each record's stored `path:` field, keeps the name-mismatch warning, and collection
retains the objects that a valid record names.
Recovery diagnostics name the record and do not suggest tracking the current or parent directory,
including for directory records written by older Pivot versions.
These names can also be data: `pivot track ..pvt`, for example, writes `..pvt.pvt`.
A tracked directory records these names as members, not as standalone tracked paths.
A stage's recorded members keep their ownership semantics. Ownership checks still refuse to
overwrite a user's sidecar. Garbage collection retains its existing refusal for unreadable
sidecar candidates, including those inside a tracked directory.
A valid `.pvt` is skipped, with
a warning naming it and exit code 0, when its `path:` names no file (`.`, `./` or empty), or
names a file whose directory really lies outside the project through a symlink.
`pivot track` and `pivot import` write `path:` as the name of the file beside the `.pvt`, which
is always restored. Other values are warned about: for a sidecar with a usable data filename,
`checkout x.pvt`, `get`, `update` and `push` take the file beside the `.pvt`, while `checkout`
with no target takes `path:`.

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `PIVOT_CACHE_DIR` | Override cache directory location |

**`PIVOT_CACHE_DIR`** takes precedence over the `cache.dir` config setting. Relative paths are
resolved against the project root. Empty or whitespace-only values are treated as unset, falling
back to the config file or `<state dir>/cache`.

A cache directory below the project root (never the root itself), other than the state
directory's own `cache` directory (which the state directory's `.gitignore` covers), gets its own
`.gitignore` that ignores everything in it. Pivot writes that file only when it creates the cache
directory, whichever command creates it, a read-only command such as `status` included when it
stores the listings of a lock an older Pivot wrote. It never writes the file into a directory that
already exists, which may hold your own files: a command that writes into such a cache without the
file (one made with `mkdir`, or by an older Pivot), such as `repro`, `checkout`, `track`, `get` or
`pull`, warns once and gives the line to add, `echo '*' > <cache>/.gitignore`, which you run only
when the directory holds nothing but the cache. `status` and `verify` give no warning, though
storing an older lock's listings writes into the cache. Pivot never replaces a `.gitignore` you
wrote, and uses a cache it cannot write without the file. A cache directory in the project must
not hold paths Pivot reads or writes in the
workspace. Pivot refuses a pipeline, when it loads it and when a run starts, whose stage outputs
or inputs lie inside it, or whose mapped stage would write its instance outputs inside it: a cache
that is or holds the directory those outputs lie in, or that is named as one of them
(`cache.dir: data/p/cut@a`, where the instances of `p/cut` write `data/p/cut@<key>`). It also
refuses a `pivot track`, `pivot import` or `pivot get` destination inside it. Each refusal names
the cache and the path. A path is judged by where it stands, so an output a symlink checkout made
a link into the cache is not refused.

Pivot compares the cache, the project root, `<state dir>/stages` and `<state dir>/cache` after it
resolves symbolic links, so a `<state dir>/cache` that links to another directory in the project
is a cache of its own. A cache outside the project root gets no file, a custom cache inside a
configured state directory outside the project included, so such a cache inside the project's
git work tree (a project in a subdirectory of a repository) stays visible to git. So does a
store that the cache's `files/` links to elsewhere in the project: the objects and the register
then live beside that store, which gets no file. In the default layout, a deleted
`.pivot/.gitignore` stays deleted until `pivot init --force` writes it again, so `.pivot/cache` is
visible to git until then. When two projects share one cache inside one of them, a cache the
other project creates while a command of the first runs gets no file, and that command gives no
warning; the next writer command does. A `pivot plots show -o` or `--tui-log` path you point into
a missing cache directory is not refused: writing it creates the cache directory with its file,
which then hides that path from git. A cache directory that equals, contains, or is inside
`<state dir>/stages` instead warns once and uses `<state dir>/cache`, so it cannot hide committed
stage locks.

---

## Stage Names

Every command and `pivot.api` resolve a stage name by one rule. A name is a qualified name
(`demo/train`), or a bare name that is the part after a `/` of exactly one stage or mapped stage
(`train`). An instance of a mapped stage is written as that mapped stage's name, qualified or
bare, then `@<key>` (`cut@a`, `sub/cut@a` and `lib/sub/cut@a` all name `lib/sub/cut@a`), whether
or not the mapped stage has expanded. A name that matches no stage, or a bare name that matches
more than one stage or mapped stage, is refused (`Unknown stage(s)`), naming each such target.
`pivot repro`, `dag`, `checkout`, `data`, `push`, `pull` and `fetch` also take output paths, and
`pivot repro` refuses a target that is neither a name nor an output path as `Unknown target(s)`,
with hints.

---

## Pipeline Execution

### `pivot repro`

Reproduce pipeline stages with full dependency resolution. This is the primary command for running pipelines.

```bash
pivot repro [STAGES...] [OPTIONS]
```

**Arguments:**

- `STAGES` - Stage names (`pipeline/stage`) or output identities to run (optional, runs all if not specified)

**Options:**

| Option | Description |
|--------|-------------|
| `--dry-run` / `-n` | Show what would run without executing |
| `--explain` / `-e` | Show detailed breakdown of why stages run |
| `--force` / `-f` | Force re-run of stages, ignoring cache (in --watch mode, first run only) |
| `--watch` / `-w` | Watch for file changes and re-run affected stages. With `--dry-run` or `--explain`, the prediction shows the session's first run; where that run would wait for an edit (a start check the session answers by waiting, such as a missing tracked file or a stage that fails to fingerprint), the prediction cannot wait and refuses with the error the session shows |
| `--debounce MS` | Debounce delay in milliseconds (default: 300, requires --watch) |
| `--tui` | Use interactive TUI display (default: plain text) |
| `--jsonl` / `--json` | Stream results as JSONL (one JSON object per line) |
| `--show-output` | Stream stage stdout/stderr to terminal |
| `--tui-log PATH` | Write TUI messages to JSONL file for monitoring |
| `--no-commit` | Run stages without writing locks or cache. For each stage it runs or restores from the run cache, StateDB keeps a record of what the stage ran, on which inputs, and wrote (with the `*.pvt` files it wrote), which `pivot commit` reads. A stage skipped because its lock is current gets no record of that run, and removes none: a record an earlier `--no-commit` run left still decides its commit, and with no record at all `pivot commit` records what is on disk without checking its inputs. File hashes are still saved |
| `--resources NAME=CAPACITY` | Override a scheduler resource capacity; may be repeated |
| `--fail-fast` | Stop on first failure (default). Refused (exit 2) with `--keep-going`, except with `--explain`, which takes both |
| `--keep-going` / `-k` | Continue running stages after failures. Skip only the stages downstream of a failed stage. With `--all`, a missing input file does not stop the other stages. Pivot excludes each stage that reads the file, and every stage downstream of it. A `Skipping:` line names each stage that reads the file, and the file. With `--watch`, a missing tracked file (`.pvt`) still stops the run. Without `--watch`, an excluded named target makes the command exit 1 after the other targets run. Without `--watch`, `--dry-run` and `--explain` exclude the same stages and targets as the run (`--explain` with `--fail-fast` too is not this mode). A missing tracked file that is, lies inside or holds a stage output still stops the run before any stage runs. If that output belongs to an instance of a mapped stage, that mapped stage fails instead and adds no instance. `--dry-run` shows a mapped stage that the run fails this way, or for any other refusal of its expansion (such as an incremental output not in the cache), as one `would fail` row (`would_run: true`, as for `cannot_run`), with the run's reason, and each mapped stage mapped over its instances, directly or through other mapped stages, which the run blocks (`WILL BE BLOCKED` in `--explain`), as one `would be blocked` row (`would_run: true`), naming it. A mapped stage whose producer the run runs, also one that `pivot pull` would restore, is shown as not yet expanded instead, waiting on that producer, with none of its instances: the run never pulls, so it runs that producer first. |
| `--serve` | Start RPC server for agent control (requires --watch) |
| `--allow-uncached-incremental` | Allow running stages with incremental output files not in cache |
| `--checkout-missing` | Restore tracked files that do not exist on disk from the cache before running. Without `--watch`, `--all --keep-going` then excludes only the stages that read a file that the restore does not bring back: one that the cache lacks, or one whose restore fails, with a `Cannot restore` warning, because the restore could not write it (this user cannot write in and search its nearest existing directory) or read its cache objects, because a socket, a FIFO or a device, or a symlink to one, stands in its place (the restore neither replaces nor opens it), or because it lies in a tracked directory whose committed listing is stale, empty or unreadable with no cached copy. `--dry-run` and `--explain` restore nothing. They decide each stage as the run decides it after its restore: each path that the restore brings back counts as present, with its `.pvt`'s hash and, for a directory, its listing's files, however the stage reads it: the file or directory itself, a file or subdirectory that the directory's listing holds, a directory that holds a restored path, or a path that reaches one of these through a symlink. A restored directory that the restore makes a symlink to the cache's whole tree (`symlink` first among the checkout modes) is left out of the hash of a directory that holds it, as the run's hash leaves out a symlinked directory. So a stage that reads one of those paths is neither excluded nor refused for it. A path that the restore does not create, such as a file that the restored directory's listing does not hold, still excludes its stage, or stops the run, as in the run. A stage that reads a created directory holding a missing tracked file that the restore does not bring back is excluded too, as in the run. On a cache whose filesystem is read-only here, the run's restore copies each object, and they read each object as the copy does. They write nothing, so they cannot tell that the run cannot register the project in the cache (a cache register that this user cannot write): the run then stops before any stage runs, while they list the stages. Two exceptions ([The skip decision](../concepts/caching.md#the-skip-decision)): wherever they look a module up, they ask as the disk stands before the restore each import finder that looks for files on the disk and whose lookup they do not model, which is any finder that is neither Python's nor Pivot's own other than setuptools' editable finder, and that finder where they do not recognise its table; and a file that the code a child interpreter they start runs reads itself, outside the import system, its startup code included (an `__init__` or a `sitecustomize` that opens a data file, for example) is read as the disk stands before the restore. |
| `--allow-missing` | Allow missing dep files if tracked (`.pvt` exists). Only affects `--dry-run` and `--explain`, and is refused (exit 2) without one of them. Refused (exit 2) with `--all --keep-going` and neither `--watch` nor `--fail-fast`: that mode excludes each stage with a missing input. |
| `--all` | Run stages across all pipelines in the project. A failed pipeline load is reported on stderr and makes an otherwise successful command exit 1. |
| `--remote-run-cache` / `--no-remote-run-cache` | Add the default remote's run-cache row after the lock and eligible local row. Only a key with no local row filed may read the remote; an unusable filed local row makes the stage run. Predictions say `would restore (remote run cache)` or `RESTORE (remote run cache)`, without restoring or storing remote objects locally. Refused (exit 2) with `--watch`, `--serve` and `--tui`, including predictions. Default: `remote.run_cache` ([Sharing Run-Cache Rows](../guides/remote-storage.md#sharing-run-cache-rows)) |
| `--push` / `--no-push` | Push each stage's objects and run-cache row to the default remote as soon as the stage finishes, so that `pivot repro --remote-run-cache` in another clone restores it with no run; with `core.watch_undeclared` on, the records of what the runs that made its result used go before the row ([What Gets Transferred](../guides/remote-storage.md#what-gets-transferred)). A push that fails is named after the summary and the command exits 1. Refused (exit 2) with `--dry-run`, `--explain`, `--watch`, `--serve` and `--tui`. Default: the `remote.push_on_repro` config key |

**Examples:**

```bash
# Run entire pipeline
pivot repro

# Run specific stages and their dependencies
pivot repro demo/train demo/evaluate

# See what would run
pivot repro --dry-run

# Watch mode - re-run on file changes
pivot repro --watch

# Continue after failures
pivot repro --keep-going

# Allow two stages that request gpu to run together
pivot repro --resources gpu=2
```

---

### `pivot run`

Execute specified stages directly, without resolving dependencies. The stages run in the order given, except that a stage runs after each other named stage whose outputs it reads.

```bash
pivot run STAGES... [OPTIONS]
```

**Arguments:**

- `STAGES` - Stage names to run (required, at least one), qualified by pipeline (`demo/train`)

**Options:**

| Option | Description |
|--------|-------------|
| `--force` / `-f` | Force re-run of stages, ignoring cache |
| `--dry-run` / `-n` | Predict the selected stages without executing or restoring them |
| `--explain` / `-e` | Show each selected stage's decision, run key and input differences |
| `--tui` | Use interactive TUI display (default: plain text) |
| `--jsonl` / `--json` | Stream results as JSONL (one JSON object per line) |
| `--show-output` | Stream stage stdout/stderr to terminal |
| `--tui-log PATH` | Write TUI messages to JSONL file for monitoring |
| `--no-commit` | Run stages without writing locks or cache. For each stage it runs or restores from the run cache, StateDB keeps a record of what the stage ran, on which inputs, and wrote (with the `*.pvt` files it wrote), which `pivot commit` reads. A stage skipped because its lock is current gets no record of that run, and removes none: a record an earlier `--no-commit` run left still decides its commit, and with no record at all `pivot commit` records what is on disk without checking its inputs. File hashes are still saved |
| `--resources NAME=CAPACITY` | Override a scheduler resource capacity; may be repeated |
| `--fail-fast` | Stop on first failure. Refused (exit 2) with `--keep-going` |
| `--keep-going` / `-k` | Continue running stages after failures |
| `--allow-uncached-incremental` | Allow running stages with incremental output files not in cache |
| `--checkout-missing` | Restore tracked files from cache before running. `--dry-run` and `--explain` restore nothing and decide each stage as if each tracked file that the restore brings back were present, as for `pivot repro`, with the same two exceptions, for import finders and for files that the code a child interpreter runs reads itself, its startup code included |
| `--all` | Run stages across all pipelines in the project. A failed pipeline load is reported on stderr and makes an otherwise successful command exit 1. |

`run` considers eligible local run-cache rows only when no lock matches and
never reads remote rows. `--dry-run` and `--explain` require targets, like
execution, and hash workspace bytes for inputs that no selected target produces. They
do not add upstream stages. They decide the targets in the run's order, so a
selected consumer waits on a selected stage it reads from that must run, in
whatever order the targets are given. Mapped templates and their instances
remain refused: use `repro`.

`--explain` takes precedence over `--dry-run` and prints text, even with
`--json`. Dry-run `--json` prints one document, not execution's JSONL stream.
Neither prediction calls the `before_run` hook. Accepted execution options
such as `--no-commit` and `--checkout-missing` do not perform their actions in
these predictions.

**Examples:**

```bash
# Run a single stage (no dependencies)
pivot run demo/train

# Run multiple stages in order
pivot run demo/preprocess demo/train

# Stop immediately on failure
pivot run demo/preprocess demo/train --fail-fast
```

---

## Pipeline Introspection

### `pivot list`

List all registered stages.

```bash
pivot list [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |
| `--deps` | Show stage dependencies |
| `--all` | List stages across all pipelines in the project. A failed pipeline load is reported on stderr and makes an otherwise successful command exit 1. |

---

### `pivot status`

Show pipeline, tracked files, and remote status.

```bash
pivot status [STAGES...] [OPTIONS]
```

**Arguments:**

- `STAGES` - Stages to check (optional, checks all if not specified)

**Options:**

| Option | Description |
|--------|-------------|
| `--verbose` / `-v` | Show all stages, not just stale |
| `--explain` / `-e` | Show detailed breakdown of why stages would run |
| `--json` | Output as JSON. Writes one document to stdout; notes go to stderr. |
| `--stages-only` | Show only pipeline status |
| `--tracked-only` | Show only tracked files |
| `--remote-only` | Show only remote status |
| `--remote` / `-r` | Include remote sync status: the files an untargeted `pivot push` would upload, and the files an untargeted `pivot pull` would download, as `pivot pull --dry-run` counts them: those the `.pvt` files and stage locks reference that the local cache lacks and the remote holds. It lists the remote: a file counts as on the remote only when the listing holds it, whatever the remote index records. It then drops from the remote index each entry the listing lacks, and records each cached file the listing holds |
| `--check-imports` | Check for import updates (requires network). JSON adds an `imports` field. |
| `--remote-run-cache` / `--no-remote-run-cache` | Add the default remote's rows to predictions; eligible local rows are considered with or without this option. No outputs are restored and no remote objects enter the local cache; missing directory listings are read into memory, and nothing read from the remote is written to disk. When enabled, resolved cached JSON rows end with `source`: `local` for the lock or a local row, `remote` for a remote row. Default: `remote.run_cache` |
| `--all` | Show status across all pipelines in the project. A failed pipeline load is reported on stderr and makes an otherwise successful command exit 1. |

Each tracked path's `status` (JSON `tracked_files`, and the text section) is `clean`,
`modified`, `missing` or `unreadable`: `unreadable` is a tracked path that is present but that
this user cannot read, or that has a member this user cannot read. A stage that reads it cannot
run, and `pivot status --tracked-only` refuses it with the read's error instead of listing it.

#### Decision fields and output words

Execution and predictions use `pivot.skip.decide`. The six `outcome` strings
are `skip`, `restore`, `run_cache`, `run`, `cannot_run` and `waits`:

| Outcome | Explain text (`Status:`) | Dry-run text |
|---------|--------------------------|--------------|
| `skip` | `SKIP` | `would skip` |
| `restore` | `RESTORE` | `would restore` |
| `run_cache` | `RESTORE (local run cache)` or `RESTORE (remote run cache)` | `would restore` |
| `run` | `WILL RUN` or `WILL RUN (forced)` | `would run` |
| `cannot_run` | `WILL FAIL` | `would fail` |
| `waits` | `WAITS` | `would wait` |

`restore` repairs outputs under a matching lock; unavailable locked outputs
require `run`, without reading a run-cache row. `run_cache` selects a previous
run's row only when no lock matches. Explain text prints
`Run key: <64-hex>` after `Status:` when inputs are known. Invalid params,
missing or unreadable inputs, and waiting stages have a null key. Dry-run text
prints the reason in parentheses, not the run key.

Each prediction (`repro --dry-run`, `repro --explain`, `run --dry-run`,
`run --explain`, and the dry run and explain of `repro --all --keep-going`)
refuses before it shows any stage exactly when its run refuses before any stage
starts, with the same message, checking in the run's order: a cache whose
`files/` is a mount of its own, a missing tracked file the run refuses (any
one, or with targets or in leave-out mode one that lies inside or holds a
stage's output; outside leave-out mode a `--checkout-missing` restore replaces
a socket or FIFO in a tracked file's place and stops on a failure, as the run's
does), an incremental output on disk that the cache does not hold,
unless `--allow-uncached-incremental`, an incremental stage whose lock an older
pivot rewrote beside this pivot's restart proof, unless `--force`, and a stage
that requests more of a resource than its capacity (`--resources` included),
each before params.yaml is read.
`pivot status` and `pivot.api.stage_decisions` take none of these refusals:
they name each stage's outcome. A mapped stage whose instances the run refuses when it
expands is shown as `would fail` (`WILL FAIL`) with the run's reason, and each
mapped stage mapped over it as `would be blocked` (`WILL BE BLOCKED`). Both
have `would_run: true`, as `cannot_run` and a `waits` below it do.

One check comes before all of these, in the run and in each surface of the
decision (the predictions, `pivot status`, `pivot commit`, `pivot verify` and
`pivot.api.stage_decisions`): where `core.state_dir` cannot be used and no state
database can be made there, the run refuses before any stage in one line naming
`core.state_dir` and the cause. Each prediction, `pivot status`, `pivot commit`
and `pivot verify` refuse with that line, and `stage_decisions` names every
stage `cannot_run` with it ([State and Cache Layout](../concepts/pipelines.md#state-and-cache-layout)).
Where the state database is there but this user cannot write it (a read-only
replica), the run refuses at its start in one line naming the file, and so do
the dry runs, `--explain` and `pivot commit`, while a watch or serve session
waits for an edit; `pivot status`, `pivot verify` and `stage_decisions` read the
database and name each stage's outcome.

JSON adds `outcome` and `run_key` without removing existing fields:

- `status --json` and `status --explain --json` keep a `stages` array. Each
  decided row includes the two fields after `upstream_stale`, before optional
  `recovery`, `unknown`, `uncounted`, `excused` and `source`. `unknown` is there only with
  `core.watch_undeclared` on, for a stage that is kept, or that has the outcome
  `run` and a `recovery` because it only needs a pull, although nobody knows
  whether something else its result used changed: the list of the reasons
  ([What is not known](../concepts/caching.md#what-is-not-known)). `uncounted`, in
  `status --explain --json` alone, lists what the import of a module used whose
  change does not run the stage
  ([What only an import used](../concepts/caching.md#what-only-an-import-used)). `excused` is there where
  something changed that the settings excuse: a line for each, with the reason
  ([What the settings excuse](../concepts/caching.md#what-the-settings-excuse)). Status remains `cached` for `skip`, `restore` and
  `run_cache`, and `stale` for `run`, `cannot_run` and `waits`; a stage whose
  step fails after its decision is `stale` whatever outcome it keeps, as a
  `cannot_run` stage is. A mapped stage
  not yet expanded keeps `status: "not_expanded"` and its empty
  `upstream_stale` list, and adds `run_key: null` with the outcome
  `pivot.api.stage_decisions` names: `cannot_run` for one the run fails, and
  `waits` for one that waits on a producer that is not current or on a mapped
  stage it is mapped over.
- `repro --dry-run --json` and `run --dry-run --json` print one object whose
  `stages` is a mapping from stage names to objects with `would_run`, `reason`,
  `outcome` and `run_key`, then optional `waits_on`, `unknown`, `uncounted`, `excused` and `source`. `would_run`
  is true for `run`, `cannot_run` and `waits`, and for a stage whose step fails
  after its decision whatever outcome it keeps; no stage is actually run. A
  mapped stage the run fails has the outcome `cannot_run`, and one blocked
  behind it `waits`, with the `waits_on` that `pivot.api.stage_decisions`
  names; both have a null `run_key`. The optional `would_remove` mapping names
  orphaned instances. Under fail-fast, a failing stage can end the run before
  a mapped stage expands, so a listed removal may not happen; with
  `--keep-going` it does.
- Execution's `repro --json` and `run --json` emit `stage_complete` JSONL
  events with `outcome` and `run_key` after `reason` when a decision was made, then `excused`
  where the decision excused something.
  JSONL schema version stays **4**.

The fields are absent where no stage decision was made: orphaned rows,
hook-refused, blocked or cancelled events, and expansion failures. CLI JSON
`source` is always last and
is emitted only when remote-row lookup is enabled; stale rows have none.
Turning it off does not turn off local row lookup.

---

### `pivot commit`

Commit current workspace state for stages. Hashes deps and outputs on disk, writes lock files, and updates cache.

```bash
pivot commit [STAGES...] [OPTIONS]
```

Without arguments, commits each stage whose decision from the workspace as it stands, each stage decided alone, is not skip or restore, and each skipped or restored stage whose outputs a `pivot repro --no-commit` run wrote (its record); a stage that cannot run (`cannot_run`) fails with its reason, and the command exits 1. With stage names, unconditionally commits those stages. Without arguments, a mapped stage whose producer is current but which cannot expand (its producer's lock or listing cannot be read or looked up) fails with the reason, and the command exits 1. Without arguments, a stage whose artifact locks cannot be taken (its `locks/` directory or a lock file in it cannot be made or opened) fails with that error, as `pivot repro` fails it, and the command exits 1.

Before it records any stage, `pivot commit` refuses where `pivot repro` refuses before any stage
on its state directory, with the same one error line: a state directory or state database that
cannot be made, a `.pivot/config.yaml` that cannot be read, and an existing state database this
user cannot write (a read-only copy of another user's project, for example).

A `.pvt` file inside an output is the stage's only when the stage's lock lists it there, or
Pivot recorded it there before writing it (a `pivot repro` run, `--no-commit` included, or
`pivot get` of the stage) and it is unchanged since. `pivot commit` refuses, naming it, any
other `.pvt` in an output, such as a user's sidecar or one this version of Pivot cannot read,
instead of recording it as the stage's output. A refusal fails that stage alone: the command
still commits the other stages, lists the refused one under `Failed`, and exits 1.

The code a lock records depends on where the outputs came from. If they are the outputs a `pivot repro --no-commit` run wrote (or restored from the run cache), unchanged since, the lock records the code that run ran, so an edit made while it ran, or since, still reruns the stage. Those outputs came from the inputs that run read: when a dependency (its bytes or its executable bit) or a param has changed since, `pivot commit` refuses the stage, naming each one that changed (`params.<name>` for a param), and writes no lock; run the stage again. It refuses too when the run's record holds no inputs, or no executable bits (an older Pivot wrote it). It does not refuse when the stage's lock already records those outputs with the current inputs (a later run skipped the stage from its lock and left the run's record): it commits the stage as its lock records it, and when the run's static code is the lock's it adds the run's rerun marks too, so the next `pivot repro` reruns the stage. A stage that `--no-commit` skipped because its lock was current writes no record and removes none: a record an earlier `--no-commit` run left still decides, and a stage with no record at all has its commit record what is on disk without checking its inputs. Otherwise (outputs edited by hand, or written another way) the lock records the code on disk now: the "trust me" path. It keeps each rerun mark that the stage's lock or its `--no-commit` record holds for that code: each speaks for a run of its own code on its own inputs. When neither is of the code and the inputs on disk now, one holds a mark, for other code, of a module its run imported that the fingerprint does not cover or whose source Pivot cannot read, and the commit carries no such mark, `pivot commit` refuses that stage instead and writes no lock, since nothing records which modules the new code imports at run time: run the stage again. A mark that a module changed after Pivot loaded it refuses nothing: a run of the code on disk now in a new pivot process records the same fingerprint without it. Over a lock of the code now on other inputs, with no mark anywhere, the commit records no mark: no run saw the code now on the inputs now.

**Options:**

| Option | Description |
|--------|-------------|
| `--all` | Commit across all pipelines in the project |

---

### `pivot history`

List recent pipeline runs.

```bash
pivot history [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--limit N` / `-n N` | Maximum number of runs to show (at least 1; default: 10) |
| `--json` | Output as JSON |

Limits below 1 are usage errors and exit 2.

---

### `pivot show`

Show details of a specific run.

```bash
pivot show [RUN_ID] [OPTIONS]
```

**Arguments:**

- `RUN_ID` - Run ID to show (optional, shows most recent if not specified)

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |

---

### `pivot dag`

Visualize the pipeline DAG.

```bash
pivot dag [TARGETS...] [OPTIONS]
```

Shows the dependency graph of artifacts (default) or stages. Without targets, shows the entire graph. With targets, shows the subgraph containing those targets and their upstream dependencies.

**Arguments:**

- `TARGETS` - Stage names or artifact paths to filter (optional, shows entire graph if not specified). Stage names take precedence when a name matches both a stage and a file path.

**Options:**

| Option | Description |
|--------|-------------|
| `--dot` | Output Graphviz DOT format |
| `--mermaid` | Output Mermaid format |
| `--md` | Output Mermaid wrapped in markdown |
| `--stages` | Show stages as nodes (default: artifacts) |
| `--all` | Show the DAG across all pipelines in the project |

**Examples:**

```bash
# Show entire artifact DAG
pivot dag

# Show DAG for specific stage and its dependencies
pivot dag demo/train

# Output as Mermaid diagram
pivot dag --mermaid

# Show stage-level DAG instead of artifacts
pivot dag --stages

# Output Graphviz DOT for external rendering
pivot dag --dot > pipeline.dot
```

---

### `pivot verify`

Verify pipeline was reproduced and outputs are available.

```bash
pivot verify [STAGES...] [OPTIONS]
```

Checks that all stages are cached (code, params, deps match lock files) and output files exist locally or on remote. Use in CI pre-merge gates to ensure pipeline is reproducible.

For a directory output, `pivot verify` also checks that the workspace path is a directory. A file
at that path fails verification.

Every committed listing file a stage's lock records, its outputs' and its directory inputs', must
hash to its record; one that does not fails that stage, naming the file and how to put it right.
With no stage named, `pivot verify` also checks each tracked directory's `<path>.pvt.listing`
against its `.pvt`, whether or not a stage reads it, and fails naming that path.
The plain-text result row escapes control characters in that path; `--json` keeps the raw path.

**Arguments:**

- `STAGES` - Stage names to verify (optional, verifies all if not specified)

**Options:**

| Option | Description |
|--------|-------------|
| `--allow-missing` | Allow missing local files if on remote |
| `--json` | Output as JSON |
| `--all` | Verify all stages (ignore target filtering) |

**Exit Codes:**

- `0` - Verification passed
- `1` - Verification failed (stale stages or missing files)

**Examples:**

```bash
# Verify entire pipeline
pivot verify

# Verify specific stages
pivot verify demo/train demo/evaluate

# CI gate: allow missing local files if on remote
pivot verify --allow-missing

# JSON output for scripting
pivot verify --json
```

---

## File Tracking

### `pivot track`

Track files or directories for caching.

```bash
pivot track PATHS... [OPTIONS]
```

**Arguments:**

- `PATHS` - File or directory paths to track (required)

**Options:**

| Option | Description |
|--------|-------------|
| `--force` / `-f` | Overwrite existing `.pvt` files and a directory's `.pvt.listing` file |

Creates a `.pvt` sidecar for a file. For a directory it also creates
`<path>.pvt.listing`, the committed listing of its files and empty directories;
commit both files. `track` refuses a target that is the `.pvt` or listing file
of another tracked path, or whose own `.pvt` or listing file would be another
tracked path, naming that path; any other name can be tracked, one ending in
`.pvt` or `.pvt.listing` included. It warns when git ignores either sidecar.
`--force` rewrites or removes a `<path>.pvt.listing` only when Pivot wrote it:
the cache (also the `.pivot` cache from before `core.state_dir` was set) holds
exactly its bytes, or, with no cached copy, its bytes hash to the directory the
`.pvt` records. Any other file there is refused, naming it.

`pivot track` loads every pipeline in the project and refuses a new path that overlaps a
declared output of any of them, including pipelines this directory does not select, and names
the stage that writes that output. A `pipeline.py` that fails to load makes `pivot track` and
`pivot import` refuse until it is fixed; one that loads but defines no Pivot pipeline declares no
outputs. `pivot track` also refuses a path whose `.pvt` sidecar the lock of a stage that no longer
exists in any pipeline records as that stage's file: every command reads such a stage's files as
its own, by the lock it left, so a sidecar written there would not be read as tracking anything.
The error names that lock, or both when the stage left one in each state directory. If the stage
is gone for good, remove the lock (or both), then run `pivot track --force` on the path, which
tracks the file whatever its `.pvt` then says. A
file tracked or imported inside an output before this check stays where it is:
`pivot status` and `pivot repro` (with `--all` for another pipeline's output) warn once per run
naming it, `pivot track --force` updates it in place with the same warning, and any stage write,
restore, `pivot commit`, forced checkout or forced `pivot get` that would remove it or its `.pvt`
sidecar fails before changing anything. A tracked file and sidecar copied into a stage's output
while a run replaces that output fail the stage the same way, naming them: before Pivot puts the
stage's new output in place, and when a symlink-mode commit links a directory output to its cache
tree, Pivot renames an old directory output aside and checks it again before deleting it, and puts
it back, with both files, when it finds them; it checks an old file output again in place, just
before it removes it. An incremental stage's previous output is restored over the old one, with
nothing removed before the restore's checks. Not covered: a file moved over a file output in the
instant between Pivot's last check and its removal (a stage write) or replacement (a restore) is
removed; a file moved over a file output after that removal is named, unless it lands in the
instant between Pivot's check of the emptied path and its rename of the stage's new output into
place, when it is replaced by the stage's output: for an output Pivot caches, the commit then
fails the stage, naming the sidecar, while a metric output or a `--no-commit` run finishes and the
next `pivot status` or `pivot repro` warns, naming it; on a filesystem that cannot rename a
directory aside (overlayfs with `redirect_dir` off), Pivot checks the old directory in place, and a
file copied in after that check is deleted with it; a commit in hardlink mode (or symlink mode, for
a file output) checks the output once, before it links each file the stage wrote to the cache. A
forced restore of a tracked directory (or of a tracked file over a directory)
likewise fails before it would remove another tracked file, import or `.pvt` sidecar beneath it.
A restore requested through a stage name restores that stage's output, so a tracked file at that
output's path makes it fail too. Move the file and its `.pvt` sidecar outside the output (for
example under `data/raw/`). The check finds a sidecar beside its file, where Pivot writes it; a
hand-edited `.pvt` elsewhere whose `path` points into an output is not protected.

A stage may write a `*.pvt` file in a directory output: a member of a `directory` output, or a
file inside a directory a `PathOnly` output returns. Pivot treats such a file as the stage's
when the stage's lock records it at that path, or Pivot recorded it there before writing it and
it is unchanged since. A run, a run-cache restore (also under `pivot repro --no-commit`) and
`pivot get` of a stage record each such file before they write it; `pivot checkout` and
`pivot pull` restore only what the lock records. After the lock changes through git (for
example `git checkout` of an older commit), a file at a path the lock records whose content is
in the cache is the stage's too: the stage wrote it in a run Pivot cached. Every other `.pvt`
under an output is a user's sidecar, which a `.pvt` this version of Pivot cannot read may be.
`pivot commit` claims no other `.pvt`: it refuses, naming the file, rather than record it as the
stage's output, after which the next run would delete it.

---

### `pivot checkout`

Restore tracked files and stage outputs from cache.

```bash
pivot checkout [TARGETS...] [OPTIONS]
```

**Arguments:**

- `TARGETS` - Targets to restore (optional, restores all if not specified). Without targets, a stage mapped over a directory output restores its instances' outputs when its producer is current, a tracked file the workspace lacks and whose objects the cache holds counting as present at the hash its `.pvt` records, since the same checkout restores it

**Options:**

| Option | Description |
|--------|-------------|
| `--checkout-mode MODE` | `symlink`, `hardlink`, or `copy` |
| `--force` / `-f` | Overwrite existing files when every required cache object is available; otherwise refuse without changing the workspace file |
| `--only-missing` | Only restore files that don't exist on disk. For a directory, restores its missing files and empty directories; if a file differs from the target, or an extra file or directory exists, replaces the directory when every such file is pivot's own earlier output (its content is in the cache; an extra empty directory holds nothing to lose), and otherwise refuses, naming the local changes, so they are never overwritten; use `--force` to overwrite |
| `--all` | Checkout all targets (ignore target filtering) |

Checkout, pull, revision get and `repro --checkout-missing` protect this project's real `.git`
and active-state control paths. Within this project, a tracked path or user destination cannot
replace a real directory named `.git` or `.pivot`, or a directory containing one.
A single tracked file under a nested `.git` or `.pivot` is data and remains restorable.
When state moves elsewhere, ordinary tracked files such as `.pivot/u.txt` remain restorable
too; `.pivot/config.yaml` and its configuration lock stay protected. Names above the project
root do not reserve the project's data.
A stage's own `.git` and `.pivot` members inside its directory output are data: the stage can
replace and restore them. This does not let an output replace actual project control paths.
All replacements also protect persistent Pivot state and coordination entries:
the state database, stage records, artifact locks, agent socket, configuration lock and secret
key; cached objects and trees; and the actual store's project register, cache mounts and naming
and collection locks. A linked cache protects its physical store's register, not just the
configured cache directory. Parent-directory symlinks cannot bypass these checks. A control path
reached through symlinks keeps its way: a replacement or removal of a symlink or a directory its
resolution walks through, or of a directory that holds one, is refused as overlapping the way to
that control path.

Checkout checks all selected targets before restoring anything and exits 1 with the target and
control path when it refuses, with or without `--force` or `--only-missing`. Outside reserved
directories, regenerable plot galleries, logs and completion data are not metadata claims:
a plot-tagged output can still be restored when `core.state_dir: .` places it beside state
entries. Other dot-directories and unrelated data beside metadata remain restorable. Choose
a data path outside metadata and correct its `.pvt` sidecar or stage output declaration
before retrying.

Resolved control paths are cached by project, state/cache locations and shared-store layout.
A stage swap reuses its successful metadata preflight for that same project and output path;
it still checks the entry it removes for user-owned files. Unchecked paths and non-stage
destinations retain the metadata and parent-alias checks.

Checkout summaries count restored, skipped, and missing **files**. Each file in a directory output
counts separately.

Checkout finishes independent targets even when a target differs from its recorded content or
its directory listing cannot be looked up. It prints the complete restore summary, names each
failed target and its error, and exits 1. A listing lookup failure is not a cache miss: checkout
does not suggest pulling remote data for it. If a failed listing leaves a selected `.pvt`
file's membership undecided, that sidecar is reported as failed, not as an unknown target,
and remains unchanged. Without explicit targets, both the directory and its undecided
sidecars are reported as failed; neither is restored. A mapped stage whose producer is current
but whose producer's listing cannot be looked up stays unexpanded and is reported as not
restored; other mapped stages can still expand and restore. When that producer's output is
absent instead, the producer is not current, its mapped stages wait for it as usual, and its
output is reported as failed.

With explicit targets, listing failures affect only selected paths and stage outputs, sources
of selected mapped stages, and undecided sidecars inside selected targets. Healthy selected
targets still restore. Unselected listing failures produce no failure report and do not change
the exit status. Selecting only a failed mapped stage does not restore unrelated targets.

Missing ordinary tracked files and stage outputs keep the `pivot pull` hint. Missing imports
instead show `pivot update -- <sidecar>`, using the project-relative, shell-quoted `.pvt` path,
including when its `path:` names a different target. The `--` ends command options, so a
sidecar path beginning with `-` is read as a target, not an option. Update downloads the version
the import's recorded ref names **now**, not necessarily the recorded bytes: a branch or tag may
have moved since the import. Imports restored successfully from the cache show no missing-data hint.

Control-path refusals still stop checkout before any restore, also when the refused target's
listing lookup failed. With `--force`, an ownership refusal also stops all selected replacements
before any restore; a target whose listing lookup failed is excluded from those replacements,
not allowed to bypass ownership checks.

Before publishing a directory restored file by file, Pivot checks its staged filenames, content
hashes, executable bits and directories against the recorded listing, including links restored
from a legacy cache. A mismatch, including filenames collapsing on a case-insensitive filesystem,
fails without replacing the old directory. The error names the first differing member and,
for a missing or unexpected file, the expected and actual file counts. This reads every restored
byte once, including during run-cache restoration under the cache-wide naming lock: the lock
must keep collection from removing objects before their new references are committed.
Whole-directory symlink restores retain the cache tree's verification marker fast path. A tree
is content-checked when its marker is first established; an existing matching marker is trusted
without rereading bytes. This fast path does not run the staged readback.

A checkout that would replace an existing path holding another user's file refuses: a stage
output that holds a tracked file or `.pvt` sidecar, or a tracked path that holds another tracked
file, import or `.pvt` sidecar beneath it. A target that names a stage restores that stage's
outputs, so a tracked file or sidecar at one of their paths refuses it too. Only `--force` and an
`--only-missing` directory swap replace an existing path. `--force` checks every target before it
changes any: if it refuses one, it changes nothing and exits 1, naming every refused target and
the files that block it. It then checks each target again before it builds that target's
replacement, and once more at its swap, over the old output once it is moved aside, so a tracked
file and sidecar copied into an output while the command runs, even while that output's own
replacement is being built, refuse that target alone, named, and the command exits 1 with the
file kept. `pivot pull --force` restores the same way.
An `--only-missing` swap is checked when it is decided, and at its swap. A directory inside an
output that Pivot cannot read refuses the restore too, naming that directory: a tracked file may
hide inside where Pivot cannot look.

---

### `pivot get`

Retrieve files or stage outputs from a specific git revision.

Each output comes from the local cache, then git, then the remote: `get` downloads the cache objects the output is missing and restores it from the cache. An output that fails is reported with its reason; `get` still restores and reports the other targets. An object the remote does not serve (missing, corrupt, refused with an HTTP status, or a download that breaks off) fails only the outputs that need it. If no connection to the remote can be made (a DNS failure, a refused connection, a connect timeout, a TLS failure or a proxy that cannot be connected to, after `remote.retries` retries; on S3 also a connection reset on every retry), `get` stops using the remote for the rest of the command: each later output that needs it fails naming the remote, even if the remote would answer by then, so run `get` again. Missing or refused credentials do not stop it: each output that needs the remote tries again.

A target whose `.pvt` file at the revision has a field `get` cannot use fails naming the file and that field: a `path` or `hash` that is not a string, a `manifest` that is not a list, a manifest entry that is not a mapping, lacks `relpath`, `hash` or `isexec`, or whose `relpath` or `hash` is not a string, and a manifest `relpath` or an `empty_dirs` entry holding a NUL byte. A target already in the workspace is skipped first, as for a valid `.pvt` file. A `.pvt` file that is not the shape pivot writes (a mapping with `path`, `hash` and `size`, only keys pivot writes, and an `isexec` of `true` or `false` when it has one) is not read as a `.pvt` file, nor is one whose fields `get` can use but whose `path` is absolute or holds `..`: `get` looks the target up in git, and stops before restoring anything if git does not track it. A tracked file comes back with the executable bit its `.pvt` records, also when `get` writes it from git's content; a `.pvt` with no `isexec`, which Pivot 0.14.0 and earlier releases wrote, restores the file without the bit.

```bash
pivot get TARGETS... --rev REVISION [OPTIONS]
```

**Arguments:**

- `TARGETS` - Stage names (`demo/train`, or `demo/train:key` for one output), or paths of tracked (`.pvt`) or git-tracked files (required). A stage output's workspace path, such as `data/demo/train.jsonl`, works only if git tracks that file; name the stage instead.

**Options:**

| Option | Description |
|--------|-------------|
| `--rev` / `-r REV` | Git revision (SHA, branch, tag) - required |
| `--remote NAME` | Remote name (uses default if not specified). An unknown name fails before anything is restored |
| `--output` / `-o PATH` | Output path (single file only) |
| `--checkout-mode MODE` | `symlink`, `hardlink`, or `copy` |
| `--force` / `-f` | Overwrite existing files. Refuses, before changing anything, when a replaced path holds another user's file: a stage output or an `--output` path that holds a tracked file or `.pvt` sidecar, or a tracked path that holds another tracked file, import or `.pvt` sidecar beneath it. Each target is checked again before its replacement is built and once more at its swap, over the old entry once it is moved aside: one that a user's file entered meanwhile, even while its replacement was being built, fails alone, named, and the others are still restored. A target whose `.pvt` is not valid is only reported, so it refuses nothing. A tracked file restored over a file is always overwritten |

A cache object has one mode, and a file hard-linked or symlinked to it has that mode. A downloaded cache object has no executable bit, so an executable file, a single-file output or tracked file or a file in a directory output, cannot be hard-linked or symlinked to it; nor can a single file whose executable bit is not its object's, such as the second of two files with the same bytes and other bits. With a mode order that has no `copy` (`--checkout-mode hardlink` or `symlink`, or a `cache.checkout_mode` without `copy`), the restore of such a file fails with `CacheModeCollisionError` naming the file, and leaves the workspace path as it stood: an absent file stays absent, a file with older bytes keeps them and its mode, and a directory output keeps its old directory. The same holds for a restore from a shared run-cache row and for `pivot pull`. The leave-out dry run, `pivot repro --all --keep-going --checkout-missing --dry-run`, names that refusal for a missing tracked file, as the run's `--checkout-missing` restore meets it. A plain `pivot pull` (`--only-missing`, its default) skips a file that already exists before any mode check; `pivot pull --force` reaches the refusal. The default order, hardlink, symlink, copy, ends with `copy`, which restores the bit.

**Examples:**

```bash
# Get a stage's outputs from a specific commit
pivot get demo/train --rev abc123

# Get stage output from branch
pivot get demo/train --rev feature-branch

# Get a stage's single output to a custom path (relative to the current directory)
pivot get demo/train --rev v1.0 --output old_train.jsonl

# Get from a specific remote
pivot get demo/train --rev abc123 --remote origin
```

---

## Metrics

### `pivot metrics show`

Display metric values.

```bash
pivot metrics show [TARGETS...] [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |
| `--md` | Output as Markdown table |
| `--recursive` / `-R` | Search directories recursively |
| `--precision N` | Decimal precision for floats (default: 5) |

---

### `pivot metrics diff`

Compare metrics against git HEAD.

```bash
pivot metrics diff [TARGETS...] [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |
| `--md` | Output as Markdown table |
| `--recursive` / `-R` | Search directories recursively |
| `--no-path` | Hide path column |
| `--precision N` | Decimal precision (default: 5) |

---

## Plots

### `pivot plots show`

Render plots as HTML gallery.

```bash
pivot plots show [TARGETS...] [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--output` / `-o PATH` | Output HTML path (default: `<state dir>/plots/index.html`, ignored by git). Image paths are relative to the HTML file. |
| `--open` | Open browser after rendering |

---

### `pivot plots diff`

Show which plots changed since last commit.

```bash
pivot plots diff [TARGETS...] [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |
| `--md` | Output as Markdown table |
| `--no-path` | Hide path column |

---

## Parameters

### `pivot params show`

Display current parameter values.

```bash
pivot params show [STAGES...] [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |
| `--md` | Output as Markdown table |
| `--precision N` | Decimal precision (0-10, default: 5) |

---

### `pivot params diff`

Compare parameters against git HEAD.

```bash
pivot params diff [STAGES...] [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |
| `--md` | Output as Markdown table |
| `--precision N` | Decimal precision (0-10, default: 5) |

---

## Data Comparison

### `pivot diff`

Compare data files against git HEAD.

```bash
pivot diff TARGETS... [OPTIONS]
```

**Arguments:**

- `TARGETS` - Stage outputs to compare (required): a stage name, or a path at, inside or above a
  stage output. `.` compares every output. A directory output compares its CSV, JSON, and JSONL
  files one by one, and a path inside it compares the files at or below that path. A target that
  names no CSV, JSON, or JSONL file is named in a warning and not compared. An output that moved
  to a new path since git HEAD is compared as removed at its old path and added at its new one; a
  path that holds a file at git HEAD and a directory in the workspace, or the reverse, is named
  in a warning with both kinds and not compared.

A file output of `CSV()`, `JSON()`, `JSONL()` or `DataFrameJSONL()` is compared in that loader's
format (CSV, JSON or JSON Lines), so a plain `JSONL()` output, which Pivot writes as `.dat`, is
compared as JSON Lines; any other file, including each file of a directory output and the git
HEAD path of an output that moved, is read in the format its extension names, so the old `.dat`
path of a moved plain `JSONL()` output is not compared. JSON and JSON Lines keys and values are
compared as the file holds them: `"0042"` stays text, a number in a field named like a date stays
a number, keys such as `"007"` or `"2023-01-01"` keep their text, and floats are read exactly. A
JSON object that holds at least one plain value, such as a summary, or lists of different
lengths, such as a training history, is one row, its lists and objects kept as values; an object
whose values are all objects, or all lists of one length, is a table of columns. Each value keeps
its own type: an int beside a float stays an int, and an int above 2**53 is not rounded; a column
that holds an int beside a float or a null is shown with the dtype `object`. A bool and a number
are different values (`true` is not `1`), while an int and a float of the same number are equal
(`1` and `1.0`). A `DataFrameJSONL()` file Pivot wrote is read as its loader restores it.

Each `--json` entry carries `change_type`: `added`, `removed` or `modified`. A kind change has
no entry, only its warning. When git HEAD's side of an entry is not in the local cache, as in a
fresh clone, the entry keeps its change type with that side's rows and columns `null`. A warning
names the path and says to run `pivot fetch`, which fills the cache without touching the
workspace, so the next diff compares that entry; every other entry is compared as usual.

**Options:**

| Option | Description |
|--------|-------------|
| `--key COLUMNS` | Comma-separated key columns for row matching |
| `--positional` | Use positional (row-by-row) matching |
| `--summary` | Show summary only (schema + counts) |
| `--no-tui` | Print to stdout instead of TUI |
| `--json` | Output as JSON (implies --no-tui) |
| `--md` | Output as Markdown (implies --no-tui) |
| `--max-rows N` | Max rows for comparison (default: 10000) |

**Examples:**

```bash
# Interactive TUI mode
pivot diff data/demo/clean.jsonl

# Key-based row matching
pivot diff data/demo/clean.jsonl --key id,timestamp

# JSON output for scripting
pivot diff data/demo/clean.jsonl --json
```

---

## Remote Storage

Remote storage is configured using `pivot config` commands. See the [Configuration](#configuration) section below for details.

### `pivot remote list`

List configured remote storage locations.

```bash
pivot remote list
```

Shows the configured remotes, with the default marked. Remotes and `default_remote` merge the global file (`~/.config/pivot/config.yaml`) and the project file (`.pivot/config.yaml`), as `pivot config list` shows them; where both set the same key, the project file wins. A config file that cannot be read, parsed or validated fails `remote list` with the same error that `pivot config list` gives.

---

### `pivot push`

Push cached outputs to remote storage.

```bash
pivot push [TARGETS...] [OPTIONS]
```

**Arguments:**

- `TARGETS` - Stage names or file paths to push (optional, pushes all if not specified). A target sends what `pivot pull` of the same target fetches: the stage's outputs and the objects its lock lists under `reads`, or the file's or tracked path's objects. A mapped stage's instance also sends the producer listing a clone needs to expand it. Push fetches nothing, so a mapped stage whose producer listing is neither committed nor cached cannot expand, and a push of it or of an instance, by name or output path, fails saying so. A target that is not a stage, stage output or tracked path fails, naming it.

Before it skips a file, the push asks the remote whether it holds it: it asks about every file it considers, in one batch, whatever the remote index records ([Push Outputs](../guides/remote-storage.md#push-outputs)). A file deleted from the remote is sent again from the local cache. A file the remote lacks and the local cache does not hold fails the push (exit 1), naming its hash.

With `--remote-run-cache` and no targets, a mapped stage that cannot expand is named on stderr, with why, and its instances' rows are not pushed.

With `core.watch_undeclared` on, the push then sends the records that the cache has of what the runs that made a stage's locked result used, for each target's stage, or every stage of the pipeline without targets, each instance of a mapped stage included, before the stage's row where it sends one ([What Gets Transferred](../guides/remote-storage.md#what-gets-transferred)). A mapped stage that cannot expand is named on stderr with why, and the records of its instances stay behind. A record it cannot send counts as failed in the summary, is named on stderr, and fails the push (exit 1). `--dry-run` sends and reads no record.

**Options:**

| Option | Description |
|--------|-------------|
| `--remote` / `-r NAME` | Remote name (uses default if not specified) |
| `--dry-run` / `-n` | Show how many files a push would upload, asking the remote about every file as the push does; it reads and writes no remote index entry, and fails as the push would for a file it could not send. A committed listing the cache lacks is read into memory, as the push sends it from memory without storing it in the cache, and counts as one it would upload unless the remote holds it; reading a lock an older pivot wrote stores in the cache the directory listings that lock holds inline, creating the cache directory when there is none, as the run and every other command that reads such a lock do, except `pivot status`, `pivot verify`, the dry runs, `--explain`, `pivot.api.stage_decisions` and the RPC `explain`, which store nothing |
| `--jobs` / `-j N` | Parallel upload jobs (default: 20) |
| `--remote-run-cache` / `--no-remote-run-cache` | Also push the run-cache row of each stage pushed that has a lock and a local row at its key, once the remote itself holds every object the row names, and print how many rows had each outcome; a row push that fails fails the push (exit 1), and each stage whose row push failed is named on stderr, as is each stage whose row was left because the remote's row at its key cannot be read (it does not parse, or the objects it names cannot be known) or names other outputs than the stage declares. With `--dry-run`, the dry run decides each stage's row push by the push's own rules and, beyond the inline listings `--dry-run` says a lock read stores, writes nothing on the remote, in the cache or in the remote index. It asks the remote itself which of each stage's objects it holds, counting a committed listing the cache lacks as one the push sends from memory; then it reads the row already at the stage's key, its bytes alone, and checks it as the push does. A directory listing that row names and the cache lacks is taken from such a committed listing, else read from the remote into memory when the remote holds it, writing nothing to disk, and each listing is checked against the row's file count and size for its directory. It names on stderr, in the push's words, each stage whose lock, a directory listing its lock records, or local row cannot be read; each stage with a lock, with or without a row to push, one of whose objects is in neither the local cache nor the remote; and each stage whose row on the remote cannot be read or checked, or is an unreadable row the push leaves in place. It exits 1 for each of these but an unreadable row left in place, and names each other stage with a row to push as one whose row it would push. It foresees no later upload or write failing and no row another writer changes meanwhile, and its requests keep to the push's limit on requests at once. With `--remote NAME`, the rows go to that remote. Default: the `remote.run_cache` config key ([Sharing Run-Cache Rows](../guides/remote-storage.md#sharing-run-cache-rows)) |
| `--all` | Push all stages (ignore target filtering) |

---

### `pivot pull`

Pull cached outputs from remote storage.

```bash
pivot pull [TARGETS...] [OPTIONS]
```

**Arguments:**

- `TARGETS` - Stage names or file paths to pull (optional). A target fetches what `pivot checkout` of it restores, and for a stage the objects its lock lists under `reads`; not the outputs of the stages upstream of it or its tracked inputs, so a later `pivot repro` recomputes those stages or stops naming a missing tracked input unless they are pulled too. A mapped stage's instance, named by its stage name or by an output path it writes (`data/p/cut@a.yaml`), fetches the producer listing it needs to expand; no listing of a mapped stage the targets do not need is fetched, and a needed one the remote lacks fails the pull, naming it. An instance whose key the listing lacks (`p/cut@zz`) fails, naming the instance, and no output is transferred: a pull or fetch keeps in the cache the producer listing it downloaded to check the key, and a dry run stores no listing it read from the remote. The summary counts every file the pull downloaded. A target that is not a stage, stage output or tracked path fails, naming it.

Without targets, a pull fetches what is committed on disk, read without loading or expanding the pipelines: the outputs and `reads` of every stage lock under the state directory (each instance of a mapped stage included, and a stage the pipeline no longer has), the file or directory every `.pvt` file tracks, and, for each of those locks this pivot can read, the outputs its stage's lock records at git HEAD, so that `pivot diff` can compare an output a local run changed with HEAD's. A lock a newer pivot wrote is read as missing, with a warning that no pull fetches what it records. A pipeline that cannot be imported, or a mapped stage that cannot expand now (its producer edited, or not fingerprintable), still has its committed outputs fetched, so a later run reuses them. A file on the remote that nothing references, such as an output a later run superseded, is not fetched. Of the referenced files, the pull asks only for those the remote lists: one the remote lacks (a metric included, which git carries) is not a failure of the transfer, and checkout then names what it could not restore and exits 1. Without a pipeline, a pull with no targets needs `--all` to restore stage outputs, and `pivot status` suggests `pivot pull --all` there; `pivot fetch` needs no pipeline.

With `core.watch_undeclared` on, the pull also brings into the cache the remote's records of what the runs that made a stage's locked result used, for each target's stage, or every stage of the pipeline without targets, each instance of a mapped stage included once the objects came ([What Gets Transferred](../guides/remote-storage.md#what-gets-transferred)). A mapped stage that cannot expand is named on stderr with why, and the records of its instances stay behind. A record it cannot fetch counts as failed in the summary, is named on stderr, and fails the pull (exit 1) before the checkout. `--dry-run` reads no record.

**Options:**

| Option | Description |
|--------|-------------|
| `--remote` / `-r NAME` | Remote name (uses default if not specified) |
| `--dry-run` / `-n` | Show how many files a pull would download; with targets, asks the remote which it holds and fails naming each file it lacks, and without targets counts the referenced files the remote lists. It reads from the remote into memory, writing nothing to disk, the listings the clone lacks that the pull would fetch, a mapped stage's producer listing (to expand the stage) and a directory's listing (to count its files). It downloads nothing into the cache and stores no committed listing file there; reading a lock an older pivot wrote stores in the cache the directory listings that lock holds inline, creating the cache directory when there is none, as the run and every other command that reads such a lock do, except `pivot status`, `pivot verify`, the dry runs, `--explain`, `pivot.api.stage_decisions` and the RPC `explain`, which store nothing. It leaves the remote index as it is; expanding a mapped stage opens the state database, which creates it when the project has none |
| `--jobs` / `-j N` | Parallel download jobs |
| `--force` / `-f` | Overwrite existing workspace files |
| `--only-missing` | Only restore files that don't exist in workspace (the default without `--force`). A directory is replaced when every changed or extra file is pivot's own earlier output (an extra empty directory holds nothing to lose), and refused (naming the files) when one holds a local change the cache lacks |
| `--checkout-mode MODE` | `symlink`, `hardlink`, or `copy` |
| `--remote-run-cache` / `--no-remote-run-cache` | Also fetch the run-cache row of each stage pulled that has no lock and that the remote's rows resolve at its current key (as `pivot status --remote-run-cache` decides it), with each object it names, and file it locally, so that `pivot repro` restores the stage with no run; no lock is written and nothing of such a stage is checked out. Each stage it fetches no row for is named with why, each URL's credentials shown as `***`. It prints how many stages it fetched the row of, how many have no row it can fetch, and how many have a row it found whose objects it could not fetch; a stage of the last kind is named with why and fails the pull (exit 1). The row step keeps to the `--jobs` limit, else `remote.jobs`: the walk's existence checks and listing reads, a mapped stage's expansion walk and the object downloads, the dry run's walk too. With `--remote NAME`, the rows come from that remote. Default: the `remote.run_cache` config key |
| `--all` | Load every pipeline in the project: targets may name any of their stages, and the checkout after the fetch restores all of their outputs (needed where no `pipeline.py` is found) |

---

### `pivot fetch`

Fetch cached outputs from remote storage to local cache without restoring to workspace. Use `pivot pull` to also restore files, or `pivot checkout` to restore from cache.

```bash
pivot fetch [TARGETS...] [OPTIONS]
```

**Arguments:**

- `TARGETS` - Stage names or file paths to fetch (optional), as `pivot pull` takes them; without targets, fetches what `pivot pull` without targets fetches. With `core.watch_undeclared` on, it brings the records of what a run used as `pivot pull` does, and a record it cannot fetch fails it (exit 1)

**Options:**

| Option | Description |
|--------|-------------|
| `--remote` / `-r NAME` | Remote name (uses default if not specified) |
| `--dry-run` / `-n` | Show how many files a fetch would download, as `pivot pull --dry-run` counts them; it writes to the cache only what that dry run writes |
| `--jobs` / `-j N` | Parallel download jobs |
| `--all` | Load every pipeline in the project, as `pivot pull --all` does |

---

## Imports

### `pivot import`

Import a stage output from another Pivot repository.

Import reads only the source config's default remote and `core.state_dir`, refuses a default
remote URL that is not text by its kind, and ignores a non-null `core.state_dir` that is not
text with a warning that names its kind.

Import accepts text URLs written with YAML anchors, aliases, or block scalars that strip their
final newline (`|-`, `>-`). It records them as plain text in the `.pvt` sidecar without changing
their URL content.

```bash
pivot import REPO_URL ARTIFACT --out PATH [OPTIONS]
```

**Arguments:**

- `REPO_URL` - URL of the source Pivot repository (HTTPS, SSH, or `file://`)
- `ARTIFACT` - Identity of the output in the source repo: `pipeline/stage` for a single-output stage, `pipeline/stage:key` for one field of a multi-output stage, as printed by `pivot list --deps` there. A directory output is imported one file at a time: `pipeline/stage:path`, or `pipeline/stage:key/path` for a `TypedDict` field

**Options:**

| Option | Description |
|--------|-------------|
| `--rev REV` | Git ref to import from (branch, tag, commit; default: main) |
| `--out PATH` | Local path to write the file to (without it, the artifact's name with `/` for `:`, so `prep/split:test` writes `prep/split/test`) |
| `--force` | Overwrite existing files |
| `--no-download` | Create .pvt metadata without downloading |

**Examples:**

```bash
# Import a single-output stage's result
pivot import https://github.com/org/ml-models training/train --out data/raw/model.pkl

# Import one field of a multi-output stage, from a tag
pivot import https://github.com/org/data prep/split:test --rev v1.0 --out data/raw/test.csv

# Create metadata only (download later with pivot update)
pivot import https://github.com/org/data prep/split:test --out data/raw/test.csv --no-download
```

The imported file is tracked by a `.pvt` sidecar next to it; read it in a pipeline with `pipeline.input("model.pkl")`.

An import loads every pipeline in the project and refuses a **new** destination that overlaps a
declared stage output, whether or not that pipeline is currently selected. Use an input location
such as `data/raw/` instead. An import made there before this check can be updated with `--force`;
Pivot warns but leaves its data and `.pvt` sidecar in place until you move them outside the output.

---

### `pivot update`

Update imported artifacts from their source repositories.

```bash
pivot update [TARGETS...] [OPTIONS]
```

With no targets, updates all imports found in the project. Ordinary tracked files are ignored.
If no imports are found, prints `No imports found to update.` and exits 0.

An explicit target may name a data file or its `.pvt` sidecar. Each missing, unreadable,
malformed, or non-import sidecar is reported on stderr with its actual `.pvt` path. Other valid
imports still update, but the command exits 1 if any named target is invalid, including when none
are valid. With `--dry-run`, valid imports are checked without modifying files; invalid named
targets still make the command exit 1.

A named sidecar must be a regular file (symlinks are followed). A FIFO or any other
non-regular sidecar is reported as unreadable without being opened.

**Arguments:**

- `TARGETS` - Import targets to update (optional, updates all imports if not specified)

**Options:**

| Option | Description |
|--------|-------------|
| `--rev REV` | Override git ref for update |
| `--dry-run` | Show what would change without modifying |

**Examples:**

```bash
# Update all imports
pivot update

# Check for updates without applying
pivot update --dry-run

# Update specific import
pivot update data.csv

# Update to a specific revision
pivot update data.csv --rev v2.0
```

---

## Configuration

### `pivot config list`

List all configuration values.

```bash
pivot config list [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--global` | Show only global config |
| `--local` | Show only local config |
| `--json` | Output as JSON |

Without `--global` or `--local`, `config list` shows the merged configuration after validation.
It reads each config file once for the values it lists and every row's label; resolving the
state directory and its notices read the files on their own. Each row names the file in effect
for its key: the project file when it holds the key, else the global file, else the default. A
remote is looked up by its whole name, never split at a period, and a resource by the model's
rule for resource names (white space stripped from each end, then case-folded), so a project
`resources: {GPU: 2}` shows as `resources.gpu = 2 (local)`. A resource or remote name is matched
as the model reads it, so a `!!binary` name, bytes, matches the text it decodes to: a project
`resources: {!!binary IEdQVSA=: 1}` (` GPU `) shows as `resources.gpu = 1 (local)`, and a global
`remotes: {!!binary b3JpZ2lu: s3://b/x}` (`origin`) as `remotes.origin = s3://b/x (global)`.
Where several keys give one name, the row shows the entry the model keeps and labels the file
that holds it: the merge keeps each key where the global file holds it, then adds the keys only
the project file holds, and the last entry of a name stands. So with a project
`remotes: {!!binary b3JpZ2lu: s3://b/p}` and a global
`remotes: {!!binary b3JpZ2lu: s3://b/g, origin: s3://b/t}`, the project value replaces the first
global entry, the global `origin` after it stands, and the row is
`remotes.origin = s3://b/t (global)`. The scoped forms show a `!!binary` name as its bytes
(`remotes.b'origin'`), and `config get remotes.origin` matches a name as the file writes it, so
it does not find a remote whose only key is a `!!binary` name, such as the global
`remotes: {!!binary b3JpZ2lu: s3://b/x}` above.
A local `core.state_dir` that is not a string is a value the config model refuses (below); a
string `core.state_dir` that is not a path, such as an empty value, is marked with
`invalid: core.state_dir must be a path`. A config file whose top level is not a mapping (a list
or a scalar) fails, in one line naming the file, each command that reads the merged configuration
or one config file's settings, such as `config list`, `config get`, `remote list`, `status`, `push`
and `checkout`; `config set` and `config unset` refuse it the same way and leave it as it is. The
read of `core.state_dir` alone takes such a file as one that holds no key, so a command that reads
nothing else from it, such as `list` or `dag`, still runs. A config file YAML cannot parse fails
the same commands in one line, `Invalid YAML in <file>: ` and the parser's words; for a key that
one mapping, set or ordered map (`!!omap`) holds twice, the words are
`duplicate key "<key>" at lines <a> and <b>` (`at line <a>` when both keys are on one line), the
key shown by the key rule below (a remote name by the remote name rule, also under a `remotes`
the top level gets through a merge key `<<`, or from a list in that key's list at any depth, or
holds as an ordered map, `--- !!omap`, and in a mapping or an ordered map that a merge key
inside `remotes` gives it, that a list in such a merge key's list holds at any depth, or that a
`remotes` written as a list or an ordered map holds or merges) and no value; a key
written as a list or a mapping, as YAML writes it (an ordered map is written as a list), shows by
its kind alone, unquoted: `duplicate key (a list) at lines <a> and <b>`, or `(a mapping)`. An
ordered map refuses a key it holds twice before it builds that entry's value. Pairs
(`!!pairs`) may hold a key more than once. For a value or a key YAML cannot build, such as
`!!int abc`, `!!timestamp` on text that is not a date, an ordered-map entry that holds two pairs
(`!!omap [{a: 1, b: 2}]`) or a key that cannot be hashed, the words are
`cannot build the value at line <n>`, the line where the value that failed
starts (for a key that cannot be hashed, the mapping that holds it), with neither the value nor
the reason. A file nested too deep to read, such as block mappings 400 levels deep, fails with
the same words, `<n>` the line where the read stopped; 100 levels read. A command that cannot walk
a value to show or write it also fails with these words. Lists that aliases nest 1,000 levels
deep can cause this failure when they hold no list or mapping twice; 800 levels read. Here,
`<n>` is the line where the value whose walk failed starts (an alias's value starts at its
anchor). A `!!pairs` value starts at the line of
its anchor, or of its tag when it has no anchor, not at its first pair. A mapping key that aliases
nest about 1,000 levels deep (`k0: &k0 {flag: true}`, then `k<i>: &k<i> {? *k<i-1> : 1}` for each
`i` up to 1,000) fails with these words each `config list` with `--local` or `--global`, plain or
`--json`, whose display of it walks its depth: in a key path the listing expands, as a remote
name, or inside a value that holds no list or mapping twice. `<n>` is the line where the value
of the top-level key that holds it starts, or, for a key that is itself a top-level key, the line
where its value starts (line 1 for a value that is neither a mapping, a list nor a `!!pairs`
value). In a plain scoped listing, though, such a key inside a value that a row shows (a list,
a `!!pairs` value or a `remotes` mapping) is refused at the line where that value starts, as a
value too deep is. Where the value that holds such a key holds a list or mapping twice, as a
list or a `!!pairs` value holding the chain's mappings does through the keys it shows in full,
the scoped listing shows that value by its kind (`a list` for those) and exits 0, as described
below. The merged `config list`, plain or `--json`, and the commands that check the merged
configuration with the config model, such as `status` and `remote list`, refuse such a key in
these words where the config model reads it (under `resources`), naming the file that sets it,
and where the merge compares such keys of the two files, naming the project file.
`config set`, and `config unset` of a key the file holds, write such a key whole, each alias in
it expanded, so they exit 1 with
`Error: Cannot write <file> without changing what it means; the file is unchanged` and leave the
file as it is; lists that aliases nest as deep are written once each, their aliases naming them,
and such a write succeeds.
Scoped commands first normalize the file's mappings and lists with an explicit stack.
This preparation refuses no entry at any depth. Parsing still refuses invalid files as described
above. For depth failures after parsing, scoped `config get` refuses only for its requested value
or a key on its path, not for an unrelated entry.

A plain scoped listing then flattens each top-level entry into rows and formats each row's value.
A JSON listing converts and encodes each top-level entry. A requested value that holds no list
or mapping twice and is too deep to build still refuses in both scoped `config get` forms.
The refusal names the line where that value starts, at its anchor for an alias.
A plain scoped listing uses that same line for a row's value too deep to build.
The scoped JSON listing instead names the line where the containing top-level entry's value starts.
A merged read also refuses a value too deep to show in the config model's refusal message.
The name of an alias that names no anchor, in
`found undefined alias '<name>'`, and of an anchor a file gives twice, in the warning
`found duplicate anchor '<name>'` that a read of that file prints before it goes on, once per
process while the file is unchanged on disk, is shown by
the key rule too, quoted as Python's `repr()` quotes text, as ruamel does (`"a'b"`), which
escapes a control character once (`'a\u202eb'` for U+202E). A config
file in which a mapping or list holds itself through an alias, directly or through other mappings
and lists (`&r` on the first line, then `core: *r` or `resources: *r`), fails the same commands
in one line, `Invalid config in <file>: a mapping holds itself`, for a list too. A read meets every
alias of a file before it builds a value, so this refusal comes before a key held twice or a
value that cannot be built, wherever they stand, and before a syntax error after the alias. A
value that the config model refuses
makes each command that reads the merged configuration exit 1, in one line with one clause for each
refused value, including each refused remote: the clause names the dotted key, the file that sets
it (the project file when it holds the key, else the global file), the value, and the rule. A
refused value that is a YAML-tagged scalar, one tagged `!!str` included, shows by its kind alone,
`a tagged value`, and a refused list, mapping or set that holds one at any depth (as a key, a
value, a list item, a set member or in a `!!pairs` pair) as `a list`, `a mapping` or `a set`:
neither its text, which can hold a password with a space or a `/`, nor its tag, which can be a
URL, shows. A
refused value or a value shown whole by `config list` or `config get`, scoped or merged, plain or
`--json`, shows by its kind alone, `a list` or `a mapping`, when its text would write one list or
mapping more than once: through its values and items, and through each key it holds that shows in
full, with everything inside that key. A key holding a list or mapping twice shows as
`(a mapping)` where it stands, without quotes or its contents, so nothing inside it counts. This
includes keys of `!!pairs`, which can also be lists and show as `(a list)`. JSON keeps keys with the
same shown text separate with `:<n>` suffixes, for example `(a mapping):1`. Remote names keep
their own masks, `***` or `***:<n>`, instead.
This by-kind rule applies at any depth and never builds the value's full text.
Listings judge each top-level entry separately. Mapping levels keep their rows unless a mapping
branch repeats; then the entry shows as `a mapping` before flattening can multiply its rows.
Each list or other leaf is judged on its own, so aliases in separate displayed leaves stay
fully shown when no leaf holds a container twice. A JSON listing uses the same boundaries in
its nested shape. `config get` judges its whole requested value by the same rule: all its values
and items, and each mapping key, set member or `!!pairs` key in it that shows in full.
A value repeating only a scalar still shows that scalar in full at each alias. A
refused remote shows its URL as `<scheme>://***`, with no bucket, prefix or user-info, whatever
the reason: user-info, an empty bucket part, a scheme other than `s3` or `gs`, a bucket name
Cloud Storage does not allow, or the remote's name. This also applies to YAML `!!binary` URLs,
which show as bytes, to literal `***@` user-info, and to passwords with spaces or `/`. A URL
whose text before its first `://` is not a scheme, or that has no `://`, shows as `***`. A
refused remote value that is neither text nor bytes, whether one entry or the whole `remotes`
value, shows only its kind, never its contents: `null`, `a boolean`, `an integer`, `a float`,
`a list`, `a mapping`, `a set`, `a tagged value` (a YAML scalar under a tag YAML does not define), or
`a value of type <type>`. Only an `s3://` bucket part in S3's access point ARN form allows `:`
(see [Remote Storage](../guides/remote-storage.md#configure-a-remote)).
Pivot checks each remote name against its whole text, so a name with a final newline is refused.
A remote URL holding any control character is refused as a URL Pivot cannot parse.
A refused remote name shows as written only when it holds no `@`, `:`, `/` or control character
(as defined under [Global Options](#global-options)). Any other refused name shows as `***`: in
the dotted key (`remotes.***`) and the rule of a merged-config refusal, and as `'***'` in a
`config set remotes.<name>` refusal. The `Unknown config key` errors from `config get` and
`config unset` use the same plain `remotes.***` mask and still exit 1. Harmless invalid names
such as `my.remote!`, `bad name` and `[key]` remain visible.
A `cache.dir` that holds a NUL byte is a value the model refuses, since no command
can use it. Pivot reads and writes each config file as UTF-8, whatever the
codec of the locale. A config file that holds a byte that is not UTF-8 fails each command that
reads its settings, in one line naming the file; a command that needs only the state directory,
such as `list` or `dag`, still runs, and warns when the project file is the one that is not UTF-8.

`--local` and `--global` inspect that one file without validating the merged configuration.
The supported remote forms below remain readable with exit 0 even when the model refuses them.
`--local` labels every row `(local)`, as `--global` labels every row `(global)`, whatever the
key: a remote name or another key that holds a period, or a key YAML reads as a number or a date.
For example, `core.state_dir: 5` shows as `core.state_dir = 5 (local)`. Inside a project, the
text forms label every row of a global `core.state_dir` `(global, ignored)` instead, whatever its
type: a mapping shows one row for each nested key. Only the project's own
`.pivot/config.yaml` sets the state directory. `--json` prints the values as JSON, with no source
labels for any key.

For a visible global state-directory row, the plain `--global` listing emits its ignored-value
warning after flattening, before formatting values. This warning can precede a refusal while
formatting a later value. If the by-kind `core = a mapping` row hides the state-directory rows,
the recovered warning waits until every output row formats successfully, before any row is
printed. `--json` does not emit this warning.

Raw listings show an unsafe remote name as `***:<n>`, where `<n>` is its 1-based position among
all entries in that file's `remotes` mapping, not just masked entries. Text and JSON use the
same positions. A literal `***` name stays as written; a literal `***:2` contains `:` and is
itself masked using its actual position. These placeholders cannot collide with each other or
with a name shown as written, so masking loses no entries from the JSON object. A name that YAML
reads as a number, a boolean, null, a date or a complex key shows as text. The text form shows a
boolean, null or non-finite float name as Python prints it (`True`, `None`, `inf`); JSON writes
it as JSON does (`true`, `null`, `Infinity`). In JSON, a name whose text an earlier entry already
holds (such as `7` and `'7'`) shows as `***:<n>`, so every entry keeps a key of its own; the text
form keeps both rows.

A valid URL, including an S3 access point ARN, stays whole in raw inspection. A refused or
unparsed URL shows only its scheme and `***`, or `***` if its text before `://` is not a scheme
or it has no `://`. A list, mapping or YAML `!!set` used as a remote value shows only its kind,
including a whole `remotes` list or set; its contents are not parsed. A set shows as `a set`.
Bytes and YAML-tagged scalars are checked through their URL text: valid URLs stay whole, and
unsafe ones are masked. Bytes keep the `b'...'` text form, such as `b's3://good/x'` or
`b's3://***'`. The `default_remote` value follows the remote name rule in `config set`,
`config get` and `config list`, text and JSON, merged or raw: text that holds `@`, `:`, `/` or a
control character shows as `***`, other text as written, and a value that is not text, such as a
list or a mapping, only its kind, as one value, also in a merged-config refusal; the merged
configuration reads bytes as text. The file keeps the value as written. Other stored values keep
the free-text URL redaction described under [Global Options](#global-options).

`--json` writes text, numbers, booleans, null, lists and mappings as JSON (a non-finite float as
`"NaN"`, `"Infinity"` or `"-Infinity"`), each pair of a YAML `!!pairs` as a two-item array
(below), and every other value, such as bytes, a YAML-tagged scalar, a date, a timestamp or a
set, as the text ordinary output shows for it.

A boolean with a YAML anchor displays as a boolean without one, including in a key, set member
or pair, and in a key written as a sequence or a mapping, at any depth of the keys it holds. For
example, the scalar `&a false` shows as `False` in text and `false` in JSON, not `0`, and the key
`? [&a true, x]` shows as `(True, 'x')`, not `(1, 'x')`. A refused remote value or name of this
kind shows as `a boolean`, not `an integer`.
Only output is converted: the loaded document keeps its boolean anchors and aliases, and an
unrelated `config set` keeps them in the file. Integers `0` and `1` remain integers.

A config key that holds `://` shows its text up to its first `://`, then `***`, whatever follows
(user-info or not), and the file keeps the key as written: a project
`resources: {'s3://bucket/x': 1}` lists as `resources.s3://*** = 1 (local)` and `--json` writes
the key `"s3://***"`. The rule applies to each key of a row, to each mapping key `--json` writes
at any depth, to each mapping key and set member inside a value ordinary output shows (a row of
`config list`, the value of `config get`, and the value a refusal of the merged configuration
shows, which for a refused key that is not text, such as a tagged or complex resource name, is
that key), to the dotted key of that refusal and the name in
`resource '<name>' is declared more than once`, and to the key in the `Unknown config key` error
of `config get`, `config set` and `config unset`: `config get 'foo.s3://u:SEC RET@b/x'` fails
with `Unknown config key: 'foo.s3://***'`. A key without `://` shows as written. Rows sort by the
key text they show, so rows that show one text keep their file order. A mapping inside a list is
part of a row's value, so `resources: {a: [{'https://someuser@h': 2}]}` lists as
`resources.a = {'https://***': 2} (local)`; values inside keep their own rule (see
[Global Options](#global-options)): `resources: {b: [{'s3://u:SEC RET@b/x': 'https://someuser@h/p'}]}`
lists as `resources.b = {'s3://***': 'https://***@h/p'} (local)`. A YAML `!!set` shows as
`{<member>, …}`, its members in the file's order, each by the key rule, so members that show one
text all stay: `foo: !!set {'s3://u:SEC RET@b/x': null, 's3://u:sec ret@b/y': null}` lists as
`foo = {'s3://***', 's3://***'} (local)`, and an empty set as `foo = set() (local)`; `--json`
writes that text. A YAML `!!pairs` shows each pair as `(<key>, <value>)`, its key by the key rule:
`foo: !!pairs [{'s3://u:SEC RET@b/x': 1}]` lists as `foo = ('s3://***', 1) (local)`. `--json`
writes each pair as a two-item array, at any depth: the key's text as a mapping key's before
`:<n>` (`5` as `"5"`, `true` as `"true"`, `null` as `"null"`), never numbered, so pairs that
repeat a key or show one key text all stay, and the value as `--json` writes any value:
`foo: !!pairs [{'s3://u:SEC RET@b/x': 1}, {5: [true]}]` writes `[["s3://***", 1], ["5", [true]]]`.
A key tagged `!!str` is read as its text wherever it stands, the key of an ordered map
(`!!omap`) and of a pair (`!!pairs`) included: `!!str remotes` is the key `remotes`, a mapping,
set or ordered map that holds both `a` and `!!str a` holds a key twice (above), and
`foo: !!pairs [{!!str a: 1}, {a: 2}]` lists as `foo = ('a', 1), ('a', 2) (local)`, which
`--json` writes as `[["a", 1], ["a", 2]]`. A
key under a tag YAML does not define, such as `!custom remotes`, is read two ways. The scoped
forms (`config list` and `config get` with `--local` or `--global`, plain and `--json`) read
every such key, in every mapping they reach through other mappings and lists, as its text
before they match it, so `!custom remotes` lists and masks remotes as `remotes` does, a global
`core: {!custom state_dir: /x}` lists as `core.state_dir = /x (global, ignored)` inside a
project, and `config get --local default_remote` finds `!custom default_remote`.
Where its mapping already holds that text, before or after it, the key stays an entry of its
own, matched by the same text: `a: 1` beside `!custom a: 2` lists as `a = 1 (local)` and
`a = 2 (local)`, and `--json` writes the keys `"a"` and `"a:1"` (below). For each part of its
key, `config get` tries the text key of that text first, then each such tagged key in file
order, and takes the first that leads to the rest of the key: with `core: {max_workers: 2}`
beside `!custom core: {state_dir: /tmp/x}`, `config get --local core.state_dir` shows `/tmp/x`,
and the same global file shows `/tmp/x (global, ignored)` with `--global` inside a project. The
warning that a global `core.state_dir` is ignored prints only when the merged configuration
holds that value, under keys with no such tag. The merged forms (`config list` and
`config get` without a scope) read the configuration the model reads, where such a key is not
the key its text names: a project `!custom resources: {gpu: 2}` sets no resource, and with a
project `!custom default_remote: origin` alone, `config get default_remote` shows the default.
In `--json` a text key the rule leaves unchanged is written as it is.
A mapping key that is a number, a boolean or null is written as JSON writes it as a key (`5`,
`true`, `null`), and any other key that is not text, such as a date, as ordinary output shows
it, after the key rule. When the text of such a key, or of a text key the rule changed, is a
text key of the same mapping written as it is or a key already written, the key gets `:<n>`,
the smallest `n` from 1 that gives a key no text key written as it is and no key already
written holds: `resources: {5: 1, '5': 2}` writes the keys `"5:1"` and `"5"`, and
`foo: {'https://h/x': 1, 'https://h/y': 2}` the keys `"https://***"` and `"https://***:1"`. The
keys of `remotes` keep the `***:<n>` rule above.

---

### `pivot config get`

Get a configuration value.

```bash
pivot config get KEY [OPTIONS]
```

**Arguments:**

- `KEY` - Config key (e.g., `cache.dir`, `remotes.origin`, `default_remote`)

**Options:**

| Option | Description |
|--------|-------------|
| `--global` | Get from global config |
| `--local` | Get from local config |
| `--json` | Output as JSON |

This command reads the stored value or its default without validating the merged configuration.
For a valid key, a supported stored value can still be inspected with exit 0 when the model
refuses it, using the remote URL and kind masks of a raw [config listing](#pivot-config-list).
Inspection does not change the file. `config set` and `config unset` can still repair values
under valid keys; invalid keys remain errors with exit 1. An unsafe remote name in an
`Unknown config key` error shows as `remotes.***`, without an ordinal, and a key that holds `://`
shows by the key rule of [`config list`](#pivot-config-list).
A missing value stays `(not set)` in text and `null` in JSON. `--json` writes the value by the
rule of [`config list --json`](#pivot-config-list): a value JSON cannot hold, such as bytes, a
YAML-tagged scalar, a date, a timestamp or a set, as the exact text ordinary output shows,
including the `b'...'` wrapper for bytes, and a mapping key that is not text or that holds `://`
as that rule writes it. A `default_remote` value that is not text, bytes and tagged scalars
included, shows only its kind in text and JSON (see [`pivot config list`](#pivot-config-list)).

---

### `pivot config set`

Set a configuration value.

`config set` and `config unset` rewrite the file in one step and keep the rest of it: its other
keys and its comments (a file that holds only comments keeps them above the new keys), and its
mode. A config file that `config set` creates is readable by its owner alone (mode 0600),
whatever the umask, since a remote URL can hold credentials. A config file that is a symbolic
link stays one: the file it names is the one rewritten. Before either writes anything, it reads
the text it would write back as Pivot reads a config file and compares it with the edited file
by meaning: the same keys in the same order (a mapping that holds a merge key `<<` has its own
keys first, then the keys of its merge sources in their order, skipping keys already held; the
first source wins when several hold one key), the same kind of value at each, compared as YAML
reads it (null, a boolean, an integer, a float, text, `!!binary` bytes, a timestamp, a date, a mapping,
an `!!omap` ordered map, a list, a `!!pairs` value and each of its pairs, a set, or a tagged
value with its tag and text, so `1` and `1.0` differ, and so do a timestamp and a date, and an
empty `!!pairs []` is not an empty list `[]`), never by its comments, spacing, quoting, flow or
block style, or anchors and aliases.
YAML sets with list members, including empty lists, keep their set type and members when another
key is edited.
The writer keeps its default output and 80-column target width whenever that output reads back
as the edited file. If the read-back differs or the config reader refuses it, the command retries
once, writing each key that is itself a mapping or a list as an explicit key (`? <key>`, then
`: <value>`). These keys can span lines, exceed
YAML's 1,024-character limit for implicit keys, and keep a comment after the key inside its
mapping. The command checks the retry's meaning before writing the file.
When the retry also reads back with another meaning, or not at all, such as an
alias used as a key of a flow mapping (`bar: {*k : 2}`, which the writer writes as an undefined
alias `k:`) or a `!!pairs` value, empty or not (which the writer writes as a list), the command
exits 1 with `Error: Cannot write <file> without changing what it means; the file is unchanged`
and leaves the file byte for byte as it was. Serialization, read-back and comparison failures
produce the same refusal, without exposing file values in the error.
An unset that removes nothing writes nothing.

Removing a mapping's own override reveals the inherited value. Changing a merge source updates
the mappings that merge it, including when adding or removing an entry. Removing an inherited-only
key still refuses while its mapping holds any other entry, its own or inherited: the unchanged
merge would bring that key back when the file is read again. When the removal leaves the mapping
empty, `config unset` removes its merge key too, so the mapping holds nothing: every other alias of
it, as an entry or a list item, keeps it, empty. A mapping that a removal leaves empty is removed
from the mapping that holds it as its own entry, but stays, empty, where only a merge key gives it,
as its merge source still holds it. The library function
`pivot.remote.config.remove_remote` refuses instead when removing its own remote, or its own
`default_remote` that names it, reveals the same remote again or a default that names it: it
raises
`Cannot remove remote '<name>' from <file>: a merge key (<<) gives it back; the file is unchanged`
and writes nothing.

```bash
pivot config set KEY VALUE [OPTIONS]
```

**Arguments:**

- `KEY` - Config key (e.g., `cache.dir`, `remotes.origin`, `default_remote`)
- `VALUE` - Value to set

**Options:**

| Option | Description |
|--------|-------------|
| `--global` | Set in global config (~/.config/pivot/config.yaml) |

**Examples:**

```bash
# Add a remote
pivot config set remotes.origin s3://my-bucket/pivot-cache

# Set default remote
pivot config set default_remote origin

# Set global cache directory
pivot config set cache.dir /shared/cache --global

# Set max parallel workers
pivot config set core.max_workers 8

# With core.watch_undeclared on, a change of this variable starts no stage
pivot config set excused.BUILD_ID "only names the build"

# Hash installed files of these package-index distributions
pivot config set core.keyed_index_distributions task-cuts,task-package
```

---

### `pivot config unset`

Remove a configuration value.

```bash
pivot config unset KEY [OPTIONS]
```

**Arguments:**

- `KEY` - Config key to remove

**Options:**

| Option | Description |
|--------|-------------|
| `--global` | Remove from global config |

**Examples:**

```bash
# Remove a remote
pivot config unset remotes.backup

# Clear default remote
pivot config unset default_remote
```

---

### Configuration Keys

| Key | Description | Default |
|-----|-------------|---------|
| `cache.dir` | Cache directory path | `<state dir>/cache` |
| `cache.checkout_mode` | Checkout mode order; a hard link refused because the cache object is at the filesystem's link limit makes a copy instead | `hardlink,symlink,copy` |
| `core.max_workers` | Most parallel workers (-1 = all CPUs); a run starts fewer when fewer of its stages can run at once | `-2` |
| `core.run_history_retention` | Runs kept in run history. When the history holds more, each run's prune drops the oldest runs and the run-cache rows older than the oldest run it keeps, the row `pivot commit` files included ([Run-cache keys and restores](../concepts/caching.md#run-cache-keys-and-restores)) | `100` |
| `core.state_dir` | Where Pivot keeps lock files, the state database, the default cache, the RPC socket, secret keys and plot galleries. Set it in the project's `.pivot/config.yaml`; a global value is ignored with a warning, and `config set --global core.state_dir` is refused. Two projects must never point at the same directory | `.pivot` |
| `core.keyed_index_distributions` | Distribution names whose package-index installs get installed-file `dist:` keys, just like git or local installs; see below | `[]` |
| `core.watch_undeclared` | Run a stage again when a file or an environment variable changed that it used and does not declare ([What a stage uses and does not declare](../concepts/caching.md#what-a-stage-uses-and-does-not-declare)); `pivot push`, `pull`, `fetch`, `repro --push` and `--remote-run-cache` then also carry the records of what each result's runs used ([What Gets Transferred](../guides/remote-storage.md#what-gets-transferred)) | `false` |
| `excused` | Environment variables, and files outside the project by their absolute path, whose change starts no stage with `core.watch_undeclared` on, each with the reason, which the output names: `excused.BUILD_ID`. A line without a reason, or with a path in the project, is refused ([What the settings excuse](../concepts/caching.md#what-the-settings-excuse)) | `{}` |
| `resources` | Scheduler resource capacities | `{}` |
| `remote.jobs` | Parallel transfer jobs | `20` |
| `remote.retries` | Transfer retry count | `10` |
| `remote.connect_timeout` | Connection timeout (seconds) | `30` |
| `remote.run_cache` | Read run-cache rows from the default remote (`pivot repro`, `status`, `pull`) and send them (`pivot push`) when a command is given neither `--remote-run-cache` nor `--no-remote-run-cache`; `pivot push` and `pivot pull` read and send them on the remote `-r NAME` names when given one. Does not apply with `--watch`, `--serve` or `--tui`, which say so on stderr | `false` |
| `remote.push_on_repro` | `pivot repro` pushes each stage's objects and run-cache row to the default remote as it finishes, when given neither `--push` nor `--no-push`; `--dry-run` and `--explain` open that remote as the run does, and refuse one they cannot open as the run refuses it, then push nothing and say so; it does not apply with `--watch`, `--serve` or `--tui` | `false` |
| `watch.debounce` | Watch debounce (milliseconds) | `300` |
| `display.precision` | Float display precision | `5` |
| `diff.max_rows` | Max rows for diff | `10000` |
| `default_remote` | Default remote name | (none) |

`core.keyed_index_distributions` is a list of distribution names, not import names.
Set it in `.pivot/config.yaml`:

```yaml
core:
  keyed_index_distributions:
    - task-cuts
    - task-package
```

`pivot config set` accepts comma-separated names. Every entry must be a whole PEP 508 name:
ASCII letters, digits, `.`, `_` and `-`, starting and ending with a letter or digit.
Invalid entries are configuration errors. Names compare after PEP 503 normalisation:
lower case, with each run of `-`, `_` and `.` replaced by one `-`, so `Task_Cuts` matches
`task-cuts`.

For a listed package-index install (one with no `direct_url.json`, including a
`--find-links` install), a stage that reaches it, or a distribution that requires it,
gets `dist:<normalised-name>`. Pivot hashes its installed files from RECORD by the
same rules as a version-control install; a missing or unreadable RECORD refuses the
stage with a reason. A file change changes the key, but a version-only change with
identical installed files does not. Only stages that reach the distribution directly
or through requirements get its key. Pivot's own distribution remains excluded.

An absent or empty list leaves all existing manifest keys unchanged. Unlisted
package-index installs stay unkeyed. Version-control and local installs remain keyed
whether listed or not; editable installs and remote archives keep their existing
decisions. The [installed-library rules](../architecture/fingerprinting.md#libraries-installed-from-git-or-a-local-path)
describe which files are hashed and how requirements are followed.

The usual precedence applies: defaults, then `~/.config/pivot/config.yaml`, then the
selected project's `.pivot/config.yaml`. Pivot does not merge ancestor projects'
config files. Independently selected projects each need their own list, unless a user
sets the list globally with `pivot config set --global core.keyed_index_distributions
task-cuts,task-package`. There is no environment-variable override for this key.

`pivot.api.distribution_key_values(name)` keeps its project-free default behavior:
package-index installs get no key. To match a configured project's stage keys, pass
the resolved names explicitly as its keyword-only `keyed_index_distributions`
argument. That argument uses the same name validation and normalisation as this
setting; the helper reads no ambient project configuration.

---

## Project Setup

### `pivot init`

Initialize a new Pivot project.

```bash
pivot init [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--force` / `-f` | Overwrite `.pivot/.gitignore` only for the default state directory. A configured state directory keeps any existing entry and creates a missing one atomically. |

Writes `.pivot/.gitignore`, a `.pivotignore` if there is none, and the line
`*.listing -merge` into `.gitattributes` (created if absent), so git never
merges a listing line by line (see
[Listing files](../concepts/outputs.md#listing-files)).

---

## Utilities

### `pivot doctor`

Check environment and configuration for issues.

```bash
pivot doctor [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--json` | Output as JSONL |
| `--remote` | Also check remote connectivity |

Configuration errors identify the invalid key, the file that sets it and the value, and state the
required format.

---

### `pivot gc`

Remove the cache objects no record names.

```bash
pivot gc [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--dry-run` | Print the plan and remove nothing |
| `--yes` / `-y` | Remove without asking. Required when stdin is not a terminal |
| `--projects PATH` | Another project that shares this cache. Repeatable, and recorded in the cache's register |
| `--grace-hours FLOAT` | Keep every object published, or whose hard links changed, in the last N hours (default 24) |
| `--remove-linked` | Also remove objects a directory entry outside the cache, or a tree this run keeps, still hardlinks |
| `--json` | Write one JSON document to stdout; notes go to stderr |

Pivot keeps every object named by a stage lock (`outs`, `deps` and `reads`, the objects its run
read by hash), a `.pvt` file, a run-cache row (its outputs and `reads`), a `--no-commit` run's
record of what it read by hash or a workspace link, in this project and in every
project the cache records; every object published, or whose hard links changed, in the last
`--grace-hours`; and every object some directory entry outside the cache, or a file of a tree the
run keeps, still hardlinks. It removes the rest. See
[Caching](../concepts/caching.md#what-keeps-a-cache-object-alive) for the
whole rule (how a tree's files link their objects, and a link made or removed while the run
collects), and for what `pivot gc` does with a cache several projects share. A `--projects` path
must be a real pivot project (a directory with a readable `.pivot` marker); its records are read
from that project's configured `core.state_dir`, which can be outside `.pivot`. A path whose state
directory cannot be read is refused and nothing is removed. A registered project is read only
when its root, `.pivot`, state directory and project id are visible; on the host that
registered it, every recorded mount below it must also be mounted. Otherwise the run refuses,
names the entry, and removes nothing. A symlinked directory in a project that leads outside it
(`data -> /mnt/big/data`, or a plain `.venv -> /opt/venvs/x`), a symlink whose target is
missing, or a link Pivot cannot classify as a cache object may hide records. `pivot gc` keeps every
object, removes nothing, and names the link. A link into the cache's own `files/` or `trees/` is
a checkout; a link elsewhere under a broad cache root (such as `PIVOT_CACHE_DIR=/scratch`) is
outside the project and keeps everything.

In the summary, `still hardlinked elsewhere` counts the objects kept only because a directory
entry outside the cache, or a file of a tree the run keeps, still links them. A run that keeps
every object because a symlink this run could not follow may hide records counts them under
`kept.by.unfollowed` in the `--json` document. When that count is not zero, the summary prints
`every object was kept because a symlink this run could not follow may hide records` in place
of the per-reason list. A cache that exists but holds no objects counts none there, so its
summary prints the per-reason list, each reason keeping 0 objects.
Each inode's bytes count once in every total the run reports, however many names it has.

When it collects, the run also prunes this project's run history to
`core.run_history_retention`, as every pipeline run does, and counts the run-cache rows that
prune drops in its plan. A `--dry-run` prunes nothing and reports exactly what a real run
would remove; a refused run prunes nothing and removes nothing. Pruning does not shrink
`.pivot/state.lmdb/`: deleting rows frees pages inside the file for reuse, and the file itself
shrinks only when you delete the directory. The first `pivot gc` of a project that has never
cached anything reports nothing to remove and exits 0.

It also removes each record of what a result's runs used that is older than `--grace-hours`,
once one of that result's outputs is named by no record above; a result with no outputs keeps
its records. The summary, `--json` and `--dry-run` count none of them, and a run that keeps every
object removes none ([Caching](../concepts/caching.md#pivot-gc)).

**Examples:**

```bash
# What would go, and how much space it holds
pivot gc --dry-run

# Collect, asking first on a terminal
pivot gc

# Collect from a script or a CI job
pivot gc --yes

# A cache two projects share, named once and recorded for later runs
pivot gc --projects ../other-experiment

# Keep objects no record names for one hour instead of 24
pivot gc --yes --grace-hours 1
```

```
$ pivot gc --dry-run
Scanned 163,692 objects (33.5 GB) in /data/pivot-cache/files.
Kept 141,398 objects (29.1 GB): 137,204 named by 235 locks and 812 run-cache entries in 2 projects,
  3,996 by 110,024 workspace links, 198 by the 24.0h grace, 1,204 still hardlinked elsewhere.
Would remove 22,294 objects (4.4 GB). Nothing was removed (--dry-run).
```

After a collection, `pivot diff` and `pivot get --rev` may need `pivot fetch` for a revision
whose objects were removed.

A project that has used more than one cache (`cache.dir` changed, or a library run with another
`cache_dir`) lists each in its state directory, and every naming step brings the project's entry
in each listed cache up to date. `pivot gc` of any of them refuses an entry that holds an older
nonce than the state directory it reads (a copy of the project), and checks every other cache
any view of the project lists the same way, refusing while one cannot be read; see
[Caching](../concepts/caching.md#a-project-that-uses-more-than-one-cache).

---

### `pivot forget-cache`

Remove a cache from the caches this view of the project lists.

```bash
pivot forget-cache CACHE
```

**Arguments:**

- `CACHE` - The cache's path, or its id, as a warning or a `pivot gc` refusal names it

Use it when this view of the project (this host and mount namespace) can no longer reach a cache
it lists and no longer uses it, for example one that was deleted or is on a disk that is gone,
and only in the project itself, never in a copy of it. While a cache is listed, every naming step
brings the project's entry there up to date, a step that cannot reach it warns, and `pivot gc`
refuses while it cannot be read; removing it stops all three for this view. It refuses a cache
this view reaches whose entry for the project is current, and removes nothing then. It removes
only this view's record: a record another view holds stays, for that view to remove (or, if that
view is gone for good, for you to delete at the path a refusal names). It deletes nothing from
any cache, and any pivot command that uses the removed cache lists it again. An unknown CACHE
fails and prints the caches this view lists.

```bash
pivot forget-cache /mnt/old-disk/pivot-cache
pivot forget-cache 3f2a1c0d9e8b7a653f2a1c0d9e8b7a65
```

---

### `pivot completion`

Generate shell completion script.

```bash
pivot completion {bash|zsh|fish}
```

**Arguments:**

- `SHELL` - Shell type: `bash`, `zsh`, or `fish`

**Examples:**

```bash
# Bash (~/.bashrc)
eval "$(pivot completion bash)"

# Zsh (~/.zshrc)
eval "$(pivot completion zsh)"

# Fish (~/.config/fish/config.fish)
pivot completion fish | source
```

Shell-completion candidates are argument data for shell insertion, not terminal display lines, so
accepted values are emitted as exact UTF-8 bytes without escaping or ANSI stripping. Candidates
that a shell's completion protocol cannot represent as one item are omitted instead: any candidate
containing a newline (`\n`) is omitted in bash, zsh and fish, and fish also omits candidates
containing a tab (`\t`) or comma (`,`). Every other candidate — including carriage return (`\r`),
ESC and Unicode layout controls — is returned verbatim.

Generated completion scripts (`pivot completion <shell>` and the `*_source` instructions) are
shell code, not display lines. Their source and command identities stay unchanged.
During completion, warnings and logs on standard error or standard output use the same plain-CLI
rules in every thread. Stream handlers on these streams follow the native-formatter,
custom-formatter and own-`emit` rules above, including their terminal-versus-pipe differences.
The console command keeps this protection through process exit.
Embedded calls restore the previous diagnostic hooks, handler registrations and logger levels,
including on failure. File, queue, socket and in-memory handlers on other streams keep their
own formats and raw text.

The script registers completion for the name the command was run as, the file name of the
invoked path, so a link such as `pivot-dev` or `pivot.dev` completes under its own name. Its
requests reach that command through the environment variable Click derives from that name:
`_PIVOT_COMPLETE` for `pivot`, with `-` and `.` made `_` (`_PIVOT_DEV_COMPLETE` for both
`pivot-dev` and `pivot.dev`). `_PIVOT_DEV_COMPLETE=bash_source pivot.dev` writes the same script
as `pivot.dev completion bash`.

---

### `pivot fingerprint`

Manage function fingerprinting cache.

#### `pivot fingerprint reset`

Reset cached function fingerprints and cached stage manifests. Use after encountering stale cache issues or when troubleshooting unexpected stage re-runs.

```bash
pivot fingerprint reset
```

**Example:**

```bash
# Clear all cached fingerprints
pivot fingerprint reset
# Cleared 42 cached fingerprint entries.
```

---

### `pivot check-ignore`

Check if paths are ignored by .pivotignore.

```bash
pivot check-ignore [TARGETS...] [OPTIONS]
```

**Arguments:**

- `TARGETS` - Paths to check

**Options:**

| Option | Description |
|--------|-------------|
| `--details` / `-d` | Show matching pattern and source |
| `--json` | Output as JSON |
| `--show-defaults` | Show default patterns for starter .pivotignore |

Exit code 0 if any target is ignored, 1 if none are ignored.

It reads only the project's `.pivotignore` and answers as `git check-ignore` (git 2.52) answers
for the same patterns in a root `.gitignore`: a path under an ignored directory is ignored,
whatever later `!` patterns say, and a symlink is tested as a file even when it points to a
directory. (A git older than 2.52 answers otherwise for a `**` right after a pattern's literal
prefix: it took `foo**/bar` to ignore `foobar` too.) It differs from `git check-ignore` in four
ways: a relative path is taken from the project root, not the current directory; `pipeline.py`
and `.pivot/` at the project root are never ignored, whatever the patterns say; the project
root itself is never ignored, where `git check-ignore .` reports it ignored by `*`; and a line
with more than 256 runs of `*` tried at more than one place (not one at the end of the line,
nor a lone `*` right before a `/`; consecutive `**/` count as one) is matched differently, with
a warning: `check-ignore` tests each path as a *member*, which such a negation is taken to match
and any other such line not to. Hashing applies the same rules to a directory input's members.
To decide whether the input directory itself, or one above it, is ignored, such a line is taken
the other way round: a negation matches none, so an input an earlier rule ignores stays
ignored, and any other such line matches every one. An ignored input is hashed whole, so
either way the input counts every file git might count. It is also whole when `.pivotignore`
itself ignores it; `check-ignore` reports its files ignored, but they count for its hash. See
[Directory inputs and `.pivotignore`](../concepts/dependencies.md#directory-inputs-and-pivotignore).

**Examples:**

```bash
# Check single file
pivot check-ignore app.log

# Show matching pattern details
pivot check-ignore --details *.pyc

# JSON output for scripting
pivot check-ignore --json build/ temp.log
```
