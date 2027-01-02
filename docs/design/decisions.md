# Design Decisions

This page states the rules Pivot's design follows. Every pull request is reviewed against it and
the repository's `AGENTS.md` before it merges. The code does not follow every rule yet, and the
notes below name the largest gaps: a change may close a gap, never widen it. A rule here changes
only by the maintainer's decision, and the pull request that changes a rule says so.

## Artifacts, locks and the skip decision

- Pivot is artifact-first: the DAG of stages comes from the artifacts each stage reads and
  writes, not from links declared between stages. Ask "this file changed; what has to happen
  because of it?"
- The registry, built from `pipeline.py`, is the one source of stage definitions: inputs,
  outputs, tags and params. Lock files record execution state (the code manifest, params, the
  hashes of the inputs and outputs, the output paths and the objects read by hash, from the last
  run), never stage definitions, so no code infers a stage's inputs, outputs, tags or params from
  a lock file.
- Invalidation is content-addressed: Pivot reuses a stage's stored outputs while its code,
  params and inputs are unchanged, and reruns the stage when any of them changes. No option
  skips a stage whose code, params or inputs changed; a pipeline that wants such a skip changes
  its stages instead, for example so the stage no longer reads that input. `pivot commit`
  records the outputs on disk as current without running the stage. Outputs that a
  `--no-commit` run wrote are recorded with the code and inputs of that run. Where a param or
  an input changed since, `pivot commit` refuses and names it, unless the lock in place already
  records these same outputs with what is there now. Other outputs are recorded as given by
  hand, with the code, params and inputs of now.
- `core.watch_undeclared`, off by default, adds to that rule and never takes from it: a stage
  also reruns when something it used without declaring it changed. With it on, unchanged code,
  params and inputs are no longer enough to reuse a result, to restore an edited output or to
  take a stored or shared result. The record of what a run used is stored, pushed and pulled
  with its result, and the machine that takes the result checks it there. A result whose run
  left no record is taken on its code, params and inputs alone, and `pivot status` says that it
  is not known whether anything else changed. `pivot commit`, `checkout`, `pull`, `push`,
  `fetch`, `list`, `dag` and `params` decide without that question ([What a stage uses and does
  not declare](../concepts/caching.md#what-a-stage-uses-and-does-not-declare)).
  What only a module of the project used as it was imported counts for the stages whose own code
  gets at that module; for each other stage a change of it runs nothing, and Pivot names it in
  `pivot status`, `--explain` and `pivot verify` instead, never silently
  ([What only an import used](../concepts/caching.md#what-only-an-import-used)).
  A prediction asks as the disk stands before the run. Where the run itself first changes such a
  place (a tracked file it restores, an output no stage makes any more, a file a stage writes
  beside its outputs), the two can differ, which is an accepted exception to the next rule.
- One skip decision: `pivot.skip.decide` is the one function that decides whether a stage
  reruns, for execution and for `pivot status`, `--explain`, both dry runs, `pivot commit`,
  `pivot verify`, the RPC `explain` query and `pivot.api.stage_decisions`. For the same inputs
  and the same available bytes, each names the same outcome for each stage and input key. It
  checks the lock file, then the run cache
  ([The skip decision](../concepts/caching.md#the-skip-decision)). Pivot does not follow this in
  one case yet: a prediction does not check a remote non-listing object's bytes against its
  hash, so only `pivot repro` detects that corruption. An import finder that is neither
  Python's nor Pivot's own, and that looks for a module's file on the disk in its own code or
  through Python's own finder that it calls, is an accepted exception where Pivot does not model
  its lookup: a finder on `sys.meta_path` other than setuptools' editable finder, setuptools'
  editable finder where Pivot does not recognise its table, and a path-entry finder that a
  third-party hook makes whose `find_spec` is not `FileFinder`'s. A prediction asks such a finder
  as the disk stands before the run. A file that the code a prediction's child interpreter runs
  reads itself, outside the import system (the probe of its check for hidden dependencies, or the
  interpreter that confirms where a worker imports a module; the interpreter's startup code
  included, the reads of `site` and of Pivot's own code in the child excepted) is an accepted
  exception too: a prediction's child reads it as the disk stands before the run. A difference in
  a stage's outcome or run key, or in what a prediction says the run removes or leaves, that
  follows from either case is part of it
  ([The skip decision](../concepts/caching.md#the-skip-decision)).
- An output edited by hand is restored: the next `pivot repro` replaces it with the version its
  lock file records, from the cache. A metric output, which Pivot does not cache, or an output
  the cache has lost, is rebuilt by running the stage. So is one whose edit changed the cache's
  file too, through a link
  ([A cache object changed outside Pivot](../concepts/caching.md#a-cache-object-changed-outside-pivot)).
- Lock files are YAML because people read them in diffs and reviews, and they stay readable. If
  Pivot reads lock files too slowly, first remove repeated parsing; change the format only if
  that is not enough.
- A directory is recorded like a file: one hash in the lock file, and a listing of its files
  and their hashes committed beside the lock file, so a git diff shows which files changed
  ([Listing files](../concepts/outputs.md#listing-files)).

## Configuration and fingerprinting

- Configuration goes in the stage's `StageParams`. Its fields may hold containers and nested
  models, defaults included, because the lock file records their values. Any other value a
  stage reads, at module level or through a default argument, a `functools.partial`, an enum
  member, or a dataclass or model field default, is a scalar: `bool`, `int`, `float`, `str`,
  `bytes` or `None`. Every other such value, a container or an instance, is refused.
- The checks fingerprinting makes on a captured value are cheap: O(1) shallow or static checks,
  no deep recursive traversal of the value.
- Pivot does not follow these two rules in full yet. Besides scalars, it accepts module-level
  tuples and frozensets of scalars, compiled regular expressions, and containers written as
  literal default arguments. It also walks, and hashes, the value of an enum member that a stage
  reads through its class; a `StageParams` instance, an `IntEnum` or `StrEnum` member, or a
  `functools.partial` given as a default argument; and the user-class instances that a
  `functools.partial` or a dataclass or `StageParams` field default holds
  ([Fingerprinting](../concepts/fingerprinting.md) describes what it accepts today). That object
  walk is deleted once the pipelines that use these forms pass those values as scalars,
  containers or nested models in `StageParams` fields. No change widens what fingerprinting
  accepts.
- Pivot also walks a loader's configuration (the fields of every loader a stage reads or writes
  through, whether an annotation names it or `pipeline.input(..., format=...)` passes it, and of
  a loader that one holds), against the cheap-checks rule
  ([Writing custom loaders](../concepts/loaders.md#writing-custom-loaders)). The configuration
  rule does not cover it.
- A soundness risk (a change could go undetected) is an error; a noise risk (only spurious
  reruns) is a warning. Collect every fingerprinting error before reporting; each message names
  the captured variable or type and suggests `StageParams`.
- A stage is refused when two or more distinct objects it reaches take one manifest key (a name
  defined twice in one module, classes that one factory makes) and their values under one entry
  of that key differ: a manifest holds one value per entry, so a change to another object's
  value could go undetected. An object that holds the item but records no entry for it, such as
  a default equal to its literal, counts as an explicit absence, which differs from a recorded
  value. Objects whose values are all equal, and `@overload` functions, pass. The check compares
  only the values the walk already records. This rule is the maintainer's decision (his answer,
  "Refuse duplicates (except @overload)":
  `dispatch://BET-36/ask/8542adbc-500c-4244-9ff1-2e9a3acf83fb#b-b5`).
- Unsafe fingerprinting is opt-in through one config flag, `core.unsafe_fingerprinting` (or
  `PIVOT_UNSAFE_FINGERPRINTING=1`); the default is strict. The only other ways out of AST
  fingerprinting are two decorators: `@no_fingerprint` on a stage, and `@fingerprint_by_name`
  only on a helper that cannot change a stage's output. No change adds another.
- The manifest cache (`sm:`) is best-effort: correctness never depends on it.

## Execution

- Pivot's core stays in Python, except the shared engine's comparison of a stage's last run with
  what is there now. Another part moves only when a measurement shows the need.
- Workers stay warm: Pivot reuses its worker processes within one `pivot repro`, and across the
  runs of one long-lived engine such as a `pivot repro --watch` session, so imports made for one
  stage serve the next ([Warm Workers](../architecture/execution.md#warm-workers)).
- One writer: workers write into a staging area, and only the coordinator, the process that
  schedules stages, updates outputs, lock files and listing files. A command that runs no stage
  in a worker, such as `pivot commit`, writes lock and listing files in its own process.
  `pivot repro` and `pivot run` do not work this way yet: each worker writes its own stage's
  outputs, lock file and listing files.
- One implementation writes into the workspace for every command, keeping each command's
  behaviour. Pivot does not work this way yet: several code paths write into the workspace.
- Pivot starts no background session on its own. A background session, one long-lived process
  per project that runs the project's `pivot` commands, runs only when a person or an agent
  starts it, or when a setting in the project's configuration starts it on demand. Pivot has no
  such session yet.

## Outputs and formats

- A DataFrame output that names no format is written as JSONL. Arrow, when it is added, is an
  option beside JSONL, not the default.
- Content hashes are xxhash64 today. A single file's identity holds its executable bit (the
  owner's execute bit) beside its hash, as a directory's listing holds each file's. A planned
  one-time format change moves cache keys to full-width BLAKE3.

## Sharing results between machines

- The end state is distributed execution: Pivot runs the stages of one pipeline on many
  machines that share one cache.
- The first step is a shared run cache: machines reuse each other's results through one remote
  object store ([Remote Storage](../guides/remote-storage.md)), with no new service and no
  remote execution.
- Any machine with write access to the remote may publish results to it. Pivot reuses a shared
  result with no sharing check: it trusts the result as it trusts a committed lock file.

## Planned features

Chosen to be built, and not built yet:

- Fan-in: one stage reads the outputs of every instance of a mapped stage (`pipeline.map`).
- Semantic early cutoff: when a rerun gives an equivalent result, Pivot keeps the stored bytes,
  so the stages that read that output do not rerun. It is for stages whose output bytes differ
  from run to run although the result is the same.

## Consumers and deletion

- Pivot has more than one consumer. Code that no consumer uses is deleted, but only after a
  check of every consumer: finding no use in one consumer's code does not show that nobody uses
  it.
- The JSON-RPC server (`--serve`, and the socket that `--tui` uses) is the one interface that
  the TUI and agents use to drive Pivot. Each change keeps it readable by its existing clients.
  A change may add methods, parameters and fields, and it removes or renames none.
