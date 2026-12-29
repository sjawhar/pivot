---
tags: [python, caching, skip-detection, statedb, fingerprinting]
category: architecture
module: executor, storage
symptoms: ["stage re-runs unexpectedly", "stage skips when it shouldn't", "predictions disagree with execution"]
---

# Skip Detection Invariants

## Correction — 2026-12-11

The former generation-based fast path and its StateDB state have been removed.
The durable lesson is that a skip needs evidence of the same code, params,
inputs and reusable outputs, not merely a previous successful run. One function,
`pivot.skip.decide`, now supplies that decision for execution and predictions.
The cache-key format did not change; an old lock's `dep_generations` key is
ignored without migration.

## One decision, six outcomes

`skip` leaves current outputs alone; `restore` repairs workspace outputs from
the cache under a matching lock; `run_cache` restores a matching local or
requested remote row. `run` executes code, `cannot_run` records a refusal and
`waits` names direct producers that must finish first. Unknown inputs give no
run key. See [The skip decision](../concepts/caching.md#the-skip-decision).

### Lock comparison before rows

After validating effective params and hashing available dependencies, the
decision compares the code manifest, serialized params, dependency hashes and
output identities against the lock. Params compare by canonical JSON text, so
different serialized types invalidate a stage even when Python equates them.
The dependency records include each single file's executable bit.

An eligible local run-cache row can restore a previous configuration after
params or inputs change back. Execution and predictions consider rows only
when no lock matches; unavailable locked outputs require execution, not a
different cached result. Only when no local row is filed at the key may the
requested remote row be read; a filed but unusable local row leaves the stage
to run. Output cache flags remain part of the run key.

### Coordinator settles; worker runs

The coordinator reads the stage lock after acquiring artifact locks. It first
takes READ on dependencies and outputs. A restore or execution releases those
locks, takes READ on dependencies and WRITE on outputs, and decides again. A
stage with no lock file cannot skip, and the refusal a decision under READ
could give it is the decision under WRITE's too, so it takes READ on
dependencies and WRITE on outputs at once and decides once.
The coordinator applies restores; a row restore rechecks the row and records
its result within a naming unit. For execution it retains the artifact locks
through worker completion. Workers make no skip decision.

### External inputs use the same rule

Both Pivot-produced artifacts and external files use content hashes, with
stat-validated cached hashes for unchanged files. No producer-only state
permits a skip without the shared decision. A metadata-preserving external
rewrite can still evade the stat cache until metadata changes; removing the
old generation path does not change that limit.

### Missing objects are not waived

`--allow-missing` supplies recorded dependency hashes, not permission to ignore
output or read-object availability. An indexed read object absent locally can
remain current for the default remote's current URL, without a remote request.
An unindexed missing read requires execution, with `pull_reads` recovery only
when the outputs can also be recovered. `verify --allow-missing` performs its
own batched remote-object check.


## File-Hash Write-Back

Workers open StateDB in **readonly mode** during execution to avoid write contention. (One write
cannot wait for the coordinator: a worker adds a `*.pvt` member to the stage's `nocommit:` record
before it writes that member, so a crash never leaves it unrecorded; see `storage/AGENTS.md`.)
However, dependency hashing produces file hash entries (path, change time, mtime_ns, size, dev,
inode, hash) that should be cached in StateDB for future O(1) lookups.

The solution: workers collect these entries in `file_hash_entries` (returned from `hash_dependencies()`) and include them in `DeferredWrites`. The coordinator writes them back to StateDB after stage completion via `apply_deferred_writes()`. This gives the performance benefit of hash caching without requiring workers to hold write locks on StateDB.

The coordinator's settle hashes the dependencies to decide under read locks; a stage it does not skip or refuse there is decided again under write locks. A stage with no lock file is decided once, under write locks. The settle saves nothing itself unless it fails after its first decision. The entries its decisions read, where the stage's state directory holds a database to save them in, go to its later decision when that decision reads the database, and to the worker of a stage it sends to run (`WorkerStageInfo.known_file_hashes`); each matches them before the database (`StateDB.with_known_file_hashes`). Where the directory holds no database, each later reader reads the files itself. The entries a settle's result does not carry (`Settled.file_hash_entries`) are saved with the stage's own writes when it completes; the run's end saves those of a stage whose completion never reached its write.

`DeferredWrites.file_hash_entries` is a list of `(path, change time, mtime_ns, size, dev, inode, hash)` tuples (`types.FileHashEntry`). The coordinator writes these entries back to StateDB as provided. If a file changed between the worker's read and the coordinator's write, the entry may contain stale metadata — the next run will detect the mismatch and re-hash (self-healing).

## Logical Path vs Physical Identity

Lock files and StateDB use different path semantics:

- **Lock files** store project-relative paths. In memory, paths are first normalized to absolute form via `project.normalize_path()`, and `storage/lock.py` converts between those absolute paths and the project-relative paths written to (and read from) the lock file. Symlinks are preserved. Using project-relative paths ensures portability across machines and stable lock file content.

- **StateDB file hash cache** keys an entry by the absolute path as given (`os.fsencode(os.path.abspath(path))`), with no symlink followed. The entry holds the `(change time, mtime_ns, size, device, inode)` of a `stat()` that follows symlinks (`cache.file_hash_fields`), so two links to one file hold two entries, and a link re-pointed at another file, on this filesystem or another, no longer matches.


## Manifest Cache

Fingerprint manifests (the code_manifest dict mapping `"self:func_name"` → hash) are cached in StateDB under the `sm:` prefix, along with source maps that record which source files contributed to the manifest. The key names the stage function by its identity (`fingerprint.function_identity`: module, qualname, project-relative source file, code hash, closure cell values and default values) as well as the stage name, because two `pipeline.py` files can declare the same pipeline name and so register the same stage name with different functions, and one factory (`make_stage(2)`, `make_stage(5)`) builds functions that differ only in a closure cell. The same identity decides whether `Pipeline.include()` sees one stage reached twice or two stages under one name. A source map holds the files of the functions walked plus the file of every project module loaded when the manifest was computed: a manifest records values bound in other modules' namespaces (`settings.FACTOR`, `from settings import FACTOR`, a module rebinding an imported helper), and an edit to any of those modules must invalidate the entry. An entry also records every live value the walk read: each global, closure cell, default argument, `module.NAME` attribute, partial argument, class in type hints and pydantic schema (field defaults included), as a path from the stage function and a token for what was found there. A value computed at import from the environment, a settings file or the date changes without touching any source file, so the cache saves only the walk: a hit requires every recorded file's content digest to be unchanged and every recorded read to give its token again (one dict, cell or attribute read per entry; a schema hash is computed once per class per process). The source map and the function-hash cache (`fp:`) record a file by its content, not its mtime, size and inode, which an edit can keep (two writes inside one kernel timestamp tick, or a tool that restores the mtime); each file is read once per `fingerprint.fingerprint_pass()`. Manifests computed with unsafe-capture warnings are never cached. `pivot fingerprint reset` clears both `fp:` and `sm:` entries.

**Flush boundaries** (where pending manifest cache writes are committed to StateDB):
- After discovery loads `pipeline.py` (`discovery.py`)
- In watch mode, after a successful reload and its reload event, before the re-run starts
- As each CLI invocation ends (`fingerprint.flush_and_close`, from the `cli` callback's close callbacks). Process exit runs it again for a library caller and for a TUI session whose engine thread fingerprints after that callback.

**Where a pending entry is written:** each entry is filed under the state directory read where it was produced (`fingerprint._producing_state_dir`), and every flush writes it there and resolves no state directory. A CLI invocation holds that directory for the whole command. A library caller has no invocation, so every library entry point that produces entries holds one state-directory record for its whole call (`state_dir.entry_invocation`): an engine run (`executor.run`), discovery, a pipeline's load, each `Pipeline.ensure_fingerprint`, each `fingerprint.get_stage_fingerprint_cached` and `executor.commit.commit_stages`. A pipeline resolves `core.state_dir` once, when it loads, and records that directory on its stages; its fingerprints, runs and commits start their record from it (`Pipeline.resolved_state_dirs`). The record keeps each root's outcome, failures included: a value that cannot be used (`''` falls back to `.pivot`; `5` fails), and a path that cannot become a directory (a regular file, a read-only parent), kept as `StateDirTargetError`. For that path the stages keep `.pivot`, and the record decides once, with the value, what a command that needs the configured directory gets (`StateDirTargetError.fallback`): `.pivot` when the path still holds a state database the process can write, otherwise the path, where a run, and each command that predicts or decides it, refuses before any stage when no state database can be made there (`state_dir.start_refusal`). A pipeline keeps that outcome as its load decided it, so its runs, commits and `stage_decisions` fall back or refuse as `pivot repro` does, and a worker's record starts with its Pivot process's resolution, not a directory derived from it. One entry point reads the configuration at most once. So a pipeline's fingerprints and cache entries stay in one directory, also when a stage or the caller edits `core.state_dir`, re-points a symbolic link it names, or makes the path it names usable after the load. A run of such a pipeline refuses instead (`discovery.require_current_state_dirs`, which reads the configuration now through `state_dir.current_resolution`): its locks would name objects in a directory `pivot gc` no longer reads. Every engine run checks before it registers or writes anything, `executor.run(pipeline=...)`'s included, and a run outside a watch or serve session raises. A `--watch` or `--serve` session reloads when `.pivot/config.yaml` changes, and every reload reads the configuration again (`config_io.reload_config`, which replaces the command's record only when the read accepts the files and keeps the last good configuration and record when it refuses one), so the reloaded pipeline and its runs use the new directory, while the entries the old pipeline produced stay filed under the old one. A move no edit announces (a re-pointed link) marks the session's pipeline invalid, and it runs nothing until a reload. A caller who wants the new directory loads the pipeline again, and `include()` refuses to combine pipelines whose loads resolved two directories. Nothing derived from a state directory is remembered outside a record: the default cache (`<state dir>/cache`) is derived where it is used, the readonly lookup database follows the producing directory, and a low-level call such as `fingerprint.get_stage_fingerprint` by hand reads and resolves the configuration for each lookup. A flush runs where its producer no longer does, so an edit between production and the flush takes no entry either.

**Retention and validation in watch mode:** A reload keeps completed manifest candidates, including pending writes, even when it is cancelled or rejected before producing replacements. Each lookup still validates source digests, recorded reads, origins, projections and manifest revision before admitting a candidate; retaining one does not make changed code a cache hit. A newly computed candidate for the same key replaces the old one through the normal write path. Direct callers can still selectively remove source-dependent candidates with `fingerprint.invalidate_manifests_for_paths`, which scans stored source maps and drops matching pending entries.

## Safe Fingerprinting

Pivot fingerprints stage functions by hashing their AST and the ASTs of any helper functions they call. A module-level `bool`, `int`, `float`, `str`, `bytes` or `None` that a stage reads is recorded by value (`const:` keys), so editing it re-runs the stage. So is a `tuple` or `frozenset` whose members are all such scalars (frozenset members sort by canonical JSON text, never by `hash()`, which is seeded per process) and a compiled regex (its full pattern and flags; its `repr` truncates the pattern at 200 characters). Any other module-level value a stage reads (list, dict, set, a tuple holding a non-scalar, enum member, class instance, or a method bound to an instance such as `np.random.default_rng(SEED).normal`) is not safely trackable: its contents can change without the AST changing. A library function or class it reads is recorded by name (`ext:` keys).

By default, such captures raise `StageDefinitionError` with a message that names the variable and suggests moving it into `StageParams`.

**Escape hatches:**
- Config: `core.unsafe_fingerprinting: true` in `.pivot/config.yaml` (`pivot config set core.unsafe_fingerprinting true`)
- Environment: `PIVOT_UNSAFE_FINGERPRINTING=1`

When enabled, these captures produce a warning instead of an error. This is unsafe because it can lead to silent wrong outputs: the captured value may change without triggering re-execution. A stage whose fingerprint needed the downgrade (`RegistryStageInfo.unsafe_fingerprint`, copied to `WorkerStageInfo`) is kept out of the run cache: `skip.decide` takes no row, the worker files no result, and `pivot commit` files none either.
