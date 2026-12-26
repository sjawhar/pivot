# Pipelines

A pipeline is a named group of stages. You build one with a
`with Pipeline("name") as pipeline:` block in a file called `pipeline.py`;
Pivot runs that file to discover the stages and their dependencies.

## Creating a Pipeline

```python
# pipeline.py
import pandas as pd

from pivot import Pipeline, StageParams, stage


class TrimParams(StageParams):
    keep: int = 2


@stage
def trim(raw: pd.DataFrame, params: TrimParams) -> pd.DataFrame:
    return raw.head(params.keep)


with Pipeline("demo") as pipeline:
    trim(pipeline.input("values.csv"), params=TrimParams())
```

Rules for `pipeline.py`:

- The pipeline must be bound to a module-level variable named `pipeline`.
  Otherwise discovery fails with `does not define a 'pipeline' variable`.
- The `with` block is ordinary Python: loops, conditionals, helper functions and
  dict comprehensions all work, because Pivot executes the block to build the DAG.
- Inside the block, a stage call records a stage and returns a handle; the stage
  runs later, in a worker process, when you run `pivot repro` or `pivot run`.
- Errors in the block (unsupported argument types, wrong arity) are collected
  and reported together when the block exits.

A stage whose type annotations, or whose output `TypedDict`, nest too deep for Python's stack is
refused with an error naming the stage. A mapped stage whose parameters nest too deep is left
unexpanded, with a reason naming it in `pivot status` and `pivot list`, and `pivot repro` fails.

`Pipeline(name, root=None)` takes the pipeline name. A pipeline keeps its lock files and state in
the project's configured state directory and its outputs in the project's `data/`, so `root` may
only be the project root (the top-most directory that contains `.pivot/`) or omitted; discovery
refuses any other `root`, and so does a library run (`pivot.executor.run(pipeline=...)`) of a
pipeline that sets one or includes one that does. `pivot.api.stage_decisions` reads the project
at the pipeline's own root, and refuses a pipeline that includes one with another `root`.

### Where Pivot looks

Pivot uses the `pipeline.py` in the current directory if you are inside the
project, otherwise the one at the project root. `--all` (on `repro`, `run`,
`status`, `list`, `dag` and others) loads every `pipeline.py` under the project
root, skipping `.venv`, `.git`, `__pycache__` and similar directories.

Changing directories alone does not switch `pivot.executor.run()` to another project. A run
from a different project raises `PipelineConfigError` naming the held project and current
directory, before discovery or execution. Moving within the held project, or returning to it,
is supported. Starting a new Python process selects another project without retaining its
predecessor's caches or imports.

An explicit discovery (`discover_pipeline(project_root=...)`) or direct load
(`load_pipeline_from_path(...)`) can select the held project from another directory. That
selection belongs to the import session: repeated runs in the same directory retain it;
ending or replacing the session releases it. After the caller resets its project/import
state, it can select the next project in the same process. A later bare directory change does
not reuse that exception. Supplying `pipeline=` without explicit discovery also works when
the current directory belongs to no initialized Pivot project; automatic discovery otherwise
requires a directory inside the held project.

## Stage Names

A stage's name is `<pipeline>/<function>`. The CLI takes qualified names:

```bash
pivot run demo/trim
pivot repro demo/trim
```

## Variants

Variants are Python loops. Calling the same stage more than once in one
pipeline gives the later calls a numeric suffix (`trim`, `trim@1`, `trim@2`).
For readable names, wrap calls in `pipeline.variant()`:

```python
# pipeline.py
import pandas as pd

from pivot import Pipeline, StageParams, stage


class TrimParams(StageParams):
    keep: int = 2


@stage
def trim(raw: pd.DataFrame, params: TrimParams) -> pd.DataFrame:
    return raw.head(params.keep)


@stage
def sizes(tables: list[pd.DataFrame]) -> dict:
    return {"rows": [len(t) for t in tables]}


with Pipeline("demo") as pipeline:
    raw = pipeline.input("values.csv")
    trimmed = []
    for keep in [1, 3]:
        with pipeline.variant(f"keep{keep}"):
            trimmed.append(trim(raw, params=TrimParams(keep=keep)))
    sizes(trimmed)
```

This defines `demo/trim@keep1`, `demo/trim@keep3` and `demo/sizes`. Nested
variant blocks append both names (`trim@outer@inner`). Variant names may
contain letters, digits, `_`, `.` and `-`; `/` and `@` separate the parts of
a stage name, so `pipeline.variant()` rejects them. A list collects handles
the pipeline knows when it loads; it cannot collect the instances of a mapped
stage yet (see [`pipeline.map`](outputs.md#one-stage-per-file-pipelinemap)).

Each variant has its own lock file, outputs (`data/demo/trim@keep1.jsonl`) and
parameters. In `params.yaml`, a key without the `@` suffix applies to every
variant and a full name overrides one (see [Parameters](parameters.md)).

## Several Pipelines

Pipeline names must be unique within a project. A pipeline's name is the directory of its lock
files (`<state dir>/stages/<pipeline>/`) and outputs (`data/<pipeline>/`), so two pipelines with
one name would share both.
`pivot repro --all` refuses two `pipeline.py` files that declare the same
name, and names both files.

Imports resolve from the project root (the directory holding `.pivot/`): a root
`pipeline.py` imports sibling modules directly (`from stages import clean`); a
pipeline in a subdirectory imports with the full path
(`from report.helpers import x`, `from prep.pipeline import kept`).

A handle is an ordinary Python object, so one pipeline can consume another's
output by importing it. Pivot adds the upstream stages it needs and runs them
first. See [Multi-Pipeline Projects](../guides/multi-pipeline.md) for a full
example.

### `include()`

`include()` copies every stage of another pipeline into this one, which is how
you make one root pipeline from several. It can be called inside the `with`
block or after it:

```python
# pipeline.py
from pivot import Pipeline
from prep.pipeline import pipeline as prep
from report.pipeline import pipeline as report

pipeline = Pipeline("all")
pipeline.include(prep)
pipeline.include(report)
```

Included stages keep their names (`prep/...`, `report/...`) and their own state
directories. A stage reached twice (two included pipelines that share an
upstream stage, or one pipeline included twice) is added once. Two stages under
one name are refused unless they are one function (same file, name, code, closure
values and default values) called with the same inputs and input formats, outputs
and output formats, params, resources, variant and fingerprint settings; the
error names the first difference and the source files. A pipeline cannot include
itself.

Included stage or template metadata nested too deep for Python's stack is refused with an error
naming both pipelines and the stage or template, and `include()` rolls back.

A pipeline resolves `core.state_dir` when it loads, and its stages and caches
use that directory. When the value, or the path it names, cannot be used, its
stages record `.pivot`, and the pipeline keeps the outcome its load decided, the
one a `pivot` command decides ([State and Cache Layout](#state-and-cache-layout)):
a run of it (`executor.run(pipeline=...)`), `pivot.api.stage_decisions` and a
commit of it fall back to `.pivot` where `pivot repro` falls back, and refuse
where `pivot repro` refuses, as for a regular file, a link to a path under one,
or a directory it cannot make. Loading it raises nothing. A program that loads
it is told what a `pivot` command says: that `.pivot` is used where it falls
back, and the line the run refuses with where it refuses, once per process
while that path is unchanged on disk, so `discover_pipeline(all_pipelines=True)`
prints one line for all the pipeline files of a project, and a later load
prints it again only once the path has changed or been usable in between. A
run of a loaded pipeline refuses when `core.state_dir` names another directory
than the one the pipeline loaded with: after an edit of the value, of a
symbolic link it names, or of whether the path it names can be used. The error
names both directories, since
the run would record its stages where `pivot gc` does not read them; load the
pipeline again and run that. So `include()` likewise refuses a pipeline loaded
before such a change into one loaded after it. Load both pipelines after the
change. The pipelines of one `pivot` command, or of one discovery, always share
one directory.

## State and Cache Layout

`core.state_dir` selects the state directory and defaults to `.pivot`. The `.pivot/` marker stays
at the project root and holds the project configuration.

A state directory belongs to one project. Set `core.state_dir` in the project's own
`.pivot/config.yaml`: a value in the global config is ignored, with a warning. Never point two
projects at the same directory, including with an absolute path. They would share lock files
and overwrite each other's records of what ran, so each would see the other's stages as stale.

`config get core.state_dir` shows the stored configuration value. It does not resolve the state
directory, create anything, or warn when that stored value is unusable. `config list` likewise
does not resolve state; it displays a validated merged configuration. As in Pivot 0.5.2, a
non-string `core.state_dir` makes `config list` fail in one line that names the key and its
expected string type. A command that reads or writes state does resolve it. If
`.pivot/config.yaml` cannot be read, or its `core.state_dir` cannot be used or created as a
writable, searchable directory (including a read-only directory), that command prints one
warning naming the file and the problem. Pivot creates a configured state directory on its first
write.

`pivot repro` and `pivot run` open the state database to write before any stage runs. The
commands that predict or decide such a run — `pivot status`, `pivot verify`, `pivot commit`,
each `--dry-run` and `--explain` of `repro` and `run`, the dry run of `repro --all --keep-going`,
and `pivot.api.stage_decisions` — resolve `core.state_dir` as that run does: they fall back to
`.pivot` where it falls back. Where it refuses before any stage runs, because the directory it
would open holds no state database and none can be made there, the run and those commands
refuse in the same one error line, with no warning before it, which names `core.state_dir` and
the cause when the configured path is at fault: `stage_decisions` names every stage `cannot_run`
with it, and `pivot commit` records no stage. A state database there that this user cannot write
(a read-only replica, or a read-only filesystem) refuses the run at its start, and its
predictions and `pivot commit` with it; `pivot status`, `pivot verify` and `stage_decisions`
read the replica and refuse nothing. Every other state-using command that
Pivot 0.5.2 ran keeps its exit code, warns once and uses the
default `.pivot`; one that 0.5.2 failed still fails in one error line. The exception is a
hand-edited empty value: `show` returns 0 because it reads the retained `.pivot` run history,
and `history` reports that same history. `--quiet` silences the warning.

A command decides once, when it first resolves the value, what a path that cannot be used
means, and every part of the command, its worker processes included, takes that answer. A
path Pivot 0.5.2 ran such a command with — one that already holds the database and the lock
directory 0.5.2 opened, as a state directory that lost its write permission after a run does —
falls back to `.pivot` for everything the command writes. Any other unusable path, including one
whose lock directory 0.5.2 would have had to create, stays the command's state directory. A run,
and each command that predicts or decides it, refuses there before any stage where no state
database can be made there; a run that finds one, as in a directory that lost its write
permission but keeps a database Pivot writes, starts there. Any other command that opens such a
path fails there with 0.5.2's error, as on 0.5.2.

The fallback decides where Pivot **writes**; it never decides where Pivot **reads** state that
already exists, because reading needs no write permission. So one project has at most two state
directories to read, and Pivot reads the state that is current, whichever directory holds it:
`pivot history` and `pivot show` merge the runs of both, newest first, and when both hold a lock
for one stage, the current lock is the one the project's run records name (the newest run that
ran or kept the stage, matched to a lock by the outputs its run-cache entry records), never the
first directory's or the newer file's. So a run made while a configured directory had lost its
write permission stays the current one after the permission returns, and `pivot status`,
`pivot checkout` and a restore read its lock, not the older one left in that directory. During a
run, a stage whose lock that run wrote takes that lock as current for the rest of the run. Every
command that reads a directory's committed listing, or an incremental stage's restart proof,
reads the file beside the current lock, even when the other directory holds an older copy, so a
mapped stage expands from the listing its producer just wrote; at a git revision, it reads the
file beside the lock it read there. Pivot writes a listing or a restart proof beside the lock it
writes, in the state directory the command writes to.

When `core.state_dir` names another directory but `.pivot` holds stage locks or cache objects,
Pivot reads a stage lock missing from the configured directory, and its cached objects, from
`.pivot`. Earlier Pivot releases kept them there, and so does a run while `core.state_dir` is
unset or cannot be used (an empty value, or a path that is not a writable directory). Pivot
warns once per command and directs new writes to the configured state directory.
A committed run may clear stale instance membership from an existing lock in
the other directory so that moving the lock cannot make its files eligible for removal. The warning
says how to move the locks: `mv <project>/.pivot/stages "<state dir>/stages"`, which works
whether or not git tracks them, or, when `<state dir>/stages` already exists or `<state dir>`
does not, to move the lock files into `<state dir>/stages`. Delete them instead if a run that
could not use `core.state_dir` made them.

When a stage's lock is in both directories and the one in the configured directory is current,
the `.pivot` lock is never used again, but Pivot still reads both directories' run records to
tell the two apart on every command that reads that stage. After the command, Pivot warns once
and names every such `.pivot` lock with the command that removes them: `rm -r
<project>/.pivot/stages` when every lock there is one of them, or `rm` of each one otherwise,
run before moving any other lock out of `.pivot/stages`.

Each of these warnings reports one cause, once per command. Every warning a read gives about a
file (a stage lock, a committed listing, a `.pvt` file, `.pivotignore`, a cache tree, a config
file, or the path `core.state_dir` names) is given once per process while that file is
unchanged on disk, and one about a file at a git commit (`pivot get --rev`, `pivot import`) once
per process for that commit. A long-lived process (`--watch`, `--serve`, a library caller of
`pivot.api.stage_decisions`) gives it again once the file changes, or once a read has found its
problem gone (a permission put back, a symbolic link moved back) and the problem comes back. A
program that calls `pivot.cli.main` more than once sees each such warning in the first call
alone while the file is unchanged. The notice about an ignored global `core.state_dir`, the
notice about locks in `.pivot` and the notice about older `.pivot` locks report different
facts, so a command can print more than one; a project value or path that cannot be used is
the one exception, as its warning replaces the global notice.

```
<project_root>/
  .pivot/
    config.yaml
  <state dir>/
    cache/files/       # Content-addressable cache (shared across pipelines)
    stages/<pipeline>/ # Per-stage lock files (commit these)
    state.lmdb/        # LMDB database (hashes, run cache)
    locks/             # Artifact locks, and the agent socket's lock (agent.sock.lock)
  data/raw/            # Inputs you provide
  data/<pipeline>/     # Stage outputs
  metrics/<pipeline>/  # Outputs tagged metric
  plots/<pipeline>/    # Outputs tagged plot
```

## Relationship to Other Concepts

- Stages receive [dependencies](dependencies.md) and return [outputs](outputs.md)
- Stage code is tracked via [fingerprinting](fingerprinting.md)
- Stage configuration is tracked via [parameters](parameters.md)
- Execution and skip logic use the [caching](caching.md) system
