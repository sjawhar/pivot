# Pivot - Project Rules

Python 3.13+, Unix only, 90%+ test coverage. Pre-alpha: breaking changes are fine, and no migration code or
compatibility shims are needed.

## Where things are

- `packages/pivot/src/pivot/`: the library and the `pivot` CLI. Package guides: `cli/AGENTS.md`,
  `executor/AGENTS.md`, `remote/AGENTS.md`, `storage/AGENTS.md`; tests: `packages/pivot/tests/AGENTS.md`.
- `packages/pivot-tui/src/pivot_tui/`: the Textual TUI, a client of the engine's JSON-RPC server
  (`pivot_tui/AGENTS.md`).
- `packages/pivot/src/pivot/api.py`: the stable programmatic interface for code that drives Pivot from outside
  (hooks around the CLI, stage fingerprints, lock key values). With the names `pivot` exports it is the stable
  surface: a change to it that breaks a caller is a `feat!` commit whose message names what broke, so the release
  notes name it. Other modules' names carry no such promise. `scripts/private_uses.py <repository>` lists the
  private names another repository still uses.
- `docs/`: the published documentation; `docs/architecture/` explains the engine, execution, storage, fingerprinting and
  watch mode. `docs/solutions/` holds past learnings: read the ones on your topic before you change
  multiprocessing and worker lifecycle, typing, fingerprinting, LMDB/StateDB, or path resolution.
- The user-facing guide to writing pipelines is `skills/writing-pivot-stages/SKILL.md`.

## Development

```bash
uv sync --active                                                                                # install
PIVOT_TEST_UV="$(command -v uv)" uv run pytest packages/pivot/tests packages/pivot-tui/tests -n auto  # test
uv run ruff format . && uv run ruff check . && uv run basedpyright                              # quality
```

Run all three before you push or return work to the user. With `CI` set, the tests that install pivot into a
fresh venv also run and need `PIVOT_TEST_UV` (`tests.helpers.venv_pivot`), and
`test_helper_edited_in_the_second_its_process_started_on_a_whole_second_file_system` needs `mkfs.ext4` and
passwordless `sudo`. Test conventions: `packages/pivot/tests/AGENTS.md`.

## Design

`docs/design/decisions.md` holds the design rules every change follows. Read it before you change how Pivot
behaves.

## Architecture

- Avoid module-level mutable state: use `contextvars.ContextVar` or explicit parameters for context such as the
  current stage.
- Keep LMDB read transactions short: materialise a generator's output inside the context manager.
- All paths in lock files are relative to the stage's working directory.
- Before you add a lock, guard or extra validation, check whether DAG ordering, lock files or transaction isolation
  already makes the case safe.

## Code style

Follow `docs/contributing/style.md` (imports, Python 3.13 types, TypedDict, simplicity). Beyond it:

- Zero basedpyright warnings: a targeted ignore reads `# type: ignore[code] - reason`. Prefer stub packages over
  ignores; check `typings/` before you add one (`scripts/generate_stubs.py`).
- A module is imported either at run time or under `TYPE_CHECKING`, never both (`pathlib.Path` in annotations, not
  a second `from pathlib import Path`). Lazy imports are allowed in the CLI, and for pandas, numpy and matplotlib
  as `docs/contributing/style.md` describes.
- `_prefix` for private functions.

## Error Handling

- Validate at boundaries (CLI, file I/O, config) and trust internals. Let errors propagate; catch only what you
  can handle, and only the specific exceptions you expect. Avoid a blanket `except Exception` unless it re-raises
  or logs at a boundary.
- A failed operation returns to the last known good state.
- Put an expensive diagnostic check (`exists()`, a stat) at debug level, behind
  `logger.isEnabledFor(logging.DEBUG)`.

## Pull requests and CI

- Before a pull request merges, an agent that did not write it reviews its final head against
  `docs/design/decisions.md` and this file, and posts the verdict on the pull request as a review
  (`gh pr review <n> --comment --body-file <file>`) whose first line is `Design review: approve` or
  `Design review: changes requested`, so a count over merged pull requests can find it. The pull request
  merges only when the latest verdict on its final head is `Design review: approve`. Fix each finding; an
  answer in place of a fix stands only when the reviewer then approves.
- A draft pull request runs no suite, and a skipped job reads as passed: `draft-marker.yml` sets
  `ci/untested-draft` to failure on a draft's head. Mark it ready (`gh pr ready <n>`) to run Tests. If a ready
  head still reads untested and no Tests run of it is going, push again or run
  `gh pr ready --undo <n> && gh pr ready <n>`.
- A regression found on main gets a line in `.github/known-regressions`, by pull request. Main then stays red and
  nothing publishes until the fix's pull request deletes the line. A red weekly Benchmark run opens a GitHub issue
  with each project's comparison: triage it into such a line, a fix, or a recalibration.
- A pull request that changes `docs/`, `mkdocs.yml`, the docs workflow, `packages/pivot/src`, a `pyproject.toml` or
  `uv.lock` builds the docs with `mkdocs build --strict` (`docs.yml`): a broken link or a link to a missing anchor
  fails it. The check is not required to merge: a path filter keeps it from reporting on a pull request that
  changes none of those paths, and a required check that never reports blocks that pull request for good. Read
  the failure and fix the link; nothing else stops it from reaching main.
- A pull request that changes `packages/*/src`, `benchmarks/`, `.github/workflows/benchmark.yaml` or `uv.lock` gets
  the `benchmark` label before its final review (`gh pr edit <n> --add-label benchmark`), so the gate runs on the
  final head. Without the label Benchmark skips every job. The run costs about 130 job-minutes of a cap all of the
  account's repositories share, so add it when the change is ready for that review, not earlier.
- The gate compares each scenario's median per-rep ratio head/base with its limit. Each limit is three times the
  largest absolute change of that ratio from 1 in any A/A sample, rounded up to a whole percent and at least 2%. The
  rule and the threshold commands are in the `benchmarks/compare.py` docstring. A change under `benchmarks/` changes
  the gate itself, because the job runs `compare.py` and `threshold.json` from the merge commit: review it as such.
- To recalibrate, take four or more A/A samples, each from its own `workflow_dispatch` run of Benchmark with `base`
  and `head` set to the same ref (not a re-run: a run whose next attempt ran every job again kept only the artifacts of
  its last attempt, as run 39422515292 did, and a run whose next attempt ran only its failed job kept both, as runs
  40398791765 and 40454958651 did), write a new `benchmarks/calibration.json` with `compare.py --write-calibration`,
  then derive `benchmarks/threshold.json` from it. To give new scenarios limits, run those samples with the `projects`
  input naming only the projects that have them, write their samples with `--write-calibration` to a separate file,
  add them to the `samples` of `benchmarks/calibration.json` under new sample numbers, and derive `threshold.json`
  from the whole file. The tests rebuild every sample of `calibration.json` from its fixture and run the gate on it,
  so within 90 days of each A/A run, before GitHub deletes its artifacts, keep each job's `base.jsonl` and `head.jsonl`
  as `benchmarks/fixtures/<job id>/base.jsonl.gz` and `head.jsonl.gz` (`gzip -n -9`), as `benchmarks/fixtures/README.md`
  says, with a row in that README's table; list each job with its sample in `_CALIBRATION_JOBS` of
  `benchmarks/test_verdict_table.py`, in the order of `calibration.json`; and delete the fixtures, and their rows in
  that README's table, of the samples a new `calibration.json` drops, except the jobs that
  `benchmarks/test_verdict_table.py` reads by their job ids, which that README names; a kept job's row then shows `—`
  as its sample.
- Never pin `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` or `MKL_NUM_THREADS` for a measurement: the benchmark runs
  pivot with a user's environment.
