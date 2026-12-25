# Testing Guide

Guidelines for writing tests in Pivot.

## Philosophy

**Real assurance over passing tests.** Tests prove correctness, not just exercise code paths. A test that mocks internal logic proves nothing - it just confirms mocks return what you told them to.

## Structure

- **No `class Test*`** - Use flat `def test_*` functions; group with comment separators if needed
- **No `@pytest.mark.skip`** - If a test isn't ready, don't write it yet
- **No lazy imports** - All imports at module level, never inside test functions
- **No duplicate library code** - Import and test the real library, don't reimplement helpers

## Naming

- Files: `test_<module>.py`
- Functions: `test_<behavior>` - e.g., `test_helper_function_change_triggers_rerun` not `test_fingerprint`

## Module-Level Helpers

Inline functions inside tests do NOT capture module imports in closures - `getclosurevars()` can't see them. **Always define helpers at module level with `_helper_` prefix:**

```python
# Module level - works
def _helper_uses_math():
    return math.pi

# Inline in test - FAILS fingerprinting
def test_it():
    def uses_math():  # math won't be in closure!
        return math.pi
```

## Parametrization

- **Consolidate repetitive tests** with `@pytest.mark.parametrize`
- **Put data in parameters, not logic** - No if/else in test bodies based on parameters
- **Use `pytest.param(id="...")`** for readable test names
- **Consolidate when:** Same test logic, different input data
- **Keep separate when:** Different behaviors, complex assertions, unique edge cases

## Fixtures

### Global State (autouse)

`conftest.py` has autouse fixtures that reset state between tests:

- `reset_pivot_state` points the project root cache at a shared default project and clears the
  config cache.
- `restore_import_machinery` undoes import-hook changes.
- `restore_stage_pool_picklers` restores the `reducer_override` class attributes on
  standard-library `ForkingPickler` and joblib's `CustomizablePickler` when loaded, removing hooks
  absent before the test. This includes joblib first loaded during the test. The fixture does not
  import joblib itself.
- `restore_zipimport` gives zipimport's namespace back its values after each test: the same
  directory cache dict, holding the entries it held before the test, each plain-`dict` table with
  the members it held (a table of another type, such as a child's restored table, is put back as
  the same object, as the test left it), no reader of a child's overlay left installed, and no
  parent archive lookup left running on the thread, so an archive a test reads or a child's
  overlay caches leaves no directory for a later test.
- `reads_closed` fails a test that leaves a settle read open, then clears the leaked read state
  and removes its root handler. It covers the Pivot suite; pivot-tui uses its own conftest.

**Never** manually reset these in individual tests or create duplicate fixtures. For a project of your own, use `set_project_root`, `pipeline_dir`, `mock_discovery`, or `isolated_pivot_dir(runner, tmp_path)` in place of `runner.isolated_filesystem()`.

The test process sees none of your shell's `PIVOT*` variables except the suite inputs `PIVOT_TEST_UV`, `PIVOT_DIFFERENTIAL_SEEDS` and `PIVOT_IGNORE_GIT_CASES`, and no `VIRTUAL_ENV` or AWS profile. Git's background maintenance is off; a test that runs git in an environment without the test process's `GIT_*` variables must turn `maintenance.auto` off itself, and so must a test that pushes to a local repository, because git starts its `receive-pack` without those variables (`test_release_workflow.py` sets it in its gitconfig). Each test has a `HOME` of its own, and `PIVOT_CACHE_DIR` is unset. A test that needs one of these variables sets it with `monkeypatch`. `packages/pivot/tests/shell_isolation.py` has the details.

An agreement or guard test that crosses a large grid (read sites, fault kinds, surfaces, modes) runs a covering set by default, each value of each dimension at least once, and a cheap test of its own asserts that the covering set is part of the full grid and covers it. `PIVOT_DIFFERENTIAL_SEEDS=N` (or `A:B`) runs cases 0 to N-1 (A to B-1) of the full grid beside the covering set, for a long run outside CI, so a run of the whole suite under a range still runs every covering set; each module clamps the range to its own grid, and its coverage test fails a range that is empty or reaches past it. `tests.helpers.seeded_cases` takes the cases, and `tests.helpers.seeded_range_outside` gives the refusal the coverage test asserts; `tests/cli/test_start_agreement.py` is the pattern.

### usefixtures

When a test needs a fixture's side effect but not its return value:

```python
@pytest.mark.usefixtures("set_project_root")
def test_something(tmp_path: pathlib.Path) -> None:
    ...
```

### Available Fixtures

- `tmp_pipeline_dir` - Temporary directory for pipeline tests
- `sample_data_file` - Create sample CSV
- `set_project_root` - Set project root to `tmp_path`
- `git_repo` - Create a git repo with commit function

## Mocking

- **Use `mocker` or `monkeypatch`** - Never manual assignment (they auto-restore)
- **Always `autospec=True`** when mocking functions/methods (catches signature mismatches)
- **Exception:** No autospec when patching to a literal value (None, {}, etc.)

### Mock Boundaries Only

Mock external boundaries (network, filesystem in unit tests, time, randomness). Never mock internal functions to control return values.

**Signs of circular mock testing:**

- Mock returns X, test asserts X is returned
- Mocking the function you're trying to test
- Mock setup mirrors the assertion exactly

## Test Behavior, Not Implementation

- **No private attribute access** in assertions - Use public interfaces
- **No position-based CLI output parsing** - Use simple containment checks or `--json` output

## Assertions

Use assertion messages that appear in failure output:

```python
assert x, "Should have y"  # Good - message in failure output

# Don't use inline comments
assert x  # Should have y  # Bad - comment not shown
```

## CLI Integration Tests

Every CLI command needs an integration test that:

1. Creates real filesystem (`tmp_path` or `runner.isolated_filesystem()`)
2. Writes actual files (Python stages, data, `.git`)
3. Runs actual CLI via `runner.invoke()`
4. Verifies both output AND filesystem state

Required test cases:

- Success paths
- Error paths
- Output formats (`--json`, `--md`)

## Garbage collection at the recursion limit

The boundary tests live in `packages/pivot/tests/test_recursion_gc_guard.py` for configuration
and JSON consumers, and `packages/pivot/tests/fingerprint/test_recursion_gc.py` for
`fingerprint.py` and `loaded_source.py`. Both files can run whole without forking or reaping.
`packages/pivot/tests/test_gc_guard.py` holds the guard's nested-scope, overlapping-thread,
failed-entry and real-fork cases.

Use `sys.monitoring` to arm automatic collection near the recursion limit. An explicit
`gc.collect()` still runs while automatic collection is disabled, so collect explicitly only
before and after the walk. Compare clean and armed calls at the same stack depth, because a
deep-input refusal can depend on the remaining frames.

Protect error-to-text conversion separately from the call under test. Pydantic renders a
refused input recursively again in `str(ValidationError)`, which can create a second GC fault.
Initialize Hypothesis's persistent Python GC timing callback in isolated runs, because earlier
`@given` tests leave it installed.

Run the boundary and guard suites together:

```bash
uv run pytest \
  packages/pivot/tests/test_recursion_gc_guard.py \
  packages/pivot/tests/fingerprint/test_recursion_gc.py \
  packages/pivot/tests/test_gc_guard.py \
  --cov --cov-fail-under=0
```

The guard suite uses real `os.fork()` and reaps its children. If the environment prohibits
these operations, select non-fork test functions by name instead of running the whole file.
Use one-shot fault injection so cleanup can finish without a second injected interruption.

## Coverage

- Minimum: 90%
- Critical files (100%): `fingerprint.py`, `lock.py`, `dag.py`, `scheduler.py`
- CLI/explain: 80-85% acceptable

Tests that install a trace callback save `sys.gettrace()` and restore it in `finally`, including
when the callback raises. Clearing it instead disables coverage collection for later tests on
the same worker thread. Keep the previous callback on new threads too: coverage may install
one through the thread startup hook.

## Fingerprint Tests

All fingerprint tests live in `tests/fingerprint/`. Before modifying fingerprinting behavior, consult `tests/fingerprint/README.md` for the change detection matrix. Update it when adding tests.

## Debugging

```bash
pytest -x       # Stop on first failure
pytest -s       # Show print statements
pytest --pdb    # Debugger on failure
pytest --lf     # Re-run failed tests
```

## Cross-Process Tests

When testing multiprocessing behavior, use file-based state instead of shared memory:

```python
# Bad - shared mutable state silently fails in multiprocessing
execution_log = list[str]()

def my_stage():
    execution_log.append("ran")  # Each process has its own copy!

# Good - file-based logging for cross-process communication
def my_stage():
    with open("log.txt", "a") as f:
        f.write("ran\n")
```

## Watch-Mode Tests

A real file watcher can report a watched file's creation or truncation and its later write in
separate batches.
Separate batches can cause separate reloads and runs, and one of them can read the empty file.
A test with a real watcher (a running `FilesystemSource` with the real `watchfiles.awatch`, or
`pivot repro --watch`) writes each watched file with `helpers.publish_file` once the watcher runs.
Keep direct writes when those writes are the behavior under test, such as a sink's appends.
The helper writes the complete file to a staging directory outside every watched root, on the same
file system, then publishes it with `os.replace`.
Stage in `tmp_path` when the project is a directory under it.
When `tmp_path` is the watched root, stage in a directory from `tmp_path_factory.mktemp`.
See `test_watch_reload_checks_dependencies_once` in
`packages/pivot/tests/integration/test_warm_workers.py`.

## TypedDict Test Patterns

When tests construct TypedDict instances (like `PipelineReloaded`, `StageCompleted`), they must include all required fields:

```python
# Good - includes all required fields
event: types.PipelineReloaded = {
    "type": "pipeline_reloaded",
    "stages": ["stage_a", "stage_b"],  # Required field
    "stages_added": ["stage_b"],
    "stages_removed": [],
    "stages_modified": [],
    "error": None,
}

# Bad - missing required "stages" field (basedpyright will catch this)
event: types.PipelineReloaded = {
    "type": "pipeline_reloaded",
    "stages_added": ["stage_b"],
    ...
}
```

**When adding required fields to TypedDicts:**

1. Search for all test usages: `rg "TypedDictName" tests/`
2. Update all instances with the new field
3. Run `uv run basedpyright .` locally before pushing

## See Also

- [Code Style](style.md) - Coding conventions
- [Common Gotchas](gotchas.md) - Pitfalls to avoid
