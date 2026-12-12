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

**Never** manually reset these in individual tests or create duplicate fixtures. For a project of your own, use `set_project_root`, `pipeline_dir`, `mock_discovery`, or `isolated_pivot_dir(runner, tmp_path)` in place of `runner.isolated_filesystem()`.

The test process sees none of your shell's `PIVOT*` variables except the suite inputs `PIVOT_TEST_UV`, `PIVOT_DIFFERENTIAL_SEEDS` and `PIVOT_IGNORE_GIT_CASES`, and no `VIRTUAL_ENV` or AWS profile. Git's background maintenance is off; a test that runs git in an environment without the test process's `GIT_*` variables must turn `maintenance.auto` off itself, and so must a test that pushes to a local repository, because git starts its `receive-pack` without those variables (`test_release_workflow.py` sets it in its gitconfig). Each test has a `HOME` of its own, and `PIVOT_CACHE_DIR` is unset. A test that needs one of these variables sets it with `monkeypatch`. `packages/pivot/tests/shell_isolation.py` has the details.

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

`packages/pivot/tests/recursion_gc_support.py` holds the finalizer, monitoring, run, GC-state
and thread-overlap instrumentation. `packages/pivot/tests/recursion_gc_cases.py` defines each
boundary once, with its deep-input and non-recursion-error preparations together. Rows 2, 3,
5 and 6 use those same cases, partitioned by domain without a separate error inventory. The
support modules contain no collected tests.

The finalizers need 20 stack frames and record completion or failure. The tests arm automatic
collection near the recursion limit with `sys.monitoring`, then compare the result with a clean
run at the same stack depth. They collect explicitly only before and after the walk:
`gc.collect()` inside the walk would still collect while automatic collection is disabled, so
it would not exercise the same case.

The harness pauses automatic collection only while converting a caught error to text, not
around the call under test. Pydantic renders a refused input recursively again in
`str(ValidationError)`, after the validator's own pause ends. That reporting walk must not
introduce a second GC fault. Each test module has a local fixture that calls the shared
initialization helper for Hypothesis's persistent Python GC timing callback. Isolated runs
therefore also exercise the process state left by earlier `@given` tests, without a globally
autouse fixture.

Each guarded walk also has cases for a caller that disabled collection, a non-recursion error,
and overlapping threads. In the shared issue pod, run only small named non-fork checks:

```bash
uv run pytest \
  packages/pivot/tests/test_gc_guard.py::test_gc_guard_nested_scopes_restore_state \
  --cov --cov-fail-under=0
```

Whole boundary files perform no fork or reaper operations, but a full selection can exceed the
pod's three-minute work limit. Send runs that exceed that limit to a Job; do not reduce the
tests to make them fit. On a suitable machine without that work limit, run both complete
boundary files and every non-fork guard function in one pytest process:

```bash
uv run pytest \
  packages/pivot/tests/test_recursion_gc_guard.py \
  packages/pivot/tests/fingerprint/test_recursion_gc.py \
  packages/pivot/tests/test_gc_guard.py::test_gc_guard_nested_scopes_restore_state \
  packages/pivot/tests/test_gc_guard.py::test_gc_guard_failed_entry_restores_state \
  packages/pivot/tests/test_gc_guard.py::test_gc_guard_failed_entry_preserves_active_pause \
  packages/pivot/tests/test_gc_guard.py::test_gc_guard_thread_overlap_keeps_gc_disabled_until_last_thread_exits \
  --cov --cov-fail-under=0
```

The fork cases use real `os.fork()` and reap their children; one starts a subprocess that
forks. Each fork callback writes its short marker and newline together with one `os.write`,
so parent and child cannot interleave parts of a record in the shared capture pipe.
Run the complete guard file only in remote CI or a Job, never in the shared issue pod.
In that remote environment, run all three test files together:

```bash
uv run pytest \
  packages/pivot/tests/test_recursion_gc_guard.py \
  packages/pivot/tests/fingerprint/test_recursion_gc.py \
  packages/pivot/tests/test_gc_guard.py \
  --cov --cov-fail-under=0
```

Guard-entry cases inject one-shot failures before and after disabling GC or registering the
calling thread. Failed `__enter__` gets no `__exit__`: entry must undo its collector and
bookkeeping changes, preserve existing pauses, and re-raise the same exception object without
changing thresholds. The cases check a later balanced pause and a fork after failed registration;
only real pauses on the surviving thread may remain in the child. Cleanup assumes no second
interruption.

## Coverage

- Minimum: 90%
- Critical files (100%): `fingerprint.py`, `lock.py`, `dag.py`, `scheduler.py`
- CLI/explain: 80-85% acceptable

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
