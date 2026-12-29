# Common Gotchas

Pitfalls and discoveries from Pivot development. Read this to avoid rediscovering these issues.

## Fingerprinting

### Test Helpers Must Be Module-Level

`getclosurevars()` doesn't see imports in inline closures:

```python
# Works - module level
def _helper_uses_math():
    return math.pi

# FAILS - inline in test
def test_it():
    def uses_math():  # math won't be in closure!
        return math.pi
```

### Single Underscore Functions ARE Tracked

Only dunders (`__name__`, `__init__`) are filtered from fingerprinting. Single underscore functions like `_helper()` ARE tracked.

### Lambdas Without Source Are Hashed by Code Object

A lambda in a source file is hashed by its AST. One without accessible source (`eval`, `exec`, a REPL) is hashed by `marshal` of its `__code__` with the source path removed: stable across interpreter sessions, and sensitive to bytecode and constants. Only a callable with neither source nor `__code__` is hashed by `id()`, which differs between sessions and reruns its stage every time.

**Prefer named functions in stage definitions**, whose AST hash ignores formatting and comments:

```python
# Hashed by code object: any compiler-visible change reruns
filter_func = eval("lambda x: x > 0.5")

# AST-based fingerprint
def filter_positive(x: float) -> bool:
    return x > 0.5
```

### User Code Never Loads Through Mtime-Checked Bytecode

CPython reuses a cached `.pyc` while the source's size and whole-second mtime match the ones it recorded, so an edit that keeps a file's size, written in the second its previous version was written and cached, imports the previous code. While a discovery imports the project, every file fingerprinting treats as user code (`fingerprint.is_library_file` is false for it; under the project root, outside the tooling directories discovery skips) imports through `discovery._ProjectSourceLoader`, and so does every such import in a worker of a pool started while the discovery's import session lasts (from that discovery until the next one ends it), whose initializer installs the same path hook for the worker's life (`discovery.install_user_code_loader`). A file `is_library_file` counts as a library's, pivot's own packages under an editable install of pivot included, loads as CPython loads it and its bytecode is left alone; what it counts (and what `fingerprint.is_library_path` counts for a directory) is stated once, in `packages/pivot/tests/fingerprint/README.md` decision 17. A worker imports by name a module that discovery does not send by value and that a stage's pickle refers to (one outside the root, or under it in a `src` layout), each module such a module imports, and any module a stage body imports. The loader caches checked-hash bytecode (PEP 552), checked against the source's content on every import by any process, after replacing other bytecode for the file (removing it under `sys.dont_write_bytecode`). It compiles from source when it cannot write the cache (a read-only `__pycache__`), under `sys.dont_write_bytecode`, and under `--check-hash-based-pycs never`, which workers do not inherit. A library package symlinked into the root loads as CPython loads it. A process pivot does not start, such as a subprocess a stage runs, imports with CPython's loader and can still read mtime-checked bytecode left in a read-only `__pycache__`. Once a discovery returns, fails or is interrupted, the process that discovered imports with CPython's default loader again, and no recorder records what it loads: a test that rewrites a module and imports it outside a discovery, for example with `importlib.util.spec_from_file_location`, should remove `importlib.util.cache_from_source(path)` first. The suite's `restore_import_machinery` fixture (`packages/pivot/tests/conftest.py`) restores `sys.meta_path`, `sys.path_hooks`, `sys.path_importer_cache` and `importlib.util.spec_from_file_location` after each test and ends the discovery session the test started, so a test that installs a worker's loader in the test process, or discovers, cannot change what a later test in the same pytest-xdist worker imports or fingerprints.

Fingerprinting's own caches, of function hashes (`fp:`) and stage manifests (`sm:`), record each source file by the digest of its content, not by its mtime, size and inode, which an edit can keep to the nanosecond (two writes inside one kernel timestamp tick, or a tool that restores the mtime). For a user module the process loaded with a loader Pivot trusts (`_ProjectSourceLoader`, which replaces CPython's `SourceFileLoader` from an editable install's finder or `spec_from_file_location` too, a zip archive's `.py` member, which Pivot compiles and runs itself because zipimport's own `exec_module` runs a matching `.pyc` member whatever the spec's origin says, or Pivot's own loader inside another that wraps it), that digest and the source a function's AST is hashed from are the bytes the module was compiled from (`loaded_source`), not the file now: a test that edits a loaded module and fingerprints it again without importing it again gets the loaded version, as a run does. A module any other loader loaded has no such bytes (`discovery._RecordingLoader.exec_module` trusts by allowlist): such a loader may run stale bytecode, or zipimport's own finder may pick a `.pyc` member, so the module is unreadable, and its record names the loader. A new discovery in the same process drops the previous session's records and `linecache` lines (`loaded_source.prune`).

## Multiprocessing

### loky Can't Pickle `mp.Queue()`

`multiprocessing.Queue()` can't be pickled for loky workers. Use manager queues:

```python
# Bad
queue = mp.Queue()

# Good
queue = mp.Manager().Queue()
```

### Cross-Process Tests Need File-Based State

Shared lists don't work across processes - each process gets a copy:

```python
# Bad - each process has its own copy
execution_log = list[str]()

def my_stage():
    execution_log.append("ran")  # Silently fails!

# Good - file-based logging
def my_stage():
    with open("log.txt", "a") as f:
        f.write("ran\n")
```

### Stage Functions Belong at Module Level

Workers receive stage functions by pickling (loky uses cloudpickle). A `@stage` defined inside a factory function does pickle and run, and the values it captures are fingerprinted, but configuration passed that way bypasses `StageParams`: it is not shown by `pivot params`, cannot be overridden in `params.yaml`, and the stage name no longer says which configuration it ran with. Define stages at module level and pass configuration as `StageParams`.

```python
# Good
class ProcessParams(StageParams):
    threshold: float = 0.5


@stage
def process(data: pd.DataFrame, params: ProcessParams) -> pd.DataFrame: ...


# Bad - configuration hidden in a closure
def make_stage(threshold):
    @stage
    def process(data: pd.DataFrame) -> pd.DataFrame:
        return data[data["value"] > threshold]

    return process
```

## Types

### Return-Type TypedDicts Should Be Module-Level

With postponed/string annotations (for example, `from __future__ import annotations`), Pivot resolves a stage's return annotation with `get_type_hints()`, which looks names up in the function's module namespace. A `TypedDict` defined inside a function is not there, and the pipeline fails to load with `name 'ProcessOutputs' is not defined`. Without postponed annotations Python 3.13 can preserve a function-local `TypedDict`, but module-level definitions work in both cases and are the project convention.

```python
# Good - module level
class ProcessOutputs(TypedDict):
    rows: pd.DataFrame
    summary: Annotated[dict, metric]


@stage
def process(data: pd.DataFrame) -> ProcessOutputs: ...


# Bad with postponed annotations - inline
def create_stage():
    class ProcessOutputs(TypedDict):  # Can't resolve type hints!
        ...
```

### AST Manipulation: Function Bodies Need Statements

Empty function bodies cause AST errors. Add `ast.Pass()` if needed:

```python
# When manipulating AST, ensure body has content
if not func_node.body:
    func_node.body = [ast.Pass()]
```

## Storage

### Incremental Outputs Use COPY Mode

An `Annotated[T, incremental]` output restores its previous cached artifact as a
writable copy before the stage receives the value bound by `pipeline.previous()`.
Copy mode prevents in-place changes from corrupting the cached version.

### Path Strategies in StateDB

- File-hash keys are the absolute path as given, with no symlink followed; the entry's `(ctime_ns, mtime_ns, size, device, inode)` from `stat()` decides whether a cached hash still applies. A linked output's entry holds no ctime (`cache._change_time_ns`): each further hard link moves it
- Skip decisions use `pivot.skip.decide`: compare the lock, then an eligible local row,
  then a requested remote row only when no local row is filed. Workers never decide skips

### Atomic Writes: Track fd Closure

When using `mkstemp()` + rename for atomic writes, ensure the file descriptor is closed before rename:

```python
fd, tmp_path = tempfile.mkstemp()
try:
    os.write(fd, data)
finally:
    os.close(fd)  # Must close before rename!
os.rename(tmp_path, final_path)
```

## Dependencies

### Path Overlap Detection: Use pygtrie

String matching fails for path overlap detection (`data/` vs `data/file.csv`). Use pygtrie for prefix trees.

### LMDB for All State

Don't create new databases. Extend `StateDB` with prefixes:

```python
# Good - use prefixes
state_db.set("myfeature:key", value)

# Bad - new database
my_db = lmdb.open("my_state.lmdb")
```

## Configuration

### ruamel.yaml vs PyYAML

- **ruamel.yaml** - For every read and write of a config file, through `config_files.py` and `config/io.py` (preserves comments, and reads YAML 1.2 as `config set` writes it)
- **PyYAML** - For every other YAML file: lock files, `.pvt` files, params, data (faster)

Never read a config file with PyYAML, even for one key: PyYAML reads YAML 1.1, so an unquoted `on` written by `config set` comes back as `True` and `1:20` as `80`. `docs/solutions/2026-02-01-yaml-library-choice-ruamel-vs-pyyaml.md` explains the choice.

```python
# Config files - one reader and one writer
from pivot import config_files
present, value = config_files.read_config_file_value(path, "core.state_dir")

# Every other YAML file
import yaml
data = yaml.safe_load(f)
```

## Circular Imports

Extract shared types to a separate module rather than using lazy imports or `sys.path` manipulation:

```python
# Bad - lazy import to avoid circular
def get_thing():
    from pivot.other import Thing  # Circular!
    return Thing()

# Good - extract to types module
# pivot/types.py
class Thing: ...

# pivot/module_a.py
from pivot.types import Thing
```

## Mental Model Mistakes

### 1. Over-Engineering

Adding validation modes, config options, or abstractions for hypothetical future needs. If you can't articulate when each option would be used, you don't need options.

### 2. Defensive Over-Programming

Try/catch that returns a default on both paths; "safe" wrappers that swallow errors and hide bugs. Let errors surface.

### 3. Stage-Centric Thinking

**Wrong:** "Stage A triggers Stage B"
**Right:** "This artifact changed. What needs to happen because of that?"

The DAG emerges from artifact dependencies, not explicit stage wiring.

### 4. Type Safety Regression

Defaulting to `Any` when typing gets hard. Find the correct type or use TypeVar. `Any` is a last resort with documented justification.

## See Also

- [Code Style](style.md) - Coding conventions
- [Testing Guide](testing.md) - Writing tests
- [Architecture: Fingerprinting](../architecture/fingerprinting.md) - How fingerprinting works
