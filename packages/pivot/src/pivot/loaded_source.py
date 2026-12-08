"""The source each user module was compiled from, recorded when this process loaded it.

A stage's fingerprint must describe the code its worker runs. The worker receives a project
module's functions by value: the code this process compiled when discovery imported the module.
`inspect.getsource` reads a file's current lines through `linecache`, which re-reads a file whose
size or mtime changed, so a file edited after the import (by an upstream stage, or in an editor
during a run) would be hashed as edited while the worker runs the version that was loaded.
Fingerprinting therefore reads source and source digests from what this module recorded, and a
worker compares the modules a stage used against what the coordinator loaded (`check_stage`).

The contract is about the module, not the loader. `discovery._ProjectSourceLoader` records the
bytes it compiles; every other user-code module an import finds (an editable install's finder, a
zip on `sys.path`, `importlib.util.spec_from_file_location`, a sourceless `.pyc`) is recorded when
its loader executes it (`discovery._RecordingLoader`), and a module the recorder loaded without
recording it when it appears (`record_modules`, `record_user_modules`). The recorder trusts a
loader's source only where it can show that source runs: for CPython's `SourceFileLoader`, which
`_ProjectSourceLoader` replaces, and a zip archive's `.py` member, Pivot compiles and runs the
bytes it records itself, and a loader that ran Pivot's own inside it keeps the record Pivot's
loader made. Every other user module is recorded as unreadable, with a reason that
names its loader: Pivot cannot tell which code it holds, so a stage that uses it is never
trusted. A user module no recorder saw compile, because it was imported before the recorder was
installed (by `sitecustomize`, a `.pth` import line or the program that runs Pivot), by a loader
called directly (`SourceFileLoader(...).load_module()`) or by a loader with only `load_module`,
which the recorder does not wrap, is recorded from its file only where Pivot can show the file
holds the code it was compiled from, and as unreadable otherwise (`record_unseen_modules`, at the
end of discovery, when a worker starts and after each stage a worker runs).

Import machinery and `linecache` are process-global, so this record is too. A module loaded again
(a watch reload) replaces its entry, and `prune`, at the end of an import session, drops the
entries, and the `linecache` lines, of modules no longer loaded and of modules no recorder saw
compile. A worker gets the coordinator's records once, when it starts
(`digests_for_workers`, `set_coordinator`); a stage carries their `token`, and all of them only
when the coordinator's record changed after the workers started (`digests_for_stage`).
"""

from __future__ import annotations

import _imp
import ast
import concurrent.futures
import enum
import importlib.machinery
import importlib.util
import inspect
import io
import json
import linecache
import logging
import marshal
import multiprocessing.process
import multiprocessing.spawn
import multiprocessing.util
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import tokenize
import types
import warnings
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import cloudpickle
import xxhash

# `fingerprint` imports this module; the cycle resolves through `sys.modules`. A local import
# would run inside the worker's import hook, which calls `record_modules`, and recurse.
from pivot import exceptions, fingerprint, import_origin

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

logger = logging.getLogger(__name__)


class _Loaded(NamedTuple):
    """One user module's source when this process loaded it.

    `data` and `digest` are None for an unreadable module: Pivot cannot show which code it holds.
    `reason` says why Pivot cannot trust an unreadable module's code, and what to do.
    """

    filename: str  # the name the compiled code carries (`co_filename`, the module's `__file__`)
    path: str  # `filename` resolved
    module: str
    data: bytes | None
    digest: str | None
    reason: str | None = None


class WorkerSpec(NamedTuple):
    """What a worker would import for a module name, predicted in this process without importing
    it (`worker_spec`): where it comes from (`origin`, `import_origin.of_spec`, which resolves a
    file; None when nothing would find it, `("unknown", why)` when a finder raised), and the file
    as the import would locate it, not resolved (`file`, `import_origin.file_of_spec`; None when
    nothing would find the module, a finder raised, or it would come from no file)."""

    origin: import_origin.Origin | None
    file: str | None


class ChildEnvironment(enum.Enum):
    """Where a kind of child's launcher takes the environment the child starts in."""

    # A mapping made from `os.environ`, as loky makes a worker's.
    PYTHON = "python"
    # The process's C environment, which multiprocessing's launchers let the child inherit. It
    # differs from `os.environ` after a direct `os.putenv` or `os.unsetenv`.
    NATIVE = "native"


class ChildModules(NamedTuple):
    """The modules one kind of child imports on its start path and later on its worker path,
    where its launcher takes its environment (`environment`), and whether that launcher passes
    it this interpreter's flags (`launcher_flags`)."""

    start: tuple[str, ...]
    other: tuple[str, ...]
    environment: ChildEnvironment
    optional: tuple[str, ...] = ()
    loaders: bool = False
    runs_main: bool = False
    launcher_flags: bool = False


class _ReplayInput(NamedTuple):
    """A source that measured child names depend on: the module `name` an import finds on the
    probe's replay path (empty for a main script named by its path), its resolved `file` (empty
    for a namespace package), the digest of its content (a namespace package's directories), and
    the bytecode file its import reads (empty for none) with that file's digest, None while it
    is absent."""

    name: str
    file: str
    digest: str
    bytecode: str
    bytecode_digest: str | None


class ChildNames(NamedTuple):
    """The new top-level module names measured in one kind of child, and the non-library
    sources they depend on, which each reuse checks again (`_replay_inputs`); None when the
    names cannot be kept for reuse."""

    start: frozenset[str]
    other: frozenset[str]
    inputs: tuple[_ReplayInput, ...] | None


class _ChildCandidate(NamedTuple):
    folder: pathlib.Path
    entry: pathlib.Path
    module: str
    package: bool


class _ProbedModule(NamedTuple):
    """One module a probe interpreter held when it finished: its file (empty for none), its
    loader (the class name of one of CPython's own, `other` for any other, empty for none), its
    package's directories, and the bytecode file its spec names (empty for none)."""

    name: str
    file: str
    loader: str
    locations: tuple[str, ...]
    cached: str


class _ProbeReport(NamedTuple):
    """One probe interpreter's names, the modules it held and when it started (wall clock)."""

    start: frozenset[str]
    other: frozenset[str]
    modules: tuple[_ProbedModule, ...]
    started_ns: int


class _ProbeContext(NamedTuple):
    """The main replay and launcher inputs shared by a check's cache keys and probes."""

    main: Mapping[str, str]
    replay_path: list[str]
    argv: tuple[str, ...]
    flags: tuple[str, ...]


class _MainKey(NamedTuple):
    preparation: str
    argv: tuple[str, ...]
    replay_path: tuple[str, ...]


# The key and the probes see this process as the check finds it: a file edited, or the
# environment changed, after the check and before Pivot starts the child is not seen. Nothing
# holds them still until the child starts.
class _ChildKey(NamedTuple):
    """The inputs that determine one kind of child's measured imports."""

    name: str
    child: ChildModules
    path: tuple[str, ...]
    cwd: str
    environment: tuple[tuple[str, str], ...]
    main: _MainKey | None
    flags: tuple[str, ...]
    loader_modules: frozenset[str]


# Each child's names that can be kept (`ChildNames.inputs` not None), which every reuse checks
# again. Unlike stage import predictions, child imports stay valid across discovery sessions.
_child_names = dict[_ChildKey, ChildNames]()

# CPython's path-based loaders, whose module runs the bytes of its file.
_PATH_LOADERS = frozenset({"SourceFileLoader", "SourcelessFileLoader", "ExtensionFileLoader"})
# The size of each read of a file whose digest a probe's inputs record.
_DIGEST_CHUNK = 1 << 20


# Every recorded module with source, by the name its code carries and by its resolved path.
_by_file = dict[str, _Loaded]()
# Every recorded user module, unreadable ones included, by module name.
_by_module = dict[str, _Loaded]()
# The module object each name was recorded for, so a module is read once per object.
_recorded_objects = dict[str, types.ModuleType]()
# The `linecache` entry made from each recorded module's text, by the name its code carries.
_line_entries = dict[str, tuple[int, None, list[str], str]]()
# `token()` of the current record, computed when first asked for after a change.
_token: str | None = None
# In a worker: the coordinator's `token()` and `digests()` when the worker started.
_coordinator: tuple[str, dict[str, str]] | None = None
# The `token()` of the records last given to starting workers (`digests_for_workers`).
_sent_token: str | None = None
# The modules `record_unseen_modules` recorded; `prune` forgets them when the session ends.
_unseen = set[str]()
# The unreadable modules whose reason this process has logged (`check_stage`).
_warned = set[str]()
# What a worker imports for each module name, and the file as the import would locate it
# (`worker_spec`), by name, `sys.path` and the working directory (a relative entry names a
# directory under it); `prune` forgets them when the session ends.
_worker_specs = dict[tuple[str, tuple[object, ...], str], WorkerSpec]()
# What a new interpreter started as a worker starts reported for each module name (`_confirm`),
# by name, the worker's `sys.path` and the working directory; `prune` forgets them.
_confirmed = dict[tuple[str, tuple[str, ...], str], import_origin.Origin | None]()
# The `sys.path` and working directory for which this session already confirmed every suspected
# module the program held (`_held_suspects`); `prune` forgets them.
_confirmed_held = set[tuple[tuple[object, ...], str]]()
# The modules `sys.modules` held when the latest import session started, by name: the ones the
# program that runs Pivot loaded (`note_held_modules`). `prune` keeps them, so a pipeline
# fingerprinted after its session ended (a later discovery found nothing) still compares against
# what the program held; the next session's start replaces them. Replaced whole, never changed
# in place, so a fingerprint on another thread never reads it half made.
_held: Mapping[str, types.ModuleType] = {}
# Whether this process was forked without exec from one that imported this module: it holds
# modules its parent loaded before this process started (`_note_fork`).
_forked = False

# Manifest key kinds whose entry hashes code or a value of a user module. `ext:` records a
# function by name only (its body is not hashed), and `module:` only marks an import as covered.
_CODE_KINDS = frozenset({"func", "class", "const", "default", "schema", "partial", "loader"})

# How long before the process start a file's change time must be for the file to count as
# unchanged since. A file system that keeps whole seconds (ext4 with 128-byte inodes) stamps a
# change up to 1 s before it happened, the kernel's coarse clock up to one tick before, and a
# forward step of the wall clock between an edit and the import of this module moves the start
# later by the step. The three share this one margin: 2 s covers a step of up to 2 s where the
# file system stamps exact times, and of about 1 s where it keeps whole seconds. A file system
# that keeps change times in 2-second steps (FAT, Linux's `vfat`) spends all of it: on a FAT32 loop
# mount every change time is an even second, so an edit reads up to just under 2 s early (1.7 s
# measured), and the margin covers no clock step there (a stated limit). Linux's FAT driver also
# sets an inode's change time to its modification time when it reads the inode from disk
# (`fs/fat/inode.c`, `fat_fill_inode`), so there a modification time put back puts the change
# time back once the inode is read again; only `_bytecode_reason` can then catch the edit (a
# stated limit). The cost: a module edited less than 2 s before a process started is unreadable
# in that process.
_CHANGE_TIME_SLACK_NS = 2_000_000_000

# On Linux, the wall clock less the boot clock when this module was imported: the wall-clock time
# of boot as the wall clock read then. `_process_start_ns` takes the smaller of it and the value
# now, so a forward step of the wall clock after the import cannot move the start later.
_WALL_AT_BOOT_ON_IMPORT_NS = (
    time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME) if sys.platform == "linux" else 0
)


def _note_fork() -> None:
    global _forked
    _forked = True


os.register_at_fork(after_in_child=_note_fork)


def record(filename: str, module: str, data: bytes) -> None:
    """Record that `module` was compiled from `data`, the content of `filename` at load time."""
    path = os.path.realpath(filename)
    _store(_Loaded(filename, path, module, data, _hash(data)))
    if (loaded := sys.modules.get(module)) is not None:
        _recorded_objects[module] = loaded


def record_loaded_module(
    module: types.ModuleType, data: bytes | None, reason: str | None = None
) -> None:
    """Record a user module at the loader execution that produced this module object: from
    `data`, or as unreadable, for `reason`, when `data` is None.

    A source read afterward is not a snapshot: the file can already have changed. The discovery
    and worker import recorders call this wrapper around `loader.exec_module`.
    """
    if not fingerprint.is_user_code(module):
        return
    name = module.__name__
    filename = _module_file(module)
    if filename is None:
        return
    _recorded_objects[name] = module
    path = os.path.realpath(filename)
    if data is None:
        _store(_Loaded(filename, path, name, None, None, reason))
    else:
        _store(_Loaded(filename, path, name, data, _hash(data)))


# The reason `record_modules` gives a module the recorder loaded but has not recorded: one still
# executing, whose body imported a submodule. Its recorder records it when the execution ends.
_NO_SOURCE_RECORDED = "pivot's recorder loaded it but recorded no source for the code it ran"


def record_marker(name: str) -> object:
    """What `recorded_since` compares against: module `name`'s record now."""
    return _by_module.get(name)


def recorded_since(name: str, marker: object) -> bool:
    """Whether a recorder recorded module `name` since `record_marker(name)` returned `marker`:
    readable where Pivot's loader compiled it, or unreadable for a loader the recorder does not
    trust. A record made before, or the one `record_modules` makes for a module still executing
    (`_NO_SOURCE_RECORDED`), is not."""
    loaded = _by_module.get(name)
    return loaded is not marker and loaded is not None and loaded.reason != _NO_SOURCE_RECORDED


def record_modules(names: Iterable[str]) -> None:
    """Bring the record up to date with `sys.modules` for `names`. A module object that took the
    place of a recorded module from the same file (a module that puts a ModuleType subclass
    under its own name while it loads) keeps that record. A module loaded through the recorder
    that its recorder has not recorded yet, one still executing whose body imported a submodule,
    is unreadable (`_NO_SOURCE_RECORDED`) until the recorder records it as the execution ends. A
    module any other loader loaded is left to `record_unseen_modules`.
    """
    for name in names:
        module = sys.modules.get(name)
        if not isinstance(module, types.ModuleType) or _recorded_objects.get(name) is module:
            continue
        filename = _module_file(module) if fingerprint.is_user_code(module) else None
        if filename is None:
            _recorded_objects[name] = module
            continue
        existing = _by_module.get(name)
        if existing is not None and existing.path == os.path.realpath(filename):
            _recorded_objects[name] = module
            continue
        # The recorder wrapper is known by its type name, to avoid a circular import that the
        # import hook would loop on. A module another loader loaded stays unread here, so that
        # `record_unseen_modules` still judges it.
        loader = getattr(vars(module).get("__spec__"), "loader", None)
        if type(loader).__name__ != "_RecordingLoader":
            continue
        _recorded_objects[name] = module
        _store(_Loaded(filename, os.path.realpath(filename), name, None, None, _NO_SOURCE_RECORDED))


def record_user_modules() -> None:
    """Record every loaded user-code module not recorded yet (`record_modules`)."""
    record_modules(list(sys.modules))


def record_unseen_modules() -> None:
    """Record every loaded user module that no recorder saw compile: one imported before Pivot
    installed its recorder, by `sitecustomize`, a `.pth` import line or the program that runs
    Pivot, or by a loader the recorder does not wrap (a loader called directly, as
    `SourceFileLoader(...).load_module()` or `spec_from_loader` with `exec_module`).

    Its record holds its file's bytes where they are shown to be the bytes it was compiled from
    (`_verified_source`). Otherwise it is unreadable, with the reason, so a stage that uses it is
    never reused, and `check_stage` logs the reason once per process. Discovery calls this once
    it has imported the project, and a worker when it starts and after each stage it runs
    (`worker._untrusted_modules`), so a worker judges every user module it loaded, whatever
    loaded it; `prune` forgets these records when the import session ends, so the next discovery
    judges the modules again.
    """
    started = _process_start_ns()
    for name in list(sys.modules):
        module = sys.modules.get(name)
        if not isinstance(module, types.ModuleType) or _recorded_objects.get(name) is module:
            continue
        filename = _module_file(module) if fingerprint.is_user_code(module) else None
        _recorded_objects[name] = module
        if filename is None:
            continue
        data, why = _verified_source(module, filename, started)
        _store(
            _Loaded(
                filename,
                os.path.realpath(filename),
                name,
                data,
                None if data is None else _hash(data),
                None if why is None else _unseen_reason(why),
            )
        )
        _unseen.add(name)


def _unseen_reason(why: str) -> str:
    """Why Pivot cannot trust a module no recorder saw compile, for `why`, and what to do."""
    return (
        "pivot did not see it compile (it was imported before pivot installed its recorder, by "
        + "sitecustomize, a .pth file or the program that runs pivot, or by a loader the "
        + "recorder does not wrap), and cannot show that its file holds the code it runs, "
        + f"because {why}. Fix: import it from the pipeline or from a stage instead, with no "
        + "import hook that loads it with its own loader"
    )


def prune() -> None:
    """Forget every module that is no longer the one `sys.modules` holds under its name, as after
    an import session removed the modules it imported, and every module `record_unseen_modules`
    recorded, with the `linecache` lines pinned for them."""
    global _token
    for name, loaded in list(_by_module.items()):
        module = sys.modules.get(name)
        module_file = getattr(module, "__file__", None)
        if (
            name not in _unseen
            and isinstance(module_file, str)
            and os.path.realpath(module_file) == loaded.path
        ):
            continue
        del _by_module[name]
        _recorded_objects.pop(name, None)
        for key in (loaded.filename, loaded.path):
            if _by_file.get(key) is loaded:
                del _by_file[key]
        entry = _line_entries.pop(loaded.filename, None)
        if entry is not None and linecache.cache.get(loaded.filename) is entry:
            del linecache.cache[loaded.filename]
        _token = None
    _unseen.clear()
    _worker_specs.clear()
    _confirmed.clear()
    _confirmed_held.clear()


def note_held_modules(modules: Iterable[tuple[str, object]]) -> None:
    """Keep the modules `sys.modules` holds as an import session starts (`check_worker_imports`)."""
    global _held
    _held = {name: module for name, module in modules if isinstance(module, types.ModuleType)}


def digest(file: str) -> str | None:
    """The xxhash64 digest of the content `file` had when this process loaded a module from it,
    or None if it recorded no source for it. `file` is a module's `__file__` or its resolved
    path."""
    loaded = _by_file.get(file)
    return None if loaded is None else loaded.digest


def snapshot_files(module_names: Iterable[str]) -> frozenset[tuple[str, str]]:
    """Keep the trusted source identities of one pipeline's import session."""
    return frozenset(
        (record.filename, record.digest)
        for name in module_names
        if (record := _by_module.get(name)) is not None and record.digest is not None
    )


def changed_files(snapshot: frozenset[tuple[str, str]]) -> list[str]:
    """Find files whose current fingerprint source differs from a loaded pipeline's."""
    changed = set[str]()
    for filename, original_digest in snapshot:
        current_digest = digest(filename)
        if current_digest is None:
            current_digest = digest(os.path.realpath(filename))
            if current_digest is None:
                try:
                    with open(filename, "rb") as source:
                        current_digest = _hash(source.read())
                except OSError:
                    pass
        if current_digest != original_digest:
            changed.add(filename)
    return sorted(changed)


def digests() -> dict[str, str]:
    """Every recorded user module by name: its resolved path and digest, the digest empty for an
    unreadable module, followed by the reason Pivot recorded for an unreadable one."""
    return {name: _record_text(loaded) for name, loaded in _by_module.items()}


def token() -> str:
    """A digest of `digests()`: equal tokens mean equal records."""
    global _token
    if _token is None:
        _token = _token_of(digests())
    return _token


def digests_for_workers() -> dict[str, str]:
    """`digests()`, for the initializer arguments of a pool's starting workers."""
    global _sent_token
    _sent_token = token()
    return digests()


def digests_for_stage() -> dict[str, str] | None:
    """What a stage must carry besides `token()`: None while the record is the one starting
    workers got last (`digests_for_workers`), else all of `digests()`."""
    return None if _sent_token == token() else digests()


def set_coordinator(coordinator_digests: Mapping[str, str]) -> None:
    """In a worker, keep the coordinator's `digests()` for `check_stage`."""
    global _coordinator
    _coordinator = (_token_of(coordinator_digests), dict(coordinator_digests))


def is_worker() -> bool:
    """Whether this process is a worker: it started with the coordinator's records
    (`set_coordinator`). In any other process a stage is checked against this process's own
    records, so there is no other process's record to differ from."""
    return _coordinator is not None


def coordinator_record(module_name: str) -> str | None:
    """The coordinator's record of `module_name` that this worker started with
    (`set_coordinator`), as `digests` gives it: the module's resolved path and the digest of the
    code the coordinator loaded. None where it started with none, and in any other process."""
    return None if _coordinator is None else _coordinator[1].get(module_name)


def getsource(obj: Callable[..., Any] | types.CodeType) -> str:
    """`inspect.getsource(obj)`, read from the text `obj`'s file had when it was loaded.

    `inspect` reads source through `linecache`. The loaded text goes in as an entry without an
    mtime, which `linecache.checkcache` leaves alone (as it does for source a module loader
    supplied), and goes back in whenever something has cleared or replaced it. The file is found
    as `inspect.getsource` finds it, after following `__wrapped__` (a `functools.cache` helper);
    an object it cannot find a file for gets `inspect.getsource`'s own answer.
    """
    try:
        filename = inspect.getsourcefile(
            obj if isinstance(obj, types.CodeType) else inspect.unwrap(obj)
        )
    except (TypeError, ValueError):
        filename = None
    loaded = None if filename is None else _by_file.get(filename)
    if filename is not None and loaded is not None and loaded.data is not None:
        entry = _line_entries.get(filename)
        if entry is None:
            lines = _source_lines(loaded.data)
            if lines is not None:
                entry = (len(loaded.data), None, lines, filename)
                _line_entries[filename] = entry
        if entry is not None and linecache.cache.get(filename) is not entry:
            linecache.cache[filename] = entry
    return inspect.getsource(obj)


def modules_from_files(paths: set[str]) -> set[str]:
    """The names of the modules recorded, by this process or the coordinator's records it holds,
    as loaded from one of the resolved `paths`."""
    names = {name for name, loaded in _by_module.items() if loaded.path in paths}
    if _coordinator is not None:
        names.update(
            name for name, text in _coordinator[1].items() if _record_fields(text)[0] in paths
        )
    return names


def check_stage(
    manifest: Mapping[str, str],
    outputs: Collection[str],
    imported: Iterable[str],
    coordinator_token: str,
    coordinator_digests: Mapping[str, str] | None,
) -> tuple[list[str], list[str]]:
    """The user modules one stage used that it cannot trust: (edited, unreadable).

    A stage used a module when its manifest hashes that module's code or values (a `func:`,
    `class:`, `const:`, `default:`, `schema:`, `partial:` or `loader:` entry, its loaders'
    included, which the stage's output keys `outputs` place; not an `ext:` by-name entry), or
    when it imported the module while it ran (`imported`). A module another stage on this worker
    used is not this stage's concern.

    Edited: this process holds a record for the module (path and content) that differs from
    the coordinator's, so the stage ran code its fingerprint does not describe. A different file
    for the same name (a new package shadowing a module) differs too. Unreadable: either side has
    no source it can trust for the module, so no one can tell which code ran; the reason is logged
    once per process.

    The coordinator's records are the ones the worker started with, or `coordinator_digests` when
    the stage carries them. When neither matches `coordinator_token`, nothing can be compared, so
    every used module this process recorded counts as edited. A process that never got the
    coordinator's records is the coordinator itself, which has no other process's record to
    compare against: only unreadable modules count there.
    """
    known = set(_by_module)
    expected: dict[str, str] | None = None
    records_stale = False
    if _coordinator is not None:
        started_with, start_records = _coordinator
        if coordinator_digests is not None:
            expected = dict(coordinator_digests)
        elif started_with == coordinator_token:
            expected = start_records
        else:
            expected = {}
            records_stale = True
        known.update(expected)
    used = _manifest_modules(manifest, outputs, known)
    used.update(name for name in imported if name in known)
    edited = list[str]()
    unreadable = list[str]()
    for name in sorted(used):
        own = _by_module.get(name)
        if expected is None:
            if own is not None and own.digest is None:
                unreadable.append(name)
                _warn_unreadable(name, own.reason)
            continue
        wanted = expected.get(name)
        # A direct executor can receive a preloaded test or library function without discovery
        # ever sending a module record to its workers. It has no coordinator snapshot to compare;
        # do not turn that legacy programmatic path into a permanent rerun. A normal discovery
        # records every user module, unreadable included, so `wanted` is present there.
        if wanted is None:
            if records_stale and own is not None:
                edited.append(name)
            continue
        if own is not None and own.digest is None:
            unreadable.append(name)
            _warn_unreadable(name, own.reason)
        elif _record_is_unreadable(wanted):
            unreadable.append(name)
            _warn_unreadable(name, _record_fields(wanted)[2])
        elif own is not None and _record_text(own) != wanted:
            edited.append(name)
    return edited, unreadable


def check_worker_imports(manifest: Mapping[str, str], outputs: Collection[str]) -> None:
    """Refuse the stage when a module its manifest names (`fingerprint.by_name_modules`, which the
    stage's output keys `outputs` place), which the program that runs Pivot held before the
    import session started, is not the module its worker would import (`fingerprint.refuse`:
    inside `fingerprint.stage_fingerprint_scope`, the refusal is reported with the stage's other
    refusals).

    A worker imports by name each module that discovery did not register by value, with the
    `sys.path` loky gives it (`worker_path`), where an import session puts the project root first.
    A program that runs Pivot in its own process (a notebook, a script, a test) may hold a module
    of that name loaded from another file, which `import` in `pipeline.py` returns from
    `sys.modules`: the stage would be fingerprinted from that module while its worker runs the
    other one. That is a soundness risk, so it is an error.

    The check is a cheap prediction (`worker_origin`), then, only for a module the prediction
    places elsewhere, a confirmation in a new interpreter started as a worker starts (`_confirm`),
    which sees what `site`, a `sitecustomize` or a `.pth` file imports at startup. It refuses only
    when that interpreter also places the module elsewhere. The first confirmation of a session
    (for one `sys.path` and working directory) also confirms every other held module the
    prediction places elsewhere (`_held_suspects`), so the stages of a session start one
    interpreter, not one each. A module nothing would find, or whose finder raised, is left
    alone: the worker's import fails loudly. A module the session imported itself resolved on the
    worker's `sys.path`; one replaced in `sys.modules` during the session is not the program's any
    more. The program's `__main__` is never compared: a worker gets its functions by value.
    """
    held_modules = _held
    by_value = cloudpickle.list_registry_pickle_by_value()
    suspects = dict[str, import_origin.Origin]()
    for name in sorted(fingerprint.by_name_modules(manifest, outputs)):
        if (held := _suspect_origin(name, held_modules, by_value)) is not None:
            suspects[name] = held
    if not suspects:
        return
    to_confirm = suspects
    session_key = (tuple(sys.path), os.getcwd())
    if session_key not in _confirmed_held:
        _confirmed_held.add(session_key)
        to_confirm = {**_held_suspects(held_modules, by_value), **suspects}
    confirmed, failure = _confirm(sorted(to_confirm))
    problems = list[str]()
    for name, held in suspects.items():
        if failure is None:
            worker = confirmed[name]
            if worker is None or worker[0] == "unknown" or worker == held:
                continue
        else:
            worker = worker_origin(name)
            assert worker is not None
        problems.append(
            f"module '{name}' is {import_origin.describe(held)} in this process, but a worker "
            + f"would import {import_origin.describe(worker)}"
        )
    if not problems:
        return
    checked = (
        "Pivot started an interpreter as it starts a worker to confirm this"
        if failure is None
        else f"Pivot could not start an interpreter to confirm this ({failure})"
    )
    fingerprint.refuse(
        "; ".join(problems)
        + f". The stage would run code its fingerprint does not describe ({checked}). Fix: "
        + "rename one of the two modules; or, when this program imported its own module of that "
        + "name before it ran Pivot, run Pivot in a new process (the `pivot` command)."
    )


def _suspect_origin(
    name: str, held_modules: Mapping[str, types.ModuleType], by_value: set[str]
) -> import_origin.Origin | None:
    """The origin of held module `name` when the prediction places the module a worker imports
    elsewhere; None when the module is not compared, or a worker would import the same one."""
    module = sys.modules.get(name)
    if (
        name == "__main__"
        or module is None
        or held_modules.get(name) is not module
        or pickled_by_value(name, by_value)
    ):
        return None
    held = import_origin.of_module(module)
    return None if worker_origin(name) in (None, held) else held


def _held_suspects(
    held_modules: Mapping[str, types.ModuleType], by_value: set[str]
) -> dict[str, import_origin.Origin]:
    """Every held module the prediction places elsewhere (`_suspect_origin`), by name: what one
    confirmation checks for every stage of a session. A submodule of a top-level module the
    prediction places where it is resolves in the same directories, so only the submodules of a
    suspect top-level module, or of one the program does not hold, are predicted. This only
    prepares the confirmations the stages' own checks read, so a module whose origin cannot be
    read is left to them."""
    by_top = dict[str, list[str]]()
    for name in held_modules:
        by_top.setdefault(name.partition(".")[0], []).append(name)
    suspects = dict[str, import_origin.Origin]()
    for top, names in by_top.items():
        try:
            if top in held_modules and _suspect_origin(top, held_modules, by_value) is None:
                continue
            for name in names:
                if (held := _suspect_origin(name, held_modules, by_value)) is not None:
                    suspects[name] = held
        except Exception:  # noqa: BLE001 - a module's own attributes can raise; see above
            logger.debug("Cannot predict held module %s", top, exc_info=True)
    return suspects


def pickled_by_value(name: str, registry: set[str]) -> bool:
    """Whether cloudpickle sends module `name` by value: it or one of its packages is in
    `registry` (`cloudpickle.list_registry_pickle_by_value()`), as
    `cloudpickle.cloudpickle._is_registered_pickle_by_value` decides."""
    parts = name.split(".")
    return any(".".join(parts[:index]) in registry for index in range(1, len(parts) + 1))


def worker_path() -> list[str]:
    """The `sys.path` a new worker searches: this process's, `""` replaced by the directory this
    process started in (`loky.backend.spawn.get_preparation_data`), a relative entry joined to
    the working directory, which loky gives the worker (a `FileFinder` makes its entry absolute
    when it is created), and without the entries that are not `str`, which `PathFinder` skips."""
    # Typeshed does not declare `ORIGINAL_DIR`; loky reads the same attribute.
    start_dir = cast("str", vars(multiprocessing.process)["ORIGINAL_DIR"])
    cwd = os.getcwd()
    # Typed `list[str]`, but a program can put any object in `sys.path` (a `pathlib.Path`).
    entries = cast("Iterable[object]", sys.path)
    return [os.path.join(cwd, entry or start_dir) for entry in entries if isinstance(entry, str)]


def worker_origin(name: str) -> import_origin.Origin | None:
    """Where a worker would import module `name` from (`worker_spec`)."""
    return worker_spec(name).origin


def worker_spec(name: str) -> WorkerSpec:
    """What a worker would import for module `name` and from which file, predicted in this
    process without importing it (`import_origin.find_spec` on `worker_path()`), found once per
    name, `sys.path` and working directory. A worker started earlier from a warm pool keeps the
    `sys.path` and working directory it started with."""
    key = (name, tuple(sys.path), os.getcwd())
    if key in _worker_specs:
        return _worker_specs[key]
    found = WorkerSpec(None, None)
    try:
        spec = import_origin.find_spec(name, worker_path())
    except Exception as exc:  # noqa: BLE001 - a finder's error leaves the origin unknown
        found = WorkerSpec(("unknown", f"{type(exc).__name__}: {exc}"), None)
    else:
        if spec is not None:
            found = WorkerSpec(import_origin.of_spec(spec), import_origin.file_of_spec(spec))
    _worker_specs[key] = found
    return found


# A new interpreter started as a loky worker starts (`python -m loky.backend.popen_loky_posix`,
# with this process's environment and working directory): it imports what that module imports
# before `prepare()` gives it the worker's `sys.path`, then reports from `import_origin`, loaded
# by its file so that nothing of pivot's is imported. The report goes to the file descriptor in
# `sys.argv[2]`, since `site`, a `sitecustomize` or a `.pth` file may write to stdout.
_CONFIRM_PROGRAM = """\
import sys
import argparse, loky.backend.popen_loky_posix
import importlib.util
spec = importlib.util.spec_from_file_location("_pivot_import_origin", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.report_worker_origins(int(sys.argv[2]))
"""
_CONFIRM_TIMEOUT_S = 120


def _confirm(
    names: list[str],
) -> tuple[dict[str, import_origin.Origin | None], str | None]:
    """What an interpreter started as a worker starts reports for each of `names`
    (`import_origin.report_worker_origins`), and None; or no results and why it could not run."""
    path = worker_path()
    cwd = os.getcwd()
    results = dict[str, import_origin.Origin | None]()
    missing = list[str]()
    for name in names:
        key = (name, tuple(path), cwd)
        if key in _confirmed:
            results[name] = _confirmed[key]
        else:
            missing.append(name)
    if not missing:
        return results, None
    payload = "\0".join([str(len(missing)), *missing, *path])
    with tempfile.TemporaryFile() as report:
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _CONFIRM_PROGRAM,
                    import_origin.__file__,
                    str(report.fileno()),
                ],
                input=os.fsencode(payload),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(report.fileno(),),
                timeout=_CONFIRM_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {}, f"{type(exc).__name__}: {exc}"
        if proc.returncode != 0:
            lines = proc.stderr.decode(errors="replace").strip().splitlines()
            return {}, f"exit {proc.returncode}: {lines[-1] if lines else 'no output'}"
        report.seek(0)
        text = report.read()
    try:
        reported = cast("dict[str, import_origin.Origin | None]", ast.literal_eval(text.decode()))
    except (ValueError, SyntaxError, UnicodeDecodeError) as exc:
        return {}, f"unreadable report: {exc}"
    for name in missing:
        results[name] = _confirmed[(name, tuple(path), cwd)] = reported.get(name)
    return results, None


def refuse_hidden_dependencies(
    root: pathlib.Path | None,
    loader_modules: Collection[str],
    children: Mapping[str, ChildModules],
) -> None:
    """Refuse top-level project or cwd modules that would hide a child's library imports."""
    if getattr(multiprocessing.process.current_process(), "_inheriting", False):
        raise RuntimeError(
            "An attempt has been made to start Pivot's child processes before the current "
            + "process has finished its bootstrapping phase. Use the proper idiom in the main "
            + "module: if __name__ == '__main__':"
        )

    root = None if root is None else root.resolve()
    cwd = pathlib.Path.cwd().resolve()
    folders = dict.fromkeys([cwd] if root is None else [root, cwd])
    candidates = [candidate for folder in folders for candidate in _child_candidates(folder)]
    worker = worker_path()
    worker_folders = {pathlib.Path(entry).resolve() for entry in worker}
    # Remove these entries, not descendants: an installed .venv under the root stays.
    path = [entry for entry in worker if pathlib.Path(entry).resolve() not in folders]
    suspects = list[tuple[_ChildCandidate, import_origin.Origin]]()
    for candidate in candidates:
        try:
            spec = import_origin.find_spec(candidate.module, path)
        except Exception:
            # A finder failing to locate a library does not establish that this name hides one.
            continue
        if spec is not None:
            origin = import_origin.of_spec(spec)
            if origin[0] not in ("built-in", "frozen"):
                suspects.append((candidate, origin))
    if not suspects:
        return

    # Each kind of child's environment, as its launcher gives it, read once and kept in memory
    # only: its probe starts in it, its start folders read it and its kept names are keyed by it.
    environments, read_failure = _child_environments(children)
    if read_failure is not None:
        raise _hidden_dependency_error(
            root,
            suspects,
            "Pivot could not read the environment a child process inherits "
            + f"({read_failure}), so it refuses each one. ",
        )
    child_environments = {name: environments[child.environment] for name, child in children.items()}
    environment_keys = {
        source: tuple(sorted(environment.items())) for source, environment in environments.items()
    }
    context = _ProbeContext(
        main=_main_preparation() if any(child.runs_main for child in children.values()) else {},
        replay_path=_replay_path(path, worker),
        argv=tuple(sys.argv),
        flags=tuple(_launcher_flags()),
    )
    modules = frozenset(loader_modules)
    keys: dict[str, _ChildKey] = {
        name: _ChildKey(
            name=name,
            child=child,
            path=tuple(path),
            cwd=os.getcwd(),
            environment=environment_keys[child.environment],
            main=(
                _MainKey(
                    repr(sorted(context.main.items())), context.argv, tuple(context.replay_path)
                )
                if child.runs_main
                else None
            ),
            flags=context.flags if child.launcher_flags else (),
            loader_modules=modules if child.loaders else frozenset(),
        )
        for name, child in children.items()
    }
    known = dict[str, ChildNames]()
    for name, key in keys.items():
        kept = _child_names.get(key)
        if kept is None:
            continue
        if kept.inputs is not None and _inputs_unchanged(kept.inputs, context.replay_path):
            known[name] = kept
        else:
            _ = _child_names.pop(key, None)
    missing = {name: child for name, child in children.items() if name not in known}
    reason = None
    if missing:
        probed, reason = _probe_children(missing, path, modules, child_environments, context)
        known.update(probed)
        for name, names in probed.items():
            if names.inputs is not None:
                _child_names[keys[name]] = names
    if reason is not None:
        refused = suspects
    else:
        # Each child's start names count only in the folders its own start path holds.
        start_folders = {
            name: _start_folders(children[name], cwd, child_environments[name]) for name in known
        }
        refused = [
            (candidate, origin)
            for candidate, origin in suspects
            if any(
                (candidate.module in names.start and candidate.folder in start_folders[name])
                or (candidate.module in names.other and candidate.folder in worker_folders)
                for name, names in known.items()
            )
        ]
    if not refused:
        return
    failure = (
        "Pivot could not start an interpreter to confirm which of them a child process imports "
        + f"({reason}), so it refuses each one. "
        if reason is not None
        else ""
    )
    raise _hidden_dependency_error(root, refused, failure)


def _hidden_dependency_error(
    root: pathlib.Path | None,
    refused: Iterable[tuple[_ChildCandidate, import_origin.Origin]],
    failure: str,
) -> exceptions.HiddenDependencyError:
    """The one error that names each refused file or folder and the module it hides, with
    `failure`, why Pivot refuses every suspect, when it does."""
    items = list[str]()
    for candidate, origin in refused:
        entry = candidate.entry
        shown = (
            str(entry.relative_to(root))
            if root is not None and entry.is_relative_to(root)
            else str(entry)
        )
        if candidate.package:
            shown += "/"
        items.append(
            f"{shown} would replace module '{candidate.module}' ({import_origin.describe(origin)})"
        )
    return exceptions.HiddenDependencyError(
        "Pivot's child processes would import these files or folders of the project in place "
        + f"of the modules they hide: {'; '.join(sorted(items))}. A child process starts with "
        + "the working directory or the project folder first on its import path. "
        + f"{failure}Rename each of these files or folders."
    )


def _child_environments(
    children: Mapping[str, ChildModules],
) -> tuple[dict[ChildEnvironment, dict[str, str]], str | None]:
    """The environment each launcher of `children` gives its child, read once for each source:
    `os.environ` for `PYTHON`, the C environment for `NATIVE` (`_native_environment`); or no
    environment and why the read of the C environment failed."""
    sources = {child.environment for child in children.values()}
    environments = dict[ChildEnvironment, dict[str, str]]()
    if ChildEnvironment.PYTHON in sources:
        environments[ChildEnvironment.PYTHON] = dict(os.environ)
    if ChildEnvironment.NATIVE in sources:
        native, failure = _native_environment()
        if native is None:
            return {}, failure
        environments[ChildEnvironment.NATIVE] = native
    return environments, None


def _native_environment() -> tuple[dict[str, str] | None, str | None]:
    """A copy of this process's C environment, or None and why it could not be read, in words
    that hold no value of it. On CPython 3.13 a new instance of the built-in `posix` module
    reads the C environment as it starts (`convertenviron`); it is never put in `sys.modules`,
    and `os.environ` is left as it is. The test holds Pivot's `requires-python` to that Python
    (`test_the_c_environment_reader_is_pinned_to_the_python_pivot_supports`). Native
    bytes are decoded once with `os.fsdecode`: on POSIX, `subprocess` encodes them back with
    `os.fsencode`, preserving undecodable bytes through surrogateescape."""
    # Read at run time, not narrowed by the type checker's Python version.
    if sys.implementation.name != "cpython" or sys.implementation.version[:2] != (3, 13):
        return None, "Pivot reads it on CPython 3.13 only"
    loaded = sys.modules.get("posix")
    try:
        spec = importlib.machinery.BuiltinImporter.find_spec("posix")
        if spec is None or spec.loader is None:
            return None, "there is no built-in posix module"
        fresh = importlib.util.module_from_spec(spec)
        # The instance this process holds keeps the environment read when Python started.
        if fresh is loaded:
            return None, "the built-in posix module gave back the instance this process holds"
        spec.loader.exec_module(fresh)
    except Exception as error:
        return None, f"{type(error).__name__} as a new posix module started"
    environ = vars(fresh).get("environ")
    if loaded is not None and environ is vars(loaded).get("environ"):
        return None, "a new posix module held the environment mapping this process holds"
    if not isinstance(environ, dict):
        return None, "a new posix module held no environment mapping"
    entries = cast("dict[object, object]", environ)
    if not all(
        isinstance(key, bytes) and isinstance(value, bytes) for key, value in entries.items()
    ):
        return None, "a new posix module held an environment that is not bytes"
    return {
        os.fsdecode(key): os.fsdecode(value)
        for key, value in cast("dict[bytes, bytes]", entries).items()
    }, None


def _child_candidates(folder: pathlib.Path) -> list[_ChildCandidate]:
    """List one folder once, retaining only top-level files and regular packages Python imports."""
    suffixes = importlib.machinery.all_suffixes()
    candidates = list[_ChildCandidate]()
    try:
        with os.scandir(folder) as listing:
            for entry in listing:
                name = entry.name
                module = inspect.getmodulename(name)
                if module and "." not in module and os.path.isfile(entry.path):
                    candidates.append(
                        _ChildCandidate(folder, pathlib.Path(entry.path), module, False)
                    )
                elif (
                    "." not in name
                    and os.path.isdir(entry.path)
                    and any(
                        os.path.isfile(os.path.join(entry.path, f"__init__{suffix}"))
                        for suffix in suffixes
                    )
                ):
                    candidates.append(_ChildCandidate(folder, pathlib.Path(entry.path), name, True))
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        return []
    return candidates


def _main_preparation() -> dict[str, str]:
    """Only the main-module replay selected by multiprocessing for a spawned child."""
    preparation = multiprocessing.spawn.get_preparation_data("probe")
    return {
        key: cast("str", preparation[key])
        for key in ("init_main_from_name", "init_main_from_path")
        if key in preparation
    }


def _replay_path(path: list[str], worker: list[str]) -> list[str]:
    """Append main's own folders to the probe's path to find main and its project helpers."""
    kept = set(path)
    return [*path, *(entry for entry in worker if entry not in kept)]


def _launcher_flags() -> list[str]:
    """The interpreter flags `multiprocessing`'s launchers give each child they start: the
    output-queue manager and both resource trackers. loky's worker launcher passes none."""
    # Typeshed does not declare the function the launchers call; read it as they do.
    flags = cast(
        "Callable[[], list[str]]", vars(multiprocessing.util)["_args_from_interpreter_flags"]
    )
    return flags()


def _start_folders(
    child: ChildModules, cwd: pathlib.Path, environment: Mapping[str, str]
) -> set[pathlib.Path]:
    """The folders ahead of the libraries on the path a child of this kind starts with: the
    working directory, unless the child starts in safe-path mode, and `PYTHONPATH`'s entries,
    unless it ignores the environment. A launcher that passes this interpreter's flags passes
    those modes (`-P`, `-E`, `-I`); a child that does not ignore the environment also reads
    `PYTHONSAFEPATH` and `PYTHONPATH` from `environment`, the one its launcher gives it."""
    reads_environment = not (child.launcher_flags and sys.flags.ignore_environment)
    safe_path = (child.launcher_flags and bool(sys.flags.safe_path)) or (
        reads_environment and bool(environment.get("PYTHONSAFEPATH"))
    )
    folders = set[pathlib.Path]() if safe_path else {cwd}
    pythonpath = environment.get("PYTHONPATH", "") if reads_environment else ""
    if pythonpath:
        # CPython reads an empty entry of a set PYTHONPATH as the working directory, even in
        # safe-path mode; a wholly empty PYTHONPATH adds no folder.
        folders.update((cwd / entry).resolve() for entry in pythonpath.split(os.pathsep))
    return folders


def _main_replay(main: Mapping[str, str], path: list[str]) -> tuple[tuple[str, str], ...] | None:
    """The source a manager replays as `__mp_main__` with `main`, as
    `multiprocessing.spawn.prepare` chooses it: `((name, file),)`, with the module name an import
    finds it by on `path` (empty for a script named by its path); `()` when it replays none; or
    None when Pivot cannot locate a file a path-based loader runs. The bytecode file that run
    reads is the probe's to report (`_replay_inputs`)."""
    name = main.get("init_main_from_name")
    if name is not None:
        if name == "__main__" or name.endswith(".__main__"):
            return ()
        try:
            spec = import_origin.find_spec(name, path)
        except Exception:
            # A finder that raises leaves the replay unknown: its names are never kept.
            return None
        if spec is None or type(spec.loader).__name__ not in _PATH_LOADERS:
            return None
        file = import_origin.file_of_spec(spec)
        return None if file is None else ((name, file),)
    file = main.get("init_main_from_path")
    if file is None:
        return ()
    return (("", os.path.join(file, "__main__.py") if os.path.isdir(file) else file),)


def _library_module(module: _ProbedModule) -> bool | None:
    """Whether a probe's module is a library's (`fingerprint.is_library_file`; for a namespace
    package, every directory a library path), or None when no path-based loader loaded it from
    a file or its file cannot be resolved."""
    try:
        if module.loader == "NamespaceLoader":
            return all(
                fingerprint.is_library_path(pathlib.Path(directory).resolve())
                for directory in module.locations
            )
        if module.file and module.loader in _PATH_LOADERS:
            return fingerprint.is_library_file(module.file)
    except OSError:
        return None
    return None


def _replay_inputs(
    report: _ProbeReport, child: ChildModules, context: _ProbeContext
) -> tuple[_ReplayInput, ...] | None:
    """What the names `report` measured depend on besides their cache key: the main source a
    manager replays and each module the probe held that is no library's, each with the bytecode
    file its import reads, to check again on the replay path before the names are reused.
    Library sources are not checked. None when one cannot be checked: a module outside every
    library that no path-based loader loaded from a file, or a file or bytecode file changed,
    written or removed since the probe started, whose bytes the probe may not have run."""
    sources = list[tuple[str, str, str]]()
    by_name = {module.name: module for module in report.modules}
    if child.runs_main:
        replay = _main_replay(context.main, context.replay_path)
        if replay is None:
            return None
        # The bytecode file main's run read is the one the probe reports for `__mp_main__`,
        # chosen by the probe's own optimization and pycache prefix; a script has none. Without
        # that run, `__mp_main__` is `multiprocessing`'s alias of this probe's own `__main__`,
        # a record with no file, which names no main.
        if replay:
            replayed = by_name.get("__mp_main__")
            if replayed is None or not replayed.file:
                return None
            for name, file in replay:
                sources.append((name, file, replayed.cached))
    inputs = list[_ReplayInput]()
    for module in report.modules:
        if module.name == "__mp_main__":
            continue
        if not (module.file or module.loader or module.locations):
            # A module object made in place, with no spec, file or package path (Cython's
            # `cython_runtime`), was loaded from no source.
            continue
        library = _library_module(module)
        if library is None:
            # A module made without a file (`six.moves`) is its top-level package's.
            top = by_name.get(module.name.partition(".")[0])
            if top is None or top is module or not _library_module(top):
                return None
        elif library:
            continue
        elif module.loader == "NamespaceLoader":
            inputs.append(
                _ReplayInput(module.name, "", _namespace_text(module.locations), "", None)
            )
        else:
            sources.append((module.name, module.file, module.cached))
    for name, file, cached in sources:
        try:
            if fingerprint.is_library_file(file):
                continue
        except OSError:
            return None
        resolved = os.path.realpath(file)
        # Read before the change time: a file unchanged since before the probe started holds
        # the bytes the probe ran.
        digest = _file_digest(resolved)
        if digest is None or not _unchanged_since(resolved, report.started_ns):
            return None
        bytecode = os.path.realpath(cached) if cached else ""
        if bytecode == resolved:
            bytecode = ""
        # The bytecode file the import reads, or its absence, held the same way: one written,
        # replaced or removed while the probe ran leaves the code the probe ran unknown.
        bytecode_digest = _file_digest(bytecode) if bytecode else None
        if bytecode and not _unchanged_since(bytecode, report.started_ns):
            return None
        inputs.append(_ReplayInput(name, resolved, digest, bytecode, bytecode_digest))
    return tuple(inputs)


def _unchanged_since(path: str, started_ns: int) -> bool:
    """Whether `path` has not changed since before a probe that started at `started_ns`: its
    change time is older or, when it is absent, that of the nearest folder above it that
    exists, which the removal of an entry changes."""
    while True:
        try:
            return os.stat(path).st_ctime_ns < started_ns - _CHANGE_TIME_SLACK_NS
        except FileNotFoundError:
            parent = os.path.dirname(path)
            if parent == path:
                return False
            path = parent
        except OSError:
            return False


def _inputs_unchanged(inputs: tuple[_ReplayInput, ...], path: list[str]) -> bool:
    """Whether each input of kept names is as its probe found it: an import of its module on
    `path` still finds that file, or that namespace package's directories, and the file and its
    bytecode file still hold those bytes, or that bytecode file is still absent."""
    for item in inputs:
        if item.name:
            try:
                spec = import_origin.find_spec(item.name, path)
            except Exception:
                # A finder that raises cannot show the module is the one the probe ran.
                return False
            if spec is None:
                return False
            file = import_origin.file_of_spec(spec)
            if not item.file:
                # A folder that gains an `__init__` runs it: it is no namespace package then.
                if file is not None:
                    return False
                if _namespace_text(spec.submodule_search_locations or ()) != item.digest:
                    return False
                continue
            if file is None or os.path.realpath(file) != item.file:
                return False
        if _file_digest(item.file) != item.digest:
            return False
        if item.bytecode and _file_digest(item.bytecode) != item.bytecode_digest:
            return False
    return True


def _file_digest(file: str) -> str | None:
    """The xxhash64 digest of `file`'s bytes, read in bounded parts, or None when it cannot be
    read."""
    digest = xxhash.xxh64()
    try:
        with open(file, "rb") as source:
            while chunk := source.read(_DIGEST_CHUNK):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _namespace_text(directories: Iterable[str]) -> str:
    return "\0".join(sorted(os.path.realpath(directory) for directory in directories))


# The bootstrap imports only sys, already held at interpreter start. Importing report helpers
# (even json) before the snapshot would exempt real child imports or count support imports.
# Counted NUL-separated sections need no evaluation of the parent's input.
_CHILD_PROBE_PROGRAM = """\
import sys
# Kept apart first: the coordinator's main, which the manager's probe runs, may change sys.argv.
report_fd = int(sys.argv[1])
held = {name.split(".", 1)[0] for name in sys.modules}

def names():
    result = set()
    for name, module in list(sys.modules.items()):
        if name in ("__main__", "__mp_main__"):
            continue
        spec = getattr(module, "__spec__", None)
        if getattr(spec, "origin", None) in ("built-in", "frozen"):
            continue
        if isinstance(getattr(module, "__file__", None), str) or getattr(module, "__path__", None):
            result.add(name.split(".", 1)[0])
    return result

fields = iter(sys.stdin.buffer.read().decode(sys.getfilesystemencoding(), "surrogateescape").split("\\0"))
sections = []
for _ in range(6):
    sections.append([next(fields) for _ in range(int(next(fields)))])
path, replay_path, argv, start_modules, other_modules, optional_modules = sections
main = dict(zip(fields, fields))
# Before the first import that searches sys.path: the probe starts with its child's flags only,
# so until now the working directory may be on it. (A codec the decode above loads is found in
# the `encodings` package, not on sys.path.)
sys.path[:] = path
for name in start_modules:
    __import__(name)
after_start = names()
path_finder = sys.modules["_frozen_importlib_external"].PathFinder

class CleanNamespaces:
    # During main's run: a top-level name that `path` holds only as a namespace package stays
    # that package, though a folder appended for main holds a module of that name. Such a
    # project module is a suspect, measured by its library. A namespace portion appended for
    # main still joins the package, and a name `path` lacks is found in main's folders.
    # `PathFinder.find_spec` gives a namespace package's spec no loader; the import gives it one.
    @staticmethod
    def find_spec(name, target_path=None, target=None):
        if target_path is not None:
            return None
        clean = path_finder.find_spec(name, path)
        if clean is None or clean.loader is not None:
            return None
        found = path_finder.find_spec(name)
        if found is None or found.loader is None:
            return None
        return clean

if main:
    # As `multiprocessing.spawn.prepare` runs main in the manager: with the coordinator's
    # arguments, and with main's own folders on the path, after every folder of `path`.
    process = sys.modules["multiprocessing.process"].current_process()
    process._inheriting = True
    sys.argv = argv
    sys.path[:] = replay_path
    sys.meta_path.insert(sys.meta_path.index(path_finder), CleanNamespaces)
    try:
        sys.modules["multiprocessing.spawn"].prepare(main)
    finally:
        sys.meta_path.remove(CleanNamespaces)
        process._inheriting = False
        sys.path[:] = path
for name in other_modules:
    __import__(name)
for name in optional_modules:
    try:
        __import__(name)
    except ModuleNotFoundError as error:
        if error.name is None or not (name == error.name or name.startswith(error.name + ".")):
            raise
reported = {"start": sorted(after_start - held), "other": sorted(names() - after_start - held)}
# Gathered after both name sets, importing nothing, so it changes neither. `__mp_main__` is
# main as this probe ran it, with the bytecode file its own optimization and pycache prefix
# chose, or, with no main run, `multiprocessing`'s alias of `__main__`, this program, which has
# no file. `__main__`, this program or main, is left out.
modules = []
for name, module in list(sys.modules.items()):
    spec = getattr(module, "__spec__", None)
    if name == "__main__" or getattr(spec, "origin", None) in ("built-in", "frozen"):
        continue
    loader = getattr(spec, "loader", None)
    if loader is None:
        kind = ""
    elif type(loader).__module__ == "_frozen_importlib_external":
        kind = type(loader).__name__
    else:
        kind = "other"
    file = getattr(module, "__file__", None)
    cached = getattr(spec, "cached", None)
    modules.append((
        name,
        file if isinstance(file, str) else "",
        kind,
        [str(entry) for entry in getattr(spec, "submodule_search_locations", None) or ()],
        cached if isinstance(cached, str) else "",
    ))
reported["modules"] = modules
with open(report_fd, "w", encoding="utf-8") as report:
    report.write(repr(reported))
"""


def _probe_children(
    children: Mapping[str, ChildModules],
    path: list[str],
    loader_modules: Collection[str],
    environments: Mapping[str, Mapping[str, str]],
    context: _ProbeContext,
) -> tuple[dict[str, ChildNames], str | None]:
    """Measure each child's imports concurrently, each probe started in that child's
    environment (`environments`, by child name); every subprocess is waited for, even on
    failure."""
    if not children:
        return {}, None
    results = dict[str, ChildNames]()
    # Each thread supplies stdin immediately; sequential communicate(input=...) would leave
    # the other interpreters idle. subprocess.run kills and waits for its process on timeout.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(children)) as executor:
        futures = {
            name: executor.submit(
                _probe_child,
                child,
                path,
                loader_modules,
                context,
                environments[name],
            )
            for name, child in children.items()
        }
        for name, future in futures.items():
            report, reason = future.result()
            if reason is not None:
                return {}, f"{name}: {reason}"
            assert report is not None
            results[name] = ChildNames(
                report.start,
                report.other,
                _replay_inputs(report, children[name], context),
            )
    return results, None


def _probe_child(
    child: ChildModules,
    path: list[str],
    loader_modules: Collection[str],
    context: _ProbeContext,
    environment: Mapping[str, str],
) -> tuple[_ProbeReport | None, str | None]:
    sections = (
        path,
        context.replay_path if child.runs_main else (),
        context.argv if child.runs_main else (),
        child.start,
        child.other,
        (*child.optional, *(sorted(loader_modules) if child.loaders else ())),
    )
    fields = list[str]()
    for section in sections:
        fields.extend((str(len(section)), *section))
    if child.runs_main:
        for key, value in sorted(context.main.items()):
            fields.extend((key, value))
    # Exactly the flags the child's launcher gives it: main's run sees the child's own
    # `sys.flags`. The program replaces `sys.path` before it imports any module.
    command = [
        sys.executable,
        *(context.flags if child.launcher_flags else ()),
        "-c",
        _CHILD_PROBE_PROGRAM,
    ]
    started_ns = time.time_ns()
    try:
        with tempfile.TemporaryFile() as report:
            proc = subprocess.run(
                [*command, str(report.fileno())],
                input=os.fsencode("\0".join(fields)),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(report.fileno(),),
                env=environment,
                timeout=_CONFIRM_TIMEOUT_S,
                check=False,
            )
            if proc.returncode != 0:
                lines = proc.stderr.decode(errors="replace").strip().splitlines()
                return None, f"exit {proc.returncode}: {lines[-1] if lines else 'no output'}"
            report.seek(0)
            text = report.read()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    try:
        reported = cast("object", ast.literal_eval(text.decode()))
    except (ValueError, SyntaxError, UnicodeDecodeError) as exc:
        return None, f"unreadable report: {exc}"
    if not isinstance(reported, dict):
        return None, "unreadable report: expected module names and held modules"
    values = cast("dict[object, object]", reported)
    if values.keys() != {"start", "other", "modules"}:
        return None, "unreadable report: expected module names and held modules"
    for key in ("start", "other"):
        value = values[key]
        if not isinstance(value, list) or not all(
            isinstance(name, str) and name and "." not in name
            for name in cast("list[object]", value)
        ):
            return None, "unreadable report: expected lists of top-level module names"
    held = values["modules"]
    if not isinstance(held, list):
        return None, "unreadable report: expected a list of held modules"
    modules = list[_ProbedModule]()
    for entry in cast("list[object]", held):
        module = _probed_module(entry)
        if module is None:
            return None, "unreadable report: expected a list of held modules"
        modules.append(module)
    return _ProbeReport(
        frozenset(cast("list[str]", values["start"])),
        frozenset(cast("list[str]", values["other"])),
        tuple(modules),
        started_ns,
    ), None


def _probed_module(entry: object) -> _ProbedModule | None:
    """One held module of a probe's report, or None when `entry` is not one."""
    if not isinstance(entry, tuple):
        return None
    fields = cast("tuple[object, ...]", entry)
    if len(fields) != 5:
        return None
    name, file, loader, locations, cached = fields
    if not all(isinstance(text, str) for text in (name, file, loader, cached)):
        return None
    if not isinstance(locations, list):
        return None
    directories = cast("list[object]", locations)
    if not all(isinstance(directory, str) for directory in directories):
        return None
    return _ProbedModule(
        cast("str", name),
        cast("str", file),
        cast("str", loader),
        tuple(cast("list[str]", directories)),
        cast("str", cached),
    )


def _warn_unreadable(name: str, reason: str | None) -> None:
    """Log, once per process, why Pivot cannot trust an unreadable module's code."""
    if not reason or name in _warned:
        return
    _warned.add(name)
    logger.warning(
        "Pivot cannot trust the code of user module '%s', so a stage that uses it is never "
        + "reused: %s.",
        name,
        reason,
    )


def _manifest_modules(
    manifest: Mapping[str, str], outputs: Collection[str], known: set[str]
) -> set[str]:
    """The names in `known` whose code or values a manifest entry hashes: an entry whose kind is
    one of `_CODE_KINDS`, with the module named first in what follows the kind (up to a `:`).
    Each entry is read as its walk keyed it (`fingerprint.manifest_entries`, which the stage's
    output keys `outputs` place), so no dependency, output, field or stage named like a kind is
    read as one."""
    used = set[str]()
    for entry in fingerprint.manifest_entries(manifest, outputs):
        kind, colon, rest = entry.partition(":")
        if not colon or kind not in _CODE_KINDS:
            continue
        dotted = rest.partition(":")[0].split(".")
        for end in range(1, len(dotted) + 1):
            prefix = ".".join(dotted[:end])
            if prefix in known:
                used.add(prefix)
    return used


def _store(loaded: _Loaded) -> None:
    global _token
    _unseen.discard(loaded.module)
    previous = _by_module.get(loaded.module)
    if previous is not None:
        for key in (previous.filename, previous.path):
            if _by_file.get(key) is previous:
                del _by_file[key]
        if previous.filename != loaded.filename:
            entry = _line_entries.pop(previous.filename, None)
            if entry is not None and linecache.cache.get(previous.filename) is entry:
                del linecache.cache[previous.filename]
    _by_module[loaded.module] = loaded
    if loaded.data is not None:
        _by_file[loaded.filename] = loaded
        _by_file[loaded.path] = loaded
    _line_entries.pop(loaded.filename, None)
    _token = None


def _hash(data: bytes) -> str:
    return xxhash.xxh64(data).hexdigest()


def _record_text(loaded: _Loaded) -> str:
    text = f"{loaded.path}\0{loaded.digest or ''}"
    return text if loaded.reason is None else f"{text}\0{loaded.reason}"


def _record_fields(text: str) -> tuple[str, str, str]:
    """A record's resolved path, digest (empty for an unreadable module) and reason (empty unless
    the module is unreadable and Pivot recorded why)."""
    path, _, rest = text.partition("\0")
    digest, _, reason = rest.partition("\0")
    return path, digest, reason


def _record_is_unreadable(text: str) -> bool:
    return not _record_fields(text)[1]


def _module_file(module: types.ModuleType) -> str | None:
    """The file a module's code came from: its `__file__`, else its spec's origin."""
    filename = vars(module).get("__file__")
    if not isinstance(filename, str):
        filename = getattr(vars(module).get("__spec__"), "origin", None)
    return filename if isinstance(filename, str) else None


def _process_start_ns() -> int | None:
    """When this process started, in wall-clock nanoseconds, or None if the system does not say,
    or this process was forked from one that imported this module: its modules were loaded before
    it started.

    Linux gives the start in clock ticks since boot. Added to the wall-clock time of boot, the
    smaller of its value when this module was imported and now, it lands within one tick before
    the true start, unless the wall clock stepped forward between the start and the import of
    this module: then it is late by the step. psutil reads it elsewhere.
    """
    if _forked:
        return None
    if sys.platform != "linux":
        import psutil

        try:
            return int(psutil.Process().create_time() * 1_000_000_000)
        except psutil.Error:
            return None
    try:
        with open("/proc/self/stat") as stat:
            fields = stat.read().rpartition(")")[2].split()
        boot_ns = int(fields[19]) * 1_000_000_000 // os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None
    wall_at_boot = time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    return boot_ns + min(_WALL_AT_BOOT_ON_IMPORT_NS, wall_at_boot)


def _verified_source(
    module: types.ModuleType, filename: str, started: int | None
) -> tuple[bytes | None, str | None]:
    """`filename`'s bytes if they are the bytes `module` was compiled from, else None and why
    Pivot cannot show that.

    No recorder saw the module compile, so its file is read now. Those bytes are its code when
    CPython's source file loader imported it (a plain `sys.path` import), the file's change time
    is at least `_CHANGE_TIME_SLACK_NS` older than this process's start, so every import in this
    process read these bytes, and the bytecode that loader may have run instead is the code of
    these bytes (`_bytecode_reason`). A forward step of the wall clock between an edit and the
    import of this module spends that margin, less what the file system's timestamp granularity
    already takes of it, and a larger step makes the edit look older than the start.
    """
    spec = vars(module).get("__spec__")
    loader = getattr(spec, "loader", None) or vars(module).get("__loader__")
    if type(loader) is not importlib.machinery.SourceFileLoader:
        name = f"{type(loader).__module__}.{type(loader).__qualname__}"
        return None, f"its loader, {name}, is not CPython's source file loader"
    if started is None:
        return None, "pivot cannot tell when this process loaded it"
    since = started - _CHANGE_TIME_SLACK_NS
    try:
        with open(filename, "rb") as file:
            data = file.read()
            source = os.fstat(file.fileno())
        link = os.lstat(filename)
    except OSError as error:
        return None, f"its file cannot be read ({error.strerror})"
    if max(source.st_ctime_ns, link.st_ctime_ns) >= since or len(data) != source.st_size:
        return None, "its file changed after this process started"
    reason = _bytecode_reason(filename, data, source, since)
    return (data, None) if reason is None else (None, reason)


def _bytecode_reason(filename: str, data: bytes, source: os.stat_result, since: int) -> str | None:
    """Why the bytecode CPython's source file loader may have run for `filename` might not be the
    code of `data`, the file's bytes since before `since`; None when it is, or was not run.

    The loader runs the cached file when it accepts it for the source (`_bytecode_accepted`) and
    compiles the source otherwise. A cached file that has not changed since `since` is the one
    the import saw, so it must be rejected for this source or be the code of `data`. A cached
    file written since then replaced the one the import saw. CPython's import writes mtime-checked
    bytecode only after rejecting the file it found for the source, which this process saw too,
    so it then compiled the source as well; such a file must also be the code of `data`. Any other
    replacement could have followed an import that ran stale bytecode. With no cached file, and
    none removed from its directory since `since`, the import compiled the source.
    """
    try:
        cached = importlib.util.cache_from_source(filename)
    except NotImplementedError:  # this interpreter caches no bytecode
        return None
    try:
        with open(cached, "rb") as file:
            bytecode = file.read()
            changed = os.fstat(file.fileno()).st_ctime_ns >= since
    except FileNotFoundError:
        try:
            removed = os.stat(os.path.dirname(cached)).st_ctime_ns >= since
        except FileNotFoundError:
            return None
        except OSError as error:
            return f"its bytecode directory cannot be read ({error.strerror})"
        return "its bytecode directory changed after this process started" if removed else None
    except OSError as error:
        return f"its bytecode file cannot be read ({error.strerror})"
    accepted = _bytecode_accepted(bytecode, data, source)
    if not changed and not accepted:
        return None
    if accepted and (not changed or bytecode[4:8] == bytes(4)):
        # Compiling here must not repeat the module's SyntaxWarnings: its import showed them.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                compiled = compile(data, filename, "exec", dont_inherit=True)
                if marshal.loads(bytecode[16:]) == compiled:
                    return None
            except (EOFError, TypeError, ValueError, SyntaxError):
                pass
    if changed:
        return "its bytecode file changed after this process started"
    return "its cached bytecode is not the code of its file"


def _bytecode_accepted(bytecode: bytes, data: bytes, source: os.stat_result) -> bool:
    """Whether CPython's source file loader runs `bytecode` for a source file with this content
    and status rather than compiling it, as `SourceLoader.get_code` decides (PEP 552)."""
    if len(bytecode) < 16 or bytecode[:4] != importlib.util.MAGIC_NUMBER:
        return False
    flags = int.from_bytes(bytecode[4:8], "little")
    if flags == 0:
        return bytecode[8:16] == (int(source.st_mtime) & 0xFFFFFFFF).to_bytes(4, "little") + (
            source.st_size & 0xFFFFFFFF
        ).to_bytes(4, "little")
    if flags & ~0b11:
        return False
    if _imp.check_hash_based_pycs == "never" or (
        _imp.check_hash_based_pycs == "default" and not flags & 0b10
    ):
        return True
    return bytecode[8:16] == importlib.util.source_hash(data)


def _token_of(records: Mapping[str, str]) -> str:
    return _hash(json.dumps(sorted(records.items())).encode())


def _source_lines(data: bytes) -> list[str] | None:
    """Split source as `linecache.updatecache` splits a file (`tokenize.open`, universal
    newlines, a final newline added), so the text `inspect` returns is the one it would read
    from a file with this content. None if the text cannot be decoded."""
    buffer = io.BytesIO(data)
    try:
        encoding, _ = tokenize.detect_encoding(buffer.readline)
        buffer.seek(0)
        lines = io.TextIOWrapper(buffer, encoding, line_buffering=True).readlines()
    except (SyntaxError, UnicodeDecodeError, LookupError):
        return None
    if not lines:
        return ["\n"]
    if not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines
