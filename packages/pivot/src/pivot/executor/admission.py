from __future__ import annotations

import concurrent.futures
import contextlib
import enum
import errno
import importlib.machinery
import importlib.util
import inspect
import multiprocessing.process
import multiprocessing.spawn
import multiprocessing.util
import os
import pathlib
import sys
from typing import TYPE_CHECKING, NamedTuple, cast

from pivot import (
    exceptions,
    import_origin,
    loaded_source,
    view_finder,
)
from pivot import state_dir as state_dir_mod
from pivot.storage import lock

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping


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


class ChildImportKind(enum.Enum):
    """What won a child's lookup before the probe substituted any clean module."""

    CANDIDATE = "candidate"
    ALIAS = "alias"
    LIBRARY = "library"


class ChildImport(NamedTuple):
    """A selected spec's lexical origin, classification and candidate folder, if any."""

    origin: str | None
    kind: ChildImportKind
    folder: str | None


class ChildImports(NamedTuple):
    """Top-level import winners, including failed clean loads, in each of a child's two phases."""

    start: dict[str, ChildImport]
    other: dict[str, ChildImport]


class _ChildCandidate(NamedTuple):
    folder: pathlib.Path
    entry: pathlib.Path
    module: str
    package: bool


class _ProbeContext(NamedTuple):
    """Replay inputs and candidate classifications for child probes.

    A prediction supplies records of the run's earlier writes; the run supplies no changes.
    Both use `restored_load.Overlay`. Reads outside import-system loaders remain reads of the
    standing disk, an accepted difference described in `docs/concepts/caching.md`."""

    main: Mapping[str, str]
    worker_path: list[str]
    argv: tuple[str, ...]
    flags: tuple[str, ...]
    candidates: tuple[tuple[str, str, ChildImportKind], ...]
    changes: view_finder.OverlayRecords


def refuse_hidden_dependencies(
    root: pathlib.Path | None,
    loader_modules: Collection[str],
    children: Mapping[str, ChildModules],
    foresee: lock.ForeseenStores | None,
) -> None:
    """Refuse top-level project or cwd modules that would hide a child's library imports, each
    folder resolved and listed, each search path entry resolved and each module looked up as
    reads through `foresee`'s view find them (`lock.view_of`): the disk itself for the run's
    pool, or a prediction's view of the writes the run makes before its pool starts, with its
    model of the cache as the run's downloads leave it. A working directory those writes
    delete fails the check as the run's `os.getcwd()` fails (`_working_directory`). The probe
    interpreters of a prediction read the workspace through the records of its view's writes
    (`view_finder.overlay_records`), as the run's read the disk once those writes ran, except a
    file the code they run reads itself, outside the import system, which they read as the disk
    stands before the run: an accepted exception (`docs/concepts/caching.md`, "The skip
    decision"). Loaders in Python's `FileFinder` tables are checked by
    `restored_load.Overlay`: class overrides of `get_data` or `path_stats` are noted at lookup,
    even when they call `super()`; an own `get_code` is judged by whether its load reads the
    module's own file, or the bytecode Python's source loader cached of it, through the patched
    `get_data`. Python's `LazyLoader` is checked through its inner loader, and each module it
    defers is run before the probe's imports end, its load judged then. A note ends the probe
    and refuses every suspect, with the module and loader named, even if user code catches the
    first refusal, except a note startup's code makes, while site's startup runs or later on a
    thread that runs only startup's code (`restored_load.Overlay.of_startup`), which the probe
    drops, as the interpreter that confirms a worker's imports does."""
    view = lock.view_of(foresee)
    if getattr(multiprocessing.process.current_process(), "_inheriting", False):
        raise RuntimeError(
            "An attempt has been made to start Pivot's child processes before the current "
            + "process has finished its bootstrapping phase. Use the proper idiom in the main "
            + "module: if __name__ == '__main__':"
        )

    root = None if root is None else view.resolve(root)
    cwd = _working_directory(view)
    folders = dict.fromkeys([cwd] if root is None else [root, cwd])
    candidates = [candidate for folder in folders for candidate in _child_candidates(folder, view)]
    worker = loaded_source.worker_path()
    # Remove these entries, not descendants: an installed .venv under the root stays.
    path = [entry for entry in worker if view.resolve(pathlib.Path(entry)) not in folders]
    realpath = state_dir_mod.resolver(view)
    suspects = list[tuple[_ChildCandidate, import_origin.Origin]]()
    # Structurally identical aliases stay in probe scheduling: their normal imports can
    # introduce another dependency that a project module hides.
    candidate_kinds = dict[tuple[str, str], ChildImportKind]()
    for candidate in candidates:
        try:
            spec = view_finder.find_spec(candidate.module, path, foresee)
        except Exception:
            # A finder failing to locate a library does not establish that this name hides one.
            continue
        if spec is not None:
            origin = import_origin.of_spec(spec, realpath=realpath)
            if origin[0] not in ("built-in", "frozen"):
                suspects.append((candidate, origin))
                candidate_kinds[(candidate.module, str(candidate.folder))] = (
                    ChildImportKind.ALIAS
                    if _same_import_target(candidate, spec, foresee, realpath)
                    else ChildImportKind.CANDIDATE
                )
    if not suspects:
        return

    # Each kind of child's environment, as its launcher gives it, read once and kept in memory
    # only: its probe starts in that same snapshot.
    environments, read_failure = _child_environments(children)
    if read_failure is not None:
        raise _hidden_dependency_error(
            root,
            suspects,
            "Pivot could not read the environment a child process inherits "
            + f"({read_failure}), so it refuses each one. ",
        )
    child_environments = {name: environments[child.environment] for name, child in children.items()}
    with contextlib.ExitStack() as scratch:
        context = _ProbeContext(
            main=_main_preparation() if any(child.runs_main for child in children.values()) else {},
            worker_path=worker,
            argv=tuple(sys.argv),
            flags=tuple(_launcher_flags()),
            candidates=tuple(
                (name, folder, kind) for (name, folder), kind in candidate_kinds.items()
            ),
            changes=view_finder.overlay_records(foresee, scratch),
        )
        # Every child is probed at each check, and no child's names are kept for the next: they
        # depend on code that can read any file, the coordinator's main module that the manager
        # runs again and the loader modules a worker imports. The probes see this process as the
        # check finds it: a file edited, or the environment changed, after the check and before
        # Pivot starts the child is not seen. Nothing holds them still until the child starts.
        known, reason = _probe_children(
            children, path, frozenset(loader_modules), child_environments, context
        )
    if reason is not None:
        refused = suspects
    else:
        refused = list[tuple[_ChildCandidate, import_origin.Origin]]()
        for candidate, origin in suspects:
            for imports in known.values():
                for phase in imports:
                    winner = phase.get(candidate.module)
                    if (
                        winner is not None
                        and winner.kind is ChildImportKind.CANDIDATE
                        and winner.folder == str(candidate.folder)
                        and winner.origin is not None
                        and (
                            candidate.package
                            or pathlib.Path(winner.origin).name == candidate.entry.name
                        )
                    ):
                        refused.append((candidate, origin))
                        break
                else:
                    continue
                break
    if not refused:
        return
    failure = (
        "Pivot could not confirm which of them a child process imports "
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
    `os.environ` for `PYTHON`, the C environment for `NATIVE` (`_native_environment`), each as a
    worker of the run starts in it (`view_finder.worker_environment`); or no environment and why
    the read of the C environment failed."""
    sources = {child.environment for child in children.values()}
    environments = dict[ChildEnvironment, dict[str, str]]()
    if ChildEnvironment.PYTHON in sources:
        environments[ChildEnvironment.PYTHON] = view_finder.worker_environment(os.environ)
    if ChildEnvironment.NATIVE in sources:
        native, failure = _native_environment()
        if native is None:
            return {}, failure
        environments[ChildEnvironment.NATIVE] = view_finder.worker_environment(native)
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


def _child_candidates(folder: pathlib.Path, view: state_dir_mod.View) -> list[_ChildCandidate]:
    """List one folder once, as reads through `view` find it (`View.listdir`), retaining only
    top-level files and regular packages Python imports."""
    suffixes = importlib.machinery.all_suffixes()
    try:
        names = view.listdir(folder)
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        return []
    candidates = list[_ChildCandidate]()
    for name in names:
        entry = folder / name
        module = inspect.getmodulename(name)
        # An entry that cannot be read, such as a symlink loop, is neither a file nor a folder,
        # as for os.path.isfile and os.path.isdir; it hides no sibling.
        if module and "." not in module and state_dir_mod.is_file_lenient(view, entry):
            candidates.append(_ChildCandidate(folder, entry, module, False))
        elif (
            "." not in name
            and state_dir_mod.is_dir_lenient(view, entry)
            and any(
                state_dir_mod.is_file_lenient(view, entry / f"__init__{suffix}")
                for suffix in suffixes
            )
        ):
            candidates.append(_ChildCandidate(folder, entry, name, True))
    return candidates


class DeletedWorkingDirectoryError(FileNotFoundError):
    """The run's writes delete the directory from which its pool check starts."""


def _working_directory(view: state_dir_mod.View) -> pathlib.Path:
    """`pathlib.Path.cwd().resolve()` as the run reads it once the writes `view` records ran.
    Where they remove the directory this process works in, or restore an entry in its place or
    above it, the run's process works in a deleted directory, whose `os.getcwd()` fails; this
    raises the error that call raises then."""
    cwd = pathlib.Path.cwd()
    if state_dir_mod.written(view, cwd):
        raise DeletedWorkingDirectoryError(errno.ENOENT, os.strerror(errno.ENOENT))
    return view.resolve(cwd)


def _main_preparation() -> dict[str, str]:
    """Only the main-module replay selected by multiprocessing for a spawned child."""
    preparation = multiprocessing.spawn.get_preparation_data("probe")
    return {
        key: cast("str", preparation[key])
        for key in ("init_main_from_name", "init_main_from_path")
        if key in preparation
    }


def _launcher_flags() -> list[str]:
    """The interpreter flags `multiprocessing`'s launchers give each child they start: the
    output-queue manager and both resource trackers. loky's worker launcher passes none."""
    # Typeshed does not declare the function the launchers call; read it as they do.
    flags = cast(
        "Callable[[], list[str]]", vars(multiprocessing.util)["_args_from_interpreter_flags"]
    )
    return flags()


def _same_import_target(
    candidate: _ChildCandidate,
    library: importlib.machinery.ModuleSpec,
    foresee: lock.ForeseenStores | None,
    realpath: Callable[[str], str],
) -> bool:
    """Whether `candidate`'s module, found in its folder through `foresee`, is an alias of
    `library`, the spec found for its name on the check's path: the same type of loader, the one
    the run's finder makes for each, a file the run's earlier writes restore included
    (`restored_load.Overlay.located`), its origin resolved by `realpath` (the view's), and for a
    package the same submodule search locations resolved the same way. Each probe measures the
    alias's normal imports."""
    try:
        own = view_finder.path_spec(candidate.module, [str(candidate.folder)], foresee)
    except Exception:
        # A finder that raises cannot show that the folder's module is the library's.
        return False
    if own is None or type(own.loader) is not type(library.loader):
        return False
    if import_origin.file_of_spec(own) is None or import_origin.file_of_spec(library) is None:
        return False
    return import_origin.of_spec(own, realpath=realpath) == import_origin.of_spec(
        library, realpath=realpath
    ) and (_search_locations(own, realpath) == _search_locations(library, realpath))


def _search_locations(
    spec: importlib.machinery.ModuleSpec, realpath: Callable[[str], str]
) -> tuple[str, ...] | None:
    """A package's submodule search locations after `realpath`; None for a module."""
    locations = spec.submodule_search_locations
    if locations is None:
        return None
    return tuple(realpath(location) for location in locations)


# Before its snapshot of the modules held (`held`), the program imports only sys, held at
# interpreter start, and runs the site startup the child's own start runs
# (`restored_load.run_site`). Importing report helpers (even json) before the snapshot would
# exempt real child imports, or after it count support imports. Counted NUL-separated sections
# need no evaluation of the parent's input.
_CHILD_PROBE_PROGRAM = """\
import sys
# Kept apart first: the coordinator's main, which the manager's probe runs, may change sys.argv.
report_fd = int(sys.argv[1])

def run_file(name, file):
    module = type(sys)(name)
    with open(file, encoding="utf-8") as source:
        exec(compile(source.read(), file, "exec"), vars(module))
    return module

# Loaded first, by a read that imports nothing: it takes the program's own search path entry off
# the path until site's startup runs, whose imports a file there (a restored `site.py`, where
# frozen modules are off) would replace (`restored_load.run_site`).
restored_load = run_file("_pivot_restored_load", sys.argv[2])
first = restored_load.start_path_off()
restored_records = run_file("_pivot_restored_records", sys.argv[3])
path_walk = run_file("_pivot_path_walk", sys.argv[4])
restored_archive = run_file("_pivot_restored_archive", sys.argv[5])
# Selection metadata belongs to the returned spec, not its name: a lookup alone loads nothing.
# Retain the spec object so a discarded query's identity cannot be reused for a later load. Each
# selection also keeps the loader and name it was selected for, which a loading entry must match.
selections = {}
started_candidates = {}

# Every candidate record goes through here, so the first record of a name stays its phase's winner.
def start_candidate(name, spec, winner):
    started_candidates.setdefault(name, (spec, winner))

def loaded_winner(name, module):
    spec = getattr(module, "__spec__", None)
    selection = selections.get(id(spec))
    if selection is not None and selection[0] is spec:
        return selection[1]
    # Direct loaders and later meta-path finders may never call ProbeImports. Classify the
    # loaded module's own located file instead of assuming that an unobserved name is a library.
    # The file's shape decides, never the spec's search locations, which the module's own code
    # can change (six sets them): a candidate is `name` plus an import suffix, or a folder `name`
    # holding `__init__` plus one, in a candidate folder.
    origin = getattr(spec, "origin", None)
    if name in candidates and getattr(spec, "has_location", False) and isinstance(origin, str):
        folder, tail = path_split(origin)
        physical = any(tail == name + suffix for suffix in suffixes)
        if not physical and tail in init_files:
            folder, tail = path_split(folder)
            physical = tail == name
        if physical:
            try:
                status = path_os.stat(folder or ("/" if origin.startswith("/") else "."))
            except OSError:
                pass
            else:
                candidate = candidates[name].get((status.st_dev, status.st_ino))
                if candidate is not None:
                    folder, kind = candidate
                    return (origin, kind, folder)
    return (origin, "library", None)

def names():
    result = {}
    for name, module in list(sys.modules.items()):
        if name in ("__main__", "__mp_main__"):
            continue
        spec = getattr(module, "__spec__", None)
        if getattr(spec, "origin", None) in ("built-in", "frozen"):
            continue
        top = name.split(".", 1)[0]
        if top in result:
            continue
        if isinstance(getattr(module, "__file__", None), str) or getattr(module, "__path__", None):
            top_module = sys.modules.get(top)
            result[top] = (
                top_module, getattr(top_module, "__spec__", None), loaded_winner(top, top_module)
            )
    # Failed clean loads leave no module in sys.modules, but their selected candidates count.
    # Keep the load's spec as its identity when there is no held module to compare across phases.
    for name, (spec, winner) in started_candidates.items():
        module = sys.modules.get(name)
        result[name] = (module, getattr(module, "__spec__", spec), winner)
    return result

fields = iter(
    sys.stdin.buffer.read()
    .decode(sys.getfilesystemencoding(), "surrogateescape")
    .split("\\0")
)
sections = []
for _ in range(13):
    sections.append([next(fields) for _ in range(int(next(fields)))])
(
    path,
    worker_path,
    argv,
    start_modules,
    other_modules,
    optional_modules,
    loader_modules,
    candidate_names,
    candidate_folders,
    candidate_kinds,
    runs_site,
    report_due,
    pythonpath,
) = sections
# Started without `PYTHONPATH`, so its own start read no directory it names, as the confirming
# interpreter is (`import_origin.started_environment`).
added = restored_load.pythonpath_back(pythonpath)

def refuse_unmodelled(why):
    # A class note stops the probe before its loader runs; a note on a loader's own get_code
    # comes once that load ran (`restored_load.Overlay.run_deferred` runs a deferred one). The
    # held note is checked again after the imports because user code can catch SystemExit.
    raise SystemExit(why)

external = sys.modules["_frozen_importlib_external"]

def unheld(name):
    # Made apart from `sys.modules`, so the imports the probe measures do not find it held.
    machinery = sys.modules["_imp"]
    if name in sys.builtin_module_names:
        module = machinery.create_builtin(sys.modules["_frozen_importlib"].ModuleSpec(name, None))
        machinery.exec_builtin(module)
        return module
    loaders = (external.ExtensionFileLoader, external.EXTENSION_SUFFIXES)
    for entry in sys.path:
        spec = external.FileFinder(entry, loaders).find_spec(name)
        if spec is not None:
            module = machinery.create_dynamic(spec)
            machinery.exec_dynamic(module)
            return module
    raise ImportError(name)

select = unheld("select")
clock = unheld("time")

# This child's own asks for an object's bytes wait for Pivot's answer no later than its report
# is due, as the confirming interpreter's do (`import_origin.deadline_fields`).
def readable(fd):
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    return bool(poller.poll(max(0.0, float(report_due[0]) - clock.monotonic()) * 1000))

# The run supplies no changes; predictions supply records of its earlier writes. A note
# startup's code makes is no note here (`restored_load.Overlay.of_startup`), as in the
# confirming interpreter, so the two children answer one startup alike.
backend = restored_records.RecordsBackend.read(fields, path_walk)
backend.bound_asks(readable)
overlay = restored_load.Overlay(
    backend, path_walk, archive=restored_archive, noted=refuse_unmodelled
)
main = dict(zip(fields, fields))
path_finder = external.PathFinder
# Started with `-S`, the child runs the site startup its launcher's start runs, through the run's
# earlier writes, so the modules startup imports are the ones a child started after them holds.
if runs_site:
    # The child this models starts without `-S`; code it runs, the coordinator's main among it,
    # may read its arguments.
    sys.orig_argv.remove("-S")
    restored_load.run_site(overlay, path_finder, first, added)
else:
    restored_load.start_path_back(first, added)
start_path = list(sys.path)
held = {name.split(".", 1)[0] for name in sys.modules}
sys.path[:] = path
# PathFinder's built-in filesystem module needs no helper imports that would affect measurement.
path_os = external._os
path_split = external._path_split
# The suffixes of the files Python's path finder imports, as `importlib.machinery.all_suffixes()`.
suffixes = external.SOURCE_SUFFIXES + external.BYTECODE_SUFFIXES + external.EXTENSION_SUFFIXES
init_files = {"__init__" + suffix for suffix in suffixes}
candidates = {}
for name, folder, kind in zip(candidate_names, candidate_folders, candidate_kinds):
    status = path_os.stat(folder)
    candidates.setdefault(name, {})[(status.st_dev, status.st_ino)] = (folder, kind)
main_top = main.get("init_main_from_name", "").partition(".")[0]
running_main = False

# A load starts only when a caller runs a loader's create_module, exec_module or legacy
# load_module: a spec query, a method lookup or another loader method starts none. Local PY_START
# events on the Python code of a clean substitute's own entries see each call, through saved bound
# methods too, and leave the loader object, its class and every argument, result, cache write and
# exception as they are in an ordinary child. The same events on the import system's load start
# and on module creation see a selected spec before any of its loader's entries runs.
monitoring = sys.monitoring
missing = object()
opaque = object()
unbound = object()
# The source of an entry the loader instance holds, in its instance dict or a data slot.
held_by_instance = object()
function_type = type(loaded_winner)
# The type of a bound method (types.MethodType), read from a classmethod without importing types.
method_type = type(path_finder.find_spec)
# Read class metadata through type's own descriptors so no metaclass or __dict__ property runs.
class_mro = type.__dict__["__mro__"].__get__
class_namespace = type.__dict__["__dict__"].__get__
class_dictoffset = type.__dict__["__dictoffset__"].__get__
class_qualname = type.__dict__["__qualname__"].__get__
getset_descriptor = type(type.__dict__["__dict__"])
member_descriptor = type(type.__dict__["__dictoffset__"])
# FileLoader.load_module is a name-check wrapper whose code get_filename and others also run.
check_name_code = class_namespace(external.FileLoader)["load_module"].__code__
entry_targets = {
    "create_module": "spec",
    "exec_module": "module",
    "load_module": "fullname",
}
# Strong references keep these identities from being reused while selections name them.
observed_loaders = {}
# id(code) -> {"code": code, "bound": {id(bound): [record]}, "unbound": [record], "next_order": n}
# with each record (order, entry, cells, bound, loader, source); order spans both record lists.
entry_codes = {}
attribution_failures = []
# Not loader entries: each gets the spec whose load or module creation starts, from the import
# system or any caller of module_from_spec, also when the loader's entries have no Python code.
bootstrap = sys.modules["_frozen_importlib"]
creation_code = bootstrap.module_from_spec.__code__
load_starts = {
    id(function.__code__): function.__code__
    for function in (bootstrap._load_unlocked, bootstrap.module_from_spec)
}
legacy_load_code = bootstrap._load_backward_compatible.__code__
exec_code = bootstrap._exec.__code__
# These callers use spec.loader, so their own spec names the loader a shared binding runs for.
# Only FileLoader's name-check wrapper frames may sit between the entry and that caller.
entry_callers = {
    "create_module": (creation_code,),
    "exec_module": (bootstrap._load_unlocked.__code__, exec_code),
    "load_module": (legacy_load_code, exec_code),
}

def keys_are_exact_str(keys):
    # Native iteration runs no key __eq__; any non-exact-str key could run Python code on lookup.
    return all(type(key) is str for key in keys)

def mro_lookup(mro, name):
    # Walk namespaces in native lookup order, stopping at the first hit or any unsafe namespace.
    for owner in mro:
        namespace = class_namespace(owner)
        if not keys_are_exact_str(namespace):
            return opaque, None, False, False
        value = namespace.get(name, missing)
        if value is not missing:
            flags = descriptor_flags(value)
            if flags is None:
                return opaque, None, False, False
            has_get, is_data = flags
            return value, owner, has_get, is_data
    return missing, None, False, False

def instance_dict(loader, loader_type, owner_mro):
    # Establish the instance dict without running custom hooks or key equality. Returns None when
    # the type has no instance dict, the dict when readable with exact-str keys, or opaque.
    if class_dictoffset(loader_type) == 0:
        return None
    for owner in owner_mro:
        namespace = class_namespace(owner)
        if not keys_are_exact_str(namespace):
            return opaque
        descriptor = namespace.get("__dict__")
        if (
            type(descriptor) is getset_descriptor or type(descriptor) is member_descriptor
        ) and descriptor.__objclass__ is owner:
            try:
                own = descriptor.__get__(loader, loader_type)
            except AttributeError:
                return opaque
            if not issubclass(type(own), dict):
                return opaque
            if not keys_are_exact_str(dict.__iter__(own)):
                return opaque
            return own
    return opaque

def descriptor_flags(value):
    has_get = False
    has_data = False
    for owner in class_mro(type(value)):
        namespace = class_namespace(owner)
        if not keys_are_exact_str(namespace):
            return None
        if not has_get and "__get__" in namespace:
            has_get = True
        if not has_data and ("__set__" in namespace or "__delete__" in namespace):
            has_data = True
        if has_get and has_data:
            break
    return has_get, has_get and has_data

def entry_function(loader, entry):
    # Resolve precedence statically before letting a built-in lookup bind a known-safe entry.
    # Unknown getters and bindings needing unsafe or inaccessible storage stay outside observation.
    # The third value is the entry's source: (owner class, the raw value its namespace stores), or
    # held_by_instance when the instance holds the entry; None when there is no function.
    loader_type = type(loader)
    is_class = issubclass(loader_type, type)
    owner_mro = class_mro(loader_type)
    found, found_owner, has_get, is_data = mro_lookup(owner_mro, entry)
    if found is opaque:
        return None, unbound, None
    if is_class and not is_data:
        # A metaclass data descriptor wins; otherwise the loader class precedes its metaclass.
        own, own_owner, own_has_get, own_is_data = mro_lookup(class_mro(loader), entry)
        if own is opaque:
            return None, unbound, None
        if own is not missing:
            found, found_owner, has_get, is_data = own, own_owner, own_has_get, own_is_data
    kind = type(found)
    safe_getter = (
        not has_get
        or kind is function_type
        or kind is classmethod
        or kind is staticmethod
        or kind is method_type
        or (kind is member_descriptor and found.__objclass__ is found_owner)
    )
    if not safe_getter and (is_class or is_data):
        return None, unbound, None
    own = None
    if not is_class and not is_data:
        # Native object.__getattribute__ checks the instance dict before any non-data class entry.
        own = instance_dict(loader, loader_type, owner_mro)
        if own is opaque:
            return None, unbound, None
    # The instance holds the entry in a slot, or in its instance dict, which native lookup takes
    # before a non-data class entry: own is that readable dict only for such an instance loader.
    if kind is member_descriptor or (own is not None and dict.__contains__(own, entry)):
        source = held_by_instance
    else:
        source = (found_owner, found)
    if safe_getter:
        # Native lookup bypasses user attribute hooks and preserves slots, bound methods, and
        # classmethod receivers. Wait until binding to catch uninitialized wrappers so an instance
        # override still wins first.
        getter = type.__getattribute__ if is_class else object.__getattribute__
        try:
            found = getter(loader, entry)
        except AttributeError:  # a missing entry or unset native slot
            return None, unbound, None
        except RuntimeError:
            if (kind is classmethod or kind is staticmethod) and found.__func__ is None:
                return None, unbound, None
            raise
    else:
        # An opaque non-data getter can still be shadowed by a readable instance override.
        found = missing if own is None else dict.get(own, entry, missing)
    bound = unbound
    if type(found) is method_type:
        found, bound = found.__func__, found.__self__
    if type(found) is function_type and found.__code__ is check_name_code:
        # Observe the method it wraps, which only a load_module call reaches.
        found = found.__closure__[check_name_code.co_freevars.index("method")].cell_contents
    if type(found) is not function_type:
        return None, unbound, None
    return found, bound, source

def observe_loader(loader):
    if loader is None or observed_loaders.get(id(loader)) is loader:
        return
    observed_loaders[id(loader)] = loader
    for entry in ("create_module", "exec_module", "load_module"):
        function, bound, source = entry_function(loader, entry)
        if function is None:
            continue
        code = function.__code__
        known = entry_codes.get(id(code))
        if known is None:
            known = entry_codes[id(code)] = {
                "code": code, "bound": {}, "unbound": [], "next_order": 0
            }
            add_local(code)
        order = known["next_order"]
        known["next_order"] = order + 1
        record = (order, entry, function.__closure__ or (), bound, loader, source)
        if bound is unbound:
            known["unbound"].append(record)
        else:
            known["bound"].setdefault(id(bound), []).append(record)

def entry_argument(local, code, index, keyword=None):
    # Recover by position, *args, then protocol-named keyword-only parameter or **kwargs entry.
    if index < code.co_argcount:
        return local.get(code.co_varnames[index], missing)
    if code.co_flags & 4:  # CO_VARARGS
        rest = local.get(code.co_varnames[code.co_argcount + code.co_kwonlyargcount], ())
        if index - code.co_argcount < len(rest):
            return rest[index - code.co_argcount]
    if keyword is not None:
        kw_end = code.co_argcount + code.co_kwonlyargcount
        if keyword in code.co_varnames[code.co_argcount:kw_end]:
            return local.get(keyword, missing)
        if code.co_flags & 8:  # CO_VARKEYWORDS
            kw_index = kw_end + (1 if code.co_flags & 4 else 0)
            kwargs = local.get(code.co_varnames[kw_index])
            if issubclass(type(kwargs), dict):
                return kwargs.get(keyword, missing)
    return missing

def runs_binding(local, code, cells, bound, first):
    # The one rule for "this frame runs this binding": a receiver-bound entry needs the frame's
    # first argument to be its receiver, and functions that share one wrapper's code differ in
    # what their free variables hold.
    if bound is not unbound and first is not bound:
        return False
    for variable, cell in zip(code.co_freevars, cells):
        try:
            value = cell.cell_contents
        except ValueError:
            value = missing
        if local.get(variable, missing) is not value:
            return False
    return True

def entry_calls(frame, code):
    # The observed loaders whose entry this frame runs, each with the entry, its argument, its
    # receiver and the source its lookup took the entry from.
    known = entry_codes.get(id(code))
    if known is None or known["code"] is not code:
        return []
    local = frame.f_locals
    first = entry_argument(local, code, 0)
    bound_records = () if first is missing else known["bound"].get(id(first), ())
    unbound_records = known["unbound"]
    if not unbound_records:
        records = bound_records
    elif not bound_records:
        records = unbound_records
    else:
        # Preserve original registration order across receiver-indexed and unbound entries.
        records = sorted((*bound_records, *unbound_records), key=lambda item: item[0])
    calls = []
    for _, entry, cells, bound, loader, source in records:
        if runs_binding(local, code, cells, bound, first):
            index = 0 if bound is unbound else 1
            target = entry_argument(local, code, index, entry_targets[entry])
            calls.append((entry, loader, target, bound, source))
    return calls

def loads_ordinary_selection(frame, code, entry, spec, name, calls):
    # The call is the spec's own loader's load only if every matched record holds a shared binding
    # with the receiver that loader's lookup gives, none bound to its own loader, and, unless an
    # instance holds the entry, the same class namespace and stored object (binding-source rule).
    selection = selections.get(id(spec))
    if not (
        selection is not None
        and selection[0] is spec
        and selection[3] == name
        and selection[1][1] != "candidate"
        and selection[2] is not None
    ):
        return False
    function, bound, source = entry_function(selection[2], entry)
    if function is None or function.__code__ is not code:
        return False
    if any(
        call_bound is not bound or call_bound is call_loader
        for _, call_loader, _, call_bound, _ in calls
    ):
        return False
    # The binding-source rule; compared by identity, so no user __eq__ runs.
    if (
        source is not held_by_instance
        and all(call_source is not held_by_instance for _, _, _, _, call_source in calls)
        and any(
            call_source[0] is not source[0] or call_source[1] is not source[1]
            for _, _, _, _, call_source in calls
        )
    ):
        return False
    local = frame.f_locals
    return runs_binding(
        local, code, function.__closure__ or (), bound, entry_argument(local, code, 0)
    )

def import_system_spec(frame, entry):
    caller = frame.f_back
    while caller is not None and caller.f_code is check_name_code:
        caller = caller.f_back
    if caller is not None and any(
        caller.f_code is caller_code for caller_code in entry_callers[entry]
    ):
        return caller.f_locals.get("spec")
    return None

def fail_attribution(loader, entry, name, reason):
    owner = loader if issubclass(type(loader), type) else type(loader)
    attribution_failures.append(
        f"loading entry {class_qualname(owner)}.{entry}({name!r}) cannot be attributed to a "
        + f"selected spec: {reason}"
    )

def attribute_entry(frame, code):
    calls = entry_calls(frame, code)
    if not calls:
        return
    entry, loader, target, _, _ = calls[0]
    loaders = [call_loader for _, call_loader, _, _, _ in calls]
    if any(
        call_entry != entry or call_target is not target
        for call_entry, _, call_target, _, _ in calls
    ):
        fail_attribution(loader, entry, None, "its code runs more than one loading entry")
        return
    if target is missing:
        name = None
        spec = None
    elif entry == "create_module":
        spec = target
        name = getattr(spec, "name", None)
    elif entry == "exec_module":
        name = getattr(target, "__name__", None)
        spec = getattr(target, "__spec__", None)
    else:
        name = target
        spec = None
    if not isinstance(name, str):
        name = None
    reason = None
    if spec is not None:
        selection = selections.get(id(spec))
        if selection is None or selection[0] is not spec:
            reason = "its spec was not selected by an import"
        elif (
            selection[1][1] == "candidate"
            and selection[3] == name
            and any(selection[2] is known for known in loaders)
        ):
            start_candidate(name, spec, selection[1])
            return
        # A record not bound to its own loader (a static method, a class method of an instance
        # loader, or a bound method of another object) does not show which loader object the
        # caller used, and a record bound to its own loader shows the receiver but not whose
        # attribute the caller read; either matters only when another observed loader's record
        # matched the same call.
        elif selection[3] == name and (
            all(known is selection[2] for known in loaders)
            or (
                any(
                    call_loader is selection[2] and call_bound is call_loader
                    for _, call_loader, _, call_bound, _ in calls
                )
                and import_system_spec(frame, entry) is spec
            )
        ):
            return
        elif import_system_spec(frame, entry) is spec and loads_ordinary_selection(
            frame, code, entry, spec, name, calls
        ):
            # Another loader runs the binding its class shares on its own library or alias spec.
            return
        else:
            reason = "its spec was selected for another loader or module name"
            # Fail before first-winner handling can hide misuse of another unstarted candidate.
            if selection[1][1] == "candidate" and selection[3] not in started_candidates:
                fail_attribution(loader, entry, name, reason)
                return
    if target is missing or name is None:
        if any(
            selection[1][1] == "candidate"
            and selection[3] not in started_candidates
            and any(selection[2] is known for known in loaders)
            for selection in list(selections.values())
        ):
            reason = (
                "its target argument could not be recovered"
                if target is missing
                else "its target has no module name"
            )
            fail_attribution(loader, entry, name, reason)
        return
    if entry == "load_module" and loads_ordinary_selection(
        frame, code, entry, import_system_spec(frame, entry), name, calls
    ):
        return
    # Only a loader that served a candidate selection of this name can start it.
    served = [
        selection
        for selection in list(selections.values())
        if selection[3] == name and any(selection[2] is known for known in loaders)
    ]
    # Keep the phase's winner, including the fresh spec Python's legacy load_module shim makes
    # for the same already-started name. The mismatched unstarted-spec check above still wins.
    if name in started_candidates or all(
        selection[1][1] != "candidate" for selection in served
    ):
        return
    if entry == "load_module":
        # load_module gets only a name: the loader's selections of that name must agree.
        if len({selection[1] for selection in served}) == 1:
            start_candidate(name, served[0][0], served[0][1])
            return
        reason = "its loader served specs of this name with different winners"
    elif reason is None:
        reason = "the module has no spec" if entry == "exec_module" else "it was given no spec"
    fail_attribution(loader, entry, name, reason)

def record_load_start(frame, code):
    # Only the selected spec object itself counts: another spec here is another load, never an
    # attribution failure.
    spec = entry_argument(frame.f_locals, code, 0)
    selection = selections.get(id(spec))
    if selection is None or selection[0] is not spec or selection[1][1] != "candidate":
        return
    if code is creation_code:
        # Module creation counts only when the loader has no Python create_module to observe:
        # an observed create_module records its own call.
        loader = spec.loader
        if loader is None or entry_function(loader, "create_module")[0] is not None:
            return
    start_candidate(selection[3], spec, selection[1])

def add_local(code):
    # The overlay may share this tool: keep any event it set on the same code object.
    held = monitoring.get_local_events(tool, code)
    monitoring.set_local_events(tool, code, held | monitoring.events.PY_START)

def drop_local(code):
    held = monitoring.get_local_events(tool, code)
    monitoring.set_local_events(tool, code, held & ~monitoring.events.PY_START)

def entry_started(code, instruction_offset, frame=None):
    if frame is None:
        frame = sys._getframe(1)
    try:
        if load_starts.get(id(code)) is code:
            record_load_start(frame, code)
        else:
            attribute_entry(frame, code)
    except Exception as error:
        # A callback's exception would surface in the loader's own call: fail the probe instead.
        attribution_failures.append(
            f"loading entry {code.co_qualname} could not be attributed: {type(error).__name__}"
        )

tool = None
if "candidate" in candidate_kinds:
    # A free tool id, so a debugger, coverage tool or profiler that holds one keeps it.
    tool = next((i for i in range(6) if monitoring.get_tool(i) is None), None)
    if tool is None:
        raise SystemExit("every sys.monitoring tool id is in use, so no loading entry is observed")
    monitoring.use_tool_id(tool, "pivot admission probe")
    for code in load_starts.values():
        add_local(code)
# Both run and prediction check FileFinder loader classes and watch custom get_code loads.
overlay.install(path_finder, tool, entry_started if tool is not None else None)

def entry_lookup(name, entry):
    # The module or regular package `name` that path entry `entry` holds, or None; read through
    # the overlay, over a prediction's records, as every path finder lookup is.
    spec = path_finder.find_spec(name, [entry])
    return None if spec is None or spec.loader is None else spec

class ProbeImports:
    @staticmethod
    def find_spec(name, target_path=None, target=None):
        if target_path is not None:
            # A submodule's lookup stays the path finder's.
            return None
        if running_main and name == main_top:
            spec = path_finder.find_spec(name)
            # A later meta-path finder may supply main from an editable install.
            if spec is not None:
                selections[id(spec)] = (spec, (spec.origin, "library", None), spec.loader, name)
            return spec
        found = None
        winner = None
        kind = "library"
        if name in candidates:
            # Search in the child's actual path order. Namespace portions do not hide a later
            # regular module. Directory identity also handles relative or symlinked path entries.
            for entry in sys.path:
                if not isinstance(entry, str):
                    continue
                found = entry_lookup(name, entry)
                if found is None:
                    continue
                folder = None
                try:
                    status = path_os.stat(entry or ".")
                except OSError:
                    pass
                else:
                    candidate = candidates[name].get((status.st_dev, status.st_ino))
                    if candidate is not None:
                        folder, kind = candidate
                winner = (found.origin, kind, folder)
                break
        if winner is None:
            found = path_finder.find_spec(name)
            if found is None:
                # Later meta-path finders, editable and synthetic-module importers among them,
                # answer as the import system asks them.
                return None
            winner = (found.origin, kind, None)
        if kind == "candidate":
            # The clean module loads in the candidate's place. Where there is none, the import
            # goes on to the path finder over sys.path, which finds this winner, unselected.
            found = path_finder.find_spec(name, path)
            if found is None:
                return None
        selections[id(found)] = (found, winner, found.loader, name)
        if kind == "candidate":
            observe_loader(found.loader)
        return found

sys.meta_path.insert(sys.meta_path.index(path_finder), ProbeImports)
sys.path[:] = start_path
for name in start_modules:
    __import__(name)
after_start = names()
started_candidates.clear()
if main or other_modules or optional_modules or loader_modules:
    sys.path[:] = worker_path
if main:
    # As multiprocessing.spawn.prepare runs main in the manager, including its arguments and
    # bootstrapping mark. Ordinary imports keep the selected loader and its lexical cache path.
    process = sys.modules["multiprocessing.process"].current_process()
    process._inheriting = True
    running_main = True
    sys.argv = argv
    try:
        sys.modules["multiprocessing.spawn"].prepare(main)
    finally:
        running_main = False
        process._inheriting = False
for name in other_modules:
    __import__(name)
for name in optional_modules:
    try:
        __import__(name)
    except ImportError:
        pass
for name in loader_modules:
    __import__(name)
# A module `LazyLoader` defers runs at its first read: run each one, and those their bodies
# import, while the overlay serves their reads and their imports are measured, then take the
# report's modules before the overlay closes.
overlay.run_deferred()
imported = names()
if tool is not None:
    # Measurement ends here: nothing that runs while the report is written or at exit is a
    # child's import.
    for code in load_starts.values():
        drop_local(code)
    for known in entry_codes.values():
        drop_local(known["code"])
overlay.close()
if tool is not None:
    monitoring.free_tool_id(tool)
notes = overlay.unmodelled
if notes:
    raise SystemExit(notes[0][1])
if attribution_failures:
    # The parent refuses every suspect, with this reason, the last line of stderr.
    raise SystemExit(attribution_failures[0])
reported = {
    "start": {name: loaded[2] for name, loaded in after_start.items() if name not in held},
    "other": {},
    "platform_limits": list(restored_load.PLATFORM_LIMITS),
}
for name, (module, spec, winner) in imported.items():
    previous = after_start.get(name)
    if name in held or (
        previous is not None and previous[0] is module and previous[1] is spec
    ):
        continue
    if previous is None or previous[2] != winner:
        reported["other"][name] = winner
with open(report_fd, "w", encoding="utf-8") as report:
    report.write(repr(reported))
"""


def _probe_children(
    children: Mapping[str, ChildModules],
    path: list[str],
    loader_modules: Collection[str],
    environments: Mapping[str, Mapping[str, str]],
    context: _ProbeContext,
) -> tuple[dict[str, ChildImports], str | None]:
    """Measure each child's imports concurrently, each probe started in that child's
    environment (`environments`, by child name); every subprocess is waited for, even on
    failure."""
    if not children:
        return {}, None
    results = dict[str, ChildImports]()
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
            names, reason = future.result()
            if reason is not None:
                return {}, f"{name}: {reason}"
            assert names is not None
            results[name] = names
    return results, None


def _probe_child(
    child: ChildModules,
    path: list[str],
    loader_modules: Collection[str],
    context: _ProbeContext,
    environment: Mapping[str, str],
) -> tuple[ChildImports | None, str | None]:
    flags = context.flags if child.launcher_flags else ()
    runs_site = "-S" not in flags
    sections = (
        path,
        context.worker_path,
        context.argv if child.runs_main else (),
        child.start,
        child.other,
        child.optional,
        sorted(loader_modules) if child.loaders else (),
        tuple(module for module, _, _ in context.candidates),
        tuple(folder for _, folder, _ in context.candidates),
        tuple(kind.value for _, _, kind in context.candidates),
        ("1",) if runs_site else (),
        import_origin.deadline_fields(view_finder.CHILD_TIMEOUT_S)[:1],
        import_origin.pythonpath_fields(environment),
    )
    # The flags the child's launcher gives it, and `-S`: the program runs the site startup the
    # child's own start runs through the overlay (`restored_load.run_site`), so a prediction's
    # startup reads the run's earlier writes as the run's does, then sets `sys.path` before it
    # imports any module it measures.
    command = [
        sys.executable,
        *flags,
        *(("-S",) if runs_site else ()),
        "-c",
        _CHILD_PROBE_PROGRAM,
    ]
    fields = list[str]()
    for section in sections:
        fields.extend((str(len(section)), *section))
    main = list[str]()
    if child.runs_main:
        for key, value in sorted(context.main.items()):
            main.extend((key, value))
    values, failure = view_finder.overlay_child(
        command, context.changes, fields, main, env=environment
    )
    if values is None:
        return None, failure
    if values.keys() != {"start", "other", "platform_limits"}:
        return None, "unreadable report: expected both import phases"
    kinds = {kind.value: kind for kind in ChildImportKind}
    phases = list[dict[str, ChildImport]]()
    for key in ("start", "other"):
        value = values[key]
        if not isinstance(value, dict):
            return None, "unreadable report: expected top-level names and import winners"
        phase = dict[str, ChildImport]()
        for name, raw in cast("dict[object, object]", value).items():
            if not isinstance(name, str) or not name or "." in name:
                return None, "unreadable report: expected top-level module names"
            if not isinstance(raw, tuple) or len(cast("tuple[object, ...]", raw)) != 3:
                return None, "unreadable report: expected an origin, kind and candidate folder"
            origin, kind, folder = cast("tuple[object, object, object]", raw)
            if origin is not None and (not isinstance(origin, str) or not origin):
                return None, "unreadable report: expected a spec origin"
            if not isinstance(kind, str) or kind not in kinds:
                return None, "unreadable report: expected an import winner kind"
            winner_kind = kinds[kind]
            if winner_kind is ChildImportKind.LIBRARY:
                if folder is not None:
                    return None, "unreadable report: a library winner has no candidate folder"
            elif (
                not isinstance(origin, str)
                or not isinstance(folder, str)
                or (name, folder, winner_kind) not in context.candidates
            ):
                return None, "unreadable report: expected a known candidate winner"
            phase[name] = ChildImport(origin=origin, kind=winner_kind, folder=folder)
        phases.append(phase)
    if any(phases[0][name] == phases[1][name] for name in phases[0].keys() & phases[1].keys()):
        return None, "unreadable report: an unchanged held import has only its earlier winner"
    return ChildImports(start=phases[0], other=phases[1]), None
