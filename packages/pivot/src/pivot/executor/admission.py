from __future__ import annotations

import ast
import concurrent.futures
import enum
import importlib.machinery
import importlib.util
import inspect
import multiprocessing.process
import multiprocessing.spawn
import multiprocessing.util
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, NamedTuple, cast

from pivot import exceptions, import_origin, loaded_source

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
    """The replay inputs and candidate classifications shared by child probes."""

    main: Mapping[str, str]
    worker_path: list[str]
    argv: tuple[str, ...]
    flags: tuple[str, ...]
    candidates: tuple[tuple[str, str, ChildImportKind], ...]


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
    worker = loaded_source.worker_path()
    # Remove these entries, not descendants: an installed .venv under the root stays.
    path = [entry for entry in worker if pathlib.Path(entry).resolve() not in folders]
    suspects = list[tuple[_ChildCandidate, import_origin.Origin]]()
    # Structurally identical aliases stay in probe scheduling: their normal imports can
    # introduce another dependency that a project module hides.
    candidate_kinds = dict[tuple[str, str], ChildImportKind]()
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
                candidate_kinds[(candidate.module, str(candidate.folder))] = (
                    ChildImportKind.ALIAS
                    if _same_import_target(candidate, spec)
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
    context = _ProbeContext(
        main=_main_preparation() if any(child.runs_main for child in children.values()) else {},
        worker_path=worker,
        argv=tuple(sys.argv),
        flags=tuple(_launcher_flags()),
        candidates=tuple((name, folder, kind) for (name, folder), kind in candidate_kinds.items()),
    )
    # Every child is probed at each check, and no child's names are kept for the next: they
    # depend on code that can read any file, the coordinator's main module that the manager runs
    # again and the loader modules a worker imports. The probes see this process as the check
    # finds it: a file edited, or the environment changed, after the check and before Pivot
    # starts the child is not seen. Nothing holds them still until the child starts.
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


def _launcher_flags() -> list[str]:
    """The interpreter flags `multiprocessing`'s launchers give each child they start: the
    output-queue manager and both resource trackers. loky's worker launcher passes none."""
    # Typeshed does not declare the function the launchers call; read it as they do.
    flags = cast(
        "Callable[[], list[str]]", vars(multiprocessing.util)["_args_from_interpreter_flags"]
    )
    return flags()


def _same_import_target(
    candidate: _ChildCandidate, library: importlib.machinery.ModuleSpec
) -> bool:
    """Whether `candidate`'s module, as an import finds it in its folder, is an alias of
    `library`, the spec found for its name on the check's path: the same kind of loader, the
    same origin file after `os.path.realpath`, and for a package the same submodule search
    locations after `os.path.realpath`. Each probe measures the alias's normal imports."""
    try:
        own = importlib.machinery.PathFinder.find_spec(candidate.module, [str(candidate.folder)])
    except Exception:
        # A finder that raises cannot show that the folder's module is the library's.
        return False
    if own is None or type(own.loader) is not type(library.loader):
        return False
    if import_origin.file_of_spec(own) is None or import_origin.file_of_spec(library) is None:
        return False
    return import_origin.of_spec(own) == import_origin.of_spec(library) and (
        _search_locations(own) == _search_locations(library)
    )


def _search_locations(spec: importlib.machinery.ModuleSpec) -> tuple[str, ...] | None:
    """A package's submodule search locations after `os.path.realpath`; None for a module."""
    locations = spec.submodule_search_locations
    if locations is None:
        return None
    return tuple(os.path.realpath(location) for location in locations)


# The bootstrap imports only sys, already held at interpreter start. Importing report helpers
# (even json) before the snapshot would exempt real child imports or count support imports.
# Counted NUL-separated sections need no evaluation of the parent's input.
_CHILD_PROBE_PROGRAM = """\
import sys
# Kept apart first: the coordinator's main, which the manager's probe runs, may change sys.argv.
report_fd = int(sys.argv[1])
start_path = list(sys.path)
held = {name.split(".", 1)[0] for name in sys.modules}
# Selection metadata belongs to the returned spec, not its name: a lookup alone loads nothing.
# Retain the spec object so a discarded query's identity cannot be reused for a later load.
selections = {}
started_candidates = {}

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

fields = iter(sys.stdin.buffer.read().decode(sys.getfilesystemencoding(), "surrogateescape").split("\\0"))
sections = []
for _ in range(10):
    sections.append([next(fields) for _ in range(int(next(fields)))])
path, worker_path, argv, start_modules, other_modules, optional_modules, loader_modules, candidate_names, candidate_folders, candidate_kinds = sections
main = dict(zip(fields, fields))
sys.path[:] = path
external = sys.modules["_frozen_importlib_external"]
path_finder = external.PathFinder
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

class ProbeImports:
    @staticmethod
    def find_spec(name, target_path=None, target=None):
        if target_path is not None:
            return None
        if running_main and name == main_top:
            spec = path_finder.find_spec(name)
            # A later meta-path finder may supply main from an editable install.
            if spec is not None:
                selections[id(spec)] = (spec, (spec.origin, "library", None))
            return spec
        found = None
        folder = None
        kind = "library"
        if name in candidates:
            # Search in the child's actual path order. Namespace portions do not hide a later
            # regular module. Directory identity also handles relative or symlinked path entries.
            for entry in sys.path:
                if not isinstance(entry, str):
                    continue
                spec = path_finder.find_spec(name, [entry])
                if spec is None or spec.loader is None:
                    continue
                found = spec
                try:
                    status = path_os.stat(entry or ".")
                except OSError:
                    break
                candidate = candidates[name].get((status.st_dev, status.st_ino))
                if candidate is not None:
                    folder, kind = candidate
                break
        if found is None:
            found = path_finder.find_spec(name)
        if found is None:
            # Keep later meta-path finders, including editable and synthetic-module importers.
            return None
        winner = (found.origin, kind, folder)
        if kind == "candidate":
            found = path_finder.find_spec(name, path)
        if found is not None:
            selections[id(found)] = (found, winner)
        return found

# CPython calls _load_unlocked only after choosing a spec for an actual load, not a finder query.
# Record before module creation or execution can fail, without replacing the ordinary loader.
bootstrap = sys.modules["_frozen_importlib"]
original_load_unlocked = bootstrap._load_unlocked

def load_selected(spec):
    selection = selections.get(id(spec))
    if selection is not None and selection[0] is spec and selection[1][1] == "candidate":
        started_candidates.setdefault(spec.name, (spec, selection[1]))
    return original_load_unlocked(spec)

bootstrap._load_unlocked = load_selected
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
reported = {
    "start": {name: loaded[2] for name, loaded in after_start.items() if name not in held},
    "other": {},
}
for name, (module, spec, winner) in names().items():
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
    try:
        with tempfile.TemporaryFile() as report:
            proc = subprocess.run(
                [*command, str(report.fileno())],
                input=os.fsencode("\0".join(fields)),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(report.fileno(),),
                env=environment,
                timeout=loaded_source._CONFIRM_TIMEOUT_S,  # pyright: ignore[reportPrivateUsage] - the deadline `loaded_source._confirm` gives its interpreter, shared so a probe waits as long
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
        return None, "unreadable report: expected import winners"
    values = cast("dict[object, object]", reported)
    if values.keys() != {"start", "other"}:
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
