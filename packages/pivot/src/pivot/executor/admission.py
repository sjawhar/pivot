from __future__ import annotations

import ast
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
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, NamedTuple, cast, final

from pivot import exceptions, import_origin, loaded_source, restored_load, view_finder
from pivot import state_dir as state_dir_mod
from pivot.storage import lock, restore_record, workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    from pivot.storage import cache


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
    """The replay inputs and candidate classifications shared by child probes, and the answers
    the parent gives them for lookups the run's earlier writes change (`_Answers`): a filesystem
    finder's in the project and working directories (`_foreseen_places`), setuptools' editable
    finder's (`_foreseen_finders`), each package directory of those answers as reads through
    the view list it, for its submodules (`_Answers.walk`), and the payload of each file they
    name (`restored_load`)."""

    main: Mapping[str, str]
    worker_path: list[str]
    argv: tuple[str, ...]
    flags: tuple[str, ...]
    candidates: tuple[tuple[str, str, ChildImportKind], ...]
    foreseen: tuple[tuple[str, str, str], ...]
    mapped: tuple[tuple[str, str], ...]
    directories: tuple[str, ...]
    payloads: Mapping[str, str]


def refuse_hidden_dependencies(
    root: pathlib.Path | None,
    loader_modules: Collection[str],
    children: Mapping[str, ChildModules],
    foresee: lock.ForeseenStores | None = None,
) -> None:
    """Refuse top-level project or cwd modules that would hide a child's library imports, each
    folder resolved and listed, each search path entry resolved and each module looked up as
    reads through `foresee`'s view find them (`lock.view_of`): the disk itself for the run's
    pool, or a prediction's view of the writes the run makes before its pool starts, with its
    model of the cache as the run's downloads leave it. A working directory those writes
    delete fails the check as the run's `os.getcwd()` fails (`_working_directory`). The probe
    interpreters read the disk; a prediction gives them its own answer, and what runs it, for
    each lookup that its view changes (`_Answers`)."""
    view = lock.view_of(foresee)
    published = None if foresee is None else foresee.published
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
            spec = view_finder.find_spec(candidate.module, path, view, published)
        except Exception:
            # A finder failing to locate a library does not establish that this name hides one.
            continue
        if spec is not None:
            origin = import_origin.of_spec(spec, realpath=realpath)
            if origin[0] not in ("built-in", "frozen"):
                suspects.append((candidate, origin))
                candidate_kinds[(candidate.module, str(candidate.folder))] = (
                    ChildImportKind.ALIAS
                    if _same_import_target(candidate, spec, view, published, realpath)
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
    with contextlib.ExitStack() as copies:
        answers = None if foresee is None else _Answers(foresee, copies)
        foreseen = () if answers is None else _foreseen_places(candidates, folders, answers)
        mapped = () if answers is None else _foreseen_finders(answers)
        context = _ProbeContext(
            main=_main_preparation() if any(child.runs_main for child in children.values()) else {},
            worker_path=worker,
            argv=tuple(sys.argv),
            flags=tuple(_launcher_flags()),
            candidates=tuple(
                (name, folder, kind) for (name, folder), kind in candidate_kinds.items()
            ),
            foreseen=foreseen,
            mapped=mapped,
            directories=() if answers is None else tuple(answers.directories),
            payloads={} if answers is None else answers.payloads,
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


def _child_candidates(folder: pathlib.Path, view: state_dir_mod.View) -> list[_ChildCandidate]:
    """List one folder once, as reads through `view` find it (`restore_record.listed_names`),
    retaining only top-level files and regular packages Python imports."""
    suffixes = importlib.machinery.all_suffixes()
    try:
        names = restore_record.listed_names(folder, view)
    except (FileNotFoundError, PermissionError, NotADirectoryError):
        return []
    candidates = list[_ChildCandidate]()
    for name in names:
        entry = folder / name
        module = inspect.getmodulename(name)
        # An entry that cannot be read, such as a symlink loop, is neither a file nor a folder,
        # as for os.path.isfile and os.path.isdir; it hides no sibling.
        if module and "." not in module and state_dir_mod.is_file(view, entry):
            candidates.append(_ChildCandidate(folder, entry, module, False))
        elif (
            "." not in name
            and state_dir_mod.is_dir(view, entry)
            and any(state_dir_mod.is_file(view, entry / f"__init__{suffix}") for suffix in suffixes)
        ):
            candidates.append(_ChildCandidate(folder, entry, name, True))
    return candidates


def _foreseen_places(
    candidates: Iterable[_ChildCandidate], folders: Iterable[pathlib.Path], answers: _Answers
) -> tuple[tuple[str, str, str], ...]:
    """Each top-level module of `folders`, as the view lists them (`candidates`) or the disk
    does, whose lookup in its folder the run's earlier writes change (`_Answers.changed`): its
    name, its folder, and the file found through the view (`_Answers.answer`)."""
    view = answers.foresee.view
    published = answers.foresee.published
    modules = {(str(candidate.folder), candidate.module) for candidate in candidates}
    for folder in folders:
        modules.update(
            (str(folder), candidate.module)
            for candidate in _child_candidates(folder, workspace.DISK)
        )
    places = list[tuple[str, str, str]]()
    for folder, module in sorted(modules):
        try:
            seen = view_finder.path_spec(module, [folder], view, published)
            disk = view_finder.path_spec(module, [folder], workspace.DISK, None)
        except Exception:
            # A finder that raises shows no lookup the view changes: the probe reads the disk.
            continue
        if answers.changed(seen, disk):
            places.append((module, folder, answers.answer(seen)))
    return tuple(places)


def _foreseen_finders(answers: _Answers) -> tuple[tuple[str, str], ...]:
    """Each name setuptools' editable finder maps whose answer the run's earlier writes change
    (`view_finder.editable_answers`, `_Answers.changed`): its name, and the file the answer
    through the view loads (`_Answers.answer`)."""
    foresee = answers.foresee
    return tuple(
        (name, answers.answer(seen))
        for name, (seen, disk) in sorted(
            view_finder.editable_answers(foresee.view, foresee.published).items()
        )
        if answers.changed(seen, disk)
    )


@final
class _Answers:
    """What a prediction's probe runs in place of the files the run's earlier writes change, as
    `foresee` reads them: each file's payload (`restored_load`), kept in `payloads`, and each
    package directory of those answers as its view lists it (`walk`, kept in `directories`), so
    the probe runs what the run's probe runs, a package's submodules included. An extension
    module runs from a private copy, in a temporary directory of its own that `copies` removes
    once the probes end."""

    def __init__(self, foresee: lock.ForeseenStores, copies: contextlib.ExitStack) -> None:
        self.foresee = foresee
        self.payloads = dict[str, str]()
        self.directories = list[str]()
        self._walked = set[str]()
        self._copies = copies
        self._directory: pathlib.Path | None = None

    def changed(
        self,
        seen: importlib.machinery.ModuleSpec | None,
        disk: importlib.machinery.ModuleSpec | None,
    ) -> bool:
        """Whether the probe is given `seen`, a lookup's answer through the view, in place of
        `disk`, its answer on the disk: they load other files, or the run's writes touch the
        file `seen` loads, or for a package a path at or below its directory, so its bytes or
        its submodules can differ at the same path."""
        file = _loaded(seen)
        if file != _loaded(disk):
            return True
        if seen is None or file is None:
            return False
        view = self.foresee.view
        path = pathlib.Path(file)
        if seen.submodule_search_locations is None:
            return view.restored(path) is not None
        directory = path.parent
        return (
            view.restored(directory) is not None
            or bool(view.restored_in(directory))
            or view.skipped(directory) is not None
        )

    def answer(self, spec: importlib.machinery.ModuleSpec | None) -> str:
        """The file `spec`, an answer through the view, loads, its payload kept (`keep`), `""`
        where it loads none; a package's directory is walked (`walk`)."""
        file = _loaded(spec)
        if spec is None or file is None:
            return ""
        if spec.submodule_search_locations is not None:
            self.walk(pathlib.Path(file).parent)
        self.keep(pathlib.Path(file))
        return file

    def keep(self, path: pathlib.Path) -> None:
        """Keep the payload of the file at `path` as the run's writes and downloads leave it
        (`_answer_bytes`): its bytes, an extension module's private copy, or an unreadable
        file's mark, which fails its load."""
        key = str(path)
        if key in self.payloads:
            return
        held = _answer_bytes(self.foresee, path)
        if held is None or not key.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
            self.payloads[key] = restored_load.payload(held)
            return
        if self._directory is None:
            self._directory = pathlib.Path(
                self._copies.enter_context(tempfile.TemporaryDirectory(prefix="pivot-probe-"))
            )
        copy = self._directory / str(len(self.payloads)) / path.name
        copy.parent.mkdir()
        copy.write_bytes(held)
        self.payloads[key] = restored_load.extension_payload(str(copy))

    def walk(self, directory: pathlib.Path) -> None:
        """Keep in `directories` `directory` and each directory below it a submodule's import
        can search, as reads through the view list them, and the payload of each module file in
        them (`keep`). The probe answers a lookup in them from these alone, as the run's lookup
        reads them once its writes ran."""
        view = self.foresee.view
        pending = [directory]
        while pending:
            current = pending.pop()
            if str(current) in self._walked:
                continue
            self._walked.add(str(current))
            self.directories.append(str(current))
            for name in restore_record.listed_names(current, view):
                entry = current / name
                stem, dot, suffix = name.partition(".")
                if not stem.isidentifier():
                    continue
                if not dot:
                    # A `__pycache__` holds only the bytecode its sources' own loads read.
                    if name != "__pycache__" and state_dir_mod.is_dir(view, entry):
                        pending.append(entry)
                elif f".{suffix}" in importlib.machinery.all_suffixes() and state_dir_mod.is_file(
                    view, entry
                ):
                    self.keep(entry)


def _loaded(spec: importlib.machinery.ModuleSpec | None) -> str | None:
    """The file an import loads with `spec` (`import_origin.file_of_spec`); None for no spec."""
    return None if spec is None else import_origin.file_of_spec(spec)


def _answer_bytes(foresee: lock.ForeseenStores, path: pathlib.Path) -> bytes | None:
    """The bytes of the file at `path` once the run's earlier writes ran, as `foresee` reads
    them: those of the file a restore of the run leaves there (`view_finder.restored_bytes`),
    else the disk's own; None where they cannot be read."""
    restored = foresee.view.restored(path)
    if restored is not None:
        return view_finder.restored_bytes(restored, foresee.published)
    try:
        return foresee.view.resolve(path).read_bytes()
    except OSError:
        return None


def _working_directory(view: state_dir_mod.View) -> pathlib.Path:
    """`pathlib.Path.cwd().resolve()` as the run reads it once the writes `view` records ran.
    Where they remove the directory this process works in, or restore an entry in its place or
    above it, the run's process works in a deleted directory, whose `os.getcwd()` fails; this
    raises the error that call raises then."""
    cwd = pathlib.Path.cwd()
    if view.removed(cwd) or view.restored(cwd) is not None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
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
    view: state_dir_mod.View,
    published: cache.Published | None,
    realpath: Callable[[str], str],
) -> bool:
    """Whether `candidate`'s module, as an import finds it in its folder through `view` (with
    `published`, its model of the cache's objects), is an alias of `library`, the spec found
    for its name on the check's path: the same kind of loader, the same origin file after
    `realpath` (the view's), and for a package the same submodule search locations resolved the
    same way. Each probe measures the alias's normal imports."""
    try:
        own = view_finder.path_spec(candidate.module, [str(candidate.folder)], view, published)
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


# The bootstrap imports only sys, already held at interpreter start. Importing report helpers
# (even json) before the snapshot would exempt real child imports or count support imports.
# Counted NUL-separated sections need no evaluation of the parent's input.
_CHILD_PROBE_PROGRAM = """\
import sys
# Kept apart first: the coordinator's main, which the manager's probe runs, may change sys.argv.
report_fd = int(sys.argv[1])
loader_file = sys.argv[2]
start_path = list(sys.path)
held = {name.split(".", 1)[0] for name in sys.modules}
# Runs a file from the payload the parent gives for it; its module imports nothing.
restored_load = type(sys)("_pivot_restored_load")
with open(loader_file, encoding="utf-8") as loader_source:
    exec(compile(loader_source.read(), loader_file, "exec"), vars(restored_load))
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
for _ in range(16):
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
    foreseen_names,
    foreseen_folders,
    foreseen_origins,
    mapped_names,
    mapped_origins,
    directories,
) = sections
payloads = restored_load.read_fields(fields)
main = dict(zip(fields, fields))
sys.path[:] = path
external = sys.modules["_frozen_importlib_external"]
path_finder = external.PathFinder
# PathFinder's built-in filesystem module needs no helper imports that would affect measurement.
path_os = external._os
path_split = external._path_split
path_join = external._path_join
# The suffixes of the files Python's path finder imports, as `importlib.machinery.all_suffixes()`.
suffixes = external.SOURCE_SUFFIXES + external.BYTECODE_SUFFIXES + external.EXTENSION_SUFFIXES
# The same suffixes in the order Python's default filesystem finder tries them.
finder_suffixes = (
    external.EXTENSION_SUFFIXES + external.SOURCE_SUFFIXES + external.BYTECODE_SUFFIXES
)
init_files = {"__init__" + suffix for suffix in suffixes}
candidates = {}
for name, folder, kind in zip(candidate_names, candidate_folders, candidate_kinds):
    status = path_os.stat(folder)
    candidates.setdefault(name, {})[(status.st_dev, status.st_ino)] = (folder, kind)
# The parent's answer for each lookup in a candidate folder that the writes a run makes before
# its children start change, which this child cannot see on the disk: by name and folder
# identity, the file of the module found there, "" for none.
foreseen = {}
for name, folder, origin in zip(foreseen_names, foreseen_folders, foreseen_origins):
    status = path_os.stat(folder)
    foreseen.setdefault(name, {})[(status.st_dev, status.st_ino)] = origin
# The parent's answer for each name setuptools' editable finder maps whose answer those writes
# change: the file of the module they leave, None where they leave none.
mapped = {name: origin or None for name, origin in zip(mapped_names, mapped_origins)}
# Each package directory of those answers as the writes leave it, by path: its module files'
# names and the directories in it the parent walked too. Every file these answers name runs
# from its payload.
trees = {directory: (set(), set()) for directory in directories}
for file in payloads:
    parent, tail = path_split(file)
    if parent in trees:
        trees[parent][0].add(tail)
for directory in trees:
    parent, tail = path_split(directory)
    if parent in trees:
        trees[parent][1].add(tail)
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
            monitoring.set_local_events(tool, code, monitoring.events.PY_START)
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

def entry_started(code, instruction_offset):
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
    monitoring.register_callback(tool, monitoring.events.PY_START, entry_started)
    for code in load_starts.values():
        monitoring.set_local_events(tool, code, monitoring.events.PY_START)

def foreseen_origin(name, entry):
    # The parent's answer for `name` in the folder of path entry `entry`; None where it gave none.
    places = foreseen.get(name)
    if places is None:
        return None
    try:
        status = path_os.stat(entry or ".")
    except OSError:
        return None
    return places.get((status.st_dev, status.st_ino))

def answered_spec(name, origin):
    # The spec of module `name` at `origin`, a file the parent named, run from its payload.
    return restored_load.spec(name, origin, payloads[origin])

def entry_lookup(name, entry):
    # The module `name` that path entry `entry` holds, as its spec and origin, or None: the
    # parent's answer where it gave one, run from its payload; else the path finder's.
    origin = foreseen_origin(name, entry)
    if origin is None:
        spec = path_finder.find_spec(name, [entry])
        return None if spec is None or spec.loader is None else (spec, spec.origin)
    return (answered_spec(name, origin), origin) if origin else None

def search_path(name):
    # sys.path without each entry where the parent found no module `name`; None, the path
    # finder's sys.path itself, where it gave no such answer.
    if name not in foreseen:
        return None
    return [
        entry
        for entry in sys.path
        if not isinstance(entry, str) or foreseen_origin(name, entry) != ""
    ]

def view_path_spec(name):
    # The path finder's answer for top-level `name` over sys.path with each lookup the parent
    # answered taken from its answer (entry_lookup): the first module or package, else the
    # namespace portions on the disk without each entry where the parent found no module.
    if name not in foreseen:
        return path_finder.find_spec(name)
    for entry in sys.path:
        if isinstance(entry, str):
            looked = entry_lookup(name, entry)
            if looked is not None:
                return looked[0]
    return path_finder.find_spec(name, search_path(name))

def tree_spec(name, directory):
    # FileFinder.find_spec(name) of `directory` as the parent walked it: a package holding an
    # __init__ file, else a module file, each suffix in the default finder's order, else the
    # directory as a namespace portion.
    files, directories = trees[directory]
    tail = name.rpartition(".")[2]
    base = path_join(directory, tail)
    if tail in directories:
        for suffix in finder_suffixes:
            if "__init__" + suffix in trees[base][0]:
                return answered_spec(name, path_join(base, "__init__" + suffix))
    for suffix in finder_suffixes:
        if tail + suffix in files:
            return answered_spec(name, path_join(directory, tail + suffix))
    if tail in directories:
        spec = bootstrap.ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [base]
        return spec
    return None

def tree_path_spec(name, search):
    # The path finder's answer for submodule `name` in the directories `search`, each one the
    # parent walked answered from its walk (tree_spec), each other one on the disk: the first
    # module or package, else a namespace package of the portions found.
    portions = []
    for entry in search:
        if not isinstance(entry, str):
            continue
        spec = tree_spec(name, entry) if entry in trees else path_finder.find_spec(name, [entry])
        if spec is None:
            continue
        if spec.loader is not None:
            return spec
        portions.extend(spec.submodule_search_locations or ())
    if not portions:
        return None
    spec = bootstrap.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = portions
    return spec

def editable_table(finder):
    # The table of setuptools' editable finder `finder` (the MAPPING of the module setuptools
    # generates for it), None for any other finder.
    if not isinstance(finder, type) or finder.__name__ != "_EditableFinder":
        return None
    module = sys.modules.get(finder.__module__)
    table = None if module is None else vars(module).get("MAPPING")
    return table if type(table) is dict else None

def later_spec(name, search):
    # What the finders after the path finder in sys.meta_path answer, asked in order as the
    # import system asks them once the path finder found nothing; setuptools' editable finder's
    # answer read from the parent's table for a top-level name it changed, and for an immediate
    # submodule the path finder's in the mapped directory (tree_path_spec). Where none answers,
    # the import's own error.
    finders = sys.meta_path
    for finder in finders[finders.index(path_finder) + 1 :]:
        table = editable_table(finder)
        parent = name.rpartition(".")[0]
        if table is not None and search is None and name in mapped and name in table:
            origin = mapped[name]
            spec = None if origin is None else answered_spec(name, origin)
        elif table is not None and search is not None and parent in table:
            spec = tree_path_spec(name, [table[parent]])
        else:
            find = getattr(finder, "find_spec", None)
            spec = None if find is None else find(name, search)
        if spec is not None:
            return spec
    raise ModuleNotFoundError("No module named " + repr(name), name=name)

class ProbeImports:
    @staticmethod
    def find_spec(name, target_path=None, target=None):
        if target_path is not None:
            # A submodule's lookup: the parent's walk answers it in each directory it walked.
            if not any(isinstance(entry, str) and entry in trees for entry in target_path):
                return None
            return tree_path_spec(name, target_path) or later_spec(name, target_path)
        if running_main and name == main_top:
            spec = path_finder.find_spec(name)
            # A later meta-path finder may supply main from an editable install.
            if spec is not None:
                selections[id(spec)] = (spec, (spec.origin, "library", None), spec.loader, name)
            return spec
        changed = name in foreseen or name in mapped
        found = None
        winner = None
        kind = "library"
        if name in candidates:
            # Search in the child's actual path order. Namespace portions do not hide a later
            # regular module. Directory identity also handles relative or symlinked path entries.
            for entry in sys.path:
                if not isinstance(entry, str):
                    continue
                looked = entry_lookup(name, entry)
                if looked is None:
                    continue
                found, origin = looked
                folder = None
                try:
                    status = path_os.stat(entry or ".")
                except OSError:
                    pass
                else:
                    candidate = candidates[name].get((status.st_dev, status.st_ino))
                    if candidate is not None:
                        folder, kind = candidate
                winner = (origin, kind, folder)
                break
        if winner is None:
            found = view_path_spec(name)
            if found is None:
                # Keep later meta-path finders, including editable and synthetic-module
                # importers; where the parent's answers change this name, the path finder after
                # this one would read the disk, so they are asked here.
                return later_spec(name, None) if changed else None
            winner = (found.origin, kind, None)
        if kind == "candidate":
            # The clean module loads in the candidate's place. Where there is none, the import
            # goes on to the path finder over sys.path, which finds this winner, unselected.
            found = path_finder.find_spec(name, path)
            if found is None:
                return view_path_spec(name) if name in foreseen else None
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
if tool is not None:
    # Measurement ends here: nothing that runs while the report is written or at exit is a
    # child's import.
    for code in load_starts.values():
        monitoring.set_local_events(tool, code, monitoring.events.NO_EVENTS)
    for known in entry_codes.values():
        monitoring.set_local_events(tool, known["code"], monitoring.events.NO_EVENTS)
    monitoring.register_callback(tool, monitoring.events.PY_START, None)
    monitoring.free_tool_id(tool)
if attribution_failures:
    # The parent refuses every suspect, with this reason, the last line of stderr.
    raise SystemExit(attribution_failures[0])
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
        tuple(module for module, _, _ in context.foreseen),
        tuple(folder for _, folder, _ in context.foreseen),
        tuple(origin for _, _, origin in context.foreseen),
        tuple(name for name, _ in context.mapped),
        tuple(origin for _, origin in context.mapped),
        context.directories,
    )
    fields = list[str]()
    for section in sections:
        fields.extend((str(len(section)), *section))
    fields.extend(restored_load.fields(context.payloads))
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
                [*command, str(report.fileno()), restored_load.__file__],
                input=os.fsencode("\0".join(fields)),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(report.fileno(),),
                env=environment,
                # The deadline `loaded_source._confirm` gives its interpreter, shared so a probe
                # waits as long.
                timeout=loaded_source._CONFIRM_TIMEOUT_S,  # pyright: ignore[reportPrivateUsage]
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
