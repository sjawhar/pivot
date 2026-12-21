"""Where a module comes from, as a Pivot worker imports it by name.

A leaf: it imports nothing from pivot and only modules a loky worker has loaded before its
`sys.path` is set, so `loaded_source` can load it by its file in a new interpreter started as a
worker starts (`report_worker_origins`) without changing what that interpreter's startup left.

An origin is a tuple: `("file", <resolved path>)`, `("namespace", <resolved directories>...)`,
`("built-in",)`, `("frozen",)`, `("no file",)`, `("unknown", <why>)` when a finder raised, or
`("unmodelled", <why>)` where an interpreter Pivot starts ran a module whose loader reads what
Pivot cannot measure (`report_worker_origins`).
"""

from __future__ import annotations

import builtins
import importlib.machinery
import importlib.util
import os
import sys
import types
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    type PathFinder = Callable[[str, list[str]], importlib.machinery.ModuleSpec | None]
    type MetaFinder = Callable[
        [object, str, list[str] | None], importlib.machinery.ModuleSpec | None
    ]
    # The directories a package found with a spec is searched in for its submodules.
    type PackagePath = Callable[[str, importlib.machinery.ModuleSpec], Sequence[str] | None]

type Origin = tuple[str, ...]

NO_FILE: Origin = ("no file",)

_BUILTIN_OR_FROZEN = ("built-in", "frozen")


def of_module(
    module: types.ModuleType, *, realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    """The loaded module's file or namespace directories, resolved where the caller reads."""
    file = file_of_module(module)
    if file is not None:
        return ("file", realpath(file))
    spec = getattr(module, "__spec__", None)
    if isinstance(spec, importlib.machinery.ModuleSpec) and (
        (origin := _built_in_or_frozen(spec)) is not None
    ):
        return origin
    path = getattr(module, "__path__", None)
    if path is not None:
        return _namespace(path, realpath)
    return NO_FILE


def file_of_module(module: types.ModuleType) -> str | None:
    """The file a loaded module comes from as its import located it, not resolved: its spec's
    location, else its `__file__`; None for a built-in or frozen module and for one with neither.
    `of_module` resolves it into a `("file", ...)` origin."""
    spec = getattr(module, "__spec__", None)
    if isinstance(spec, importlib.machinery.ModuleSpec):
        if _built_in_or_frozen(spec) is not None:
            return None
        if (file := file_of_spec(spec)) is not None:
            return file
    filename = getattr(module, "__file__", None)
    return filename if isinstance(filename, str) else None


def of_spec(
    spec: importlib.machinery.ModuleSpec, *, realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    """The origin of a module an import would load from `spec`, each path resolved by
    `realpath` (where a caller reads the workspace)."""
    file = file_of_spec(spec)
    if file is not None:
        return ("file", realpath(file))
    if (origin := _built_in_or_frozen(spec)) is not None:
        return origin
    if spec.submodule_search_locations is not None:
        return _namespace(spec.submodule_search_locations, realpath)
    return NO_FILE


def file_of_spec(spec: importlib.machinery.ModuleSpec) -> str | None:
    """The file an import would load a module from with `spec`, as the finder located it, not
    resolved: its origin when it has a location; else None. `of_spec` resolves it into a
    `("file", ...)` origin."""
    return spec.origin if spec.has_location and isinstance(spec.origin, str) else None


def _built_in_or_frozen(spec: importlib.machinery.ModuleSpec) -> Origin | None:
    """The origin of a built-in or frozen module's `spec`, one with no location whose origin is
    `built-in` or `frozen`: `("built-in",)` or `("frozen",)`; None for any other spec."""
    if not spec.has_location and spec.origin in _BUILTIN_OR_FROZEN:
        return (spec.origin,)
    return None


def describe(origin: Origin) -> str:
    """An origin in an error message."""
    match origin:
        case ("file", path):
            return path
        case ("namespace", *directories):
            return f"a namespace package in {', '.join(directories) or 'no directory'}"
        case ("built-in",):
            return "a built-in module"
        case ("frozen",):
            return "a frozen module"
        case ("unknown", why):
            return f"unknown (a finder raised {why})"
        case _:
            return "a module with no file"


def ask_finder(
    finder: object, fullname: str, search: list[str] | None
) -> importlib.machinery.ModuleSpec | None:
    """What `finder`, a finder of `sys.meta_path`, answers for `fullname`, searching a package's
    directories `search`, as an import asks it (`find_spec`); None for a finder with none."""
    find = getattr(finder, "find_spec", None)
    if find is None:
        return None
    return cast("importlib.machinery.ModuleSpec | None", find(fullname, search))


def recomputed(spec: importlib.machinery.ModuleSpec) -> bool:
    """Whether `spec`'s search locations are the import system's own `_NamespacePath`, which a
    namespace package's spec from `PathFinder` holds: reading it computes the portions again
    once `importlib.invalidate_caches` ran or the parent's search path changed, and looks the
    parent up in `sys.modules`. Typed as a list, and every other spec holds one (or a tuple, or
    None)."""
    return not isinstance(cast("object", spec.submodule_search_locations), list | tuple | None)


def spec_path(name: str, spec: importlib.machinery.ModuleSpec) -> Sequence[str] | None:
    """The directories package `name`, found with `spec`, holds before its `__init__` runs: its
    spec's, which is all a lookup that imports nothing knows of it. An `__init__` can add others
    (`pkgutil.extend_path`), which a worker's import of the package searches too."""
    del name
    return spec.submodule_search_locations


def listed_path(module: object) -> list[str] | None:
    """A package's stored list of search locations, never a lazily recomputed namespace path."""
    path: object = getattr(module, "__path__", None)
    if isinstance(path, list | tuple):
        return list(cast("list[str] | tuple[str, ...]", path))
    return None


def loaded_path(name: str, spec: importlib.machinery.ModuleSpec) -> Sequence[str] | None:
    """The `__path__` of package `name`, found with `spec`, where this process imported that
    package from the same file as a worker imports it, its `__init__` run (`report_worker_origins`):
    a list that `__init__` left, which can hold directories its spec does not; else the spec's
    directories (`spec_path`)."""
    module = sys.modules.get(name)
    loaded = listed_path(module)
    if (
        isinstance(module, types.ModuleType)
        and loaded is not None
        and (file := file_of_spec(spec)) is not None
        and file_of_module(module) == file
    ):
        return loaded
    return spec_path(name, spec)


def find_spec(
    name: str,
    path: Sequence[str],
    *,
    path_finder: PathFinder,
    ask: MetaFinder = ask_finder,
    package_path: PackagePath = spec_path,
    seen: Callable[[tuple[object, ...]], None] | None = None,
) -> importlib.machinery.ModuleSpec | None:
    """The spec an import of `name` finds, with `path` as `sys.path`, without importing it:
    built-in and frozen modules first (no file shadows them), then each finder of
    `sys.meta_path` in order, the filesystem finder asked as `path_finder` (the shared overlay's
    `restored_load.Overlay.path_spec`) searching `path`, each other finder as `ask`
    (`ask_finder`, or one that reads the workspace where a caller does). A submodule is searched
    in its package's `__path__` as `package_path` gives it: the spec's directories
    (`spec_path`), where nothing imported the package as a worker does, else the path that
    import left (`loaded_path`). `seen` is given `sys.meta_path` each time a step reads it
    (`find_one`)."""
    search: Sequence[str] | None = None
    spec: importlib.machinery.ModuleSpec | None = None
    parts = name.split(".")
    for index in range(len(parts)):
        package = ".".join(parts[: index + 1])
        spec = find_one(package, search, path, path_finder, ask, seen=seen)
        if spec is None:
            return None
        search = package_path(package, spec)
        if search is None and index + 1 < len(parts):
            return None
    return spec


def find_one(
    fullname: str,
    search: Sequence[str] | None,
    path: Sequence[str],
    path_finder: PathFinder,
    ask: MetaFinder,
    *,
    seen: Callable[[tuple[object, ...]], None] | None = None,
) -> importlib.machinery.ModuleSpec | None:
    """The spec of `fullname` one step of `find_spec` finds, searching `search` (a package's
    directories) or, for a top-level name, `path`: a built-in or frozen module first, then each
    finder of `sys.meta_path` in order, the filesystem finder asked as `path_finder`, each other
    as `ask`. `seen` is given the finders as the step reads them."""
    if search is None:
        if fullname in sys.builtin_module_names:
            return importlib.machinery.BuiltinImporter.find_spec(fullname)
        frozen = importlib.machinery.FrozenImporter.find_spec(fullname)
        if frozen is not None:
            return frozen
    finders = tuple(sys.meta_path)
    if seen is not None:
        seen(finders)
    for finder in finders:
        if isinstance(finder, type) and issubclass(
            finder, (importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter)
        ):
            continue
        # Discovery's recorder only asks the finders after it (`discovery._RecordingFinder`).
        if type(finder).__module__ == "pivot.discovery":
            continue
        if finder is importlib.machinery.PathFinder:
            spec = path_finder(fullname, list(path if search is None else search))
        else:
            spec = ask(finder, fullname, None if search is None else list(search))
        if spec is not None:
            return spec
    return None


def _namespace(
    directories: Iterable[str], realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    return ("namespace", *sorted(realpath(directory) for directory in directories))


def report_worker_origins(
    report_fd: int,
    restored: types.ModuleType,
    records: types.ModuleType,
    walk: types.ModuleType,
    archive: types.ModuleType,
) -> None:
    """Write to file descriptor `report_fd` the origin of each module named on stdin, in an
    interpreter started as a Pivot worker starts, once given the worker's `sys.path` (also on
    stdin) as loky's `prepare()` gives it: the loaded module's origin when startup already
    imported it (by `site`, a `sitecustomize` or a `.pth` import line, or loky's own imports), else
    the origin of the spec an import would find (`find_spec`), or None when nothing would; and
    whether startup imported it, which no file the worker's `sys.path` reaches can then shadow.
    The module itself is not imported, but the package holding it is, as a worker's import of
    the module imports it first (`_ImportNotes.package`): its `__init__` can extend its `__path__`
    (`pkgutil.extend_path`), and the module is searched in the path it left (`loaded_path`).
    The paths the run's writes before the stage change, which this interpreter cannot see on
    the disk, are read by its imports as those writes leave them (`restored_load.Overlay`,
    through `restored`, over the records of `records`, with the walk of `walk` and the archive
    reader of `archive`, each loaded by its file), every file loader's read of such a path
    included (`pkgutil.get_data` too, and a read of a member of an archive those writes change,
    `importlib.resources` too, from the archive's bytes they leave). Any other file the code it
    runs reads itself, outside the import system (an `__init__` that opens a data file), is read
    as the disk stands before those writes: the accepted file-read case
    (`docs/concepts/caching.md`). A name whose package's imports reach a loader the overlay
    cannot measure (`restored_load.Overlay.unmodelled`) has the origin `("unmodelled", <why>)`.
    Import edges include requests answered from `sys.modules`, so asking another name first
    does not hide that loader. The same overlay serves the hidden-dependency probe. An error
    an import raises is reported as a finder's is. The report has its own descriptor because
    startup code may write to stdout.

    Input: NUL-separated fields, encoded with `os.fsencode`: the number of names, the names,
    the changed entries (`restored_records.fields`), then the worker's search-path entries.
    Output: `repr` of origins, actual observed answers keyed by operation and path (the bytes a
    read of the disk gave by their hash, `restored_load.read_answer`, which the parent checks
    against its own read), any operations whose answer changed during the imports, and the
    platform limits the imports met (`restored_load.PLATFORM_LIMITS`). Empty-overlay disk imports
    are observed too, so a cached confirmation is checked against the exact facts its
    interpreter read.
    """
    fields = iter(os.fsdecode(sys.stdin.buffer.read()).split("\0"))
    names = [next(fields) for _ in range(int(next(fields)))]
    changes = records.RecordsBackend.read(fields, walk)
    path = list(fields)
    sys.path = path
    started = dict(sys.modules)
    observed = dict[tuple[str, str], object]()
    conflicts = set[tuple[str, str]]()

    def observe(op: str, found: str, answer: object) -> None:
        if isinstance(answer, bytes):
            answer = restored.read_answer(answer)
        key = op, found
        if key not in observed:
            observed[key] = answer
        elif observed[key] != answer:
            conflicts.add(key)

    changed = restored.Overlay(changes, walk, archive, observe=observe)
    changed.install(importlib.machinery.PathFinder)
    results = dict[str, tuple[Origin | None, bool]]()
    notes = _ImportNotes(changed)
    notes.install()
    try:
        for name in names:
            module = started.get(name)
            if isinstance(module, types.ModuleType):
                results[name] = (of_module(module), True)
                continue
            found: Origin | None
            try:
                notes.package(name)
                spec = find_spec(
                    name, path, path_finder=changed.path_spec, package_path=loaded_path
                )
            except Exception as exc:  # noqa: BLE001 - a finder's error is reported, not raised
                found = ("unknown", f"{type(exc).__name__}: {exc}")
            else:
                found = None if spec is None else of_spec(spec, realpath=changed.realpath)
            results[name] = (found, False)
    finally:
        notes.close()
        changed.close()
    for name, (_found, at_start) in results.items():
        if not at_start and (why := notes.reason(name)) is not None:
            results[name] = (("unmodelled", why), False)
    with os.fdopen(report_fd, "w", encoding="utf-8") as report:
        report.write(
            repr(
                {
                    "origins": results,
                    "observed": tuple(
                        (op, found, answer) for (op, found), answer in sorted(observed.items())
                    ),
                    "conflicts": tuple(sorted(conflicts)),
                    "platform_limits": list(restored.PLATFORM_LIMITS),
                }
            )
        )


class _ImportNotes:
    """Imports reached by each package, including requests answered from `sys.modules`, and
    the loader notes they reach. Python skips the finder and loader for such a request, so
    loader notes alone depend on which package was imported first."""

    def __init__(self, overlay: Any) -> None:
        self._overlay: Any = overlay
        self._edges: dict[str, set[str]] = {}
        self._notes: dict[str, str] = {}
        self._import: Callable[..., types.ModuleType] = builtins.__import__
        self._module: Callable[..., types.ModuleType] = importlib.import_module
        self._spec: Callable[..., importlib.machinery.ModuleSpec | None] = importlib.util.find_spec

    def install(self) -> None:
        builtins.__import__ = self.imported
        importlib.import_module = self.module
        importlib.util.find_spec = self.spec

    def close(self) -> None:
        builtins.__import__ = self._import
        importlib.import_module = self._module
        importlib.util.find_spec = self._spec

    def _edge(self, owner: str, name: str) -> None:
        edges = self._edges.setdefault(owner, set())
        while name:
            edges.add(name)
            name = name.rpartition(".")[0]

    def _keep(self, owner: str, start: int) -> None:
        for index in range(start, len(self._overlay.unmodelled)):
            held, why = self._overlay.unmodelled[index]
            self._notes[held] = min(why, self._notes.get(held, why))
            self._edge(owner, held)

    def package(self, name: str) -> None:
        package = name.rpartition(".")[0]
        if package:
            start = len(self._overlay.unmodelled)
            try:
                self._module(package)
            finally:
                self._keep(package, start)

    def imported(
        self,
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> types.ModuleType:
        namespace: Mapping[str, object] = {} if globals is None else globals
        owner = str(namespace.get("__name__", ""))
        absolute = name
        if level:
            package = namespace.get("__package__")
            if isinstance(package, str):
                absolute = importlib.util.resolve_name("." * level + name, package)
        self._edge(owner, absolute)
        for member in fromlist or ():
            if member != "*":
                self._edge(owner, absolute + "." + member)
        start = len(self._overlay.unmodelled)
        try:
            return self._import(name, globals, locals, fromlist, level)
        finally:
            self._keep(owner, start)

    def module(self, name: str, package: str | None = None) -> types.ModuleType:
        caller = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - the importing module
        owner = str(caller.f_globals.get("__name__", ""))
        absolute = importlib.util.resolve_name(name, package) if name.startswith(".") else name
        self._edge(owner, absolute)
        start = len(self._overlay.unmodelled)
        try:
            return self._module(name, package)
        finally:
            self._keep(owner, start)

    def spec(self, name: str, package: str | None = None) -> importlib.machinery.ModuleSpec | None:
        caller = sys._getframe(1)  # pyright: ignore[reportPrivateUsage] - the asking module
        owner = str(caller.f_globals.get("__name__", ""))
        absolute = importlib.util.resolve_name(name, package) if name.startswith(".") else name
        self._edge(owner, absolute)
        start = len(self._overlay.unmodelled)
        try:
            return self._spec(name, package)
        finally:
            self._keep(owner, start)

    def reason(self, name: str) -> str | None:
        package = name.rpartition(".")[0]
        pending = list[str]()
        while package:
            pending.append(package)
            package = package.rpartition(".")[0]
        reached = set[str]()
        reasons = list[str]()
        while pending:
            module = pending.pop()
            if not module or module in reached:
                continue
            reached.add(module)
            if module in self._notes:
                reasons.append(self._notes[module])
            pending.extend(self._edges.get(module, ()))
        return min(reasons) if reasons else None
