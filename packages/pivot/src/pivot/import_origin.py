"""Where a module comes from, as a Pivot worker imports it by name.

A leaf: it imports nothing from pivot and only modules a loky worker has loaded before its
`sys.path` is set, so `loaded_source` can run it in a new interpreter started as a worker starts
(`report_worker_origins`) without changing what that interpreter holds.

An origin is a tuple: `("file", <resolved path>)`, `("namespace", <resolved directories>...)`,
`("built-in",)`, `("frozen",)`, `("no file",)`, or `("unknown", <why>)` when a finder raised.
"""

from __future__ import annotations

import importlib.machinery
import os
import sys
import types
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    type PathFinder = Callable[[str, list[str]], importlib.machinery.ModuleSpec | None]

type Origin = tuple[str, ...]

NO_FILE: Origin = ("no file",)

_BUILTIN_OR_FROZEN = ("built-in", "frozen")


def of_module(module: types.ModuleType) -> Origin:
    """The origin of a loaded module: its spec's location, else its `__file__` (`file_of_module`),
    resolved; else the directories of a namespace package."""
    file = file_of_module(module)
    if file is not None:
        return ("file", os.path.realpath(file))
    spec = getattr(module, "__spec__", None)
    if isinstance(spec, importlib.machinery.ModuleSpec) and (
        (origin := _built_in_or_frozen(spec)) is not None
    ):
        return origin
    path = getattr(module, "__path__", None)
    if path is not None:
        return _namespace(path)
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


def find_spec(
    name: str,
    path: Sequence[str],
    *,
    path_finder: PathFinder = importlib.machinery.PathFinder.find_spec,
) -> importlib.machinery.ModuleSpec | None:
    """The spec an import of `name` finds, with `path` as `sys.path`, without importing it or
    its packages: built-in and frozen modules first (no file shadows them), then each finder of
    `sys.meta_path` in order, the filesystem finder asked as `path_finder` (`PathFinder.find_spec`,
    or one that reads the workspace where a caller does) searching `path`. A submodule is
    searched in its package's spec's directories, as an import searches the package's
    `__path__`; a namespace package's are its portions in its parent's directories
    (`_portions`), never read from the import system's own search path for it, which looks its
    parent up in `sys.modules`, where an unimported parent is not."""
    search: Sequence[str] | None = None
    spec: importlib.machinery.ModuleSpec | None = None
    parts = name.split(".")
    for index in range(len(parts)):
        fullname = ".".join(parts[: index + 1])
        spec = find_one(fullname, search, path, path_finder)
        if spec is None:
            return None
        # Typed as a list, but `PathFinder` gives a namespace package its own `_NamespacePath`.
        if not isinstance(cast("object", spec.submodule_search_locations), list | tuple | None):
            spec = _portions(fullname, path if search is None else search)
        search = spec.submodule_search_locations
        if search is None and index + 1 < len(parts):
            return None
    return spec


def _portions(fullname: str, parent: Sequence[str]) -> importlib.machinery.ModuleSpec:
    """The spec of namespace package `fullname` that the filesystem finder found in the
    directories `parent`: each portion a directory of its name in one of them, as the finder
    found no module or regular package of that name in any (`FileFinder.find_spec`)."""
    tail = fullname.rpartition(".")[2]
    namespace = importlib.machinery.ModuleSpec(fullname, None, is_package=True)
    namespace.submodule_search_locations = [
        portion
        for directory in parent
        if os.path.isdir(portion := os.path.join(os.getcwd(), directory, tail))
    ]
    return namespace


def find_one(
    fullname: str, search: Sequence[str] | None, path: Sequence[str], path_finder: PathFinder
) -> importlib.machinery.ModuleSpec | None:
    """The spec of `fullname` one step of `find_spec` finds, searching `search` (a package's
    directories) or, for a top-level name, `path`: a built-in or frozen module first, then each
    finder of `sys.meta_path` in order, the filesystem finder asked as `path_finder`."""
    if search is None:
        if fullname in sys.builtin_module_names:
            return importlib.machinery.BuiltinImporter.find_spec(fullname)
        frozen = importlib.machinery.FrozenImporter.find_spec(fullname)
        if frozen is not None:
            return frozen
    for finder in tuple(sys.meta_path):
        if isinstance(finder, type) and issubclass(
            finder, (importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter)
        ):
            continue
        # Discovery's recorder only asks the finders after it (`discovery._RecordingFinder`).
        if type(finder).__module__ == "pivot.discovery":
            continue
        if finder is importlib.machinery.PathFinder:
            # By its last part, which is all the finder reads: for a dotted name its namespace
            # package's search path looks the parent up in `sys.modules`, which may not hold it.
            tail = fullname.rpartition(".")[2]
            spec = path_finder(tail, list(path if search is None else search))
        else:
            finder_find_spec = getattr(finder, "find_spec", None)
            if finder_find_spec is None:
                continue
            spec = finder_find_spec(fullname, None if search is None else list(search))
        if spec is not None:
            return spec
    return None


def _namespace(
    directories: Iterable[str], realpath: Callable[[str], str] = os.path.realpath
) -> Origin:
    return ("namespace", *sorted(realpath(directory) for directory in directories))


def report_worker_origins(report_fd: int) -> None:
    """Write to file descriptor `report_fd` the origin of each module named on stdin, in an
    interpreter started as a Pivot worker starts, once given the worker's `sys.path` (also on
    stdin) as loky's `prepare()` gives it: the loaded module's origin when startup already
    imported it (by `site`, a `sitecustomize` or a `.pth` import line, or loky's own imports), else
    the origin of the spec an import would find (`find_spec`), or None when nothing would; and
    whether startup imported it, which no file the worker's `sys.path` reaches can then shadow.
    Nothing is imported. The report has its own descriptor because startup code may write to
    stdout.

    Input: NUL-separated fields, encoded with `os.fsencode`: the number of names, the names, then
    the entries of the worker's `sys.path`. Output: `repr` of a dict from name to (origin,
    whether startup imported it).
    """
    fields = os.fsdecode(sys.stdin.buffer.read()).split("\0")
    count = int(fields[0])
    names, path = fields[1 : 1 + count], fields[1 + count :]
    sys.path = path
    results = dict[str, tuple[Origin | None, bool]]()
    for name in names:
        module = sys.modules.get(name)
        if isinstance(module, types.ModuleType):
            results[name] = (of_module(module), True)
            continue
        try:
            spec = find_spec(name, path)
        except Exception as exc:  # noqa: BLE001 - a finder's error is reported, not raised
            results[name] = (("unknown", f"{type(exc).__name__}: {exc}"), False)
        else:
            results[name] = (None if spec is None else of_spec(spec), False)
    with os.fdopen(report_fd, "w", encoding="utf-8") as report:
        report.write(repr(results))
