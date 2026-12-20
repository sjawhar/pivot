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

    from _typeshed.importlib import PathEntryFinderProtocol

    type PathFinder = Callable[[str, list[str]], importlib.machinery.ModuleSpec | None]
    type MetaFinder = Callable[
        [object, str, list[str] | None], importlib.machinery.ModuleSpec | None
    ]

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


def entry_finder(entry: str) -> tuple[PathEntryFinderProtocol | None, bool]:
    """The finder `PathFinder` asks for search path entry `entry` on the disk, and whether it was
    made now: for an absolute entry, the finder `sys.path_importer_cache` holds for it (whose own
    listing follows the disk); else one the path hooks make now from the entry's text, kept
    nowhere; None where no hook takes the entry. A relative entry's held finder searches the
    working directory it was made in, and a new worker makes its own in this one; a hook keyed on
    the entry's exact text (setuptools' editable namespace finder's placeholder) takes it as it
    stands."""
    if not entry:
        try:
            entry = os.getcwd()
        except FileNotFoundError:
            return None, False
    if os.path.isabs(entry) and entry in sys.path_importer_cache:
        return sys.path_importer_cache[entry], False
    for hook in sys.path_hooks:
        try:
            return hook(entry), True
        except ImportError:
            continue
    return None, False


def ask_entry(
    finder: PathEntryFinderProtocol, name: str, *, made: bool
) -> importlib.machinery.ModuleSpec | None:
    """What search path entry finder `finder` answers for module `name`; one `made` for the
    question drops its own caches once it answered, so a later finder reads the disk again."""
    try:
        return finder.find_spec(name)
    finally:
        if made and (invalidate := getattr(finder, "invalidate_caches", None)) is not None:
            invalidate()


def entry_spec(entry: str, name: str) -> importlib.machinery.ModuleSpec | None:
    """What the finder of search path entry `entry` (`entry_finder`) answers for module `name`
    on the disk, as `PathFinder` asks it, with no finder kept for the entry (`ask_entry`)."""
    finder, made = entry_finder(entry)
    return None if finder is None else ask_entry(finder, name, made=made)


def combined(
    name: str,
    path: Sequence[str] | None,
    find: Callable[[str, str], importlib.machinery.ModuleSpec | None],
) -> importlib.machinery.ModuleSpec | None:
    """`PathFinder.find_spec(name, path)` (None: `sys.path`) with each search path entry
    answered by `find(entry, name)`: the first module or package wins, and the portions of a
    namespace package each entry's finder reports join in a list, never a `_NamespacePath`."""
    portions = list[str]()
    # Typed as `str`s, but a program can put any object in `sys.path`, which the finder skips.
    entries = cast("Iterable[object]", sys.path if path is None else path)
    for entry in entries:
        if not isinstance(entry, str):
            continue
        spec = find(entry, name)
        if spec is None:
            continue
        if spec.loader is not None:
            return spec
        portions.extend(spec.submodule_search_locations or ())
    if not portions:
        return None
    namespace = importlib.machinery.ModuleSpec(name, None, is_package=True)
    namespace.submodule_search_locations = portions
    return namespace


def path_spec(fullname: str, path: Sequence[str] | None) -> importlib.machinery.ModuleSpec | None:
    """`PathFinder.find_spec(fullname, path)` on the disk, each entry's finder asked by the full
    name with none kept (`entry_spec`) and a namespace package's portions joined (`combined`):
    every finder reports its own, a directory, a directory inside a zip archive, or the paths an
    editable install's table names."""
    return combined(fullname, path, entry_spec)


def find_spec(
    name: str,
    path: Sequence[str],
    *,
    path_finder: PathFinder = path_spec,
    ask: MetaFinder = ask_finder,
) -> importlib.machinery.ModuleSpec | None:
    """The spec an import of `name` finds, with `path` as `sys.path`, without importing it or
    its packages: built-in and frozen modules first (no file shadows them), then each finder of
    `sys.meta_path` in order, the filesystem finder asked as `path_finder` (`path_spec`, or one
    that reads the workspace where a caller does) searching `path`, each other finder as `ask`
    (`ask_finder`, or one that reads the workspace where a caller does). A submodule is searched
    in its package's spec's directories, as an import searches the package's `__path__`."""
    search: Sequence[str] | None = None
    spec: importlib.machinery.ModuleSpec | None = None
    parts = name.split(".")
    for index in range(len(parts)):
        spec = find_one(".".join(parts[: index + 1]), search, path, path_finder, ask)
        if spec is None:
            return None
        search = spec.submodule_search_locations
        if search is None and index + 1 < len(parts):
            return None
    return spec


def find_one(
    fullname: str,
    search: Sequence[str] | None,
    path: Sequence[str],
    path_finder: PathFinder,
    ask: MetaFinder = ask_finder,
) -> importlib.machinery.ModuleSpec | None:
    """The spec of `fullname` one step of `find_spec` finds, searching `search` (a package's
    directories) or, for a top-level name, `path`: a built-in or frozen module first, then each
    finder of `sys.meta_path` in order, the filesystem finder asked as `path_finder`, each other
    as `ask`."""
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
