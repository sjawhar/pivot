"""Where a module comes from, as a Pivot worker imports it by name.

A leaf: it imports nothing from pivot and only modules a loky worker has loaded before its
`sys.path` is set, so `loaded_source` can load it by its file in a new interpreter started as a
worker starts (`report_worker_origins`) without changing what that interpreter's startup left.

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
    import importlib.abc  # noqa: TC004 - annotations alone; `importlib` itself is bound at run time
    from collections.abc import Callable, Iterable, Sequence

    from _typeshed.importlib import PathEntryFinderProtocol

    type PathFinder = Callable[[str, list[str]], importlib.machinery.ModuleSpec | None]
    type MetaFinder = Callable[
        [object, str, list[str] | None], importlib.machinery.ModuleSpec | None
    ]
    # The directories a package found with a spec is searched in for its submodules.
    type PackagePath = Callable[[str, importlib.machinery.ModuleSpec], Sequence[str] | None]
    # The suffixes a filesystem finder tries for a module, each with the loader it takes.
    type Loaders = tuple[tuple[str, Callable[[str, str], importlib.abc.Loader]], ...]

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
    answered by `find(entry, name)`: the first module or package wins, the portions of a
    namespace package each entry's finder reports join in a list, never a `_NamespacePath`, and
    a spec with no loader and no location list (None) raises `ImportError`, as `PathFinder`
    raises it, while one whose list is empty adds nothing and the search goes on."""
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
        if spec.submodule_search_locations is None:
            raise ImportError("spec missing loader")
        portions.extend(spec.submodule_search_locations)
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
    path_finder: PathFinder = path_spec,
    ask: MetaFinder = ask_finder,
    package_path: PackagePath = spec_path,
) -> importlib.machinery.ModuleSpec | None:
    """The spec an import of `name` finds, with `path` as `sys.path`, without importing it:
    built-in and frozen modules first (no file shadows them), then each finder of
    `sys.meta_path` in order, the filesystem finder asked as `path_finder` (`path_spec`, or one
    that reads the workspace where a caller does) searching `path`, each other finder as `ask`
    (`ask_finder`, or one that reads the workspace where a caller does). A submodule is searched
    in its package's `__path__` as `package_path` gives it: the spec's directories
    (`spec_path`), where nothing imported the package as a worker does, else the path that
    import left (`loaded_path`)."""
    search: Sequence[str] | None = None
    spec: importlib.machinery.ModuleSpec | None = None
    parts = name.split(".")
    for index in range(len(parts)):
        package = ".".join(parts[: index + 1])
        spec = find_one(package, search, path, path_finder, ask)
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


def report_worker_origins(
    report_fd: int, restored: types.ModuleType, archive: types.ModuleType
) -> None:
    """Write to file descriptor `report_fd` the origin of each module named on stdin, in an
    interpreter started as a Pivot worker starts, once given the worker's `sys.path` (also on
    stdin) as loky's `prepare()` gives it: the loaded module's origin when startup already
    imported it (by `site`, a `sitecustomize` or a `.pth` import line, or loky's own imports), else
    the origin of the spec an import would find (`find_spec`), or None when nothing would; and
    whether startup imported it, which no file the worker's `sys.path` reaches can then shadow.
    The module itself is not imported, but the package holding it is, as a worker's import of
    the module imports it first (`_import_package`): its `__init__` can extend its `__path__`
    (`pkgutil.extend_path`), and the module is searched in the path it left (`loaded_path`).
    The paths the run's writes before the stage change, which this interpreter cannot see on
    the disk, are read as those writes leave them (`restored_load.Overlay`, through `restored`,
    loaded by its file). The same overlay serves the hidden-dependency probe. An error an import
    raises is reported as a finder's is. The report has its own descriptor because startup code
    may write to stdout.

    Input: NUL-separated fields, encoded with `os.fsencode`: the number of names, the names,
    the changed entries (`restored_load.fields`), then the worker's search-path entries. Output:
    `repr` of origins, actual observed answers keyed by operation and path, and any operations
    whose answer changed during the imports. Empty-overlay disk imports are observed too, so a
    cached confirmation is checked against the exact facts its interpreter read.
    """
    fields = iter(os.fsdecode(sys.stdin.buffer.read()).split("\0"))
    names = [next(fields) for _ in range(int(next(fields)))]
    records = restored.read_fields(fields)
    path = list(fields)
    sys.path = path
    started = dict(sys.modules)
    observed = dict[tuple[str, str], object]()
    conflicts = set[tuple[str, str]]()

    def observe(op: str, found: str, answer: object) -> None:
        key = op, found
        if key not in observed:
            observed[key] = answer
        elif observed[key] != answer:
            conflicts.add(key)

    changed = restored.Overlay(
        restored.RecordsBackend(records),
        observe=observe,
        archive_spec=archive.spec,
    )
    changed.install(importlib.machinery.PathFinder)
    results = dict[str, tuple[Origin | None, bool]]()
    try:
        for name in names:
            module = started.get(name)
            if isinstance(module, types.ModuleType):
                results[name] = (of_module(module), True)
                continue
            try:
                _import_package(name)
                spec = find_spec(
                    name, path, path_finder=changed.path_spec, package_path=loaded_path
                )
            except Exception as exc:  # noqa: BLE001 - a finder's error is reported, not raised
                results[name] = (("unknown", f"{type(exc).__name__}: {exc}"), False)
            else:
                results[name] = (
                    None if spec is None else of_spec(spec, realpath=changed.realpath),
                    False,
                )
    finally:
        changed.close()
    with os.fdopen(report_fd, "w", encoding="utf-8") as report:
        report.write(
            repr(
                {
                    "origins": results,
                    "observed": tuple(
                        (op, found, answer) for (op, found), answer in sorted(observed.items())
                    ),
                    "conflicts": tuple(sorted(conflicts)),
                }
            )
        )


def _import_package(name: str) -> None:
    """Import the package holding module `name`, and each above it, as a worker's import of
    `name` imports them, each `__init__` run; nothing for a top-level name."""
    package = name.rpartition(".")[0]
    if package:
        importlib.import_module(package)
