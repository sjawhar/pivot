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
    from collections.abc import Callable, Iterable, Sequence

    from _typeshed.importlib import PathEntryFinderProtocol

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


def entry_finder(
    entry: str, asked: Callable[[object], None] | None = None
) -> PathEntryFinderProtocol | None:
    """The finder `PathFinder` asks for search path entry `entry` on the disk: for an absolute
    entry, the finder `sys.path_importer_cache` holds for it (whose own listing follows the
    disk); else one the path hooks make now from the entry's text, kept nowhere; None where no
    hook takes the entry. A relative entry's held finder searches the working directory it was
    made in, and a new worker makes its own in this one; a hook keyed on the entry's exact text
    (setuptools' editable namespace finder's placeholder) takes it as it stands. `asked` is given
    each hook before it is called, so a caller that records what its lookup read sees each hook
    the lookup asked as it is (`view_finder`)."""
    if not entry:
        try:
            entry = os.getcwd()
        except FileNotFoundError:
            return None
    if os.path.isabs(entry) and entry in sys.path_importer_cache:
        return sys.path_importer_cache[entry]
    for hook in sys.path_hooks:
        if asked is not None:
            asked(hook)
        try:
            return hook(entry)
        except ImportError:
            continue
    return None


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
    the module imports it first (`_import_package`): its `__init__` can extend its `__path__`
    (`pkgutil.extend_path`), and the module is searched in the path it left (`loaded_path`).
    The paths the run's writes before the stage change, which this interpreter cannot see on
    the disk, are read by its imports as those writes leave them (`restored_load.Overlay`,
    through `restored`, over the records of `records`, with the walk of `walk` and the archive
    reader of `archive`, each loaded by its file), every file loader's read of such a path
    included (`pkgutil.get_data` too). Any other file the code it runs reads itself, outside the
    import system (an `__init__` that opens a data file), is read as the disk stands before those
    writes: the accepted file-read case (`docs/concepts/caching.md`). The same overlay serves the
    hidden-dependency probe. An error an import raises is reported as a finder's is. The report
    has its own descriptor because startup code may write to stdout.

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
                    "platform_limits": list(restored.PLATFORM_LIMITS),
                }
            )
        )


def _import_package(name: str) -> None:
    """Import the package holding module `name`, and each above it, as a worker's import of
    `name` imports them, each `__init__` run; nothing for a top-level name."""
    package = name.rpartition(".")[0]
    if package:
        importlib.import_module(package)
