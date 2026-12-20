"""A module's lookup by name, as an import makes it, where a view reads the workspace
(`state_dir.View`): the disk itself for the run, or a prediction's view of the run's earlier
writes, through which a module a restore of those writes leaves is found and one a removal of
them deletes is not. A lookup through a prediction's view leaves the import system's caches as it
found them, so nothing read through the view reaches the run's imports, and the run drops those
caches after each of its own writes (`disk_written`), so its lookups read the disk as a new
process does. Beside `import_origin`, which stays a leaf that a new interpreter loads by its
file."""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import sys
from typing import TYPE_CHECKING, Final, cast

from pivot import import_origin
from pivot import state_dir as state_dir_mod
from pivot.storage import workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

# The suffixes a directory's filesystem finder tries for a module, each with the loader it takes,
# in its order: extension modules, then source, then bytecode (`importlib.machinery.FileFinder`).
_FINDER_LOADERS: Final[tuple[tuple[str, Callable[[str, str], importlib.abc.Loader]], ...]] = (
    *(
        (suffix, importlib.machinery.ExtensionFileLoader)
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    ),
    *(
        (suffix, importlib.machinery.SourceFileLoader)
        for suffix in importlib.machinery.SOURCE_SUFFIXES
    ),
    *(
        (suffix, importlib.machinery.SourcelessFileLoader)
        for suffix in importlib.machinery.BYTECODE_SUFFIXES
    ),
)

# How many batches of writes the run has made to the workspace in this process
# (`disk_written`). Process-wide, as the import system's caches it goes with are: the run's
# writes and the fingerprints that read the disk after them run on different threads.
_disk_writes = 0


def disk_written() -> None:
    """Note a batch of the run's writes to the workspace (a restore or a removal): drop the
    import system's caches of directories it listed and of path entries it found missing
    (`importlib.invalidate_caches`), so the run's next lookup reads the disk as a new process
    does, then start a new generation of disk reads (`disk_writes`). A prediction writes
    nothing, so it never calls this."""
    global _disk_writes
    importlib.invalidate_caches()
    _disk_writes += 1


def disk_writes() -> int:
    """The generation of the run's writes (`disk_written`): a disk read made at an earlier one
    may no longer answer as it did."""
    return _disk_writes


def meta_path_spec(name: str, view: state_dir_mod.View) -> importlib.machinery.ModuleSpec | None:
    """`importlib.util.find_spec` of the top-level `name`. Through a prediction's view, the walk
    of `sys.meta_path` a worker's lookup makes (`import_origin.find_one`), with no filesystem
    finder, since `path_spec` answered for it there."""
    if view is workspace.DISK:
        return importlib.util.find_spec(name)
    return import_origin.find_one(name, None, (), _finds_nothing)


def _finds_nothing(name: str, path: list[str]) -> None:
    """A filesystem finder that finds nothing."""
    del name, path


def path_spec(
    name: str, path: Sequence[str] | None, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec | None:
    """`importlib.machinery.PathFinder.find_spec(name, path)` as it answers where `view` reads
    the workspace. On the disk, its own answer. Through a prediction's view, each entry of the
    search path answered by `_entry_spec`, combined as the finder combines its entries: the first
    module or package wins, and the directories of a namespace package join."""
    if view is workspace.DISK:
        return importlib.machinery.PathFinder.find_spec(name, path)
    return _combined(name, path, functools.partial(_entry_spec, view=view))


def namespace_spec(
    name: str, parent: Sequence[str] | None, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec:
    """The spec of loaded namespace package `name` as the run reads it at the stage's turn
    through `view`, a prediction's: once the run's writes drop the import caches
    (`disk_written`), the import system computes the package's portions again over its parent's
    search path (`parent`; None for `sys.path`) and keeps them only where it finds a namespace
    package there (`_NamespacePath`). So its portions are those `path_spec` finds through the
    view, else those the disk holds, as the package last computed them, else none; never read
    from its `__path__`, whose reading would compute them on the disk and keep finders for them."""
    namespace = importlib.machinery.ModuleSpec(name, None, is_package=True)
    namespace.submodule_search_locations = []
    for entry_spec in (functools.partial(_entry_spec, view=view), _held_spec):
        found = _combined(name, parent, entry_spec)
        if found is not None and found.loader is None and found.submodule_search_locations:
            namespace.submodule_search_locations = list(found.submodule_search_locations)
            break
    return namespace


def _combined(
    name: str,
    path: Sequence[str] | None,
    entry_spec: Callable[[str, str], importlib.machinery.ModuleSpec | None],
) -> importlib.machinery.ModuleSpec | None:
    """`PathFinder.find_spec(name, path)` with each search path entry answered by `entry_spec`:
    the first module or package wins, and the directories of a namespace package join."""
    portions = list[str]()
    # Typed as `str`s, but a program can put any object in `sys.path`, which the finder skips.
    entries = cast("Iterable[object]", sys.path if path is None else path)
    for entry in entries:
        if not isinstance(entry, str):
            continue
        spec = entry_spec(entry, name)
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


def _entry_spec(
    entry: str, name: str, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec | None:
    """The filesystem finder's answer for `name` in search path entry `entry` through `view`: its
    reads of the directory made through the view where the view touches a path it tries there
    (`_finder_touched`, `_directory_spec`), else its own answer on the disk (`_held_spec`), which
    the run's writes leave as it is. Either way nothing the import system keeps is added."""
    if _finder_touched(view, entry, name):
        return _directory_spec(view, entry, name)
    return _held_spec(entry, name)


def _held_spec(entry: str, name: str) -> importlib.machinery.ModuleSpec | None:
    """`PathFinder.find_spec(name, [entry])` on the disk with no finder kept for the entry: the
    finder `sys.path_importer_cache` holds for it (whose own listing follows the disk), else one
    the path hooks make now, kept nowhere, whose own caches it drops once it answered, so a later
    finder reads the disk again."""
    if not entry:
        try:
            entry = os.getcwd()
        except FileNotFoundError:
            return None
    if entry in sys.path_importer_cache:
        held = sys.path_importer_cache[entry]
        return None if held is None else held.find_spec(name)
    for hook in sys.path_hooks:
        try:
            finder = hook(entry)
        except ImportError:
            continue
        try:
            return finder.find_spec(name)
        finally:
            if (invalidate := getattr(finder, "invalidate_caches", None)) is not None:
                invalidate()
    return None


def _search_directory(entry: str) -> pathlib.Path:
    """The directory a search path entry names, as its filesystem finder takes it: relative to
    the working directory, `""` the working directory itself."""
    return pathlib.Path(os.getcwd(), entry)


def _finder_touched(view: state_dir_mod.View, entry: str, name: str) -> bool:
    """Whether the run's earlier writes `view` records touch a path the filesystem finder tries
    for module `name` in search path entry `entry` (the package directory, each `__init__` file
    in it, each module file): a restore that is, holds, or is reached through a link by it
    (`View.restored`), so a dangling link the run's restore makes whole counts, or a removal of
    it, of a directory above it or of a link on the way (`View.removed`). Read through the view
    alone, before any lookup on the disk."""
    directory = _search_directory(entry)
    tail = name.rpartition(".")[2]
    package = directory / tail
    tried = (
        package,
        *(package / f"__init__{suffix}" for suffix, _loader in _FINDER_LOADERS),
        *(directory / f"{tail}{suffix}" for suffix, _loader in _FINDER_LOADERS),
    )
    return any(view.restored(path) is not None or view.removed(path) for path in tried)


def _directory_spec(
    view: state_dir_mod.View, entry: str, name: str
) -> importlib.machinery.ModuleSpec | None:
    """`FileFinder.find_spec(name)` of search path entry `entry`, its reads of the directory made
    through `view`: a package directory holding an `__init__` file, else a module file, else the
    directory as a portion of a namespace package, each suffix in the finder's order."""
    directory = _search_directory(entry)
    tail = name.rpartition(".")[2]
    base = directory / tail
    namespace = state_dir_mod.is_dir(view, base)
    if namespace:
        for suffix, loader in _FINDER_LOADERS:
            init = str(base / f"__init__{suffix}")
            if state_dir_mod.is_file(view, pathlib.Path(init)):
                return importlib.util.spec_from_file_location(
                    name, init, loader=loader(name, init), submodule_search_locations=[str(base)]
                )
    for suffix, loader in _FINDER_LOADERS:
        module = str(directory / f"{tail}{suffix}")
        if state_dir_mod.is_file(view, pathlib.Path(module)):
            return importlib.util.spec_from_file_location(name, module, loader=loader(name, module))
    if not namespace:
        return None
    portion = importlib.machinery.ModuleSpec(name, None)
    portion.submodule_search_locations = [str(base)]
    return portion
