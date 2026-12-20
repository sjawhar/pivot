"""A module's lookup by name, as an import makes it, where a view reads the workspace
(`state_dir.View`): the disk itself for the run, or a prediction's view of the run's earlier
writes, through which a module a restore of those writes leaves is found and one a removal of
them deletes is not. A lookup through a prediction's view leaves the import system's caches as it
found them, so nothing read through the view reaches the run's imports; the run drops those caches
after each of its own writes (`storage.run_writes.disk_written`), so its lookups read the disk as
a new process does. Beside `import_origin`, which stays a leaf that a new interpreter loads by its
file."""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import sys
import zipimport
from typing import TYPE_CHECKING, cast

from pivot import import_origin
from pivot import state_dir as state_dir_mod
from pivot.storage import workspace

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterable, Sequence

    from pivot.storage import restore_record

    # The suffixes a filesystem finder tries for a module, each with the loader it takes.
    type _Loaders = tuple[tuple[str, Callable[[str, str], importlib.abc.Loader]], ...]


def meta_path_spec(name: str, view: state_dir_mod.View) -> importlib.machinery.ModuleSpec | None:
    """`importlib.util.find_spec` of the top-level `name`. Through a prediction's view, the walk
    of `sys.meta_path` a worker's lookup makes (`import_origin.find_one`), with no filesystem
    finder, since `path_spec` answered for it there, and each other finder answered where the
    view reads the workspace (`finder_spec`)."""
    if view is workspace.DISK:
        return importlib.util.find_spec(name)
    return import_origin.find_one(
        name, None, (), _finds_nothing, functools.partial(finder_spec, view=view)
    )


def _finds_nothing(name: str, path: list[str]) -> None:
    """A filesystem finder that finds nothing."""
    del name, path


def finder_spec(
    finder: object, fullname: str, search: list[str] | None, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec | None:
    """What `finder`, a finder of `sys.meta_path` other than the filesystem finder, answers for
    `fullname` (searching a package's directories `search`) where `view` reads the workspace.
    Through a prediction's view, setuptools' editable finder (`_editable_mapping`) answers from
    its table, each path it tries read through the view (`_editable_spec`), as the run's lookup
    asks it after the run's earlier writes. Any other is asked as it is
    (`import_origin.ask_finder`): editables' finder reads no file, and one Pivot does not know
    reads the disk as it stands before those writes."""
    mapping = None if view is workspace.DISK else _editable_mapping(finder)
    if mapping is None:
        return import_origin.ask_finder(finder, fullname, search)
    return _editable_spec(mapping, fullname, view)


def _editable_mapping(finder: object) -> dict[str, str] | None:
    """The table of setuptools' editable finder `finder`, from each top-level name to the path
    of its package or module, without its suffix: the `MAPPING` of the module
    `__editable___<distribution>_finder` whose class `_EditableFinder` the finder is, as setuptools
    generates it (`setuptools.command.editable_wheel._FINDER_TEMPLATE`); None for any other
    finder, or a table of another form."""
    if not isinstance(finder, type) or finder.__name__ != "_EditableFinder":
        return None
    name = finder.__module__
    module = sys.modules.get(name)
    if module is None or not (name.startswith("__editable___") and name.endswith("_finder")):
        return None
    mapping: object = vars(module).get("MAPPING")
    if type(mapping) is not dict:
        return None
    table = cast("dict[object, object]", mapping)
    if not all(type(key) is str and type(value) is str for key, value in table.items()):
        return None
    return cast("dict[str, str]", table)


def _editable_spec(
    mapping: dict[str, str], fullname: str, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec | None:
    """`_EditableFinder.find_spec(fullname)` with each path it tries read through `view`: for a
    top-level name `mapping` holds, the first of its path's `__init__.py` and its path with each
    module suffix (`importlib.machinery.all_suffixes`) that exists; for an immediate submodule of
    one, the filesystem finder's answer in that path (`path_spec`); else nothing."""
    if fullname in mapping:
        candidate = pathlib.Path(mapping[fullname])
        tried = (
            candidate / "__init__.py",
            *(candidate.with_suffix(suffix) for suffix in importlib.machinery.all_suffixes()),
        )
        for path in tried:
            if state_dir_mod.exists(view, path):
                return importlib.util.spec_from_file_location(fullname, path)
        return None
    parent = fullname.rpartition(".")[0]
    if parent and parent in mapping:
        return path_spec(fullname, [mapping[parent]], view)
    return None


def path_spec(
    name: str, path: Sequence[str] | None, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec | None:
    """`importlib.machinery.PathFinder.find_spec(name, path)` as it answers where `view` reads
    the workspace, `name` the full name, as each entry's finder takes it. On the disk, each
    entry's finder's own answer (`import_origin.path_spec`). Through a prediction's view, each
    entry answered by `_entry_spec`. Either way the entries combine as the finder combines them
    (`import_origin.combined`): the first module or package wins, and the portions of a
    namespace package join."""
    if view is workspace.DISK:
        return import_origin.path_spec(name, path)
    return import_origin.combined(name, path, functools.partial(_entry_spec, view=view))


def namespace_spec(
    name: str, parent: Sequence[str] | None, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec:
    """The spec of loaded namespace package `name` as the run reads it at the stage's turn
    through `view`, a prediction's: once the run's writes drop the import caches
    (`storage.run_writes.disk_written`), the import system computes the package's portions again
    over its parent's search path (`parent`; None for `sys.path`) and keeps them only where it
    finds a namespace package there (`_NamespacePath`). So its portions are those `path_spec`
    finds through the view, else those the disk holds, as the package last computed them, else
    none; never read from its `__path__`, whose reading would compute them on the disk and keep
    finders for them."""
    namespace = importlib.machinery.ModuleSpec(name, None, is_package=True)
    namespace.submodule_search_locations = []
    for find in (functools.partial(_entry_spec, view=view), import_origin.entry_spec):
        found = import_origin.combined(name, parent, find)
        if found is not None and found.loader is None and found.submodule_search_locations:
            namespace.submodule_search_locations = list(found.submodule_search_locations)
            break
    return namespace


def held_origin(module: types.ModuleType, view: state_dir_mod.View) -> import_origin.Origin:
    """The origin of loaded module `module` as the run reads it at the stage's turn
    (`import_origin.of_module`). The run computes a loaded namespace package's portions again
    once its writes drop the import caches; where the writes a prediction's view records touch a
    path the filesystem finder tries for the package in its parent's search path
    (`_finder_touched`), its portions are those `namespace_spec` finds, each resolved through the
    view, and its `__path__` is not read."""
    spec = getattr(module, "__spec__", None)
    if (
        view is workspace.DISK
        or not isinstance(spec, importlib.machinery.ModuleSpec)
        or not import_origin.recomputed(spec)
    ):
        return import_origin.of_module(module)
    parent = _search_locations(spec.name.rpartition(".")[0], view)
    # Typed as `str`s, but a program can put any object in `sys.path`, which the finder skips.
    entries = cast("Iterable[object]", sys.path if parent is None else parent)
    if not any(
        isinstance(entry, str) and _entry_touched(view, entry, spec.name) for entry in entries
    ):
        return import_origin.of_module(module)
    return import_origin.of_spec(
        namespace_spec(spec.name, parent, view),
        realpath=lambda path: str(view.resolve(pathlib.Path(path))),
    )


def _search_locations(name: str, view: state_dir_mod.View) -> list[str] | None:
    """The directories loaded package `name` is searched in as the run reads them at the stage's
    turn, None (`sys.path`) for no name: a regular package's own, a namespace package's through
    `view` (`namespace_spec`), none where `sys.modules` holds no package of that name."""
    if not name:
        return None
    spec = getattr(sys.modules.get(name), "__spec__", None)
    if not isinstance(spec, importlib.machinery.ModuleSpec):
        return []
    if spec.submodule_search_locations is None:
        return []
    if not import_origin.recomputed(spec):
        return list(spec.submodule_search_locations)
    parent = _search_locations(name.rpartition(".")[0], view)
    return list(namespace_spec(name, parent, view).submodule_search_locations or ())


def _entry_spec(
    entry: str, name: str, view: state_dir_mod.View
) -> importlib.machinery.ModuleSpec | None:
    """What the finder of search path entry `entry` (`import_origin.entry_finder`) answers for
    `name` through `view`. An entry the view's writes remove has no finder; one that a restored
    file is or holds is read as zipimport reads an archive, from the restored bytes
    (`_archive_spec`). Python's filesystem finder, whichever hook made it, reads the directory
    through the view where the view touches a path it tries there (`_finder_touched`,
    `_directory_spec`), each with its own suffixes (`_filesystem_loaders`); so does an entry no
    hook takes on the disk, which a restore of the run's earlier writes can make a directory the
    default finder takes. Any other finder (zipimport's of an archive the view does not touch, a
    third-party hook's, a subclass of Python's with a `find_spec` of its own) is asked as the
    disk stands, and so is a filesystem finder whose paths the view does not touch
    (`import_origin.ask_entry`). Either way nothing the import system keeps is added."""
    path = _search_directory(entry)
    if view.removed(path):
        return None
    restored = view.restored(path)
    if restored is not None and restored.entry.members is not None and not restored.holds():
        return None
    if restored is not None and (restored.entry.members is None or restored.file() is not None):
        return _archive_spec(restored, path, name)
    finder, made = import_origin.entry_finder(entry)
    loaders = _filesystem_loaders(finder)
    if loaders is not None and _finder_touched(view, entry, name, loaders):
        return _directory_spec(view, entry, name, loaders)
    return None if finder is None else import_origin.ask_entry(finder, name, made=made)


def _archive_spec(
    restored: restore_record.RestoredAt, path: pathlib.Path, name: str
) -> importlib.machinery.ModuleSpec | None:
    """What zipimport answers for `name` in search path entry `path`, a file a restore of the
    run's earlier writes leaves (`restored`: a restored file, or one of a restored directory) or
    a directory inside such a file, read from the cache object the restore checks it out of, as
    the run's zipimporter reads the restored file; each location it reports named under the
    entry's own path. Nothing where the file is no archive, or where the restore names no object
    for it. zipimport's cache of the object's directory is left as it was found."""
    entry = restored.entry
    if restored.file() is not None:
        archive_path, inside = path, ""
        object_path = _checked_out(entry, restored.relpath)
    else:
        archive_path = pathlib.Path(str(path)[: len(str(path)) - len(restored.relpath) - 1])
        inside = restored.relpath
        object_path = _checked_out(entry, "")
    if object_path is None:
        return None
    archive = str(object_path)
    held = cast("dict[str, object]", vars(zipimport)["_zip_directory_cache"])
    kept = archive in held
    try:
        try:
            finder = zipimport.zipimporter(f"{archive}/{inside}" if inside else archive)
        except zipimport.ZipImportError:
            return None
        spec = finder.find_spec(name)
    finally:
        if not kept:
            held.pop(archive, None)
    if spec is None:
        return None

    def named(location: str) -> str:
        if not location.startswith(archive):
            return location
        return str(archive_path) + location[len(archive) :]

    if spec.origin is not None:
        spec.origin = named(spec.origin)
    if spec.submodule_search_locations is not None:
        spec.submodule_search_locations = [
            named(found) for found in spec.submodule_search_locations
        ]
    return spec


def _checked_out(entry: restore_record.Restored, relpath: str) -> pathlib.Path | None:
    """The cache object a restore of `entry` checks the file at `relpath` out of: its own
    checkout, or its place in the cache's tree a restored directory is linked to; None where the
    restore names neither."""
    if (checkout := entry.checkout(relpath)) is not None:
        return checkout.target
    whole = entry.checkout("")
    if relpath and entry.members is not None and whole is not None:
        return whole.target / relpath
    return None


def _entry_touched(view: state_dir_mod.View, entry: str, name: str) -> bool:
    """Whether search path entry `entry`'s finder is Python's filesystem finder, or no hook takes
    the entry on the disk, and the writes `view` records touch a path it tries for `name` there
    (`_finder_touched`)."""
    finder, _made = import_origin.entry_finder(entry)
    loaders = _filesystem_loaders(finder)
    return loaders is not None and _finder_touched(view, entry, name, loaders)


def _filesystem_loaders(finder: object | None) -> _Loaders | None:
    """The suffixes, each with the loader it takes, that `finder`, Python's filesystem finder
    (one whose `find_spec` is `FileFinder.find_spec`), tries for a module, in its order: its own
    (`FileFinder._loaders`), else the default ones (`_default_loaders`), which also stand for an
    entry no hook takes on the disk (`finder` None). None for any other finder."""
    if finder is None:
        return _default_loaders()
    if getattr(type(finder), "find_spec", None) is not importlib.machinery.FileFinder.find_spec:
        return None
    held = vars(finder).get("_loaders")
    return _default_loaders() if held is None else tuple(cast("_Loaders", held))


def _default_loaders() -> _Loaders:
    """The suffixes Python's default filesystem finder tries for a module, each with the loader
    it takes, in its order: extension modules, then source, then bytecode. Read now, as its path
    hook reads the suffix lists each time it makes a finder, so a suffix a program adds to them
    counts."""
    return (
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


def _search_directory(entry: str) -> pathlib.Path:
    """The directory a search path entry names, as its filesystem finder takes it: relative to
    the working directory, `""` the working directory itself."""
    return pathlib.Path(os.getcwd(), entry)


def _finder_touched(view: state_dir_mod.View, entry: str, name: str, loaders: _Loaders) -> bool:
    """Whether the run's earlier writes `view` records touch a path a filesystem finder with
    `loaders` tries for module `name` in search path entry `entry` (the package directory, each
    `__init__` file in it, each module file): a restore that is, holds, or is reached through a
    link by it (`View.restored`), so a dangling link the run's restore makes whole counts, or a
    removal of it, of a directory above it or of a link on the way (`View.removed`). Read
    through the view alone, before any lookup on the disk."""
    directory = _search_directory(entry)
    tail = name.rpartition(".")[2]
    package = directory / tail
    tried = (
        package,
        *(package / f"__init__{suffix}" for suffix, _loader in loaders),
        *(directory / f"{tail}{suffix}" for suffix, _loader in loaders),
    )
    return any(view.restored(path) is not None or view.removed(path) for path in tried)


def _directory_spec(
    view: state_dir_mod.View, entry: str, name: str, loaders: _Loaders
) -> importlib.machinery.ModuleSpec | None:
    """`FileFinder.find_spec(name)` of search path entry `entry` with `loaders`, its reads of
    the directory made through `view`: a package directory holding an `__init__` file, else a
    module file, else the directory as a portion of a namespace package, each suffix in the
    finder's order."""
    directory = _search_directory(entry)
    tail = name.rpartition(".")[2]
    base = directory / tail
    namespace = state_dir_mod.is_dir(view, base)
    if namespace:
        for suffix, loader in loaders:
            init = str(base / f"__init__{suffix}")
            if state_dir_mod.is_file(view, pathlib.Path(init)):
                return importlib.util.spec_from_file_location(
                    name, init, loader=loader(name, init), submodule_search_locations=[str(base)]
                )
    for suffix, loader in loaders:
        module = str(directory / f"{tail}{suffix}")
        if state_dir_mod.is_file(view, pathlib.Path(module)):
            return importlib.util.spec_from_file_location(name, module, loader=loader(name, module))
    if not namespace:
        return None
    portion = importlib.machinery.ModuleSpec(name, None)
    portion.submodule_search_locations = [str(base)]
    return portion
