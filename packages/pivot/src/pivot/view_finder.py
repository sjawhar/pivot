"""A module's lookup by name, as an import makes it, where a view reads the workspace
(`state_dir.View`): the disk itself for the run, or a prediction's view of the run's earlier
writes, through which a module a restore of those writes leaves is found and one a removal of
them deletes is not. A lookup through a prediction's view leaves the import system's caches as it
found them, so nothing read through the view reaches the run's imports; the run drops those caches
after each of its own writes (`storage.run_writes.disk_written`), so its lookups read the disk as
a new process does. Beside `import_origin`, which stays a leaf that a new interpreter loads by its
file."""

from __future__ import annotations

import _imp
import contextlib
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import io
import marshal
import os
import pathlib
import sys
import time
import types
import zipfile
import zipimport
import zlib
from typing import TYPE_CHECKING, cast

from pivot import import_origin
from pivot import state_dir as state_dir_mod
from pivot.storage import restore_record, workspace

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from pivot.storage import cache


# Each lookup below takes `published`: the cache as the run's downloads leave it
# (`cache.Published`), from which an archive a download of the run publishes is read. A caller
# that reads the disk itself, or has no model of those downloads, gives None.


def find_spec(
    name: str,
    path: Sequence[str],
    view: state_dir_mod.View,
    published: cache.Published | None,
    *,
    package_path: import_origin.PackagePath = import_origin.spec_path,
) -> importlib.machinery.ModuleSpec | None:
    """`import_origin.find_spec` of `name` on the search path `path`, each finder asked where
    `view` reads the workspace: the filesystem finder as `path_spec`, each other finder of
    `sys.meta_path` as `_finder_spec`; each package searched in the directories `package_path`
    gives."""
    return import_origin.find_spec(
        name,
        path,
        path_finder=functools.partial(path_spec, view=view, published=published),
        ask=functools.partial(_finder_spec, view=view, published=published),
        package_path=package_path,
    )


def extended_package_path(
    path: Sequence[str], view: state_dir_mod.View, published: cache.Published | None
) -> import_origin.PackagePath:
    """How a worker whose `sys.path` is `path` searches each package of one lookup
    (`find_spec`) once the run's earlier writes `view` records ran: a package this process holds
    from the file the lookup finds, whose `__init__` left a `__path__` past its spec's
    directories, where those writes leave that file as it is but write or delete a directory
    `pkgutil.extend_path` scans for it (`_scanned_touched`), in the path that call gives it then
    (`_extended`), since this process's confirming interpreter reads the disk before those
    writes; any other in its spec's directories (`import_origin.spec_path`), that interpreter's
    import deciding, given an `__init__` the writes change as they leave it. Each package of the
    lookup is searched in its parent's path so given, a top-level one in `path`."""
    searched = dict[str, list[str] | None]()

    def package_path(name: str, spec: importlib.machinery.ModuleSpec) -> list[str] | None:
        own = spec.submodule_search_locations
        parent = name.rpartition(".")[0]
        found = None if own is None else list(own)
        search = path if not parent else (searched.get(parent) or ())
        if (
            own is not None
            and list(import_origin.loaded_path(name, spec) or ()) != found
            and not _file_touched(spec.origin, view)
            and _scanned_touched(name, search, view)
        ):
            found = _extended(name, list(own), search, view, published)
        searched[name] = found
        return found

    return package_path


def _file_touched(origin: str | None, view: state_dir_mod.View) -> bool:
    """Whether the writes `view` records restore or remove the file at `origin`."""
    if origin is None:
        return False
    file = pathlib.Path(origin)
    return view.removed(file) or view.restored(file) is not None


def _scanned_touched(name: str, search: Sequence[str], view: state_dir_mod.View) -> bool:
    """Whether the writes `view` records write or delete a directory `pkgutil.extend_path` scans
    for package `name` in an entry of `search` (its last name there), or write inside one."""
    tail = name.rpartition(".")[2]
    for entry in search:
        directory = _search_directory(entry) / tail
        if (
            view.removed(directory)
            or view.restored(directory) is not None
            or bool(view.restored_in(directory))
        ):
            return True
    return False


def _extended(
    name: str,
    own: list[str],
    search: Sequence[str],
    view: state_dir_mod.View,
    published: cache.Published | None,
) -> list[str]:
    """`pkgutil.extend_path(own, name)` once the run's earlier writes ran, where `view` reads the
    workspace, the package's parent searching `search`: after the directories `own`, each
    portion the finder of an entry of `search` reports for the package's last name
    (`_entry_spec`), then each line of that entry's `<name>.pkg` file (`_view_bytes`), as that
    call adds them."""
    extended = list(own)
    tail = name.rpartition(".")[2]
    for entry in search:
        found = _entry_spec(entry, tail, view, published)
        portions = () if found is None else (found.submodule_search_locations or ())
        extended.extend(portion for portion in portions if portion not in extended)
        listed = _view_bytes(_search_directory(entry) / f"{name}.pkg", view, published)
        if listed is not None:
            extended.extend(
                line
                for line in listed.decode(errors="replace").splitlines()
                if line and not line.startswith("#")
            )
    return extended


def _view_bytes(
    path: pathlib.Path, view: state_dir_mod.View, published: cache.Published | None
) -> bytes | None:
    """The bytes of the file at `path` once the run's earlier writes ran: those a restore of them
    leaves (`restored_bytes`), else the disk's; None where no file stands there or neither gives
    its bytes."""
    if not state_dir_mod.is_file(view, path):
        return None
    restored = view.restored(path)
    if restored is not None:
        return None if published is None else restored_bytes(restored, published)
    try:
        return view.resolve(path).read_bytes()
    except OSError:
        return None


def meta_path_spec(
    name: str, view: state_dir_mod.View, published: cache.Published | None
) -> importlib.machinery.ModuleSpec | None:
    """`importlib.util.find_spec` of the top-level `name`. Through a prediction's view, the walk
    of `sys.meta_path` a worker's lookup makes (`import_origin.find_one`), with no filesystem
    finder, since `path_spec` answered for it there, and each other finder answered where the
    view reads the workspace (`_finder_spec`)."""
    if view is workspace.DISK:
        return importlib.util.find_spec(name)
    return import_origin.find_one(
        name,
        None,
        (),
        _finds_nothing,
        functools.partial(_finder_spec, view=view, published=published),
    )


def _finds_nothing(name: str, path: list[str]) -> None:
    """A filesystem finder that finds nothing."""
    del name, path


def _finder_spec(
    finder: object,
    fullname: str,
    search: list[str] | None,
    view: state_dir_mod.View,
    published: cache.Published | None,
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
    return _editable_spec(mapping, fullname, view, published)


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
    mapping: dict[str, str],
    fullname: str,
    view: state_dir_mod.View,
    published: cache.Published | None,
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
        return path_spec(fullname, [mapping[parent]], view, published)
    return None


def editable_answers(
    view: state_dir_mod.View, published: cache.Published | None
) -> dict[str, tuple[importlib.machinery.ModuleSpec | None, importlib.machinery.ModuleSpec | None]]:
    """Each top-level name a setuptools editable finder of `sys.meta_path` maps
    (`_editable_mapping`; the first such finder answers for a name two of them map), with its
    answer where `view` reads the workspace (`_editable_spec`) and the finder's own answer on the
    disk (`import_origin.ask_finder`); a name whose finder raises on the disk is left out. None
    on the disk itself."""
    answers = dict[
        str, tuple[importlib.machinery.ModuleSpec | None, importlib.machinery.ModuleSpec | None]
    ]()
    if view is workspace.DISK:
        return answers
    mapped = set[str]()
    for finder in tuple(sys.meta_path):
        mapping = _editable_mapping(finder)
        if mapping is None:
            continue
        for name in sorted(mapping.keys() - mapped):
            seen = _editable_spec(mapping, name, view, published)
            try:
                disk = import_origin.ask_finder(finder, name, None)
            except Exception:  # noqa: BLE001 - a finder's error tells no file it loads
                continue
            answers[name] = (seen, disk)
        mapped.update(mapping)
    return answers


def restored_bytes(restored: restore_record.RestoredAt, published: cache.Published) -> bytes | None:
    """The bytes of the file a restore of the run's earlier writes leaves (`restored`), as the
    run reads them once its downloads ran (`cache.Published.file_bytes`): the cache's object, or
    the remote's, read whole, for an object a download of the run publishes first, whose failed
    read the walk names once. None where the restore leaves no file there, or neither gives
    the bytes."""
    record = restored.file()
    if record is None:
        return None
    try:
        return published.file_bytes(record["hash"])
    except OSError:
        return None


def path_spec(
    name: str,
    path: Sequence[str] | None,
    view: state_dir_mod.View,
    published: cache.Published | None,
) -> importlib.machinery.ModuleSpec | None:
    """`importlib.machinery.PathFinder.find_spec(name, path)` as it answers where `view` reads
    the workspace, `name` the full name, as each entry's finder takes it. On the disk, each
    entry's finder's own answer (`import_origin.path_spec`). Through a prediction's view, each
    entry answered by `_entry_spec`. Either way the entries combine as the finder combines them
    (`import_origin.combined`): the first module or package wins, and the portions of a
    namespace package join."""
    if view is workspace.DISK:
        return import_origin.path_spec(name, path)
    return import_origin.combined(
        name, path, functools.partial(_entry_spec, view=view, published=published)
    )


def namespace_spec(
    name: str,
    parent: Sequence[str] | None,
    view: state_dir_mod.View,
    published: cache.Published | None,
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
    for find in (
        functools.partial(_entry_spec, view=view, published=published),
        import_origin.entry_spec,
    ):
        found = import_origin.combined(name, parent, find)
        if found is not None and found.loader is None and found.submodule_search_locations:
            namespace.submodule_search_locations = list(found.submodule_search_locations)
            break
    return namespace


def held_origin(
    module: types.ModuleType, view: state_dir_mod.View, published: cache.Published | None
) -> import_origin.Origin:
    """The origin of loaded module `module` as the run reads it at the stage's turn
    (`import_origin.of_module`). The run computes a loaded namespace package's portions again
    once its writes drop the import caches, over its parent's search path as `_NamespacePath`
    reads it (`_search_locations`). Where the writes a prediction's view records touch a path
    the filesystem finder tries for the package in an entry of that path (`_entry_touched`), as
    the view computes it or as it stands before those writes, so a portion the writes remove
    counts with one they add, the package's portions are those `namespace_spec` finds over the
    path the view computes, each resolved through the view, and its `__path__` is not read."""
    spec = getattr(module, "__spec__", None)
    if (
        view is workspace.DISK
        or not isinstance(spec, importlib.machinery.ModuleSpec)
        or not import_origin.recomputed(spec)
    ):
        return import_origin.of_module(module)
    parent_name = spec.name.rpartition(".")[0]
    parent = _search_locations(parent_name, view, published)
    if parent is None:
        # Typed as `str`s, but a program can put any object in `sys.path`, which the finder skips.
        entries = cast("list[object]", sys.path)
    else:
        before = cast("list[object]", _search_locations(parent_name, workspace.DISK, None))
        entries = [*parent, *(entry for entry in before if entry not in parent)]
    if not any(
        isinstance(entry, str) and _entry_touched(view, entry, spec.name) for entry in entries
    ):
        return import_origin.of_module(module)
    return import_origin.of_spec(
        namespace_spec(spec.name, parent, view, published), realpath=state_dir_mod.resolver(view)
    )


def _search_locations(
    name: str, view: state_dir_mod.View, published: cache.Published | None
) -> list[str] | None:
    """The search path of loaded package `name` as `_NamespacePath` reads it for a namespace
    package inside it (`sys.modules[name].__path__`) at the stage's turn, through `view`: None
    (`sys.path`) for no name; a `__path__` that is a list as it stands, a regular package's own or
    the one its `__init__` extends (`pkgutil.extend_path`), which its spec does not hold; the
    portions of a namespace package's, which the import system computes again, through `view`
    (`namespace_spec`, over its own parent's search path); none where `sys.modules` holds no
    package of that name."""
    if not name:
        return None
    # The attribute alone: iterating a namespace package's computes its portions on the disk.
    path: object = getattr(sys.modules.get(name), "__path__", None)
    if path is None:
        return []
    if isinstance(path, list | tuple):
        return list(cast("list[str] | tuple[str, ...]", path))
    parent = _search_locations(name.rpartition(".")[0], view, published)
    return list(namespace_spec(name, parent, view, published).submodule_search_locations or ())


def _entry_spec(
    entry: str, name: str, view: state_dir_mod.View, published: cache.Published | None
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
        return _archive_spec(restored, path, name, published)
    finder, made = import_origin.entry_finder(entry)
    loaders = _filesystem_loaders(finder)
    if loaders is not None and _finder_touched(view, entry, name, loaders):
        return _directory_spec(view, entry, name, loaders)
    return None if finder is None else import_origin.ask_entry(finder, name, made=made)


def _archive_spec(
    restored: restore_record.RestoredAt,
    path: pathlib.Path,
    name: str,
    published: cache.Published | None,
) -> importlib.machinery.ModuleSpec | None:
    """What zipimport answers for `name` in search path entry `path`, a file a restore of the
    run's earlier writes leaves (`restored`: a restored file, or one of a restored directory) or
    a directory inside such a file, each location it reports named under the entry's own path,
    with the bytes the run's zipimporter reads once the run's downloads ran. An object a download
    publishes is read whole (`cache.Published.object_bytes`) and answered in memory
    (`_memory_archive_spec`), no file written; a failed read, which the walk's reader names once,
    finds nothing. Any other is read by zipimport from the cache object the restore checks it
    out of, and zipimport's cache of archive directories is left as it was found. Nothing where
    the file is no archive, or where neither gives it."""
    if restored.file() is not None:
        archive_at, archive_path, inside = restored, path, ""
    else:
        archive_at = restore_record.RestoredAt(restored.entry, "")
        archive_path = pathlib.Path(str(path)[: len(str(path)) - len(restored.relpath) - 1])
        inside = restored.relpath
    record = archive_at.file()
    if record is not None and published is not None:
        data = published.object_bytes(record["hash"])
        if data is not None:
            return _memory_archive_spec(data, archive_path, inside, name)
    object_path = _checked_out(archive_at.entry, archive_at.relpath)
    if object_path is None:
        return None
    archive = str(object_path)
    with _zip_directories_kept():
        try:
            finder = zipimport.zipimporter(f"{archive}/{inside}" if inside else archive)
        except zipimport.ZipImportError:
            return None
        spec = finder.find_spec(name)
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


@contextlib.contextmanager
def _zip_directories_kept() -> Iterator[None]:
    """Leave zipimport's cache of archive directories as the block found it: a zipimporter made
    inside reads its archive's directory into that cache, and each one it adds is dropped once
    the block ends, so a later import reads the archive again."""
    held = cast("dict[str, object]", vars(zipimport)["_zip_directory_cache"])
    found = set(held)
    try:
        yield
    finally:
        for archive in held.keys() - found:
            held.pop(archive, None)


# The members zipimport tries for a module in an archive, in its order
# (`zipimport._zip_searchorder`): each suffix after the module's path, whether it is bytecode, and
# whether it makes the module a package.
_ARCHIVE_FORMS = (
    ("/__init__.pyc", True, True),
    ("/__init__.py", False, True),
    (".pyc", True, False),
    (".py", False, False),
)

# The origin zipimport gives a module it finds but cannot load from any member
# (`importlib.util.spec_from_file_location` once `get_filename` fails).
_UNKNOWN_ORIGIN = "<unknown>"


class _DownloadedArchiveLoader(importlib.abc.Loader):
    """The loader of a spec found in an archive a download of the run publishes
    (`_memory_archive_spec`), where the run's zipimporter of the downloaded file loads the
    module. A prediction compares only where a module comes from, so it loads nothing."""


def _memory_archive_spec(
    data: bytes, archive: pathlib.Path, inside: str, name: str
) -> importlib.machinery.ModuleSpec | None:
    """`zipimport.zipimporter(f"{archive}/{inside}").find_spec(name)` where the file at
    `archive` holds the archive `data`, read in memory: the first member of zipimport's forms
    present for the module (`_ARCHIVE_FORMS`) gives whether it is a package, its origin is the
    first of them whose code zipimport takes (`_archive_origin`), and with none present, a
    directory there is a portion of a namespace package. Nothing where `data` is no archive.
    Raises what zipimport raises past an import error: a source member that does not compile, a
    bytecode member that does not unmarshal."""
    try:
        opened = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError, EOFError, ValueError):
        return None
    with opened:
        members = {member.filename: member for member in opened.infolist()}
        tail = name.rpartition(".")[2]
        module = f"{inside}/{tail}" if inside else tail
        package = next(
            (package for suffix, _code, package in _ARCHIVE_FORMS if module + suffix in members),
            None,
        )
        if package is None:
            if f"{module}/" not in members:
                return None
            portion = importlib.machinery.ModuleSpec(name, None, is_package=True)
            portion.submodule_search_locations = [f"{archive}/{module}"]
            return portion
        origin = _archive_origin(opened, members, module, archive)
    spec = importlib.machinery.ModuleSpec(
        name, _DownloadedArchiveLoader(), origin=origin, is_package=package
    )
    spec.has_location = True
    if package:
        spec.submodule_search_locations = [os.path.split(origin)[0]]
    return spec


# What reading a member of an archive in memory raises where zipimport's own read of it fails:
# a bad header, a compression method it cannot undo, data that does not decompress.
_MEMBER_READ_ERRORS = (
    zipfile.BadZipFile,
    OSError,
    EOFError,
    RuntimeError,
    NotImplementedError,
    zlib.error,
)


def _archive_origin(
    opened: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo], module: str, archive: pathlib.Path
) -> str:
    """The file zipimport loads module `module` (its path in the archive `opened`, whose
    members are `members`, without a suffix) from, named under `archive`: the first of its forms
    (`_ARCHIVE_FORMS`) whose code it takes, a source member compiled, a bytecode member checked
    as `_bytecode_taken` checks it; `_UNKNOWN_ORIGIN` where none is taken or a member cannot be
    read, as zipimport's `get_filename` then fails."""
    for suffix, bytecode, _package in _ARCHIVE_FORMS:
        member = members.get(module + suffix)
        if member is None:
            continue
        origin = f"{archive}/{member.filename}"
        try:
            content = opened.read(member)
        except _MEMBER_READ_ERRORS:
            return _UNKNOWN_ORIGIN
        if bytecode:
            if _bytecode_taken(content, members.get(member.filename[:-1]), opened, origin):
                return origin
            continue
        # zipimport compiles the source member to choose it, so one that does not compile raises
        compile(
            content.replace(b"\r\n", b"\n").replace(b"\r", b"\n"), origin, "exec", dont_inherit=True
        )
        return origin
    return _UNKNOWN_ORIGIN


def _bytecode_taken(
    data: bytes, source: zipfile.ZipInfo | None, opened: zipfile.ZipFile, origin: str
) -> bool:
    """Whether zipimport takes bytecode member `data` (`zipimport._unmarshal_code`), the source
    member beside it in the archive `opened` being `source`: this interpreter's magic number and
    known flags; a hash-based header whose check `_imp.check_hash_based_pycs` asks for, against
    the hash of the source's bytes where they can be read; else a timestamp header matching the
    source's time within a second and its size; then a code object unmarshalled.

    Raises:
        EOFError: A header shorter than 16 bytes.
        TypeError: The unmarshalled object is no code object; or what `marshal.loads` raises.
    """
    if data[:4] != importlib.util.MAGIC_NUMBER:
        return False
    if len(data) < 16:  # noqa: PLR2004 - a bytecode header's size
        raise EOFError(f"reached EOF while reading pyc header of {origin!r}")
    flags = int.from_bytes(data[4:8], "little")
    if flags & ~0b11:
        return False
    if flags & 0b1:
        check = _imp.check_hash_based_pycs
        if source is not None and check != "never" and (flags & 0b10 or check == "always"):
            try:
                source_bytes = opened.read(source)
            except _MEMBER_READ_ERRORS:
                return False
            if importlib.util.source_hash(source_bytes) != data[8:16]:
                return False
    elif source is not None:
        mtime = time.mktime((*source.date_time, -1, -1, -1))
        if (
            abs(int.from_bytes(data[8:12], "little") - mtime) > 1
            or int.from_bytes(data[12:16], "little") != source.file_size
        ):
            return False
    if not isinstance(marshal.loads(data[16:]), types.CodeType):
        raise TypeError(f"compiled module {origin!r} is not a code object")
    return True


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
    (`_finder_touched`). A zipimporter a path hook makes for an archive the import system has not
    met leaves zipimport's cache as it was found (`_zip_directories_kept`)."""
    with _zip_directories_kept():
        finder, _made = import_origin.entry_finder(entry)
    loaders = _filesystem_loaders(finder)
    return loaders is not None and _finder_touched(view, entry, name, loaders)


def _filesystem_loaders(finder: object | None) -> import_origin.Loaders | None:
    """The suffixes, each with the loader it takes, that `finder`, Python's filesystem finder
    (one whose `find_spec` is `FileFinder.find_spec`), tries for a module, in its order: its own
    (`FileFinder._loaders`), else the default ones (`import_origin.default_loaders`), which also
    stand for an entry no hook takes on the disk (`finder` None). None for any other finder."""
    if finder is None:
        return import_origin.default_loaders()
    if getattr(type(finder), "find_spec", None) is not importlib.machinery.FileFinder.find_spec:
        return None
    held = vars(finder).get("_loaders")
    if held is None:
        return import_origin.default_loaders()
    return tuple(cast("import_origin.Loaders", held))


def _search_directory(entry: str) -> pathlib.Path:
    """The directory a search path entry names, as its filesystem finder takes it: relative to
    the working directory, `""` the working directory itself."""
    return pathlib.Path(os.getcwd(), entry)


def _finder_touched(
    view: state_dir_mod.View, entry: str, name: str, loaders: import_origin.Loaders
) -> bool:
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
    view: state_dir_mod.View, entry: str, name: str, loaders: import_origin.Loaders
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
