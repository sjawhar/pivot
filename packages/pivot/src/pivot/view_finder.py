"""Parent bindings for the shared import lookup over the run's disk or a prediction's view."""

from __future__ import annotations

import contextlib
import errno
import importlib.machinery
import os
import pathlib
import stat
import sys
import tempfile
import zipimport
from typing import TYPE_CHECKING, NamedTuple, cast, override

from pivot import (
    config,
    depth_bound,
    import_origin,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
)
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, lock, restore_record, workspace

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator, Sequence

    Observer = Callable[[str, str, object], None]


class ViewBackend:
    """Component facts and bytes from the parent's view, for the shared Overlay algorithm
    (`restored_load.Backend`). With `facts`, each restore it consults through a prediction's view
    is recorded, its digest or None (`restored`)."""

    def __init__(
        self, foresee: lock.ForeseenStores | None, facts: _LookupFacts | None = None
    ) -> None:
        self.foresee: lock.ForeseenStores | None = foresee
        self.view: state_dir_mod.View = lock.view_of(foresee)
        self._facts: _LookupFacts | None = facts

    def entry(self, path: str) -> tuple[int | None, bool, bool]:
        if self.foresee is None:
            return workspace.disk_entry(path)
        return self.foresee.view.import_entry(pathlib.Path(path))

    def link(self, path: str) -> str:
        return (
            os.readlink(path)
            if self.foresee is None
            else self.foresee.view.import_link(pathlib.Path(path))
        )

    def searchable(self, path: str) -> tuple[bool, bool]:
        if self.foresee is None:
            return state_dir_mod.effective_access(path, os.X_OK), False
        return self.foresee.view.import_searchable(pathlib.Path(path))

    def listdir(self, path: str) -> list[str]:
        if self.foresee is None:
            return workspace.DISK.listdir(path)
        return restore_record.listed_names(pathlib.Path(path), self.view)

    def digest(self, path: str) -> str | None:
        # The disk restores nothing (`Disk.restored`): no digest, and no restore to record.
        if self.foresee is None:
            return None
        restored = self.view.restored(pathlib.Path(path))
        record = None if restored is None else restored.file()
        digest = None if record is None else record["hash"]
        if self._facts is not None:
            self._facts.observe("restored", path, digest)
        return digest

    def read_bytes(self, path: str) -> bytes:
        if self.foresee is not None:
            restored = self.view.restored(pathlib.Path(path))
            if restored is not None:
                record = restored.file()
                if record is None:
                    raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
                try:
                    return self.foresee.published.file_bytes(record["hash"])
                except OSError:
                    # The bytes of a recorded digest the cache cannot give: no fact of the lookup.
                    if self._facts is not None:
                        self._facts.observe("unmodelled", "restored bytes", True)
                    raise
        with open(path, "rb") as file:
            return file.read()

    def extension(self, path: str) -> str | None:
        """None: the parent's lookup runs no module it finds, so it makes no copy to run one."""
        del path


def overlay(
    foresee: lock.ForeseenStores | None, observe: Observer | None = None
) -> restored_load.Overlay:
    """The same entry lookup used by both children, backed by the parent's view. Each search
    path entry's finder is the one a new worker would ask (`import_origin.entry_finder`): a
    relative entry's finder this process holds searches the directory it was made in. With
    `observe`, it is given each fact the lookup reads (`_LookupFacts`)."""
    return _overlay(foresee, None if observe is None else _LookupFacts(observe))


def _overlay(
    foresee: lock.ForeseenStores | None, facts: _LookupFacts | None
) -> restored_load.Overlay:
    if facts is None:
        return restored_load.Overlay(
            ViewBackend(foresee),
            path_walk.resolve_path,
            restored_archive,
            importer=import_origin.entry_finder,
        )
    return restored_load.Overlay(
        ViewBackend(foresee, facts),
        path_walk.resolve_path,
        restored_archive,
        observe=facts.seen,
        importer=facts.entry_finder,
        asked=facts.asked,
    )


def find_spec(
    name: str,
    path: Sequence[str],
    foresee: lock.ForeseenStores | None,
    *,
    package_path: import_origin.PackagePath = import_origin.spec_path,
    observe: Observer | None = None,
) -> importlib.machinery.ModuleSpec | None:
    facts = None if observe is None else _LookupFacts(observe)
    reads = _overlay(foresee, facts)
    with _zip_directories_kept():
        return import_origin.find_spec(
            name,
            path,
            path_finder=reads.path_spec,
            ask=reads.finder_spec,
            package_path=package_path,
            seen=None if facts is None else facts.meta_path,
        )


def path_spec(
    name: str,
    path: Sequence[str] | None,
    foresee: lock.ForeseenStores | None,
    *,
    observe: Observer | None = None,
) -> importlib.machinery.ModuleSpec | None:
    with _zip_directories_kept():
        return overlay(foresee, observe).path_spec(name, path)


def meta_path_spec(
    name: str,
    foresee: lock.ForeseenStores | None,
    *,
    observe: Observer | None = None,
) -> importlib.machinery.ModuleSpec | None:
    facts = None if observe is None else _LookupFacts(observe)
    return import_origin.find_one(
        name,
        None,
        (),
        _finds_nothing,
        _overlay(foresee, facts).finder_spec,
        seen=None if facts is None else facts.meta_path,
    )


def _finds_nothing(name: str, path: list[str]) -> None:
    del name, path


def namespace_spec(
    name: str,
    parent: Sequence[str] | None,
    foresee: lock.ForeseenStores | None,
    *,
    observe: Observer | None = None,
) -> importlib.machinery.ModuleSpec:
    """The spec of the held namespace package `name` once the run's earlier writes ran, its
    portions computed again in its parent's search locations `parent` (None: `sys.path`), as
    its `_NamespacePath` computes them: the portions found, else, where nothing or a regular
    package is found, the portions it holds."""
    namespace = importlib.machinery.ModuleSpec(name, None, is_package=True)
    found = path_spec(name, parent, foresee, observe=observe)
    if found is not None and found.loader is None and found.submodule_search_locations:
        namespace.submodule_search_locations = list(found.submodule_search_locations)
        return namespace
    held_path = getattr(sys.modules.get(name), "__path__", None)
    namespace.submodule_search_locations = list(
        cast("Sequence[str]", getattr(held_path, "_path", ()))
    )
    return namespace


def held_origin(
    module: types.ModuleType,
    foresee: lock.ForeseenStores | None,
    *,
    observe: Observer | None = None,
) -> import_origin.Origin:
    spec = getattr(module, "__spec__", None)
    reads = overlay(foresee, observe)
    if not isinstance(spec, importlib.machinery.ModuleSpec) or not import_origin.recomputed(spec):
        return import_origin.of_module(module, realpath=reads.realpath)
    parent = _search_locations(spec.name.rpartition(".")[0], foresee, observe)
    return import_origin.of_spec(
        namespace_spec(spec.name, parent, foresee, observe=observe), realpath=reads.realpath
    )


def _search_locations(
    name: str, foresee: lock.ForeseenStores | None, observe: Observer | None
) -> list[str] | None:
    if not name:
        return None
    module = sys.modules.get(name)
    if getattr(module, "__path__", None) is None:
        return []
    if (listed := import_origin.listed_path(module)) is not None:
        return listed
    parent = _search_locations(name.rpartition(".")[0], foresee, observe)
    return list(
        namespace_spec(name, parent, foresee, observe=observe).submodule_search_locations or ()
    )


@contextlib.contextmanager
def _zip_directories_kept() -> Iterator[None]:
    held = cast("dict[str, object]", vars(zipimport)["_zip_directory_cache"])
    found = set(held)
    try:
        yield
    finally:
        for archive in held.keys() - found:
            held.pop(archive, None)


# An error a read meets that says no entry is there: an absence, which the lookup models.
_ABSENT = frozenset((errno.ENOENT, errno.ENOTDIR))
_FileLoader = cast("type", vars(sys.modules["_frozen_importlib_external"])["FileLoader"])
# A loader class built with one of these, and `object.__new__`, only keeps its name and path.
_PLAIN_INITS = (_FileLoader.__init__, importlib.machinery.ExtensionFileLoader.__init__)


class _Held:
    """An object a lookup fact names by identity, compared without running its own `__eq__`."""

    __slots__: tuple[str, ...] = ("held",)

    def __init__(self, held: object) -> None:
        self.held: object = held

    @override
    def __eq__(self, other: object) -> bool:
        return type(other) is _Held and other.held is self.held

    @override
    def __hash__(self) -> int:
        return id(self.held)

    # Equal only to a fact that holds the same object, so a copy (a copied memo's) holds it too.
    def __copy__(self) -> _Held:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> _Held:
        del memo
        return self


class _LookupFacts:
    """Each fact a module lookup in this process reads beside the overlay's own, given to
    `observe` where it is read, so a composite read whose facts all answer as they did is the
    same answer (`fingerprint.located_hold`), each asked again by `lookup_fact`: the working
    directory a relative search path entry is taken against (`cwd`), `sys.meta_path` as a step
    reads it (`meta-path`), `sys.path_hooks` (`path-hooks`), each entry's finder, held or made by
    the hooks (`finder`), and each restore a prediction's view is asked for (`restored`). Where
    the lookup leaves what Pivot models (a finder, hook or loader asked or made as it is, a read
    that fails other than for a missing entry) it gives `("unmodelled", <what>)`, and such a
    lookup is asked again in full."""

    def __init__(self, observe: Observer) -> None:
        self.observe: Observer = observe

    def seen(self, op: str, path: str, answer: object) -> None:
        """An import fact of the overlay (`restored_load.Overlay.observe`)."""
        self.observe(op, path, answer)
        if _failed(answer):
            self.observe("unmodelled", "error", True)

    def meta_path(self, finders: tuple[object, ...]) -> None:
        self.observe("meta-path", "", _meta_path_fact(finders))

    def entry_finder(self, entry: str) -> object:
        """The finder of search path entry `entry` (`import_origin.entry_finder`)."""
        if not os.path.isabs(entry):
            self.observe("cwd", "", _cwd())
        self.observe("path-hooks", "", _path_hooks_fact())
        try:
            finder = import_origin.entry_finder(entry, self._hook)
        except Exception as error:
            self.observe("finder", entry, _error(error))
            self.observe("unmodelled", "path hook", True)
            raise
        self.observe("finder", entry, _finder_fact(finder))
        return finder

    def _hook(self, hook: object) -> None:
        """A hook `import_origin.entry_finder` calls. zipimport's and Python's own filesystem
        finder's decide by the entry's kind, which the lookup reads through the overlay after."""
        if hook is not zipimport.zipimporter and restored_load.path_hook_loaders(hook) is None:
            self.observe("unmodelled", "path hook", True)

    def asked(self, consult: str, held: object, name: str, search: object) -> None:
        """A finder, hook or loader the overlay asks or makes as it is
        (`restored_load.Overlay._as_it_is`), unless Pivot models what it does: a loader class
        that only keeps its name and path, and `_distutils_hack`'s or `_virtualenv`'s finder
        for a name it has no answer for (`_answers_none`)."""
        if consult == "loader" and _plain_loader(held):
            return
        if consult == "meta-path finder" and _answers_none(held, name, search):
            return
        self.observe("unmodelled", consult, True)


def observe_tables(observe: Observer) -> None:
    """Give `observe` `sys.meta_path` and `sys.path_hooks` again as a lookup ends: one changed
    while the lookup ran (a watch reload's discovery on another thread) gives its fact a second
    answer, so nothing keeps the lookup's facts."""
    observe("meta-path", "", _meta_path_fact(tuple(sys.meta_path)))
    observe("path-hooks", "", _path_hooks_fact())


def lookup_fact(op: str, key: str, foresee: lock.ForeseenStores | None) -> object:
    """What the lookup fact `op` of `key` (`_LookupFacts`) answers now, through `foresee`."""
    match op:
        case "cwd":
            return _cwd()
        case "meta-path":
            return _meta_path_fact(tuple(sys.meta_path))
        case "path-hooks":
            return _path_hooks_fact()
        case "finder":
            with _zip_directories_kept():
                try:
                    return _finder_fact(import_origin.entry_finder(key))
                except Exception as error:  # noqa: BLE001 - the lookup records the error the same
                    depth_bound.reached_if(error)
                    return _error(error)
        case "restored":
            return ViewBackend(foresee).digest(key)
        case "unmodelled":
            return True
        case _:
            raise ValueError("not a lookup fact: " + op)


def _error(error: BaseException) -> tuple[str, str]:
    return "error", type(error).__name__


def _failed(answer: object) -> bool:
    """Whether `answer`, an import fact's (`restored_load._error`), is a read's error other than
    a missing entry's."""
    if type(answer) is not tuple or len(answer) != 3:  # pyright: ignore[reportUnknownArgumentType] - any fact's answer
        return False
    kind, name, number = cast("tuple[object, object, object]", answer)
    return (
        kind == "error"
        and type(name) is str
        and (number is None or type(number) is int)
        and number not in _ABSENT
    )


def _cwd() -> object:
    try:
        return os.getcwd()
    except OSError as error:
        return _error(error)


def _plain_loader(loader: object) -> bool:
    return (
        type(loader) is type
        and getattr(loader, "__new__", None) is object.__new__
        and getattr(loader, "__init__", None) in _PLAIN_INITS
    )


def _loaders_fact(loaders: restored_load.Loaders) -> tuple[tuple[str, _Held], ...]:
    return tuple((suffix, _Held(loader)) for suffix, loader in loaders)


def _finder_fact(finder: object) -> object:
    """A search path entry's finder as its lookup asks it (`restored_load.Overlay.entry_spec`):
    none; zipimport's, with its archive; Python's filesystem finder, with its directory and its
    loader table; else any other, by its class."""
    if finder is None:
        return None
    if getattr(type(finder), "find_spec", None) is zipimport.zipimporter.find_spec:
        held = cast("zipimport.zipimporter", finder)
        return ("zip", held.archive, held.prefix)
    loaders = restored_load.filesystem_loaders(finder)
    if loaders is not None:
        return ("file", cast("importlib.machinery.FileFinder", finder).path, _loaders_fact(loaders))
    return ("other", _Held(type(finder)))


def _path_hooks_fact() -> tuple[object, ...]:
    """`sys.path_hooks`, Python's filesystem finder's hooks by their loader tables."""
    hooks = list[object]()
    for hook in tuple(sys.path_hooks):
        loaders = restored_load.path_hook_loaders(hook)
        hooks.append(_Held(hook) if loaders is None else ("file", _loaders_fact(loaders)))
    return tuple(hooks)


def _meta_path_fact(finders: tuple[object, ...]) -> tuple[object, ...]:
    """The finders of `sys.meta_path`: setuptools' editable finder with its table and the suffixes
    it tries (`restored_load.Overlay.editable_spec`), `_distutils_hack`'s and `_virtualenv`'s with
    the names each answers, any other by identity."""
    facts = list[object]()
    for finder in finders:
        mapping = restored_load.editable_mapping(finder)
        distutils = _distutils_table(finder)
        virtualenv = _virtualenv_table(finder)
        if mapping is not None:
            suffixes = (
                tuple(importlib.machinery.SOURCE_SUFFIXES),
                tuple(importlib.machinery.BYTECODE_SUFFIXES),
                tuple(importlib.machinery.EXTENSION_SUFFIXES),
            )
            facts.append(("editable", _Held(finder), tuple(sorted(mapping.items())), suffixes))
        elif distutils is not None:
            facts.append(("distutils", _Held(finder), distutils))
        elif virtualenv is not None:
            facts.append(("virtualenv", _Held(finder), virtualenv))
        else:
            facts.append(_Held(finder))
    return tuple(facts)


def _distutils_table(finder: object) -> frozenset[str] | None:
    """The names setuptools' `_distutils_hack` finder has an answer for, a `spec_for_<name>`
    method each: for any other name its `find_spec` answers None and reads nothing. None for any
    other finder, a subclass or one whose `find_spec` its instance replaces included."""
    module = sys.modules.get("_distutils_hack")
    held = None if module is None else vars(module).get("DistutilsMetaFinder")
    if held is None or type(finder) is not held or "find_spec" in vars(finder):
        return None
    prefix = "spec_for_"
    return frozenset(name.removeprefix(prefix) for name in dir(finder) if name.startswith(prefix))


def _virtualenv_table(finder: object) -> tuple[str, ...] | None:
    """The names the finder of `_virtualenv` (the module virtualenv, and uv before 0.13, puts in
    a virtual environment's site-packages) patches, its module's `_DISTUTILS_PATCH`: for any
    other name its `find_spec` answers None and reads nothing. None for any other finder, a
    subclass or one whose `find_spec` its instance replaces included, and for a table that is not
    a tuple of names."""
    module = sys.modules.get("_virtualenv")
    namespace = None if module is None else vars(module)
    held = None if namespace is None else namespace.get("_Finder")
    if namespace is None or held is None or type(finder) is not held or "find_spec" in vars(finder):
        return None
    table: object = namespace.get("_DISTUTILS_PATCH")
    if type(table) is not tuple:
        return None
    names = cast("tuple[object, ...]", table)
    if not all(type(name) is str for name in names):
        return None
    return cast("tuple[str, ...]", names)


def _answers_none(finder: object, name: str, search: object) -> bool:
    """Whether a fixed-table finder answers None for `name`, searched in `search`, as its
    `find_spec` does: `_distutils_hack`'s for a submodule outside `test` and for a name it has no
    method for, `_virtualenv`'s for a name off its table."""
    distutils = _distutils_table(finder)
    if distutils is not None:
        return (search is not None and not name.startswith("test.")) or name not in distutils
    virtualenv = _virtualenv_table(finder)
    return virtualenv is not None and name not in virtualenv


class OverlayRecords(NamedTuple):
    records: dict[str, str]
    fds: tuple[int, ...]


def overlay_records(
    foresee: lock.ForeseenStores | None, scratch: contextlib.ExitStack
) -> OverlayRecords:
    """Final view records only, including checkout links and cache-target projections. A
    restored file's record names its object's digest; its bytes a child reads where an import
    reads them (`_payload`)."""
    if foresee is None:
        return OverlayRecords({}, ())
    view = foresee.view
    records = {str(path): restored_records.record(0) for path in view.removed_entries()}
    extensions = _Extensions(scratch)
    readable = _ImportReads()
    for root, restored, alias in sorted(
        view.restore_records(), key=lambda item: len(item[0].parts), reverse=True
    ):
        paths = [("", restored)]
        members = restored.directory()
        if members is not None:
            paths.extend(
                (
                    member["relpath"],
                    restore_record.RestoredAt(
                        restored.entry,
                        "/".join(filter(None, (restored.relpath, member["relpath"]))),
                    ),
                )
                for member in members["files"]
            )
            paths.extend(
                (
                    relpath,
                    restore_record.RestoredAt(
                        restored.entry, "/".join(filter(None, (restored.relpath, relpath)))
                    ),
                )
                for relpath in members["empty_dirs"]
            )
        for relpath, at in paths:
            path = root / relpath if relpath else root
            key = str(path)
            if relpath and any(
                str(parent) in records
                for parent in (path, *path.parents)
                if parent != root and parent.is_relative_to(root)
            ):
                continue
            checkout = None if alias else at.entry.checkout(at.relpath)
            file = at.file()
            if checkout is not None and checkout.mode is config.CheckoutMode.SYMLINK:
                mode, link, payload = stat.S_IFLNK | 0o777, str(checkout.target), ""
            elif file is None:
                mode, link, payload = stat.S_IFDIR | 0o755, "", ""
            else:
                mode = stat.S_IFREG | (0o555 if file["isexec"] else 0o444)
                if checkout is not None and checkout.mode is config.CheckoutMode.COPY:
                    mode |= 0o200
                elif checkout is not None and checkout.mode is config.CheckoutMode.HARDLINK:
                    # The file is its object's own inode, whose mode, whatever set it, is the
                    # one the parent reads (`ViewBackend.entry`).
                    with contextlib.suppress(OSError):
                        mode = view.import_entry(path)[0] or mode
                link = ""
                payload = _payload(path, file["hash"], foresee.published, extensions, readable)
            records[key] = restored_records.record(mode, payload, link, alias)
    return OverlayRecords(records, tuple(extensions.fds))


def _payload(
    path: pathlib.Path,
    digest: str,
    published: cache.Published,
    extensions: _Extensions,
    readable: _ImportReads,
) -> str:
    """The payload of the file of object `digest` a restore leaves at `path`: an extension
    module's private copy; else the cache's file of the object, which a child reads only where
    an import reads it; else, where only a download publishes the object or a lock read stores
    it, its bytes, for a file a child's imports can read (`_ImportReads`); else its digest alone,
    which is all a child records of it."""
    if path.name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
        data = _object_bytes(published, digest)
        if data is None:
            return restored_records.digest_payload(digest)
        return restored_records.extension_payload(digest, extensions.place(path.name, data))
    location = _object_file(published, digest)
    if location is not None:
        return restored_records.file_payload(digest, str(location))
    data = _object_bytes(published, digest) if readable(path) else None
    if data is None:
        return restored_records.digest_payload(digest)
    return restored_records.bytes_payload(digest, data)


def _object_file(published: cache.Published, digest: str) -> pathlib.Path | None:
    """The cache's own file of object `digest`, the one a read of a file a restore checks out of
    the cache reads (`cache.Published.file_bytes`); None where the cache lacks it, or a lock read
    stores it."""
    if published.cache_dir is None or digest in published.listings:
        return None
    return cache.resolve_cache_object_path(published.cache_dir, digest)


def _object_bytes(published: cache.Published, digest: str) -> bytes | None:
    """The bytes of object `digest` once the run's downloads ran; None where none gives them."""
    try:
        return published.file_bytes(digest)
    except OSError:
        return None


class _ImportReads:
    """Whether a child's imports can read the bytes of a file: a module, bytecode, extension or
    `.pkg` file by its suffix in a loader table a path hook gives a filesystem finder, or a file
    at or above a search path entry, which zipimport reads as an archive."""

    def __init__(self) -> None:
        tables = (restored_load.path_hook_loaders(hook) for hook in sys.path_hooks)
        self.suffixes: tuple[str, ...] = (
            ".pkg",
            *importlib.machinery.all_suffixes(),
            *(suffix for table in tables if table is not None for suffix, _loader in table),
        )
        # Typed `list[str]`, but a program can put any object in `sys.path`.
        entries = cast("list[object]", sys.path)
        self.entries: tuple[str, ...] = tuple(
            os.path.abspath(entry) for entry in entries if isinstance(entry, str)
        )

    def __call__(self, path: pathlib.Path) -> bool:
        text = str(path)
        return text.endswith(self.suffixes) or any(
            entry == text or entry.startswith(text + "/") for entry in self.entries
        )


class _Extensions:
    def __init__(self, scratch: contextlib.ExitStack) -> None:
        self.scratch: contextlib.ExitStack = scratch
        self.fds: list[int] = []
        self.directory: pathlib.Path | None = None
        self.copies: int = 0

    def place(self, name: str, data: bytes) -> str:
        if hasattr(os, "memfd_create"):
            fd = os.memfd_create(name)
            self.scratch.callback(os.close, fd)
            with open(fd, "wb", closefd=False) as written:
                written.write(data)
            self.fds.append(fd)
            return f"/proc/self/fd/{fd}"
        if self.directory is None:
            self.directory = pathlib.Path(
                self.scratch.enter_context(tempfile.TemporaryDirectory(prefix="pivot-probe-"))
            )
        copy = self.directory / str(self.copies) / name
        copy.parent.mkdir()
        copy.write_bytes(data)
        self.copies += 1
        return str(copy)
