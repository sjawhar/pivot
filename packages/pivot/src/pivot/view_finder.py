"""Parent bindings for the shared import lookup over the run's disk or a prediction's view."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import contextvars
import errno
import functools
import importlib.machinery
import logging
import os
import pathlib
import select
import stat
import subprocess
import sys
import tempfile
import threading
import zipimport
from typing import TYPE_CHECKING, NamedTuple, cast, override

import xxhash

from pivot import (
    config,
    import_origin,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
)
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, disk, lock, resolution, restore_record, workspace

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    Observer = Callable[[str, str, object], None]

logger = logging.getLogger(__name__)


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
            return resolution.disk_entry(path)
        return self.foresee.view.import_entry(pathlib.Path(path))

    def flags(self, path: str) -> int:
        """The flags (`st_flags`, macOS and BSD) of the entry at `path` as the view's writes
        leave them, as a child reads them from their records (`restored_records.RecordsBackend`):
        a file a restore leaves has those of the cache's object it checks out, which a copy
        copies and a hard link shares, and any other entry the writes decide none."""
        mode, _removed, decided = self.entry(path)
        if self.foresee is None or not decided:
            return os.lstat(path).st_flags
        restored = None if mode is None or not stat.S_ISREG(mode) else self._restored(path)
        record = None if restored is None else restored.file()
        held = None if record is None else _object_file(self.foresee.published, record["hash"])
        return 0 if held is None else os.lstat(held).st_flags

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
            return disk.DISK.listdir(path)
        return self.view.listdir(pathlib.Path(path))

    def _restored(self, path: str) -> restore_record.RestoredAt | None:
        """What a restore of a prediction's view leaves at the file `path`; None where it leaves
        the disk's own entry (`_left_to_disk`): the run reads a standing object through the link
        that names it, and a child reads it on the disk (`restored_records.RecordsBackend`)."""
        assert self.foresee is not None
        at = pathlib.Path(path)
        restored = self.view.restored(at)
        if restored is None or _left_to_disk(self.foresee.view, at):
            return None
        return restored

    def digest(self, path: str) -> str | None:
        # The disk restores nothing (`Disk.restored`): no digest, and no restore to record.
        if self.foresee is None:
            return None
        restored = self._restored(path)
        record = None if restored is None else restored.file()
        digest = None if record is None else record["hash"]
        if self._facts is not None:
            self._facts.observe("restored", path, digest)
        return digest

    def read_bytes(self, path: str) -> bytes:
        if self.foresee is None:
            with open(path, "rb") as file:
                return file.read()
        restored = self._restored(path)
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

    def archive(
        self,
        path: str,
        table: Callable[[restored_archive.Read, int], restored_archive.Members | None],
    ) -> tuple[object, restored_archive.Read, int, Callable[[], restored_archive.Members | None]]:
        """The archive at `path`: the answer of its bytes fact, its reads, its size and its
        directory as `table` reads it, once first asked (`restored_load.Backend`). Through a
        prediction's view the answer (a digest) and the directory are kept while the view stands
        as it is (`lock.kept_answers`), as zipimport keeps an archive's directory, so a later
        lookup reads only the members it selects, through the view (`View.open_regular`): the
        disk's file, or the object a restore leaves there."""
        if self.foresee is None:
            data = self.read_bytes(path)
            read = restored_archive.reads_of(data)
            return data, read, len(data), functools.cache(functools.partial(table, read, len(data)))
        restored = self._restored(path)
        kept = lock.kept_answers(self.foresee)
        if restored is None:
            read = self._reads(path)
            held = kept.get(("archive", path))
            if not isinstance(held, tuple):
                held = kept[("archive", path)] = self._digest_and_size(path)
            answer, size = cast("tuple[str, int]", held)
        else:
            record = restored.file()
            if record is None:
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
            try:
                read, size = self._object_reads(path, record["hash"])
            except OSError:
                # The bytes of a recorded digest the cache cannot give: no fact of the lookup.
                if self._facts is not None:
                    self._facts.observe("unmodelled", "restored bytes", True)
                raise
            answer = record["hash"]
        key = ("archive directory", path, answer)

        def directory() -> restored_archive.Members | None:
            if key not in kept:
                kept[key] = table(read, size)
            return cast("restored_archive.Members | None", kept[key])

        return answer, read, size, directory

    def _reads(self, path: str) -> restored_archive.Read:
        """The reads by offset and size of the file a read of `path` reaches through the view,
        each opening it again, as zipimport reads an archive's members."""
        view = self.view

        def read(offset: int, size: int) -> bytes:
            with open(view.open_regular(path), "rb") as file:
                file.seek(offset)
                return file.read(size)

        return read

    def _digest_and_size(self, path: str) -> tuple[str, int]:
        """The digest an import fact gives the bytes of the file a read of `path` reaches
        through the view (`fingerprint.import_answer`), and their size, read a chunk at a
        time."""
        digest = xxhash.xxh64()
        size = 0
        with open(self.view.open_regular(path), "rb") as file:
            while chunk := file.read(cache.CHUNK_SIZE):
                digest.update(chunk)
                size += len(chunk)
        return digest.hexdigest(), size

    def _object_reads(self, path: str, key: str) -> tuple[restored_archive.Read, int]:
        """The reads and size of the object `key` a restore leaves at `path`, as
        `cache.Published.file_bytes` gives its bytes: those a download publishes, else the
        cache's own object, which the view opens there."""
        assert self.foresee is not None
        held = self.foresee.published.object_bytes(key)
        if held is not None:
            return restored_archive.reads_of(held), len(held)
        with open(self.view.open_regular(path), "rb") as file:
            size = file.seek(0, os.SEEK_END)
        return self._reads(path), size

    def extension(self, path: str) -> str | None:
        """None: the parent's lookup runs no module it finds, so it makes no copy to run one."""
        del path

    def path_stats(self, path: str) -> dict[str, float]:
        """The stats `SourceFileLoader.path_stats` gives the file at `path` where the view reads
        the workspace (`restored_load.Backend`); the parent's lookup loads no module, so it asks
        none."""
        status = self.view.stat(pathlib.Path(path))
        return {"mtime": status.st_mtime, "size": status.st_size}

    def create_dynamic(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        """Never asked (`restored_load.Backend`): the parent's lookup runs no module it finds."""
        raise ImportError("Pivot's lookup in this process creates no module", name=spec.name)


def overlay(
    foresee: lock.ForeseenStores | None, observe: Observer | None = None
) -> restored_load.Overlay:
    """The same entry lookup used by both children, backed by the parent's view. Each search
    path entry's finder is the one this process holds for it (`_held_finder`), else the one a
    new worker's path hooks make, read through the view. With `observe`, it is given each fact
    the lookup reads (`_LookupFacts`)."""
    return _overlay(foresee, None if observe is None else _LookupFacts(observe))


def _overlay(
    foresee: lock.ForeseenStores | None, facts: _LookupFacts | None
) -> restored_load.Overlay:
    if facts is None:
        return restored_load.Overlay(
            ViewBackend(foresee),
            path_walk,
            restored_archive,
            importer=_held_finder,
        )
    return restored_load.Overlay(
        ViewBackend(foresee, facts),
        path_walk,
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
    spec = import_origin.held_attribute(module, "__spec__")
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
    reads it (`meta-path`), `sys.path_hooks` (`path-hooks`), each entry's finder this process
    holds (`finder`), and each restore a prediction's view is asked for (`restored`). Where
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
        """The finder of search path entry `entry` (`_held_finder`)."""
        if not os.path.isabs(entry):
            self.observe("cwd", "", _cwd())
        self.observe("path-hooks", "", _path_hooks_fact())
        finder = _held_finder(entry)
        self.observe("finder", entry, _finder_fact(finder))
        return finder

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
            return _finder_fact(_held_finder(key))
        case "restored":
            return ViewBackend(foresee).digest(key)
        case "unmodelled":
            return True
        case _:
            raise ValueError("not a lookup fact: " + op)


def _held_finder(entry: str) -> object:
    """The finder `PathFinder` asks for search path entry `entry` that this process holds and a
    new worker's path hooks would not make: the one `sys.path_importer_cache` holds for an
    absolute entry, unless the hooks make that same finder (`_hooks_make`). None for any other
    entry, a relative one included (a new worker makes its own in this working directory): the
    overlay then makes the finder a new worker's path hooks make, reading the entry through its
    backend (`restored_load.Overlay._hooked_spec`), so no hook reads the disk past the view, and
    the answer is the same whether this process has made that finder yet or not, or dropped it
    since (`importlib.invalidate_caches`, an import session's end)."""
    if not os.path.isabs(entry):
        return None
    held = sys.path_importer_cache.get(entry)
    if held is None or _hooks_make(held, entry):
        return None
    return held


def _hooks_make(finder: object, entry: str) -> bool:
    """Whether `finder`, held for the absolute search path entry `entry`, is the finder a hook
    of `sys.path_hooks` makes for it: zipimport's of an archive or a directory inside it, or a
    filesystem finder with the loader table of a hook `FileFinder.path_hook` made."""
    if type(finder) is zipimport.zipimporter:
        return restored_load.hooks_make_archive_finder(finder, entry)
    loaders = restored_load.filesystem_loaders(finder)
    if loaders is None or not isinstance(finder, importlib.machinery.FileFinder):
        return False
    if finder.path != entry:
        return False
    return any(restored_load.path_hook_loaders(hook) == loaders for hook in tuple(sys.path_hooks))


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
    if restored_load.is_zipimporter(finder):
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


class ObjectBytes:
    """The bytes of each object a child's records name by digest alone
    (`restored_records.digest_payload`): those a download of the run publishes, or a lock read
    stores, which the cache lacks now (`cache.Published.file_bytes`), each read once, when a
    child first asks for them (`asked`), on a daemon thread of its own, so a slow read holds up no
    ask for another object. Each answer its read gives is written on a thread of its own, so an
    asker that stops reading its answers (a relay after its last package) holds up no other
    asker's. Nothing waits for a read whose asker is gone: it runs on, and where it finds the
    remote unreachable, the command's later reads skip the remote from whatever time it ends
    (`status._read_failed`)."""

    def __init__(self, published: cache.Published, digests: frozenset[str]) -> None:
        self._published: cache.Published = published
        self._digests: frozenset[str] = digests
        self._read: dict[str, bytes | None] = {}
        # What each read still running gives its bytes to.
        self._waiting: dict[str, list[restored_records.Give]] = {}
        self._lock: threading.Lock = threading.Lock()

    def bytes_of(self, digest: str, give: restored_records.Give) -> None:
        """Give `give` the bytes of object `digest`, one the records name; None for any other,
        and where none gives them: at once where they were read, else once their read ends. A
        raised read, and one whose thread cannot start, is logged and given as None; the child's
        later asks are answered, and an ask again of an object whose read could not start reads
        it then."""
        with self._lock:
            if digest in self._digests and digest not in self._read and self._wait(digest, give):
                return
            data = self._read.get(digest)
        give(data)

    def _wait(self, digest: str, give: restored_records.Give) -> bool:
        """Have `give` wait for the read of `digest`, which starts now where none runs; False
        where its thread cannot start. Only the gives still due wait: each serve has one ask due
        at a time (`restored_records.serve`), so an object's asks again while it is read keep one
        each. Called holding the lock."""
        waiting = self._waiting.get(digest)
        if waiting is not None:
            waiting[:] = [held for held in waiting if held.due]
            waiting.append(give)
            return True
        try:
            # In a copy of this context, so a remote read's warning is held back where the
            # serve's context holds back a stage's warnings (`asked`).
            threading.Thread(
                target=contextvars.copy_context().run,
                args=(self._read_apart, digest),
                name="pivot-object-read",
                daemon=True,
            ).start()
        except RuntimeError as error:
            logger.warning(
                "Pivot could not start the read of object %s, which an interpreter it started "
                + "asked for: %s",
                digest,
                error,
            )
            return False
        self._waiting[digest] = [give]
        return True

    def _read_apart(self, digest: str) -> None:
        """Read `digest`, then give its bytes to each ask that waits for them, each on a thread of
        its own (`_given_apart`); an asker whose thread cannot start is answered as failed here,
        once every other's thread started."""
        data = self._read_once(digest)
        with self._lock:
            self._read[digest] = data
            waiting = self._waiting.pop(digest)
        unstarted = [give for give in waiting if not self._given_apart(digest, give, data)]
        for give in unstarted:
            give(None)

    def _given_apart(self, digest: str, give: restored_records.Give, data: bytes | None) -> bool:
        """Give `give` `data` on a thread of its own, so the write of no other answer waits for
        it; False, logged, where that thread cannot start."""
        try:
            threading.Thread(
                target=give, args=(data,), name="pivot-object-answer", daemon=True
            ).start()
        except RuntimeError as error:
            logger.warning(
                "Pivot could not start the answer of object %s to an interpreter it started: %s",
                digest,
                error,
            )
            return False
        return True

    def _read_once(self, digest: str) -> bytes | None:
        try:
            return _object_bytes(self._published, digest)
        except asyncio.CancelledError:
            # The process ends, which stops its remote reads (`remote.storage._ObjectReads`).
            return None
        except Exception as error:  # noqa: BLE001 - the thread that reads an object a child asked for goes on
            logger.warning(
                "Pivot could not read object %s, which an interpreter it started asked for: %s",
                digest,
                error,
            )
            return None


class OverlayRecords(NamedTuple):
    """What a child that imports through the run's earlier writes is given: the records of the
    entries they leave (`restored_records.record`), by path; the descriptors of the private
    copies of the extension modules among them; and the bytes of the objects they name by digest
    alone, which the child asks for (`asked`), None where they name none."""

    records: dict[str, str]
    fds: tuple[int, ...]
    objects: ObjectBytes | None


@contextlib.contextmanager
def asked(objects: ObjectBytes | None) -> Iterator[tuple[int, int] | None]:
    """The descriptors one child asks this process for the bytes of an object on and reads the
    answer from, which a thread of this process gives (`restored_records.serve`) until the block
    ends; None for records that name no object by digest alone. Pass both to the child, and leave
    this block once it ended: the block ends the serve (`_end_serve`), which a process the child
    left running with copies of its ends would otherwise keep waiting. Where the pipes or the
    serve's thread cannot be made, an `OSError`, none of them left open."""
    if objects is None:
        yield None
        return
    made = list[int]()
    try:
        made.extend(os.pipe())
        made.extend(os.pipe())
        asked_read, asked_write, answer_read, answer_write = made
        # In a copy of this context, so a remote read's warning is held back where this context
        # holds back a stage's warnings (`read_warnings.held_back_in_context`).
        server = threading.Thread(
            target=contextvars.copy_context().run,
            args=(restored_records.serve, asked_read, answer_write, objects.bytes_of),
            name="pivot-object-bytes",
            daemon=True,
        )
        try:
            server.start()
        except RuntimeError as error:
            raise OSError(
                f"Pivot could not start the answers to a child's asks: {error}"
            ) from error
    except BaseException:
        for fd in made:
            os.close(fd)
        raise
    try:
        yield asked_write, answer_read
    finally:
        try:
            _end_serve(asked_write, answer_read)
        finally:
            try:
                os.close(asked_write)
            finally:
                os.close(answer_read)
        server.join()


def _end_serve(asked_write: int, answer_read: int) -> None:
    """End the serve (`restored_records.serve`) of a child that ended, from this process's ends
    of its pipes: `asked_write`, the write end of the asks, and `answer_read`, the read end of the
    answers. A process the child started and left running can hold a copy of the child's ends,
    so the asks never end by themselves. The end line (`restored_records.END`) is written once
    poll finds room for it, while each answer is read off and dropped until the serve closes its
    end: the serve can wait to write an answer, so the end line may not wait for it. The line is
    shorter than `PIPE_BUF`, so a write poll found room for takes it whole at once."""
    poller = select.poll()
    poller.register(answer_read, select.POLLIN)
    poller.register(asked_write, select.POLLOUT)
    while True:
        for fd, _event in poller.poll():
            if fd == asked_write:
                poller.unregister(asked_write)
                # A serve that already ended closed its end.
                with contextlib.suppress(BrokenPipeError):
                    os.write(asked_write, restored_records.END)
            elif not os.read(answer_read, _ANSWER_CHUNK):
                return


# The most of a child's answers `_end_serve` drops at once: what a pipe holds by default.
_ANSWER_CHUNK = 65536


# How long a child Pivot starts to import through the run's earlier writes may run.
CHILD_TIMEOUT_S = 120


# The hash seed Pivot's workers start with where the user set none.
WORKER_HASH_SEED = "0"


def worker_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """`environ` as Pivot's workers start in it: `PYTHONHASHSEED` set to `0` where unset, as the
    executor sets it before it starts them (`executor.core._ensure_deterministic_environment`),
    which a prediction makes none of; so a child that models a worker's imports hashes strings
    as the worker does, in the run and every prediction alike."""
    return {**environ, "PYTHONHASHSEED": environ.get("PYTHONHASHSEED", WORKER_HASH_SEED)}


def overlay_child(
    command: Sequence[str],
    changes: OverlayRecords,
    before: Sequence[str],
    after: Sequence[str],
    *,
    env: Mapping[str, str],
    relays: bool = False,
) -> tuple[dict[object, object] | None, str | None]:
    """The report of a child interpreter that imports through the run's earlier writes as
    `changes` gives them (the interpreter that confirms where a worker imports a module, a probe
    of the pool's start check), or why there is none (`child_report`). It runs as `command`, then
    the descriptor of its report and the files of the shared lookup it loads (`restored_load`,
    `restored_records`, `path_walk`, `restored_archive`), in the environment `env`; on
    stdin it is given the NUL-separated fields `before`, the records of `changes` with the
    descriptors it asks this process for an object's bytes on (`asked`), then `after`. A child
    that `relays` the asks of the processes it starts is given other descriptors for those, and
    each answer is written apart (`ObjectBytes`), so its own asks and theirs wait for no answer of
    the other's."""
    try:
        with (
            tempfile.TemporaryFile() as report,
            asked(changes.objects) as ask,
            asked(changes.objects if relays else None) as relayed,
        ):
            fields = [*before, *restored_records.fields(changes.records, ask, relayed), *after]
            proc = subprocess.run(
                [
                    *command,
                    str(report.fileno()),
                    restored_load.__file__,
                    restored_records.__file__,
                    path_walk.__file__,
                    restored_archive.__file__,
                ],
                input=os.fsencode("\0".join(fields)),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(report.fileno(), *changes.fds, *(ask or ()), *(relayed or ())),
                env=env,
                timeout=CHILD_TIMEOUT_S,
                check=False,
            )
            report.seek(0)
            text = report.read()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return child_report(text, proc)


def child_report(
    text: bytes, proc: subprocess.CompletedProcess[bytes]
) -> tuple[dict[object, object] | None, str | None]:
    """The report `text` a child Pivot starts wrote (`overlay_child`), the `repr` of a dict, run
    as `proc`; else None and why it is none: the platform limit the child met, named whether or
    not it exited cleanly (the code it runs can catch the import the limit failed), its exit
    status with the last line of its stderr, or a report that is no dict."""
    try:
        parsed = cast("object", ast.literal_eval(text.decode()))
    except (ValueError, SyntaxError, UnicodeDecodeError) as exc:
        parsed = exc
    values = cast("dict[object, object]", parsed) if isinstance(parsed, dict) else None
    limit = restored_load.named_limit(cast("Mapping[str, object] | None", values), proc.stderr)
    if limit is not None:
        return None, limit
    if proc.returncode != 0:
        lines = proc.stderr.decode(errors="replace").strip().splitlines()
        return None, f"exit {proc.returncode}: {lines[-1] if lines else 'no output'}"
    if values is None:
        return None, f"unreadable report: {parsed}"
    return values, None


def overlay_records(
    foresee: lock.ForeseenStores | None, scratch: contextlib.ExitStack
) -> OverlayRecords:
    """The final entries the run's earlier writes leave, by path: each removal, and each entry a
    restore leaves, checkout links and the projections of their targets in the cache included,
    a restored directory's as the view lists it (`workspace.Foreseen.walk`). A restored file's
    record names its object's digest, and where a child reads its bytes (`_payload`)."""
    if foresee is None:
        return OverlayRecords({}, (), None)
    view = foresee.view
    records = {str(path): restored_records.record(0) for path in view.removed_entries()}
    restores = sorted(view.restore_records(), key=lambda item: len(item[0].parts), reverse=True)
    # A symlink checkout's object, keyed where it stands in the cache, goes by the names of the
    # links that lead to it, which say whether an import loads it as an extension module.
    names = dict[str, list[str]]()
    for root, restored, alias in restores:
        if not alias:
            for relpath, target in restored.entry.links():
                names.setdefault(str(target), []).append((root / relpath).name)
    extensions = _Extensions(scratch)
    digests = set[str]()
    for root, restored, alias in restores:
        checkout = None if alias else restored.entry.checkout(restored.relpath)
        walked: Iterable[tuple[str, int]] = ()
        if restored.directory() is not None and not _symlinked(checkout):
            walked = view.walk(root)
        for relpath in ("", *(relpath for relpath, _kind in walked)):
            path = root / relpath if relpath else root
            key = str(path)
            at = restore_record.RestoredAt(
                restored.entry, "/".join(filter(None, (restored.relpath, relpath)))
            )
            # A later write below the restore keys the path itself, or one above it.
            if relpath and (key in records or not at.holds()):
                continue
            checkout = None if alias else at.entry.checkout(at.relpath)
            file = at.file()
            if _symlinked(checkout):
                assert checkout is not None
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
                payload = _payload(
                    path,
                    names.get(key, (path.name,)),
                    file["hash"],
                    foresee,
                    extensions,
                    digests,
                    alias=alias,
                )
            records[key] = restored_records.record(mode, payload, link, alias)
    objects = ObjectBytes(foresee.published, frozenset(digests)) if digests else None
    return OverlayRecords(records, tuple(extensions.fds), objects)


def _symlinked(checkout: restore_record.Checkout | None) -> bool:
    return checkout is not None and checkout.mode is config.CheckoutMode.SYMLINK


def _payload(
    path: pathlib.Path,
    names: Sequence[str],
    digest: str,
    foresee: lock.ForeseenStores,
    extensions: _Extensions,
    digests: set[str],
    *,
    alias: bool,
) -> str:
    """The payload of the restored file at `path`, of object `digest`, named `names` (for a
    symlink checkout's object, the name of each link that leads to it): where any of them is an
    extension module's, a private copy of the object, unless `path` is the cache's own object a
    symlink names (`alias`) and the object stands there, which a child loads in place
    (`restored_load.Overlay._extension`); else the cache's file of the object, which a child
    reads where a read needs it; else its digest alone, added to `digests`, whose bytes a child
    asks this process for where a read needs them (`asked`)."""
    published = foresee.published
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    extension = next((name for name in names if name.endswith(suffixes)), None)
    if extension is not None and not (alias and _left_to_disk(foresee.view, path)):
        data = _object_bytes(published, digest)
        if data is not None:
            return restored_records.extension_payload(digest, extensions.place(extension, data))
    location = _object_file(published, digest)
    if location is not None:
        return restored_records.file_payload(digest, str(location))
    digests.add(digest)
    return restored_records.digest_payload(digest)


def _left_to_disk(view: workspace.Foreseen, path: pathlib.Path) -> bool:
    """Whether the run's earlier writes leave the entry at `path` as the disk holds it, none of
    theirs deciding it (`workspace.Foreseen.import_entry`): at the cache's own object a symlink
    checkout names, where that object stands (`restore_record.Restores.mode`)."""
    return not view.import_entry(path)[2]


def _object_file(published: cache.Published, digest: str) -> pathlib.Path | None:
    """The cache's own file of object `digest`, the one a read of a file a restore checks out of
    the cache reads (`cache.Published.file_bytes`); None where the cache lacks it, or a lock read
    stores it."""
    if published.cache_dir is None or digest in published.listings:
        return None
    return cache.resolve_cache_object_path(published.cache_dir, digest)


def _object_bytes(published: cache.Published, digest: str) -> bytes | None:
    """The bytes of object `digest` once the run's downloads ran; None where the object is
    missing. Other read errors propagate so `ObjectBytes` can name them."""
    try:
        return published.file_bytes(digest)
    except FileNotFoundError:
        return None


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
