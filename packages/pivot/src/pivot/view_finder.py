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
from typing import TYPE_CHECKING, NamedTuple, cast

from pivot import (
    config,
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
    (`restored_load.Backend`)."""

    def __init__(self, foresee: lock.ForeseenStores | None) -> None:
        self.foresee: lock.ForeseenStores | None = foresee
        self.view: state_dir_mod.View = lock.view_of(foresee)

    def entry(self, path: str) -> tuple[int | None, bool, bool]:
        candidate = pathlib.Path(path)
        if self.foresee is None:
            return workspace.resolution_entry(candidate, None, None)
        return self.foresee.view.import_entry(candidate)

    def link(self, path: str) -> str:
        candidate = pathlib.Path(path)
        return (
            os.readlink(candidate)
            if self.foresee is None
            else self.foresee.view.import_link(candidate)
        )

    def searchable(self, path: str) -> tuple[bool, bool]:
        candidate = pathlib.Path(path)
        if self.foresee is None:
            return workspace.resolution_searchable(candidate, None, None)
        return self.foresee.view.import_searchable(candidate)

    def listdir(self, path: str) -> list[str]:
        return restore_record.listed_names(pathlib.Path(path), self.view)

    def digest(self, path: str) -> str | None:
        restored = self.view.restored(pathlib.Path(path))
        record = None if restored is None else restored.file()
        return None if record is None else record["hash"]

    def read_bytes(self, path: str) -> bytes:
        if self.foresee is not None:
            restored = self.view.restored(pathlib.Path(path))
            if restored is not None:
                record = restored.file()
                if record is None:
                    raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
                return self.foresee.published.file_bytes(record["hash"])
        return pathlib.Path(path).read_bytes()

    def extension(self, path: str) -> str | None:
        """None: the parent's lookup runs no module it finds, so it makes no copy to run one."""
        del path


def overlay(
    foresee: lock.ForeseenStores | None, observe: Observer | None = None
) -> restored_load.Overlay:
    """The same entry lookup used by both children, backed by the parent's view. Each search
    path entry's finder is the one a new worker would ask (`import_origin.entry_finder`): a
    relative entry's finder this process holds searches the directory it was made in."""
    return restored_load.Overlay(
        ViewBackend(foresee),
        path_walk.resolve_path,
        restored_archive,
        observe=observe,
        importer=import_origin.entry_finder,
    )


def find_spec(
    name: str,
    path: Sequence[str],
    foresee: lock.ForeseenStores | None,
    *,
    package_path: import_origin.PackagePath = import_origin.spec_path,
    observe: Observer | None = None,
) -> importlib.machinery.ModuleSpec | None:
    reads = overlay(foresee, observe)
    with _zip_directories_kept():
        return import_origin.find_spec(
            name,
            path,
            path_finder=reads.path_spec,
            ask=reads.finder_spec,
            package_path=package_path,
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
    return import_origin.find_one(
        name, None, (), _finds_nothing, overlay(foresee, observe).finder_spec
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
