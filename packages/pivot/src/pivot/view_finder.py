"""Parent bindings for the shared import lookup over the run's disk or a prediction's view."""

from __future__ import annotations

import ast
import contextlib
import importlib.machinery
import os
import pathlib
import stat
import sys
import tempfile
import zipimport
from typing import TYPE_CHECKING, NamedTuple, cast

from pivot import import_origin, restored_archive, restored_load
from pivot import state_dir as state_dir_mod
from pivot.storage import lock, restore_record, workspace

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator, Sequence

    from pivot.storage import cache

    Observer = Callable[[str, str, object], None]


class ViewBackend:
    """Component facts and bytes from the parent's view, for the shared Overlay algorithm."""

    def __init__(self, foresee: lock.ForeseenStores | None) -> None:
        self.foresee: lock.ForeseenStores | None = foresee
        self.view: state_dir_mod.View = lock.view_of(foresee)

    def __bool__(self) -> bool:
        return self.foresee is not None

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

    def payload(self, path: str) -> str | None:
        if self.foresee is None:
            return None
        restored = self.view.restored(pathlib.Path(path))
        return (
            None
            if restored is None
            else restored_load.payload(restored_bytes(restored, self.foresee.published))
        )

    def read_bytes(self, path: str) -> bytes:
        if self.foresee is not None:
            restored = self.view.restored(pathlib.Path(path))
            if restored is not None:
                record = restored.file()
                if record is None:
                    raise IsADirectoryError(path)
                return self.foresee.published.file_bytes(record["hash"])
        return pathlib.Path(path).read_bytes()


def overlay(
    foresee: lock.ForeseenStores | None, observe: Observer | None = None
) -> restored_load.Overlay:
    """The same entry lookup used by both children, backed by the parent's view. Each search
    path entry's finder is the one a new worker would ask (`import_origin.entry_finder`): a
    relative entry's finder this process holds searches the directory it was made in."""
    return restored_load.Overlay(
        ViewBackend(foresee),
        observe,
        archive_spec=restored_archive.spec,
        importer=_worker_entry_finder,
    )


def _worker_entry_finder(entry: str) -> object:
    return import_origin.entry_finder(entry)[0]


def entry_answer(path: str, foresee: lock.ForeseenStores | None) -> object:
    """The no-follow mode actually consulted by the shared resolver."""
    return _import_answer(path, foresee, "entry")


def link_answer(path: str, foresee: lock.ForeseenStores | None) -> object:
    """The link target actually consulted by the shared resolver."""
    return _import_answer(path, foresee, "link")


def search_answer(path: str, foresee: lock.ForeseenStores | None) -> object:
    """The search permission actually consulted before dot or dot-dot."""
    return _import_answer(path, foresee, "search")


def listing_answer(path: str, foresee: lock.ForeseenStores | None) -> object:
    """The directory listing actually consulted by an import."""
    return _import_answer(path, foresee, "listing")


def _import_answer(path: str, foresee: lock.ForeseenStores | None, op: str) -> object:
    backend = ViewBackend(foresee)
    try:
        if op == "entry":
            return backend.entry(path)[0]
        if op == "link":
            return backend.link(path)
        if op == "search":
            return backend.searchable(path)[0]
        return tuple(sorted(backend.listdir(path)))
    except OSError as error:
        return "error", type(error).__name__, error.errno


def archive_answer(op: str, key: str, foresee: lock.ForeseenStores | None) -> object:
    """What a native zip archive read gives now: the directory zipimport lists for the archive
    named as `key` names it, or the bytes of the member at the stored directory entry `key`
    holds, read from the archive's current bytes. The entry is kept, not looked up again, as
    zipimport reads a member through the directory it cached."""
    archive, argument = cast("tuple[str, object]", ast.literal_eval(key))
    reads = overlay(foresee)
    if op == "archive-directory":
        try:
            data = reads.read_bytes(archive)
        except OSError:
            # zipimport lists no members of an archive it cannot open.
            return ()
        return restored_archive.directory(data, cast("str", argument))
    try:
        return restored_archive.member(
            reads.read_bytes(archive), cast("restored_archive.TocEntry", argument)
        )
    except Exception as error:  # noqa: BLE001 - zipimport's own failure is the answer
        return "error", type(error).__name__, getattr(error, "errno", None)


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
    namespace = importlib.machinery.ModuleSpec(name, None, is_package=True)
    namespace.submodule_search_locations = []
    for stores in (foresee, None):
        found = path_spec(name, parent, stores, observe=observe if stores is foresee else None)
        if found is not None and found.loader is None and found.submodule_search_locations:
            namespace.submodule_search_locations = list(found.submodule_search_locations)
            break
        if found is not None and found.loader is not None:
            # _NamespacePath retains its stored portions when a regular package appears.
            held_path = getattr(sys.modules.get(name), "__path__", None)
            namespace.submodule_search_locations = list(
                cast("Sequence[str]", getattr(held_path, "_path", ()))
            )
            break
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


def view_bytes(path: pathlib.Path, foresee: lock.ForeseenStores | None) -> bytes | None:
    try:
        return overlay(foresee).read_bytes(str(path))
    except OSError:
        return None


def restored_bytes(restored: restore_record.RestoredAt, published: cache.Published) -> bytes | None:
    record = restored.file()
    if record is None:
        return None
    try:
        return published.file_bytes(record["hash"])
    except OSError:
        return None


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
    """Final view records only, including checkout links and cache-target projections."""
    if foresee is None:
        return OverlayRecords({}, ())
    view = foresee.view
    records = {str(path): restored_load.record(0) for path in view.changed_entries().removed}
    extensions = _Extensions(scratch)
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
            if checkout is not None and checkout.mode.value == "symlink":
                mode, link, payload = stat.S_IFLNK | 0o777, str(checkout.target), ""
            elif file is None:
                mode, link, payload = stat.S_IFDIR | 0o755, "", ""
            else:
                mode = stat.S_IFREG | (0o555 if file["isexec"] else 0o444)
                if checkout is not None and checkout.mode.value == "copy":
                    mode |= 0o200
                link = ""
                held = restored_bytes(at, foresee.published)
                payload = restored_load.payload(held)
                if held is not None and key.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
                    payload = restored_load.extension_payload(extensions.place(path.name, held))
            records[key] = restored_load.record(mode, payload, link, alias)
    return OverlayRecords(records, tuple(extensions.fds))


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
