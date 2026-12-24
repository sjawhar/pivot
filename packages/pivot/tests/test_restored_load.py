"""The shared import lookup of predictions (`restored_load.Overlay`) over a child's records of the
run's earlier writes (`restored_records`) and over the parent's view (`view_finder`): restored
modules run as the same files' ordinary imports run, the child and the parent read one answer
for each path, and the facts a lookup reads are the ones its run reads."""

import ast
import contextlib
import errno
import functools
import importlib
import importlib.machinery
import importlib.util
import io
import json
import os
import pathlib
import pkgutil
import py_compile
import subprocess
import sys
import types
import zipfile
import zipimport
from typing import TYPE_CHECKING, NamedTuple, cast, override

import pytest
import xxhash

from pivot import (
    archive_scope,
    config,
    exceptions,
    fingerprint,
    import_origin,
    loaded_source,
    object_answers,
    origin_processes,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
from pivot.executor import admission
from pivot.executor import core as executor_core
from pivot.storage import cache, listing, lock, restore_record, workspace
from tests import editable_finders

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from pytest_mock import MockerFixture

_EXTENSION = importlib.machinery.EXTENSION_SUFFIXES[0]


def _helper_overlay(
    records: "Mapping[str, str]",
    observe: "Callable[[str, str, object], None] | None" = None,
    ask: "tuple[int, int] | None" = None,
) -> restored_load.Overlay:
    """A child's overlay over `records`, asking the parent for an object's bytes on `ask`."""
    return restored_load.Overlay(
        restored_records.RecordsBackend(records, path_walk, ask),
        path_walk,
        restored_archive,
        observe=observe,
    )


@contextlib.contextmanager
def _helper_installed(overlay: restored_load.Overlay) -> "Iterator[restored_load.Overlay]":
    """`overlay` installed in this process, as a child installs it, for the block."""
    overlay.install(importlib.machinery.PathFinder)
    try:
        yield overlay
    finally:
        overlay.close()


class _Facts(dict[tuple[str, str], object]):
    """The first answer of each fact a lookup records, by its kind and key."""

    def __call__(self, op: str, path: str, answer: object) -> None:
        self.setdefault((op, path), answer)


def _helper_file(objects: pathlib.Path, data: bytes) -> str:
    """The record of a read-only file a restore leaves holding `data`, read from its object's
    file in the directory `objects`."""
    key = xxhash.xxh64(data).hexdigest()
    objects.mkdir(parents=True, exist_ok=True)
    (objects / key).write_bytes(data)
    return restored_records.record(0o100444, restored_records.file_payload(key, str(objects / key)))


def _helper_object(cache_dir: pathlib.Path, data: bytes) -> str:
    """Put an object holding `data` in the cache at `cache_dir`; its key."""
    key = xxhash.xxh64(data).hexdigest()
    held = cache.get_cache_path(cache_dir, key)
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_bytes(data)
    return key


def _helper_restored_file(key: str, size: int) -> restore_record.Restored:
    return restore_record.Restored(pivot_types.FileHash(hash=key, isexec=False), None, size=size)


_SOURCE = (
    b"# coding: latin-1\r\n"
    b"import inspect\r\n\r\n"
    b"def value():\r\n"
    b"    return 'caf\xe9'\r\n\r\n"
    b"SOURCE = inspect.getsource(value)\r\n"
)


@pytest.mark.parametrize("form", ["disk", "restored"])
def test_an_import_can_inspect_its_own_restored_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    name = "restored_source_for_inspection"
    path = tmp_path / f"{name}.py"
    records = dict[str, str]()
    if form == "disk":
        path.write_bytes(_SOURCE)
    else:
        records[str(path)] = _helper_file(tmp_path / "objects", _SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, name, raising=False)

    with _helper_installed(_helper_overlay(records)):
        module = importlib.import_module(name)
    monkeypatch.delitem(sys.modules, name)

    assert module.SOURCE == "def value():\n    return 'café'\n"
    assert module.value() == "café"
    assert path.exists() is (form == "disk")


@pytest.mark.parametrize("form", ["disk", "restored"])
def test_invalid_restored_source_fails_its_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    name = "restored_source_with_a_syntax_error"
    path = tmp_path / f"{name}.py"
    source = b"def value(:\n    pass\n"
    records = dict[str, str]()
    if form == "disk":
        path.write_bytes(source)
    else:
        records[str(path)] = _helper_file(tmp_path / "objects", source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, name, raising=False)

    with _helper_installed(_helper_overlay(records)), pytest.raises(SyntaxError) as caught:
        importlib.import_module(name)

    assert caught.value.filename == str(path)
    assert name not in sys.modules


def test_a_copied_view_keeps_only_its_final_restores_and_removals(tmp_path: pathlib.Path) -> None:
    """A view restores `alias/value.py` through a link to `physical`, removes it, and restores
    it again as a symlink to a cache object. Its copy keeps that last restore alone, keyed where
    its entry stands, with the cache object its link names as a projection
    (`Foreseen.restore_records`, which the overlay's records enumerate), and no removal; a
    removal the view makes after the copy leaves the copy as it was."""
    directory = tmp_path / "physical"
    directory.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(directory, target_is_directory=True)
    first = restore_record.Restored(
        pivot_types.FileHash(hash="1111111111111111", isexec=False), None, size=1
    )
    second = restore_record.Restored(
        pivot_types.FileHash(hash="2222222222222222", isexec=False),
        None,
        size=2,
        checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, tmp_path / "object")},
    )
    view = workspace.Foreseen.empty()
    view.restore(link / "value.py", first)
    view.remove([link / "value.py"])
    view.restore(link / "value.py", second)
    copied = view.copy()
    kept = copied.restore_records()

    view.remove([link / "value.py"])

    assert kept == (
        (tmp_path / "object", restore_record.RestoredAt(second, ""), True),
        (directory / "value.py", restore_record.RestoredAt(second, ""), False),
    )
    assert copied.restore_records() == kept
    assert copied.removed_entries() == ()
    assert view.restore_records() == ()
    assert view.removed_entries() == (directory / "value.py",)


@pytest.mark.parametrize("state", ["restored", "removed", "kept"])
def test_a_filesystem_lookup_follows_package_links_through_changed_entries(
    tmp_path: pathlib.Path, state: str
) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    target = tmp_path / "output" / "values.py"
    target.parent.mkdir()
    target.write_text("VALUE = 'disk'\n")
    (package / "values.py").symlink_to(target)
    marker = {
        "restored": _helper_file(tmp_path / "objects", b"VALUE = 'restored'\n"),
        "removed": restored_records.record(0),
    }
    records = {} if state == "kept" else {str(target): marker[state]}
    overlay = _helper_overlay(records)
    finder = importlib.machinery.FileFinder(
        str(package), (importlib.machinery.SourceFileLoader, [".py"])
    )
    found = overlay.entry_spec(str(package), "pkg.values", finder)
    if state == "removed":
        assert found is None
        return
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    with _helper_installed(overlay):
        found.loader.exec_module(module)
    expected = "restored" if state == "restored" else "disk"
    assert expected == module.VALUE
    assert module.__file__ == str(package / "values.py")


def test_a_changed_directory_sends_no_unchanged_package_files(tmp_path: pathlib.Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "large.py").write_text("raise AssertionError('not imported')\n")
    (package / "again").symlink_to(".", target_is_directory=True)
    published = lock.ForeseenStores.empty(tmp_path / "cache")
    published.view.restore(
        package / "sub",
        restore_record.Restored(
            pivot_types.DirHash(hash="1111111111111111", size=0, nfiles=0),
            listing.DirListing(files=[], empty_dirs=[]),
        ),
    )

    with contextlib.ExitStack() as scratch:
        changed = view_finder.overlay_records(published, scratch)

    assert changed.records == {str(package / "sub"): restored_records.record(0o040755)}
    assert changed.fds == ()
    assert changed.objects is None


_CUSTOM_HOOK = importlib.machinery.FileFinder.path_hook(
    (importlib.machinery.SourceFileLoader, [".custom"])
)


@pytest.mark.parametrize(
    ("hooks", "found"),
    [
        pytest.param((_CUSTOM_HOOK,), (), id="a-hook-of-its-own-suffixes-first"),
        pytest.param((), ("genmod.py",), id="the-default-hooks"),
    ],
)
def test_a_directory_the_writes_make_is_searched_as_the_hook_a_new_worker_asks_takes_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    hooks: "tuple[Callable[[str], object], ...]",
    found: tuple[str, ...],
) -> None:
    """A restore makes the search path entry `gen`, which no hook takes on the disk, holding
    `genmod.py`. A new worker's first path hook that takes the directory searches it: one
    `FileFinder.path_hook` made to load only `.custom` files finds nothing, the default ones find
    `gen/genmod.py`; the parent and the child each search it so."""
    entry = tmp_path.resolve() / "gen"
    data = b"VALUE = 1\n"
    key = _helper_object(tmp_path / "cache", data)
    view = workspace.Foreseen.empty()
    view.restore(
        entry,
        restore_record.Restored(
            pivot_types.DirHash(hash="f" * 16, size=len(data), nfiles=1),
            listing.DirListing(
                files=[
                    pivot_types.DirManifestEntry(
                        relpath="genmod.py", hash=key, size=len(data), isexec=False
                    )
                ],
                empty_dirs=[],
            ),
        ),
    )
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(sys, "path_hooks", [*hooks, *sys.path_hooks])
    with contextlib.ExitStack() as scratch:
        child = _helper_overlay(view_finder.overlay_records(stores, scratch).records)
        specs = [
            view_finder.path_spec("genmod", [str(entry)], stores),
            child.path_spec("genmod", [str(entry)]),
        ]

    origins = [spec.origin for spec in specs if spec is not None]
    assert origins == [str(entry / name) for name in found for _side in specs], specs


@pytest.mark.parametrize(
    ("hooks", "found"),
    [
        pytest.param((_CUSTOM_HOOK,), ("genpkg",), id="a-hook-of-its-own-suffixes-first"),
        pytest.param((), (), id="the-default-hooks"),
    ],
)
def test_a_directory_the_writes_make_extends_a_package_path_as_the_hook_a_new_worker_asks_takes_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    hooks: "tuple[Callable[[str], object], ...]",
    found: tuple[str, ...],
) -> None:
    """A restore makes `gen`, the search path of package `vr_ns`, which no hook takes on the
    disk, holding the module `genpkg.py` beside the directory `genpkg`. A new worker's
    `pkgutil.extend_path` of `vr_ns.genpkg` asks the first path hook that takes `gen`: one
    `FileFinder.path_hook` made to load only `.custom` files finds the directory, a namespace
    portion, and adds it; the default ones find the module and add nothing. The parent and the
    child each extend the path as the worker's `pkgutil` does once the restore ran."""
    entry = tmp_path.resolve() / "gen"
    data = b"VALUE = 1\n"
    key = _helper_object(tmp_path / "cache", data)
    members = ("genpkg.py", "genpkg/inner.py")
    view = workspace.Foreseen.empty()
    view.restore(
        entry,
        restore_record.Restored(
            pivot_types.DirHash(hash="f" * 16, size=len(members) * len(data), nfiles=len(members)),
            listing.DirListing(
                files=[
                    pivot_types.DirManifestEntry(
                        relpath=relpath, hash=key, size=len(data), isexec=False
                    )
                    for relpath in members
                ],
                empty_dirs=[],
            ),
        ),
    )
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)
    package = types.ModuleType("vr_ns")
    package.__path__ = [str(entry)]
    monkeypatch.setitem(sys.modules, "vr_ns", package)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(sys, "path_hooks", [*hooks, *sys.path_hooks])
    with contextlib.ExitStack() as scratch:
        child = _helper_overlay(view_finder.overlay_records(stores, scratch).records)
        extended = [
            view_finder.overlay(stores).extend_path([], "vr_ns.genpkg"),
            child.extend_path([], "vr_ns.genpkg"),
        ]
    for relpath in members:
        (entry / relpath).parent.mkdir(parents=True, exist_ok=True)
        (entry / relpath).write_bytes(data)
    monkeypatch.setattr(sys, "path_importer_cache", {})
    run = pkgutil.extend_path([], "vr_ns.genpkg")

    assert run == [str(entry / name) for name in found], run
    assert extended == [run, run], extended


# --- What a record carries of a restored file's bytes ---


_RESTORED = b"VALUE = 'restored'\n"


def _helper_published(
    tmp_path: pathlib.Path, data: bytes, published: str
) -> tuple[cache.Published, str]:
    """The run's cache at `<tmp_path>/cache`, as its downloads leave it, with an object of `data`
    that it holds now (`cache`) or that only a download of the run publishes (`download`); the
    object's key."""
    key = xxhash.xxh64(data).hexdigest()
    if published == "cache":
        _helper_object(tmp_path / "cache", data)
        return cache.Published(tmp_path / "cache"), key
    model = cache.Published(tmp_path / "cache", read_object=lambda _key: data)
    model.add_row([key], {})
    return model, key


def _helper_restored_link(tmp_path: pathlib.Path, key: str, size: int) -> restore_record.Restored:
    """A restored file of object `key`, checked out as a symlink to that object in the cache."""
    target = cache.get_cache_path(tmp_path / "cache", key)
    return restore_record.Restored(
        pivot_types.FileHash(hash=key, isexec=False),
        None,
        size=size,
        checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, target)},
    )


def _helper_child_import(changes: view_finder.OverlayRecords, name: str) -> types.ModuleType:
    """Module `name` as a child given `changes` imports it, each of its asks for an object's
    bytes answered by this process."""
    with (
        object_answers.asked(changes.objects) as ask,
        _helper_installed(_helper_overlay(changes.records, ask=ask)),
    ):
        return importlib.import_module(name)


def test_a_restored_data_file_sends_no_bytes_its_child_reads_only_where_an_import_does(
    tmp_path: pathlib.Path,
) -> None:
    """A restored `table.csv` of 1 MiB, whose object the cache holds: its record names the object
    and its file, not its bytes, and the child reads the file where an import reads it."""
    data = os.urandom(1 << 20)
    key = _helper_object(tmp_path / "cache", data)
    placed = tmp_path / "proj" / "data" / "table.csv"
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(data)))

    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(
            lock.ForeseenStores(cache.Published(tmp_path / "cache"), view), scratch
        ).records
        child = _helper_overlay(records)

        assert len(records[str(placed)]) < 1024, len(records[str(placed)])
        assert child.read_bytes(str(placed)) == data


@pytest.mark.parametrize("name", ["gen_mod.py", "gen_pkg.pkg", "lib.whl", "table.csv"])
def test_a_file_only_a_download_publishes_is_read_by_asking_the_parent(
    tmp_path: pathlib.Path, name: str
) -> None:
    """The cache lacks the object of a restored file of 1 MiB, which a download of the run
    publishes: whatever the file, its record names the object alone, and a child reads its
    bytes by asking the parent for them; with no one to ask, the read fails."""
    data = os.urandom(1 << 20)
    published, key = _helper_published(tmp_path, data, "download")
    placed = tmp_path / "proj" / name
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(data)))

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(lock.ForeseenStores(published, view), scratch)
        with object_answers.asked(changes.objects) as ask:
            read = _helper_overlay(changes.records, ask=ask).read_bytes(str(placed))
        with pytest.raises(OSError, match="could not read"):
            _helper_overlay(changes.records).read_bytes(str(placed))

    assert len(changes.records[str(placed)]) < 1024, len(changes.records[str(placed)])
    assert read == data


def test_a_restore_whose_object_the_cache_holds_makes_no_pipe_to_ask_on(
    tmp_path: pathlib.Path,
) -> None:
    """The cache holds the object of every restored file, so no record names one by its digest
    alone: there is nothing for a child to ask for, and no pipe or thread is made for it."""
    published, key = _helper_published(tmp_path, b"VALUE = 1\n", "cache")
    view = workspace.Foreseen.empty()
    view.restore(tmp_path / "proj" / "gen_mod.py", _helper_restored_file(key, 10))

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(lock.ForeseenStores(published, view), scratch)
        with object_answers.asked(changes.objects) as ask:
            assert ask is None

    assert changes.objects is None


def _helper_unreadable_object(
    scratch: contextlib.ExitStack, cache_dir: pathlib.Path, key: str
) -> tuple[int, int]:
    """The child's ends of a parent's answers for object `key`, which a download of the run
    publishes but whose read from the remote fails."""
    published = cache.Published(cache_dir, read_object=lambda _key: None)
    published.add_row([key], {})
    ask = scratch.enter_context(
        object_answers.asked(object_answers.ObjectBytes(published, frozenset({key})))
    )
    assert ask is not None
    return ask


def _helper_answer_ending_early(
    scratch: contextlib.ExitStack, cache_dir: pathlib.Path, key: str
) -> tuple[int, int]:
    """The child's ends of pipes on which the parent answers with 3 of the 10 bytes it names,
    then ends."""
    del cache_dir, key
    asked_read, asked_write = os.pipe()
    answer_read, answer_write = os.pipe()
    for fd in (asked_read, asked_write, answer_read):
        scratch.callback(os.close, fd)
    os.write(answer_write, b"10\nabc")
    os.close(answer_write)
    return asked_write, answer_read


def _helper_parent_gone(
    scratch: contextlib.ExitStack, cache_dir: pathlib.Path, key: str
) -> tuple[int, int]:
    """The child's ends of pipes whose parent's ends are closed."""
    del cache_dir, key
    asked_read, asked_write = os.pipe()
    answer_read, answer_write = os.pipe()
    os.close(asked_read)
    os.close(answer_write)
    for fd in (asked_write, answer_read):
        scratch.callback(os.close, fd)
    return asked_write, answer_read


@pytest.mark.parametrize(
    "ask",
    [
        pytest.param(_helper_unreadable_object, id="an-object-the-parent-cannot-read"),
        pytest.param(_helper_answer_ending_early, id="an-answer-ending-early"),
        pytest.param(_helper_parent_gone, id="the-parent-gone"),
    ],
)
def test_a_childs_read_the_parent_does_not_answer_fails(
    tmp_path: pathlib.Path,
    ask: "Callable[[contextlib.ExitStack, pathlib.Path, str], tuple[int, int]]",
) -> None:
    """A child reads a restored file whose object only a download of the run publishes by
    asking the parent for its bytes. Where the parent cannot read the object, its answer ends
    early, or it is gone, the read fails as a read of a file that cannot be read does, with no
    bytes."""
    key = xxhash.xxh64(b"VALUE = 1\n").hexdigest()
    placed = tmp_path / "proj" / "gen_mod.py"
    records = {str(placed): restored_records.record(0o100444, restored_records.digest_payload(key))}
    with contextlib.ExitStack() as scratch:
        child = _helper_overlay(records, ask=ask(scratch, tmp_path / "cache", key))
        with pytest.raises(OSError, match="could not read") as caught:
            child.read_bytes(str(placed))

    assert caught.value.errno == errno.EIO


def _helper_symlinked_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, view: workspace.Foreseen, key: str
) -> str:
    """`proj/vr_dl.py`, checked out as a symlink to its object, on the search path."""
    view.restore(tmp_path / "proj" / "vr_dl.py", _helper_restored_link(tmp_path, key, 1))
    monkeypatch.syspath_prepend(str(tmp_path / "proj"))
    return "vr_dl"


def _helper_symlinked_pkg_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, view: workspace.Foreseen, key: str
) -> str:
    """`base/vr_pk.pkg`, checked out as a symlink to its object, which names the directory
    `extra` for package `vr_pk`, whose `__init__` extends its path (`pkgutil.extend_path`)."""
    package = tmp_path / "base" / "vr_pk"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import pkgutil\n__path__ = pkgutil.extend_path(__path__, __name__)\n"
    )
    (tmp_path / "extra").mkdir()
    (tmp_path / "extra" / "plug.py").write_bytes(_RESTORED)
    view.restore(tmp_path / "base" / "vr_pk.pkg", _helper_restored_link(tmp_path, key, 1))
    monkeypatch.syspath_prepend(str(tmp_path / "base"))
    return "vr_pk.plug"


def _helper_symlinked_search_path_archive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, view: workspace.Foreseen, key: str
) -> str:
    """`lib.zip`, checked out as a symlink to its object, an entry of the search path."""
    view.restore(tmp_path / "lib.zip", _helper_restored_link(tmp_path, key, 1))
    monkeypatch.syspath_prepend(str(tmp_path / "lib.zip"))
    return "vr_plug"


def _helper_package_path_archive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, view: workspace.Foreseen, key: str
) -> str:
    """`data/plugins.zip`, restored, an entry of package `vr_pp`'s path its `__init__` adds."""
    package = tmp_path / "base" / "vr_pp"
    package.mkdir(parents=True)
    archive = tmp_path / "data" / "plugins.zip"
    (package / "__init__.py").write_text(f"__path__.append({str(archive)!r})\n")
    view.restore(archive, _helper_restored_file(key, 1))
    monkeypatch.syspath_prepend(str(tmp_path / "base"))
    return "vr_pp.vr_plug"


def _helper_linked_search_path_archive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, view: workspace.Foreseen, key: str
) -> str:
    """`data/plugins.zip`, restored, which the user's symlink `entry.zip` on the search path
    names."""
    archive = tmp_path / "data" / "plugins.zip"
    (tmp_path / "entry.zip").symlink_to(archive)
    view.restore(archive, _helper_restored_file(key, 1))
    monkeypatch.syspath_prepend(str(tmp_path / "entry.zip"))
    return "vr_plug"


def _helper_module_text(root: pathlib.Path) -> bytes:
    del root
    return _RESTORED


def _helper_pkg_text(root: pathlib.Path) -> bytes:
    """A `.pkg` file naming the directory `extra`, which holds `plug.py`."""
    return f"{root / 'extra'}\n".encode()


def _helper_plugin_archive(root: pathlib.Path) -> bytes:
    """An archive holding `vr_plug.py`."""
    del root
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("vr_plug.py", _RESTORED)
    return held.getvalue()


@pytest.mark.parametrize("published", ["download", "cache"])
@pytest.mark.parametrize(
    ("place", "content"),
    [
        pytest.param(_helper_symlinked_module, _helper_module_text, id="a-symlink-checkout"),
        pytest.param(_helper_symlinked_pkg_file, _helper_pkg_text, id="a-pkg-file-checked-out-so"),
        pytest.param(
            _helper_symlinked_search_path_archive,
            _helper_plugin_archive,
            id="a-search-path-archive-checked-out-so",
        ),
        pytest.param(
            _helper_package_path_archive, _helper_plugin_archive, id="an-archive-on-a-package-path"
        ),
        pytest.param(
            _helper_linked_search_path_archive,
            _helper_plugin_archive,
            id="an-archive-a-users-link-on-the-search-path-names",
        ),
    ],
)
def test_a_child_reads_a_restored_file_by_every_route_an_import_reaches_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    place: "Callable[[pathlib.Path, pytest.MonkeyPatch, workspace.Foreseen, str], str]",
    content: "Callable[[pathlib.Path], bytes]",
    published: str,
) -> None:
    """A restore leaves the file an import reaches its module through: a module checked out as
    a symlink to its object, a `.pkg` file or a search path's archive checked out so, an archive
    a package's `__init__` puts on its path, or one a user's symlink on the search path names.
    Whether the cache holds the object or only a download of the run publishes it, the child
    imports the module the restore leaves, as the run does once the restore wrote it."""
    root = tmp_path.resolve()
    model, key = _helper_published(root, content(root), published)
    view = workspace.Foreseen.empty()
    name = place(root, monkeypatch, view, key)
    top = name.partition(".")[0]
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, top, raising=False)
    monkeypatch.delitem(sys.modules, name, raising=False)

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(lock.ForeseenStores(model, view), scratch)
        try:
            module = _helper_child_import(changes, name)
        finally:
            sys.modules.pop(name, None)
            sys.modules.pop(top, None)

    assert module.VALUE == "restored"


@pytest.mark.parametrize(
    ("checkout", "name"),
    [
        pytest.param(config.CheckoutMode.SYMLINK, "vr_lk.py", id="a-file-linked-to-its-object"),
        pytest.param(None, "vr_lk.py", id="a-copy"),
    ],
)
def test_a_link_a_restore_makes_to_a_standing_object_loads_as_the_run_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    checkout: config.CheckoutMode | None,
    name: str,
) -> None:
    """A restore leaves `proj/vr_lk.py`, checked out as a symlink to its object, which the cache
    holds, or as a copy: the child imports it from the object's bytes under the restored path,
    as the run imports it once the restore wrote it."""
    root = tmp_path.resolve()
    key = _helper_object(root / "cache", _RESTORED)
    placed = root / "proj" / name
    view = workspace.Foreseen.empty()
    entry = (
        _helper_restored_link(root, key, len(_RESTORED))
        if checkout is config.CheckoutMode.SYMLINK
        else _helper_restored_file(key, len(_RESTORED))
    )
    view.restore(placed, entry)
    monkeypatch.syspath_prepend(str(placed.parent))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_lk", raising=False)

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(
            lock.ForeseenStores(cache.Published(root / "cache"), view), scratch
        )
        try:
            module = _helper_child_import(changes, "vr_lk")
        finally:
            sys.modules.pop("vr_lk", None)

    assert (module.VALUE, module.__file__) == ("restored", str(placed))


@pytest.mark.parametrize("standing", [True, False], ids=["standing-tree", "projected-tree"])
def test_a_directory_a_restore_links_to_its_tree_loads_its_package_as_the_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, standing: bool
) -> None:
    """A restore leaves the package `proj/vr_lkpkg` as a symlink to the cache's whole tree, which
    stands, or which the restore makes: the child imports the package's `__init__` from the
    tree under the restored path, as the run imports it once the restore wrote it."""
    root = tmp_path.resolve()
    key = _helper_object(root / "cache", _RESTORED)
    tree = root / "cached-tree"
    if standing:
        tree.mkdir()
        (tree / "__init__.py").write_bytes(_RESTORED)
    placed = root / "proj" / "vr_lkpkg"
    view = workspace.Foreseen.empty()
    view.restore(
        placed,
        restore_record.Restored(
            pivot_types.DirHash(hash="fedcba9876543210", size=len(_RESTORED), nfiles=1),
            listing.DirListing(
                files=[
                    pivot_types.DirManifestEntry(
                        relpath="__init__.py", hash=key, size=len(_RESTORED), isexec=False
                    )
                ],
                empty_dirs=[],
            ),
            checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, tree)},
        ),
    )
    monkeypatch.syspath_prepend(str(placed.parent))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_lkpkg", raising=False)

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(
            lock.ForeseenStores(cache.Published(root / "cache"), view), scratch
        )
        try:
            module = _helper_child_import(changes, "vr_lkpkg")
        finally:
            sys.modules.pop("vr_lkpkg", None)

    assert (module.VALUE, module.__file__) == ("restored", str(placed / "__init__.py"))


@pytest.mark.parametrize(
    "checkout",
    [
        pytest.param(config.CheckoutMode.SYMLINK, id="a-file-linked-to-its-object"),
        pytest.param(None, id="a-copy"),
    ],
)
def test_a_module_setuptools_maps_to_a_link_a_restore_makes_loads_as_the_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, checkout: config.CheckoutMode | None
) -> None:
    """setuptools' editable finder maps `vr_lked` to `proj/vr_lked`, where a restore leaves
    `vr_lked.py`, a symlink to its object, which the cache holds, or a copy: the child imports it
    from the object's bytes under the mapped path, as the run does."""
    root = tmp_path.resolve()
    key = _helper_object(root / "cache", _RESTORED)
    placed = root / "proj" / "vr_lked.py"
    editable_finders.install_setuptools(
        monkeypatch, "lked", {"vr_lked": str(placed.with_suffix(""))}
    )
    view = workspace.Foreseen.empty()
    entry = (
        _helper_restored_link(root, key, len(_RESTORED))
        if checkout is config.CheckoutMode.SYMLINK
        else _helper_restored_file(key, len(_RESTORED))
    )
    view.restore(placed, entry)
    monkeypatch.delitem(sys.modules, "vr_lked", raising=False)

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(
            lock.ForeseenStores(cache.Published(root / "cache"), view), scratch
        )
        try:
            module = _helper_child_import(changes, "vr_lked")
        finally:
            sys.modules.pop("vr_lked", None)

    assert (module.VALUE, module.__file__) == ("restored", str(placed))


def _helper_editables(monkeypatch: pytest.MonkeyPatch, placed: pathlib.Path) -> None:
    """`editables`' finder (a hatchling editable install) maps `vr_edmod` to `placed`."""
    editable_finders.install_editables(monkeypatch, "edmod", {"vr_edmod": str(placed)})


def _helper_on_search_path(monkeypatch: pytest.MonkeyPatch, placed: pathlib.Path) -> None:
    """Python's own path finder finds `vr_edmod` in `placed`'s directory."""
    monkeypatch.syspath_prepend(str(placed.parent))


@pytest.mark.parametrize(
    "find",
    [
        pytest.param(_helper_editables, id="editables-finder"),
        pytest.param(_helper_on_search_path, id="pythons-path-finder"),
    ],
)
def test_a_module_a_finder_pivot_does_not_model_maps_to_a_restored_file_loads_its_bytes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    find: "Callable[[pytest.MonkeyPatch, pathlib.Path], None]",
) -> None:
    """A restore leaves `proj/vr_edmod.py`. `editables`' finder, asked as it stands, maps the
    module to that file and makes its loader; the child's load reads the file as the restore
    leaves it, as one through Python's own path finder does, and as the run's does."""
    root = tmp_path.resolve()
    key = _helper_object(root / "cache", _RESTORED)
    placed = root / "proj" / "vr_edmod.py"
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(_RESTORED)))
    find(monkeypatch, placed)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_edmod", raising=False)

    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(
            lock.ForeseenStores(cache.Published(root / "cache"), view), scratch
        )
        try:
            module = _helper_child_import(changes, "vr_edmod")
        finally:
            sys.modules.pop("vr_edmod", None)

    assert (module.VALUE, module.__file__) == ("restored", str(placed))


class _TransformingLoader(importlib.machinery.SourceFileLoader):
    """A `.py` loader of its own, as `beartype.claw` installs one, whose compile changes the
    source."""

    @override
    def source_to_code(self, data: object, path: object, *, _optimize: int = -1) -> types.CodeType:
        return super().source_to_code(b"TRANSFORMED = True\n" + cast("bytes", data), path)  # pyright: ignore[reportArgumentType] - a path the import gives


_TRANSFORMING_HOOK = importlib.machinery.FileFinder.path_hook((_TransformingLoader, [".py"]))


@pytest.mark.parametrize("form", ["restored", "disk"])
def test_a_restored_module_runs_under_the_loader_its_finder_makes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """A path hook of its own, first in `sys.path_hooks`, makes a `.py` loader that transforms the
    source it compiles. A module a restore leaves in its directory loads under that loader, its
    transform run on the restored bytes, as one on the disk does, and as the run loads it."""
    root = tmp_path.resolve()
    entry = root / "entry"
    entry.mkdir()
    placed = entry / "vr_tf.py"
    records = dict[str, str]()
    if form == "disk":
        placed.write_bytes(_RESTORED)
    else:
        records[str(placed)] = _helper_file(root / "objects", _RESTORED)
    monkeypatch.syspath_prepend(str(entry))
    monkeypatch.setattr(sys, "path_hooks", [_TRANSFORMING_HOOK, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_tf", raising=False)

    with _helper_installed(_helper_overlay(records)):
        try:
            module = importlib.import_module("vr_tf")
        finally:
            sys.modules.pop("vr_tf", None)

    assert type(module.__loader__) is _TransformingLoader
    assert (module.TRANSFORMED, module.VALUE) == (True, "restored")


# The loaders a path hook's table names in the rows below, as module `vr_loaders`: one of its own
# that reads its file with `open`; Python's source loader with a `get_data` of its own (with and
# without `super()`) or a `path_stats`; one whose `get_code` compiles a file outside Python's
# install with `open`; beartype.claw's form, whose `get_code` calls `super()` and whose
# `source_to_code` changes the source; one whose `source_to_code` calls `super()`, as typeguard's
# import hook does; one whose `get_code` compiles what `get_data` reads of the module's own file,
# given its name as a string or as a `pathlib.Path`, and one that compiles another file read so;
# `importlib.util.LazyLoader` around Python's source loader, around one with a `get_data` of its
# own, around one whose `get_code` compiles what `get_data` reads of the module's own file and
# around one whose `get_code` reads that file with `open`; and Python's own file loaders.
_LOADERS = """\
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import sys

SourceFileLoader = importlib.machinery.SourceFileLoader
SourcelessFileLoader = importlib.machinery.SourcelessFileLoader
ExtensionFileLoader = importlib.machinery.ExtensionFileLoader


class Opening(importlib.abc.SourceLoader):
    def __init__(self, fullname, path):
        self.name = fullname
        self.path = path

    def get_filename(self, fullname):
        return self.path

    def get_data(self, path):
        with open(path, "rb") as opened:
            return opened.read()


class OwnData(SourceFileLoader):
    def get_data(self, path):
        with open(path, "rb") as opened:
            return opened.read()


class SuperData(SourceFileLoader):
    def get_data(self, path):
        return super().get_data(path)


class OwnStats(SourceFileLoader):
    def path_stats(self, path):
        status = os.stat(path)
        return {"mtime": status.st_mtime, "size": status.st_size}


class OwnCode(SourceFileLoader):
    def get_code(self, fullname):
        if self.path.startswith((sys.prefix, sys.base_prefix)):
            return super().get_code(fullname)
        with open(self.path, "rb") as opened:
            return compile(opened.read(), self.path, "exec")


class Beartype(SourceFileLoader):
    def get_code(self, fullname):
        return super().get_code(fullname)

    def source_to_code(self, data, path, *, _optimize=-1):
        return super().source_to_code(data + b"\\nCLAWED = True\\n", path)


class Transforming(SourceFileLoader):
    def source_to_code(self, data, path, *, _optimize=-1):
        return super().source_to_code(data + b"\\nTRANSFORMED = True\\n", path)


class DirectData(SourceFileLoader):
    def get_code(self, fullname):
        return compile(self.get_data(self.path), self.path, "exec")


class PathData(SourceFileLoader):
    def get_code(self, fullname):
        return compile(self.get_data(pathlib.Path(self.path)), self.path, "exec")


class OtherPath(SourceFileLoader):
    def get_code(self, fullname):
        original = self.path
        self.path = os.path.join(os.path.dirname(original), "vr_other.txt")
        try:
            return super().get_code(fullname)
        finally:
            self.path = original


LazySource = importlib.util.LazyLoader.factory(SourceFileLoader)
LazyOwnData = importlib.util.LazyLoader.factory(OwnData)
LazyDirectData = importlib.util.LazyLoader.factory(DirectData)
LazyOwnCode = importlib.util.LazyLoader.factory(OwnCode)
"""


def _helper_loader(name: str) -> type:
    """The loader `name` of `_LOADERS`, loaded as module `vr_loaders`: a class, or the
    `LazyLoader` factory a table names in a class's place."""
    namespace: dict[str, object] = {"__name__": "vr_loaders"}
    exec(compile(_LOADERS, "vr_loaders.py", "exec"), namespace)
    return cast("type", namespace[name])


def _helper_named(module: str, loader: str, read: str, owner: str = "vr_loaders") -> str:
    """The words of a child's note of `module` that name its loader class `<owner>.<loader>`
    and the read of its own the child cannot serve: `get_data` or `path_stats`, read from the
    class, or `get_code`, judged at the load."""
    return f"module '{module}' loads through {owner}.{loader}, whose {read} "


# The import hook a `sitecustomize` puts first in the rows that start interpreters: a table that
# loads `.py` files with `vr_loaders.<loader>` beside Python's own extension and bytecode loaders,
# made by `FileFinder.path_hook` for the directories `taken` names alone (each resolved, a relative
# one against the working directory the interpreter starts in). Every other path entry, a
# package's directory and Pivot's own source among them, keeps the finder Python's own hooks
# make, so only the modules of the taken directories load through the table.
_LOADER_HOOK = """\
import importlib.machinery
import os
import sys

import vr_loaders

_table = importlib.machinery.FileFinder.path_hook(
    (importlib.machinery.ExtensionFileLoader, importlib.machinery.EXTENSION_SUFFIXES),
    (vr_loaders.{loader}, [".py"]),
    (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES),
)
_TAKEN = frozenset(map(os.path.realpath, {taken!r}))


def _taken(path):
    if os.path.realpath(path) not in _TAKEN:
        raise ImportError("a path entry this hook does not take", path=path)
    return _table(path)


sys.path_hooks.insert(0, _taken)
# The import of this module may have cached Python's own finder for a taken entry before it.
for _entry in [*sys.path_importer_cache]:
    if os.path.realpath(_entry) in _TAKEN:
        del sys.path_importer_cache[_entry]
"""


def _helper_loader_startup(
    monkeypatch: pytest.MonkeyPatch, directory: pathlib.Path, loader: str
) -> None:
    """A `sitecustomize`, first on the `PYTHONPATH` of every interpreter this test starts, that
    puts `_LOADER_HOOK` first, taking the directory ``library`` in ``directory``."""
    startup = directory / "startup"
    startup.mkdir()
    (startup / "vr_loaders.py").write_text(_LOADERS)
    (startup / "sitecustomize.py").write_text(
        _LOADER_HOOK.format(taken=(str(directory / "library"),), loader=loader)
    )
    monkeypatch.setenv("PYTHONPATH", str(startup))


def _helper_bytecode(directory: pathlib.Path, source: bytes = _RESTORED) -> bytes:
    """The bytecode file Python compiles from `source`."""
    compiled = directory / "compiled_from.py"
    compiled.write_bytes(source)
    target = directory / "compiled_from.pyc"
    py_compile.compile(str(compiled), cfile=str(target), doraise=True)
    return target.read_bytes()


def _helper_extension_bytes(directory: pathlib.Path) -> bytes:
    """Bytes in an extension module's place, which a lookup does not read."""
    del directory
    return b"\x7fELF not loaded by a lookup\n"


def _helper_source_bytes(directory: pathlib.Path) -> bytes:
    del directory
    return _RESTORED


@pytest.mark.parametrize("form", ["restored", "disk"])
@pytest.mark.parametrize(
    ("loader", "suffix", "content", "bypassed"),
    [
        pytest.param("Opening", ".py", _helper_source_bytes, "get_data", id="a-source-loader"),
        pytest.param("OwnData", ".py", _helper_source_bytes, "get_data", id="own-get-data"),
        pytest.param(
            "SuperData", ".py", _helper_source_bytes, "get_data", id="get-data-calling-super"
        ),
        pytest.param("OwnStats", ".py", _helper_source_bytes, "path_stats", id="own-path-stats"),
        pytest.param(
            "OwnCode", ".py", _helper_source_bytes, None, id="own-get-code-judged-at-its-load"
        ),
        pytest.param("Beartype", ".py", _helper_source_bytes, None, id="beartype-claws-form"),
        pytest.param(
            "Transforming", ".py", _helper_source_bytes, None, id="source-to-code-calling-super"
        ),
        pytest.param(
            "SourcelessFileLoader", ".pyc", _helper_bytecode, None, id="pythons-bytecode-loader"
        ),
        pytest.param(
            "ExtensionFileLoader",
            _EXTENSION,
            _helper_extension_bytes,
            None,
            id="pythons-extension-loader",
        ),
        pytest.param("LazySource", ".py", _helper_source_bytes, None, id="lazy-source-loader"),
        pytest.param(
            "LazyOwnData", ".py", _helper_source_bytes, "get_data", id="lazy-own-get-data"
        ),
    ],
)
def test_a_child_notes_a_module_whose_loader_class_takes_its_reads_from_elsewhere(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    loader: str,
    suffix: str,
    content: "Callable[[pathlib.Path], bytes]",
    bypassed: str | None,
    form: str,
) -> None:
    """A path hook of its own, first in `sys.path_hooks`, makes the loader of `vr_lr`, found in
    its directory. In a child, where the overlay serves the reads of Python's own file loaders,
    the module is unmodelled, with that fact, as it is looked up, where its loader class takes
    `get_data`, `path_stats` or `get_code` from elsewhere, an override that calls `super()`
    included, also inside `importlib.util.LazyLoader`, whose own class is not read; not under
    Python's own bytecode or extension loader, a subclass whose own `source_to_code` calls
    `super()`, or `LazyLoader` around Python's source loader. The check reads only the class, so
    a restored file and one on the disk, as the run's interpreter finds it, are noted alike; the
    parent's lookup, which installs nothing and runs no module, notes none."""
    root = tmp_path.resolve()
    entry = root / "entry"
    entry.mkdir()
    placed = entry / f"vr_lr{suffix}"
    data = content(root)
    records = dict[str, str]()
    if form == "disk":
        placed.write_bytes(data)
    else:
        records[str(placed)] = _helper_file(root / "objects", data)
    table = _helper_loader(loader)
    hook = importlib.machinery.FileFinder.path_hook((table, [suffix]))
    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    facts = _Facts()
    child = _helper_overlay(records, facts)
    parent = _helper_overlay(records)

    with _helper_installed(child):
        found = child.path_spec("vr_lr", [str(entry)])
    parent.path_spec("vr_lr", [str(entry)])

    made = importlib.util.LazyLoader if loader.startswith("Lazy") else table
    assert found is not None and type(found.loader) is made
    if bypassed is None:
        assert child.unmodelled == []
    else:
        ((name, why),) = child.unmodelled
        assert name == "vr_lr"
        assert _helper_named("vr_lr", loader.removeprefix("Lazy"), bypassed) in why, why
    assert (("unmodelled", "loader") in facts) is (bypassed is not None), facts
    assert parent.unmodelled == []


# A module's text that does not compile, as the disk can hold it before the run's restore
_BROKEN = b"def broken(:\n"


def _helper_load(name: str) -> str:
    """How importing module `name` and reading its `VALUE` end: that value's `repr`, or the name
    of the error raised; a module `LazyLoader` loads runs at that read."""
    try:
        return repr(importlib.import_module(name).VALUE)
    except Exception as error:  # noqa: BLE001 - the outcome is the error's name
        return type(error).__name__
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    ("loader", "form", "old", "loaded", "noted"),
    [
        pytest.param(
            "Beartype", "restored", None, "'restored'", False, id="beartype-claws-restored"
        ),
        pytest.param("Beartype", "disk", None, "'restored'", False, id="beartype-claws-disk"),
        pytest.param(
            "OwnCode", "restored", None, "FileNotFoundError", True, id="own-get-code-restored"
        ),
        pytest.param("OwnCode", "disk", None, "'restored'", True, id="own-get-code-disk"),
        pytest.param(
            "OwnCode",
            "restored",
            _BROKEN,
            "SyntaxError",
            True,
            id="own-get-code-over-old-bytes-that-do-not-compile",
        ),
        pytest.param(
            "DirectData",
            "restored",
            _BROKEN,
            "'restored'",
            False,
            id="get-code-compiling-its-own-file-read-through-get-data-restored",
        ),
        pytest.param(
            "DirectData",
            "disk",
            None,
            "'restored'",
            False,
            id="get-code-compiling-its-own-file-read-through-get-data-disk",
        ),
        pytest.param(
            "OtherPath",
            "disk",
            None,
            "'other'",
            True,
            id="get-code-compiling-another-file-read-through-get-data",
        ),
        pytest.param(
            "LazySource",
            "restored",
            _BROKEN,
            "'restored'",
            False,
            id="lazy-source-loader-over-old-bytes-that-do-not-compile",
        ),
        pytest.param(
            "PathData",
            "restored",
            _BROKEN,
            "'restored'",
            False,
            id="get-code-compiling-its-own-file-read-through-get-data-by-a-path-restored",
        ),
        pytest.param(
            "PathData",
            "disk",
            None,
            "'restored'",
            False,
            id="get-code-compiling-its-own-file-read-through-get-data-by-a-path-disk",
        ),
        pytest.param(
            "LazyDirectData",
            "restored",
            _BROKEN,
            "'restored'",
            False,
            id="lazy-get-code-compiling-its-own-file-read-through-get-data-later",
        ),
        pytest.param(
            "LazyOwnCode",
            "disk",
            None,
            "'restored'",
            True,
            id="lazy-get-code-compiling-its-file-read-with-open-later",
        ),
    ],
)
def test_a_child_notes_a_module_whose_get_code_reads_its_file_itself_at_its_load(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    loader: str,
    form: str,
    old: bytes | None,
    loaded: str,
    noted: bool,
) -> None:
    """A path hook's table loads `vr_rt` with a loader whose class has a `get_code` of its own:
    beartype.claw's form, which calls `super()`, one that compiles the file read with `open`,
    one that compiles what `get_data` reads of the module's own file, by its name as a string or
    as a `pathlib.Path`, or one that compiles another file read so; or one of those inside
    `importlib.util.LazyLoader`, whose load runs when the module is first read, and the child
    judges after it ran (`run_deferred`). The child notes the module where its load read the
    module's own file through no `get_data` of Python's own file loaders, whatever the load gave:
    the restored module whose file the disk lacks, the module on the disk, the restored module
    over old bytes that do not compile, and the module compiled from another file alike. The
    others load the restored bytes and are not noted, and a read of the module's file on the disk
    is recorded as Python's own loaders' is."""
    root = tmp_path.resolve()
    entry = root / "entry"
    entry.mkdir()
    (entry / "vr_other.txt").write_bytes(b"VALUE = 'other'\n")
    placed = entry / "vr_rt.py"
    records = dict[str, str]()
    if form == "disk":
        placed.write_bytes(_RESTORED)
    else:
        records[str(placed)] = _helper_file(root / "objects", _RESTORED)
        if old is not None:
            placed.write_bytes(old)
    hook = importlib.machinery.FileFinder.path_hook((_helper_loader(loader), [".py"]))
    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(entry))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    facts = _Facts()
    child = _helper_overlay(records, facts)

    with _helper_installed(child):
        outcome = _helper_load("vr_rt")
        child.run_deferred()

    assert outcome == loaded
    if noted:
        ((name, why),) = child.unmodelled
        assert name == "vr_rt"
        assert _helper_named("vr_rt", loader.removeprefix("Lazy"), "get_code") in why, why
    else:
        assert child.unmodelled == []
    assert (("unmodelled", "loader") in facts) is noted, facts
    if form == "disk":
        assert (("bytes", str(placed)) in facts) is not noted, facts


def _helper_lazy_entry(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, loader: str, files: dict[str, str]
) -> None:
    """`files`, by path below `root/entry`, on `sys.path` before every other entry, whose `.py`
    files load through `vr_loaders.<loader>`."""
    entry = root / "entry"
    for relative, text in files.items():
        (entry / relative).parent.mkdir(parents=True, exist_ok=True)
        (entry / relative).write_text(text)
    hook = importlib.machinery.FileFinder.path_hook((_helper_loader(loader), [".py"]))
    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(entry))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)


def test_a_deferred_run_that_raises_is_returned_with_its_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vr_rd` loads through `LazyLoader` around Python's source loader, and its `__init__`
    raises once it extended its `__path__`. `run_deferred` runs it and returns it, by name, with
    its error: CPython leaves the module half run and readable, its `__path__` extended, where a
    worker's first read of it raises that error."""
    _helper_lazy_entry(
        tmp_path.resolve(),
        monkeypatch,
        "LazySource",
        {"vr_rd/__init__.py": "__path__.append('elsewhere')\nraise RuntimeError('init fails')\n"},
    )
    child = _helper_overlay({})
    try:
        with _helper_installed(child):
            module = importlib.import_module("vr_rd")
            raised = child.run_deferred()
            path = list(module.__path__)
    finally:
        sys.modules.pop("vr_rd", None)

    assert {name: repr(error) for name, error in raised.items()} == {
        "vr_rd": "RuntimeError('init fails')"
    }
    assert path[-1] == "elsewhere"
    assert child.unmodelled == []


def test_a_deferred_run_that_exits_is_returned_with_its_exit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vr_rx`'s deferred body calls `sys.exit(3)`. `run_deferred` returns it with that
    `SystemExit`, as a worker's first read of the module raises it, and the process that ran it
    goes on."""
    _helper_lazy_entry(
        tmp_path.resolve(),
        monkeypatch,
        "LazySource",
        {"vr_rx/__init__.py": "import sys\nsys.exit(3)\n"},
    )
    child = _helper_overlay({})
    try:
        with _helper_installed(child):
            importlib.import_module("vr_rx")
            raised = child.run_deferred()
    finally:
        sys.modules.pop("vr_rx", None)

    assert {name: repr(error) for name, error in raised.items()} == {"vr_rx": "SystemExit(3)"}


def test_a_deferred_load_the_program_dropped_unread_is_noted_only_once_it_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vr_ld` loads through `LazyLoader` around a loader whose `get_code` reads its file with
    `open`, which the overlay notes once that load runs. The program drops the module from
    `sys.modules` before any read: `run_deferred` runs nothing and notes nothing. Once the
    program reads the module it holds, the load runs, and the next `run_deferred` notes it."""
    _helper_lazy_entry(
        tmp_path.resolve(), monkeypatch, "LazyOwnCode", {"vr_ld.py": "VALUE = 'held'\n"}
    )
    child = _helper_overlay({})
    try:
        with _helper_installed(child):
            module = importlib.import_module("vr_ld")
            del sys.modules["vr_ld"]
            child.run_deferred()
            unread = list(child.unmodelled)
            value = module.VALUE
            child.run_deferred()
    finally:
        sys.modules.pop("vr_ld", None)

    assert unread == []
    assert value == "held"
    ((name, why),) = child.unmodelled
    assert name == "vr_ld"
    assert _helper_named("vr_ld", "OwnCode", "get_code") in why, why


# The source an earlier import compiled the bytecode beside `vr_rt.py` from, where the run's
# earlier writes then restore that file to `_RESTORED`.
_OLD_SOURCE = b"VALUE = 'old'\n"


@pytest.mark.parametrize(
    "mode",
    [py_compile.PycInvalidationMode.TIMESTAMP, py_compile.PycInvalidationMode.UNCHECKED_HASH],
    ids=["timestamp-bytecode", "unchecked-hash-bytecode"],
)
@pytest.mark.parametrize(
    ("form", "on_disk"),
    [
        pytest.param("disk", _RESTORED, id="run"),
        pytest.param("restored", _OLD_SOURCE, id="prediction"),
    ],
)
def test_beartype_claws_form_over_the_bytecode_an_import_cached_is_not_noted(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: py_compile.PycInvalidationMode,
    form: str,
    on_disk: bytes,
) -> None:
    """beartype.claw's form (a `get_code` that calls `super()`) loads `vr_rt` beside the bytecode
    an earlier import cached of the file the disk holds, valid by its timestamp or an unchecked
    hash. Python's source loader then loads that bytecode and reads no source: its read of the
    module's own bytecode through the patched `get_data` is the load's own, so the module is not
    noted. In the run the disk holds the restored source; in a prediction the run's writes
    restore it over older bytes, the bytecode is not taken, and the restored source is read."""
    root = tmp_path.resolve()
    entry = root / "entry"
    entry.mkdir()
    placed = entry / "vr_rt.py"
    placed.write_bytes(on_disk)
    py_compile.compile(
        str(placed),
        cfile=importlib.util.cache_from_source(str(placed)),
        invalidation_mode=mode,
        doraise=True,
    )
    records = {} if form == "disk" else {str(placed): _helper_file(root / "objects", _RESTORED)}
    hook = importlib.machinery.FileFinder.path_hook((_helper_loader("Beartype"), [".py"]))
    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(entry))
    child = _helper_overlay(records, _Facts())

    with _helper_installed(child):
        outcome = _helper_load("vr_rt")

    assert outcome == "'restored'"
    assert child.unmodelled == []


# The rows of the children's agreement tests, one for each rule the in-process rows above hold
# loader by loader: the loader of `.py` files, the read of the loader's own the children note, if
# any, and the bytes the disk holds at the module's file before the run, if any. A class that
# takes `get_data` from elsewhere, also inside `LazyLoader`; a `get_code` of its own that reads
# the file itself, judged at the load, over old bytes that do not compile; one that compiles
# what `get_data` reads of the module's own file, also inside `LazyLoader`, which runs it later;
# and one whose `source_to_code` calls `super()`.
_AGREEMENT_ROWS = [
    pytest.param("OwnData", "get_data", None, id="own-get-data"),
    pytest.param("LazyOwnData", "get_data", None, id="lazy-own-get-data"),
    pytest.param(
        "LazyDirectData",
        None,
        _BROKEN,
        id="lazy-get-code-compiling-its-own-file-read-through-get-data",
    ),
    pytest.param(
        "OwnCode", "get_code", _BROKEN, id="own-get-code-over-old-bytes-that-do-not-compile"
    ),
    pytest.param(
        "DirectData", None, _BROKEN, id="get-code-compiling-its-own-file-read-through-get-data"
    ),
    pytest.param("Transforming", None, None, id="source-to-code-super"),
]

# The probes' rows beside those: a `get_code` that reads the file with `open` inside `LazyLoader`,
# judged once its load ran; and Python's source loader inside `LazyLoader`, the module imported
# by a plain import alone, whose body runs before the probe's imports end, over old bytes that
# do not compile or where the disk holds no file.
_PROBE_ROWS = [
    *_AGREEMENT_ROWS,
    pytest.param(
        "LazyOwnCode", "get_code", _BROKEN, id="lazy-get-code-compiling-its-file-read-with-open"
    ),
    pytest.param(
        "LazySource", None, _BROKEN, id="lazy-source-loader-over-old-bytes-that-do-not-compile"
    ),
    pytest.param("LazySource", None, None, id="lazy-source-loader-where-the-disk-holds-no-file"),
]


def _helper_restored_library(
    tmp_path: pathlib.Path, placed: pathlib.Path, data: bytes, old: bytes | None
) -> lock.ForeseenStores:
    """A prediction's stores, whose view the run's earlier writes leave `placed` holding `data`
    in; `old`, if any, stands there on the disk before the run."""
    if old is not None:
        placed.write_bytes(old)
    key = _helper_object(tmp_path / "cache", data)
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(data)))
    return lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)


def _helper_probe_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, hiding: str = "copy"
) -> pathlib.Path:
    """The project whose `<hiding>.py` hides that library module, the working directory and first
    on the search path, with the directory `library` beside it on the search path; the project's
    root."""
    root = tmp_path.resolve() / "project"
    root.mkdir()
    (root / f"{hiding}.py").write_text("")
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root))
    library = tmp_path.resolve() / "library"
    library.mkdir()
    monkeypatch.syspath_prepend(str(library))
    return root


@pytest.mark.parametrize(("loader", "bypassed", "old"), _PROBE_ROWS)
def test_a_probe_refuses_through_a_loader_that_takes_its_reads_from_elsewhere_as_its_run_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    loader: str,
    bypassed: str | None,
    old: bytes | None,
) -> None:
    """Every child has a path hook first whose table loads `.py` files with `loader`; the
    project's copy.py hides `copy`, and a worker imports `vr_user`, a library module the run's
    earlier writes restore, which imports `copy`. The pool's check of a prediction refuses as the
    run's does, once the restore wrote the file: where the loader's class takes `get_data` from
    elsewhere, each probe ends at the first module it locates, and where its `get_code` reads the
    file itself, at the end of that module's load (inside `LazyLoader`, once the probe ran it),
    even where the prediction's old bytes do not compile; either names the module, the loader
    and why, so every suspect is refused. Where `get_code` compiles what `get_data` reads of the
    module's own file, or `source_to_code` calls `super()`, the probes run the restored bytes and
    refuse copy.py alone. A module `LazyLoader` defers runs before the probe's imports end, so
    its body's import of `copy` is the probe's, and it runs the restored bytes in a prediction."""
    root = _helper_probe_project(tmp_path, monkeypatch)
    _helper_loader_startup(monkeypatch, tmp_path, loader)
    placed = tmp_path.resolve() / "library" / "vr_user.py"
    stores = _helper_restored_library(tmp_path, placed, b"import copy\n", old)

    with pytest.raises(exceptions.HiddenDependencyError) as predicted:
        admission.refuse_hidden_dependencies(
            root, ("vr_user",), executor_core.POOL_CHILDREN, stores
        )
    placed.write_bytes(b"import copy\n")
    with pytest.raises(exceptions.HiddenDependencyError) as ran:
        admission.refuse_hidden_dependencies(root, ("vr_user",), executor_core.POOL_CHILDREN, None)

    message = str(ran.value)
    assert str(predicted.value) == message
    assert "copy.py would replace module 'copy'" in message, message
    if bypassed is None:
        assert "so it refuses each one" not in message, message
    else:
        named = _helper_named("vr_user", loader.removeprefix("Lazy"), bypassed)
        assert ": exit 1: " + named in message, message


def test_a_probe_refuses_through_such_a_loader_though_the_users_code_swallows_the_note(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker imports `vr_wrap`, from a directory the path hook leaves to Python's own
    finder, which imports `vr_user` inside a bare `except:`, and `copy`; `vr_user`'s loader class
    takes `get_data` from elsewhere. The note that ends the probe at `vr_user`'s lookup is
    swallowed there, and the probe refuses with it at its end all the same, the run's as a
    prediction's: every suspect is refused, naming the module and its loader."""
    root = _helper_probe_project(tmp_path, monkeypatch)
    plain = tmp_path.resolve() / "plain"
    plain.mkdir()
    (plain / "vr_wrap.py").write_text("try:\n    import vr_user\nexcept:\n    pass\nimport copy\n")
    monkeypatch.syspath_prepend(str(plain))
    _helper_loader_startup(monkeypatch, tmp_path, "OwnData")
    placed = tmp_path.resolve() / "library" / "vr_user.py"
    stores = _helper_restored_library(tmp_path, placed, b"VALUE = 1\n", None)

    with pytest.raises(exceptions.HiddenDependencyError) as predicted:
        admission.refuse_hidden_dependencies(
            root, ("vr_wrap",), executor_core.POOL_CHILDREN, stores
        )
    placed.write_bytes(b"VALUE = 1\n")
    with pytest.raises(exceptions.HiddenDependencyError) as ran:
        admission.refuse_hidden_dependencies(root, ("vr_wrap",), executor_core.POOL_CHILDREN, None)

    message = str(ran.value)
    assert str(predicted.value) == message
    assert ": exit 1: " + _helper_named("vr_user", "OwnData", "get_data") in message, message


def _helper_startup_loads_through_own_data(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """The probe project whose colorsys.py hides `colorsys`, which no child imports
    (`_helper_probe_project`), where every child's `sitecustomize` puts `_LOADER_HOOK` first,
    whose table loads the `.py` files of `library` with `vr_loaders.OwnData`, a class that takes
    `get_data` from elsewhere, then imports `vr_start` from `library` through it; the project's
    root."""
    root = _helper_probe_project(tmp_path, monkeypatch, "colorsys")
    library = tmp_path.resolve() / "library"
    (library / "vr_start.py").write_text("VALUE = 1\n")
    _helper_loader_startup(monkeypatch, tmp_path, "OwnData")
    with (tmp_path / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(f"sys.path.append({str(library)!r})\nimport vr_start\n")
    return root


def test_a_probe_drops_the_note_of_a_loader_site_startup_loads_through(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Site's startup loads `vr_start` in every probe child through a loader whose class takes
    `get_data` from elsewhere. The probe drops that note, as the confirming interpreter drops
    startup's notes: no child imports `colorsys`, so the run's check and a prediction's allow
    the pool's start, the project's colorsys.py refused by neither."""
    root = _helper_startup_loads_through_own_data(tmp_path, monkeypatch)
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())

    predicted = admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, stores)
    ran = admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)

    assert (predicted, ran) == (None, None)


@pytest.mark.parametrize(
    "wrapper",
    [
        pytest.param("import vr_late\n", id="the-later-note-ends-the-probe"),
        pytest.param("try:\n    import vr_late\nexcept:\n    pass\n", id="user-code-swallows-it"),
    ],
)
def test_a_probe_refuses_at_a_note_after_startup_through_the_loader_startup_used(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, wrapper: str
) -> None:
    """As the row above, and a worker's loader module `vr_wrap` imports `vr_late` from `library`
    through the same loader, after site's startup: that note refuses every suspect, naming
    `vr_late`, not startup's `vr_start`, in the run's check and a prediction's alike, also where
    user code catches the refusal, which the probe makes again at its end."""
    root = _helper_startup_loads_through_own_data(tmp_path, monkeypatch)
    (tmp_path.resolve() / "library" / "vr_late.py").write_text("VALUE = 1\n")
    plain = tmp_path.resolve() / "plain"
    plain.mkdir()
    (plain / "vr_wrap.py").write_text(wrapper)
    monkeypatch.syspath_prepend(str(plain))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())

    with pytest.raises(exceptions.HiddenDependencyError) as predicted:
        admission.refuse_hidden_dependencies(
            root, ("vr_wrap",), executor_core.POOL_CHILDREN, stores
        )
    with pytest.raises(exceptions.HiddenDependencyError) as ran:
        admission.refuse_hidden_dependencies(root, ("vr_wrap",), executor_core.POOL_CHILDREN, None)

    message = str(ran.value)
    assert str(predicted.value) == message
    assert "colorsys.py would replace module 'colorsys'" in message, message
    assert ": exit 1: " + _helper_named("vr_late", "OwnData", "get_data") in message, message
    assert "vr_start" not in message, message


# Appended to a `sitecustomize`: a thread that imports `MODULE`, at once while startup waits for
# it, or once `{after}` is imported, whose import waits for it (`_STARTUP_THREAD_WAITER`); `{start}`
# starts it (`_STARTUP_THREAD_STARTS`).
_STARTUP_THREAD_IMPORT = """
import threading
import time

VR_DONE = threading.Event()


def _vr_thread_import():
    try:
        while {after!r} and {after!r} not in sys.modules:
            time.sleep(0.01)
        import MODULE
    finally:
        VR_DONE.set()


{start}
if not {after!r}:
    VR_DONE.wait(60)
"""

# How `_STARTUP_THREAD_IMPORT`'s thread starts: through `threading`, through `_thread` alone, or
# from a thread of `threading`'s that startup started.
_STARTUP_THREAD_STARTS = {
    "threading": "threading.Thread(target=_vr_thread_import, daemon=True).start()",
    "raw": "import _thread\n\n_thread.start_new_thread(_vr_thread_import, ())",
    "nested": "threading.Thread(\n    target=lambda: threading.Thread(target=_vr_thread_import, "
    + "daemon=True).start(),\n    daemon=True,\n).start()",
}

# A module whose import waits for the import of `_STARTUP_THREAD_IMPORT`'s thread.
_STARTUP_THREAD_WAITER = "import sitecustomize\n\nsitecustomize.VR_DONE.wait(60)\n"

# Appended to a `sitecustomize`: an executor whose one thread starts while startup runs.
_STARTUP_EXECUTOR = (
    "import concurrent.futures\n\n"
    + "VR_POOL = concurrent.futures.ThreadPoolExecutor(1)\nVR_POOL.submit(int).result()\n"
)

# The code of a note made on a thread other than the main one, each case's: what the
# `sitecustomize` adds, the module `WAITER` whose import leads to the import of `MODULE` that
# makes the note, and whether the note counts. A thread startup started, through `threading`,
# through `_thread` alone or from such a thread, imports `MODULE` itself, startup's code; a
# thread `WAITER` starts, or a task of `WAITER`'s on startup's executor, runs `WAITER`'s code.
_THREAD_NOTES: dict[str, tuple[str, str, bool]] = {
    "a-startup-thread-while-startup-waits-for-it": (
        _STARTUP_THREAD_IMPORT.format(after="", start=_STARTUP_THREAD_STARTS["threading"]),
        _STARTUP_THREAD_WAITER,
        False,
    ),
    "a-startup-thread-while-the-module-waits-for-it": (
        _STARTUP_THREAD_IMPORT.format(after="WAITER", start=_STARTUP_THREAD_STARTS["threading"]),
        _STARTUP_THREAD_WAITER,
        False,
    ),
    "a-thread-startup-starts-through-thread-alone": (
        _STARTUP_THREAD_IMPORT.format(after="WAITER", start=_STARTUP_THREAD_STARTS["raw"]),
        _STARTUP_THREAD_WAITER,
        False,
    ),
    "a-thread-a-startup-thread-starts": (
        _STARTUP_THREAD_IMPORT.format(after="WAITER", start=_STARTUP_THREAD_STARTS["nested"]),
        _STARTUP_THREAD_WAITER,
        False,
    ),
    "a-thread-the-module-starts": (
        "",
        "import threading\n\n\ndef _vr_import():\n    import MODULE\n\n\n"
        + "_vr = threading.Thread(target=_vr_import)\n_vr.start()\n_vr.join()\n",
        True,
    ),
    "a-task-the-module-gives-startups-executor": (
        _STARTUP_EXECUTOR,
        "import sitecustomize\n\n\ndef _vr_import():\n    import MODULE\n\n\n"
        + "sitecustomize.VR_POOL.submit(_vr_import).result()\n",
        True,
    ),
}


def _helper_thread_note(case: str, module: str, waiter: str) -> tuple[str, str, bool]:
    """`_THREAD_NOTES[case]` for the noted module `module` and the module `waiter`."""
    startup, waiting, counts = _THREAD_NOTES[case]
    return (
        startup.replace("MODULE", module).replace("WAITER", waiter),
        waiting.replace("MODULE", module),
        counts,
    )


@pytest.mark.parametrize("case", list(_THREAD_NOTES))
def test_a_probe_judges_a_threads_note_by_the_code_that_thread_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A worker's loader module `vr_wrap` leads to an import of `vr_threaded` from `library`,
    through a loader whose class takes `get_data` from elsewhere, on a thread of its own: a
    thread every child's `sitecustomize` started (through `threading`, through `_thread` alone,
    or from a thread it started), while startup or `vr_wrap` waits for it, or a thread `vr_wrap`
    starts, or a task of `vr_wrap`'s that it gives the executor the `sitecustomize` made. Where
    that thread runs startup's code alone, the note is startup's, whose imports the start a
    child models takes as they are: the run's check and a prediction's allow the pool's start,
    the project's colorsys.py, which no child imports, refused by neither. Where it runs
    `vr_wrap`'s code, the note refuses every suspect, naming `vr_threaded`, in both alike."""
    root = _helper_probe_project(tmp_path, monkeypatch, "colorsys")
    library = tmp_path.resolve() / "library"
    (library / "vr_threaded.py").write_text("VALUE = 1\n")
    _helper_loader_startup(monkeypatch, tmp_path, "OwnData")
    startup, waiting, counts = _helper_thread_note(case, "vr_threaded", "vr_wrap")
    with (tmp_path / "startup" / "sitecustomize.py").open("a") as written:
        written.write(f"sys.path.append({str(library)!r})\n" + startup)
    plain = tmp_path.resolve() / "plain"
    plain.mkdir()
    (plain / "vr_wrap.py").write_text(waiting)
    monkeypatch.syspath_prepend(str(plain))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())

    _helper_assert_probes_agree(
        root,
        executor_core.POOL_CHILDREN,
        stores,
        _helper_named("vr_threaded", "OwnData", "get_data") if counts else None,
    )


def _helper_assert_probes_agree(
    root: pathlib.Path,
    children: "Mapping[str, admission.ChildModules]",
    stores: lock.ForeseenStores,
    named: str | None,
) -> None:
    """Run the pool's check of `root`, whose children import the worker's loader module
    `vr_wrap`, through the prediction's `stores` and in the run, and assert that the two agree:
    each refuses every suspect, naming the note `named` on the probe's exit, or, where `named` is
    None, each allows."""
    checks = list[str | None]()
    for foresee in (stores, None):
        try:
            admission.refuse_hidden_dependencies(root, ("vr_wrap",), children, foresee)
        except exceptions.HiddenDependencyError as refused:
            checks.append(str(refused))
        else:
            checks.append(None)

    predicted, ran = checks
    assert predicted == ran
    if named is None:
        assert ran is None
    else:
        assert ran is not None
        assert ": exit 1: " + named in ran, ran


# A `sitecustomize` that loads the `.py` files of the directory `taken` through `OwnData`, whose
# `get_data` is its own, so the overlay notes each module it loads there, puts that directory on
# the search path, and imports `threading` but no `importlib`, whose code is so startup's in
# neither child; `_vr_startups_import` is startup's code that imports `module`.
_PLAIN_NOTED_HOOK = """\
import os
import sys
import threading

_external = sys.modules["_frozen_importlib_external"]


class OwnData(_external.SourceFileLoader):
    def get_data(self, path):
        with open(path, "rb") as opened:
            return opened.read()


_table = _external.FileFinder.path_hook((OwnData, [".py"]))
_TAKEN = os.path.realpath({taken!r})


def _taken(path):
    if os.path.realpath(path) != _TAKEN:
        raise ImportError("a path entry this hook does not take", path=path)
    return _table(path)


def _vr_startups_import():
    import {module}


sys.path_hooks.insert(0, _taken)
sys.path_importer_cache.pop({taken!r}, None)
sys.path.append({taken!r})
"""

# Appended to `_PLAIN_NOTED_HOOK`: startup imports `importlib.abc`, and a thread it starts imports
# `module` through `importlib.import_module` once the module `waiter` is held, which a child
# imports after startup.
_STARTUP_IMPORTLIB_THREAD = """
import importlib.abc
import time

VR_DONE = threading.Event()


def _vr_late_import():
    try:
        while {waiter!r} not in sys.modules:
            time.sleep(0.01)
        importlib.import_module({module!r})
    finally:
        VR_DONE.set()


threading.Thread(target=_vr_late_import, daemon=True).start()
"""


class _PlainThreadNote(NamedTuple):
    """What the `sitecustomize` adds to `_PLAIN_NOTED_HOOK`, the module that waits for a thread
    that imports `MODULE`, and whether the note of that import counts in a probe child and in
    the confirming interpreter."""

    added: str
    waiting: str
    counts_in_a_probe: bool
    counts_in_the_confirming_interpreter: bool


# By case: a thread the module starts that runs only C code, whose stack shows no frame but the
# import system's; one whose target is `importlib.import_module`, code of no module startup's end
# held in either child; one whose target is startup's own code; and a thread startup starts on
# `importlib.import_module` where startup imports `importlib.abc`, which makes `importlib`
# startup's in a probe child but not in the confirming interpreter, whose program imported
# `importlib` before startup: the gap `Overlay.run_startup` names.
_PLAIN_THREAD_NOTES = {
    "a-thread-that-runs-only-c-code": _PlainThreadNote(
        "",
        "import _thread\nimport functools\n\n"
        + "_thread.start_joinable_thread(functools.partial(__import__, 'MODULE')).join()\n",
        counts_in_a_probe=True,
        counts_in_the_confirming_interpreter=True,
    ),
    "a-thread-whose-target-is-importlib-import-module": _PlainThreadNote(
        "",
        "import importlib\nimport threading\n\n"
        + "_vr = threading.Thread(target=importlib.import_module, args=('MODULE',))\n"
        + "_vr.start()\n_vr.join()\n",
        counts_in_a_probe=True,
        counts_in_the_confirming_interpreter=True,
    ),
    "a-thread-whose-target-is-startups-code": _PlainThreadNote(
        "",
        "import sitecustomize\nimport threading\n\n"
        + "_vr = threading.Thread(target=sitecustomize._vr_startups_import)\n"
        + "_vr.start()\n_vr.join()\n",
        counts_in_a_probe=False,
        counts_in_the_confirming_interpreter=False,
    ),
    "a-startup-thread-on-import-module-where-startup-imports-importlib": _PlainThreadNote(
        _STARTUP_IMPORTLIB_THREAD,
        "import sitecustomize\n\nsitecustomize.VR_DONE.wait(60)\n",
        counts_in_a_probe=False,
        counts_in_the_confirming_interpreter=True,
    ),
}


def _helper_plain_noted_hook(taken: pathlib.Path, module: str, waiter: str, added: str = "") -> str:
    """`_PLAIN_NOTED_HOOK` with `added` after it, taking the directory `taken`, its startup code
    importing `module` once the module `waiter` is held."""
    return (_PLAIN_NOTED_HOOK + added).format(taken=str(taken), module=module, waiter=waiter)


@pytest.mark.parametrize("case", list(_PLAIN_THREAD_NOTES))
def test_a_probe_judges_a_threads_note_by_the_frames_its_stack_shows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A worker's loader module `vr_wrap` waits for a thread that imports `vr_threaded` from
    `library`, which the `sitecustomize` loads through `OwnData`, a loader Pivot cannot measure
    (`_PLAIN_NOTED_HOOK`). A thread `vr_wrap` starts that runs only C code shows no frame of
    startup's: the note counts. One whose target is `importlib.import_module`, code of no module
    startup's end held, as in the confirming interpreter, whose program imported `importlib`
    before startup: the note counts. One whose target is the `sitecustomize`'s function: the note
    is startup's. A thread startup started on `importlib.import_module`, where startup imports
    `importlib.abc`: the note is startup's here, though it counts in the confirming interpreter
    (the gap `restored_load.Overlay.run_startup` names). A note that counts refuses every
    suspect, naming `vr_threaded`, and one of startup's allows the pool's start, in the run's
    check and a prediction's alike."""
    root = _helper_probe_project(tmp_path, monkeypatch, "colorsys")
    library = tmp_path.resolve() / "library"
    (library / "vr_threaded.py").write_text("VALUE = 1\n")
    note = _PLAIN_THREAD_NOTES[case]
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        _helper_plain_noted_hook(library, "vr_threaded", "vr_wrap", note.added)
    )
    monkeypatch.setenv("PYTHONPATH", str(startup))
    plain = tmp_path.resolve() / "plain"
    plain.mkdir()
    (plain / "vr_wrap.py").write_text(note.waiting.replace("MODULE", "vr_threaded"))
    monkeypatch.syspath_prepend(str(plain))
    children = {
        "worker": admission.ChildModules(
            start=(), other=(), environment=admission.ChildEnvironment.PYTHON, loaders=True
        )
    }
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())

    _helper_assert_probes_agree(
        root,
        children,
        stores,
        _helper_named("vr_threaded", "OwnData", "get_data", owner="sitecustomize")
        if note.counts_in_a_probe
        else None,
    )


@pytest.mark.parametrize(
    ("loader", "bypassed", "old"),
    [
        *_AGREEMENT_ROWS,
        pytest.param(
            "LazySource",
            None,
            _BROKEN,
            id="lazy-source-loader-over-old-bytes-that-do-not-compile",
        ),
    ],
)
def test_a_confirmation_reports_a_package_run_through_such_a_loader_as_its_run_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    loader: str,
    bypassed: str | None,
    old: bytes | None,
) -> None:
    """Every interpreter has a path hook first whose table loads `.py` files with `loader`; the
    interpreter that confirms where a worker imports `vr_cp.sub` imports package `vr_cp`, whose
    `__init__` the run's earlier writes restore. A prediction's interpreter reports what the
    run's reports once the restore wrote the file: where the loader's class takes `get_data` from
    elsewhere, also inside `LazyLoader`, or its `get_code` reads the file itself, even over old
    bytes that do not compile, the name is unmodelled, naming the package, the loader and why,
    whatever the loader read; else, the restored `__init__` run even where the old bytes do not
    compile (`LazyLoader` around Python's source loader too), the file the worker imports."""
    library = tmp_path.resolve() / "library"
    (library / "vr_cp").mkdir(parents=True)
    (library / "vr_cp" / "sub.py").write_text("")
    _helper_loader_startup(monkeypatch, tmp_path, loader)
    placed = library / "vr_cp" / "__init__.py"
    stores = _helper_restored_library(tmp_path, placed, b"VALUE = 1\n", old)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [str(library), *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())

    with (
        contextlib.ExitStack() as scratch,
        fingerprint.fingerprint_pass(),
        fingerprint.stage_fingerprint_scope("p/s", stores),
    ):
        predicted = loaded_source._confirm(
            ["vr_cp.sub"], view_finder.overlay_records(stores, scratch), stores
        )
    placed.write_bytes(b"VALUE = 1\n")
    ran = loaded_source._confirm(["vr_cp.sub"], view_finder.OverlayRecords({}, (), None), None)

    assert predicted == ran
    confirmed, failure = ran
    assert failure is None
    origin, held = confirmed["vr_cp.sub"]
    assert held is False
    if bypassed is None:
        assert origin == ("file", str(library / "vr_cp" / "sub.py"))
    else:
        named = _helper_named("vr_cp", loader.removeprefix("Lazy"), bypassed)
        assert origin is not None and origin[0] == "unmodelled", origin
        assert named in str(origin[1]), origin


@pytest.mark.parametrize("form", ["restored", "disk"])
def test_a_restored_packages_own_resource_read_reads_the_file_as_the_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """A restore leaves the `__init__` of package `vr_res`, which reads `schema.json` beside it
    through its loader (`pkgutil.get_data`); the data file stands on the disk, which the restore
    leaves alone. The package reads it as it does where its `__init__` stood on the disk, and as
    the run's does."""
    root = tmp_path.resolve()
    package = root / "base" / "vr_res"
    package.mkdir(parents=True)
    (package / "schema.json").write_bytes(b'{"columns": 3}\n')
    source = b"import pkgutil\nSCHEMA = pkgutil.get_data(__name__, 'schema.json')\n"
    records = dict[str, str]()
    if form == "disk":
        (package / "__init__.py").write_bytes(source)
    else:
        records[str(package / "__init__.py")] = _helper_file(root / "objects", source)
    monkeypatch.syspath_prepend(str(root / "base"))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_res", raising=False)

    with _helper_installed(_helper_overlay(records)):
        try:
            module = importlib.import_module("vr_res")
        finally:
            sys.modules.pop("vr_res", None)

    assert module.SCHEMA == b'{"columns": 3}\n'


_SCHEMA = b'{"columns": 3}\n'


def _helper_resource_archive(init: bytes) -> bytes:
    """An archive holding package `vr_zres`, whose `__init__` is `init`, and its `schema.json`."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("vr_zres/__init__.py", init)
        archive.writestr("vr_zres/schema.json", _SCHEMA)
    return held.getvalue()


@pytest.mark.parametrize("form", ["restored", "disk"])
@pytest.mark.parametrize(
    ("init", "expected"),
    [
        pytest.param(
            b"import pkgutil\nSCHEMA = pkgutil.get_data(__name__, 'schema.json')\n",
            _SCHEMA,
            id="pkgutil-get-data",
        ),
        pytest.param(
            b"import importlib.resources\n"
            + b"SCHEMA = importlib.resources.files(__name__).joinpath('schema.json').read_bytes()\n",
            _SCHEMA,
            id="importlib-resources",
        ),
        pytest.param(
            b"import pkgutil\n"
            + b"try:\n"
            + b"    SCHEMA = pkgutil.get_data(__name__, 'absent.json')\n"
            + b"except OSError as error:\n"
            + b"    SCHEMA = (type(error).__name__, error.errno, error.filename)\n",
            ("OSError", 0, "vr_zres/absent.json"),
            id="pkgutil-get-data-of-an-absent-member",
        ),
    ],
)
def test_a_package_in_a_restored_archive_reads_its_resources_from_that_archive(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    init: bytes,
    expected: object,
    form: str,
) -> None:
    """A restore leaves `lib.zip`, an entry of the search path, holding package `vr_zres`, whose
    `__init__` reads `schema.json` beside it in the archive through its loader:
    `pkgutil.get_data`, `importlib.resources`, or `pkgutil.get_data` of a member the archive
    lacks. The package reads the archive the restore leaves as it reads the same archive on the
    disk (the control), as the run's does once the restore wrote it."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    data = _helper_resource_archive(init)
    records = dict[str, str]()
    if form == "disk":
        archive.write_bytes(data)
    else:
        records[str(archive)] = _helper_file(root / "objects", data)
    monkeypatch.syspath_prepend(str(archive))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.delitem(sys.modules, "vr_zres", raising=False)

    with _helper_installed(_helper_overlay(records)):
        try:
            module = importlib.import_module("vr_zres")
        finally:
            sys.modules.pop("vr_zres", None)

    assert expected == module.SCHEMA
    assert module.__file__ == str(archive / "vr_zres" / "__init__.py")


# A package that reads its template through its loader as it is imported, as jinja2's and
# pkg_resources' package readers do, which know zipimport's own loader by its class
_TEMPLATE_INIT = """\
import copy

import jinja2
import pkg_resources

TEMPLATE = jinja2.Environment(loader=jinja2.PackageLoader("vr_tpl")).get_template("hello.txt")
RESOURCE = pkg_resources.resource_string("vr_tpl", "templates/hello.txt")
"""


def _helper_template_package(directory: pathlib.Path, zipped: bool) -> pathlib.Path:
    """The search path entry in `directory` that holds package `vr_tpl` (`_TEMPLATE_INIT`, its
    module `sub` and its template `templates/hello.txt`): the zip archive `lib.zip` where
    `zipped`, else the directory `libdir`."""
    members = {
        "vr_tpl/__init__.py": _TEMPLATE_INIT,
        "vr_tpl/sub.py": "",
        "vr_tpl/templates/hello.txt": "hello\n",
    }
    if zipped:
        entry = directory / "lib.zip"
        with zipfile.ZipFile(entry, "w") as archive:
            for name, text in members.items():
                archive.writestr(name, text)
        return entry
    entry = directory / "libdir"
    for name, text in members.items():
        (entry / name).parent.mkdir(parents=True, exist_ok=True)
        (entry / name).write_text(text)
    return entry


@pytest.mark.parametrize("zipped", [True, False], ids=["an-untouched-archive", "a-directory"])
def test_a_package_reading_its_template_through_zipimports_loader_imports_in_the_runs_children(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, zipped: bool
) -> None:
    """Package `vr_tpl` lies in a zip archive on the search path that no write changes (in a
    directory, for the control), and reads its template as it is imported through
    `jinja2.PackageLoader` and `pkg_resources`, which read through zipimport's own loader. The
    run's probe imports it as a worker does, so the pool refuses the project's copy.py, which
    hides `copy`, for that alone; and the run's confirming interpreter places `vr_tpl.sub` where
    a worker imports it."""
    root = _helper_probe_project(tmp_path, monkeypatch)
    entry = _helper_template_package(tmp_path.resolve(), zipped)
    monkeypatch.syspath_prepend(str(entry))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())

    with pytest.raises(exceptions.HiddenDependencyError) as refused:
        admission.refuse_hidden_dependencies(root, ("vr_tpl",), executor_core.POOL_CHILDREN, None)
    monkeypatch.setattr(sys, "path", [path for path in sys.path if path != str(root)])
    confirmed = loaded_source._confirm(
        ["vr_tpl.sub"], view_finder.OverlayRecords({}, (), None), None
    )

    message = str(refused.value)
    assert "copy.py would replace module 'copy'" in message, message
    assert "so it refuses each one" not in message, message
    assert confirmed == (
        {"vr_tpl.sub": (("file", str(entry / "vr_tpl" / "sub.py")), False)},
        None,
    )


_OBJECT = b"VALUE = 'object'\n" * 64
_OBJECT_DIGEST = xxhash.xxh64(_OBJECT).hexdigest()
_OTHER = b"VALUE = 'other'\n" * 64


@pytest.mark.parametrize(
    ("first", "again", "started"),
    [
        pytest.param(
            restored_records.extension_payload(_OBJECT_DIGEST, "/tmp/pivot-probe-a/0/x.so"),
            restored_records.extension_payload(_OBJECT_DIGEST, "/tmp/pivot-probe-b/0/x.so"),
            1,
            id="an-extensions-copy-made-again",
        ),
        pytest.param(
            restored_records.file_payload(_OBJECT_DIGEST, "/cache/files/ab/cdef"),
            restored_records.file_payload(_OBJECT_DIGEST, "/legacy/cache/ab/cdef"),
            1,
            id="the-object-in-another-cache",
        ),
        pytest.param(
            restored_records.file_payload(_OBJECT_DIGEST, "/cache/files/ab/cdef"),
            restored_records.file_payload(xxhash.xxh64(_OTHER).hexdigest(), "/cache/files/ab/cdef"),
            2,
            id="another-object",
        ),
        pytest.param(
            restored_records.file_payload(_OBJECT_DIGEST, "/cache/files/ab/cdef"),
            restored_records.digest_payload(_OBJECT_DIGEST),
            2,
            id="the-same-object-asked-for",
        ),
    ],
)
def test_a_kept_confirmation_is_keyed_by_a_restored_files_object_not_where_it_is_read(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    first: str,
    again: str,
    started: int,
) -> None:
    """The records given an interpreter that confirms `vr_kept` hold `gen_mod.so` or `gen_mod.py`,
    a file a restore leaves. The kept confirmation's key names its object by its digest, not by
    where the interpreter reads its bytes: the private copy of an extension module, made again
    for each check, or the cache's file. Records of the same object reuse it; a record of
    another object, or of the same one the interpreter asks the parent for, starts an
    interpreter again."""
    root = tmp_path.resolve()
    (root / "disk").mkdir()
    (root / "disk" / "vr_kept.py").write_text("VALUE = 1\n")
    placed = str(root / "proj" / f"gen_mod{_EXTENSION}")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [str(root / "disk"), *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    spawned = mocker.spy(subprocess, "run")

    reports = list[object]()
    for payload in (first, again):
        records = {placed: restored_records.record(0o100555, payload)}
        report, failure = loaded_source._confirm(
            ["vr_kept"], view_finder.OverlayRecords(records, (), None), None
        )
        assert failure is None
        reports.append(report)

    assert reports == [{"vr_kept": (("file", str(root / "disk" / "vr_kept.py")), False)}] * 2
    assert spawned.call_count == started


def test_a_kept_confirmation_is_keyed_by_where_the_view_finds_the_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """`first/vr_moved.py` shadows `second/vr_moved.py`, and a removal of the run deletes it, so
    through the prediction's view a worker imports the second. Between two checks the user
    deletes the first on the disk: where the view finds the module, and every read the
    interpreter made through the view, answer as they did, so the kept confirmation is reused,
    though the disk alone now finds the module elsewhere."""
    root = tmp_path.resolve()
    for entry in ("first", "second"):
        (root / entry).mkdir()
        (root / entry / "vr_moved.py").write_text("VALUE = 1\n")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [str(root / "first"), str(root / "second"), *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    view = workspace.Foreseen.empty()
    view.remove([root / "first" / "vr_moved.py"])
    stores = lock.ForeseenStores(cache.Published(root / "cache"), view)
    spawned = mocker.spy(subprocess, "run")

    reports = list[object]()
    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", stores):
        for _check in range(2):
            with contextlib.ExitStack() as scratch:
                changes = view_finder.overlay_records(stores, scratch)
                report, failure = loaded_source._confirm(["vr_moved"], changes, stores)
            assert failure is None
            reports.append(report)
            (root / "first" / "vr_moved.py").unlink(missing_ok=True)

    assert reports == [{"vr_moved": (("file", str(root / "second" / "vr_moved.py")), False)}] * 2
    assert spawned.call_count == 1


# A lookup of `fastmod` in the directory given, through an overlay
type _Lookup = Callable[
    [restored_load.Overlay, pathlib.Path], importlib.machinery.ModuleSpec | None
]


def _helper_on_the_search_path(
    reads: restored_load.Overlay, project: pathlib.Path
) -> importlib.machinery.ModuleSpec | None:
    """`fastmod` looked up on the search path `project` (`Overlay.path_spec`)."""
    return reads.path_spec("fastmod", [str(project)])


def _helper_through_an_editable_table(
    reads: restored_load.Overlay, project: pathlib.Path
) -> importlib.machinery.ModuleSpec | None:
    """`fastmod` looked up through setuptools' editable finder's table, which maps it to
    `project/fastmod` (`Overlay.editable_spec`)."""
    return reads.editable_spec({"fastmod": str(project / "fastmod")}, "fastmod")


@pytest.mark.parametrize(
    "lookup",
    [
        pytest.param(_helper_on_the_search_path, id="the-search-path"),
        pytest.param(_helper_through_an_editable_table, id="an-editable-install"),
    ],
)
@pytest.mark.parametrize(
    "suffix",
    [pytest.param(_EXTENSION, id="an-extension-module"), pytest.param(".py", id="a-source-file")],
)
def test_a_restored_module_file_is_recorded_alike_by_the_parent_and_the_child(
    tmp_path: pathlib.Path,
    suffix: str,
    lookup: "_Lookup",
) -> None:
    """A restored module file the child locates on the search path or through setuptools'
    editable finder's table (`lookup`), an extension module (which the child creates from its
    private copy) as a source file: the parent and the child find it and record its bytes as
    one answer, its object's digest."""
    data = b"\x7fELF not a real extension, never loaded by a lookup\n"
    key = _helper_object(tmp_path / "cache", data)
    project = tmp_path / "proj"
    placed = project / f"fastmod{suffix}"
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(data)))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)
    parent, child = _Facts(), _Facts()

    found = [lookup(view_finder.overlay(stores, parent), project)]
    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(stores, scratch).records
        found.append(lookup(_helper_overlay(records, child), project))

    assert [spec.origin for spec in found if spec is not None] == [str(placed)] * 2, found
    assert parent["bytes", str(placed)] == child["bytes", str(placed)] == key, (parent, child)


# --- Platform limits ---


def test_a_scratch_extension_location_failure_is_named_once_and_reported_each_time(
    tmp_path: pathlib.Path,
    mocker: "MockerFixture",
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = ImportError(
        "/proc/self/fd/5: failed to map segment from shared object: Operation not permitted"
    )
    mocker.patch("_imp.create_dynamic", autospec=True, side_effect=error)
    monkeypatch.setattr(restored_load, "PLATFORM_LIMITS", list[str]())
    for name in ("first", "second"):
        origin = str(tmp_path / f"{name}{_EXTENSION}")
        overlay = _helper_overlay(
            {
                origin: restored_records.record(
                    0o100555, restored_records.extension_payload("0" * 16, "/proc/self/fd/5")
                )
            }
        )
        found = importlib.util.spec_from_file_location(name, origin)
        assert found is not None
        with _helper_installed(overlay), pytest.raises(ImportError) as caught:
            importlib.util.module_from_spec(found)
        assert caught.value is error

    named = capsys.readouterr().err.splitlines()
    assert len(named) == 1 and named[0].startswith(restored_load.PLATFORM_LIMIT_PREFIX), named
    assert [named[0], named[0]] == restored_load.PLATFORM_LIMITS


def test_a_broken_extension_is_not_named_as_a_scratch_location_limit(
    tmp_path: pathlib.Path,
    mocker: "MockerFixture",
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = ImportError("dynamic module does not define module export function (PyInit_broken)")
    mocker.patch("_imp.create_dynamic", autospec=True, side_effect=error)
    monkeypatch.setattr(restored_load, "PLATFORM_LIMITS", list[str]())
    origin = str(tmp_path / f"broken{_EXTENSION}")
    overlay = _helper_overlay(
        {
            origin: restored_records.record(
                0o100555, restored_records.extension_payload("0" * 16, "/proc/self/fd/5")
            )
        }
    )
    found = importlib.util.spec_from_file_location("broken", origin)
    assert found is not None

    with _helper_installed(overlay), pytest.raises(ImportError) as caught:
        importlib.util.module_from_spec(found)

    assert caught.value is error
    assert capsys.readouterr().err == ""
    assert restored_load.PLATFORM_LIMITS == []


class _RefusingStream(io.StringIO):
    """A standard error the program closed the descriptor beneath: each write fails."""

    @override
    def write(self, s: str) -> int:
        raise OSError(errno.EBADF, "Bad file descriptor")


_SCRATCH_REFUSED = (
    "/proc/self/fd/5: failed to map segment from shared object: Operation not permitted"
)


def _helper_report_file(path: pathlib.Path) -> int:
    """A descriptor of a new file at `path`, which the reporter writes its report on and
    closes. The test reads the report only once the reporter returned: on a pipe, a report
    larger than the pipe holds would leave the reporter's write waiting for that read."""
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)


@pytest.mark.parametrize(
    ("message", "stderr_refuses", "limited"),
    [
        pytest.param(_SCRATCH_REFUSED, False, True, id="the-scratch-copy-refused"),
        pytest.param(
            _SCRATCH_REFUSED,
            True,
            True,
            id="the-scratch-copy-refused-where-standard-error-refuses-the-line",
        ),
        pytest.param(
            "dynamic module does not define module export function (PyInit__native)",
            False,
            False,
            id="a-broken-extension",
        ),
    ],
)
def test_the_confirming_interpreter_reports_the_platform_limit_its_imports_meet(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    message: str,
    stderr_refuses: bool,
    limited: bool,
) -> None:
    """`import_origin.report_worker_origins`, made in this process and importing there
    (`import_origin.HERE`), for `vr_px.sub`: it imports
    `vr_px`, whose `__init__` imports the restored extension `vr_px._native`, created from its
    private copy. Where the platform refuses that copy, the report names the limit whatever the
    origin it reports, so the parent names it whatever the interpreter's exit status
    (`view_finder.named_failure`), also where the program closed standard error, so the line
    naming the limit there cannot be written; a broken extension names none."""
    root = tmp_path.resolve()
    package = root / "a" / "vr_px"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from . import _native\n")
    (package / "sub.py").write_text("")
    native = str(package / f"_native{_EXTENSION}")
    records = {
        native: restored_records.record(
            0o100555, restored_records.extension_payload("0" * 16, "/proc/self/fd/5")
        )
    }
    mocker.patch("_imp.create_dynamic", autospec=True, side_effect=ImportError(message))
    monkeypatch.setattr(restored_load, "PLATFORM_LIMITS", list[str]())
    if stderr_refuses:
        monkeypatch.setattr(sys, "stderr", _RefusingStream())
    stdin = "\0".join(
        [
            import_origin.HERE,
            "1",
            "vr_px.sub",
            *import_origin.environment_fields({}),
            *restored_records.fields(records, None),
            str(root / "a"),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(
        importlib.machinery.PathFinder,
        "_path_importer_cache",
        vars(importlib.machinery.PathFinder)["_path_importer_cache"],
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    report = tmp_path / "report"
    try:
        import_origin.report_worker_origins(
            _helper_report_file(report),
            restored_load,
            restored_records,
            path_walk,
            restored_archive,
            origin_processes,
        )
    finally:
        for name in ("vr_px", "vr_px._native", "vr_px.sub"):
            sys.modules.pop(name, None)
    envelope = cast("dict[str, object]", ast.literal_eval(report.read_text()))

    origin = cast("dict[str, tuple[tuple[str, ...], bool]]", envelope["origins"])["vr_px.sub"][0]
    assert origin == ("unknown", f"ImportError: {message}"), origin
    named = view_finder.named_failure(envelope, b"")
    assert (named is not None) is limited, envelope
    if limited:
        assert named is not None and named.startswith(restored_load.PLATFORM_LIMIT_PREFIX)


def test_the_confirming_interpreter_reports_a_disk_read_by_its_hash_the_parent_reads_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`import_origin.report_worker_origins`, made in this process and importing there
    (`import_origin.HERE`), imports `vr_hashed`, whose
    `__init__` stands on the disk, to report `vr_hashed.sub`. Its report gives the bytes that load
    read by their hash, not the bytes; the parent takes the bytes it reads there again where they
    hash alike, and where the file changed since, counts the read as one its facts cannot vouch
    for."""
    root = tmp_path.resolve()
    package = root / "a" / "vr_hashed"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    init.write_bytes(b"VALUE = 1\n" * 64)
    (package / "sub.py").write_text("")
    stdin = "\0".join(
        [
            import_origin.HERE,
            "1",
            "vr_hashed.sub",
            *import_origin.environment_fields({}),
            *restored_records.fields({}, None),
            str(root / "a"),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(
        importlib.machinery.PathFinder,
        "_path_importer_cache",
        vars(importlib.machinery.PathFinder)["_path_importer_cache"],
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    report = tmp_path / "report"
    try:
        import_origin.report_worker_origins(
            _helper_report_file(report),
            restored_load,
            restored_records,
            path_walk,
            restored_archive,
            origin_processes,
        )
    finally:
        for name in ("vr_hashed", "vr_hashed.sub"):
            sys.modules.pop(name, None)
    envelope = cast("dict[str, object]", ast.literal_eval(report.read_text()))
    observed = cast("tuple[tuple[str, str, object], ...]", envelope["observed"])

    assert ("bytes", str(init), restored_load.read_answer(init.read_bytes())) in observed
    assert not any(isinstance(answer, bytes) for _op, _key, answer in observed), observed
    answers, changed = loaded_source._disk_bytes(observed, None)
    assert ("bytes", str(init), init.read_bytes()) in answers
    assert changed == ()
    init.write_bytes(b"VALUE = 2\n" * 64)
    assert loaded_source._disk_bytes(observed, None)[1] == (("bytes", str(init)),)


def test_the_confirming_interpreter_reads_an_archive_once_for_every_module_it_loads_from_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """`import_origin.report_worker_origins`, made in this process and importing there
    (`import_origin.HERE`), imports package `vr_zp` from
    `lib.zip` on its path and looks up two of its modules. It reads the archive once, through
    its records, and reports that read as the one fact of the archive's content, which the
    parent reads again once (`loaded_source._disk_bytes`), not once for each member."""
    archive = tmp_path / "lib.zip"
    with zipfile.ZipFile(archive, "w") as opened:
        for name in ("vr_zp/__init__.py", "vr_zp/one.py", "vr_zp/two.py"):
            opened.writestr(name, b"VALUE = 1\n")
    stdin = "\0".join(
        [
            import_origin.HERE,
            "2",
            "vr_zp.one",
            "vr_zp.two",
            *import_origin.environment_fields({}),
            *restored_records.fields({}, None),
            str(archive),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(
        importlib.machinery.PathFinder,
        "_path_importer_cache",
        vars(importlib.machinery.PathFinder)["_path_importer_cache"],
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    child_reads = mocker.spy(restored_records.RecordsBackend, "read_bytes")
    report = tmp_path / "report"
    try:
        import_origin.report_worker_origins(
            _helper_report_file(report),
            restored_load,
            restored_records,
            path_walk,
            restored_archive,
            origin_processes,
        )
    finally:
        sys.modules.pop("vr_zp", None)
    envelope = cast("dict[str, object]", ast.literal_eval(report.read_text()))
    observed = cast("tuple[tuple[str, str, object], ...]", envelope["observed"])
    parent_reads = mocker.spy(view_finder.ViewBackend, "read_bytes")

    answers, changed = loaded_source._disk_bytes(observed, None)

    content = {"bytes", "archive-directory", "archive-member"}
    assert [(op, key) for op, key, _answer in observed if op in content] == [
        ("bytes", str(archive))
    ]
    assert [call.args[1] for call in child_reads.call_args_list] == [str(archive)]
    assert [answer for answer in answers if answer[0] == "bytes"] == [
        ("bytes", str(archive), archive.read_bytes())
    ]
    assert changed == ()
    assert [call.args[1] for call in parent_reads.call_args_list] == [str(archive)]


def test_a_disk_read_of_a_file_the_runs_writes_change_is_not_vouched_for(
    tmp_path: pathlib.Path,
) -> None:
    """The confirming interpreter reports a read of `gen_mod.py` on the disk by its hash, and the
    prediction's view restores that file from another object. Read again through the view, the
    file is the restored object, so the read is one the interpreter's facts cannot vouch for; the
    disk's bytes, read past the view, would vouch for bytes the run does not leave."""
    disk = b"VALUE = 'disk'\n"
    placed = tmp_path / "gen_mod.py"
    placed.write_bytes(disk)
    key = _helper_object(tmp_path / "cache", _RESTORED)
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(_RESTORED)))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)
    observed = (("bytes", str(placed), restored_load.read_answer(disk)),)

    assert loaded_source._disk_bytes(observed, stores) == ((), (("bytes", str(placed)),))


_SLOW = restored_records.SLOW_READ.format("/p/vr_slow.py")


@pytest.mark.parametrize(
    ("envelope", "stderr", "named"),
    [
        pytest.param(
            {"platform_limits": ["Pivot prediction platform limit: one", "two"]},
            b"Pivot prediction platform limit: three\n",
            "Pivot prediction platform limit: one",
            id="the-report-first",
        ),
        pytest.param(
            {"platform_limits": []},
            b"Traceback\nPivot prediction platform limit: three\nlast\n",
            "Pivot prediction platform limit: three",
            id="stderr-where-the-report-names-none",
        ),
        pytest.param(
            None,
            b"Pivot prediction platform limit: three\n",
            "Pivot prediction platform limit: three",
            id="stderr-where-no-report-was-read",
        ),
        pytest.param(
            {"platform_limits": [], "slow_read": _SLOW},
            b"",
            _SLOW,
            id="a-slow-read-the-report-names",
        ),
        pytest.param(
            {"platform_limits": ["Pivot prediction platform limit: one"], "slow_read": _SLOW},
            b"",
            "Pivot prediction platform limit: one",
            id="a-platform-limit-before-a-slow-read",
        ),
        pytest.param(
            None,
            b"started a line" + f"\n{_SLOW}\n".encode() + b"Traceback\n",
            _SLOW,
            id="a-slow-read-on-stderr-where-no-report-was-read",
        ),
        pytest.param(
            None,
            f"{_SLOW}\nPivot prediction platform limit: three\n".encode(),
            "Pivot prediction platform limit: three",
            id="a-platform-limit-after-a-slow-read-on-stderr-where-no-report-was-read",
        ),
        pytest.param(
            {"platform_limits": [], "slow_read": None},
            f"{_SLOW}, the program's own line\n".encode(),
            None,
            id="a-programs-own-line-like-a-slow-read-beside-a-report",
        ),
        pytest.param({"origins": {}}, b"exit\n", None, id="none"),
    ],
)
def test_one_parser_names_a_childs_platform_limit_or_slow_read(
    envelope: "dict[str, object] | None", stderr: bytes, named: str | None
) -> None:
    assert view_finder.named_failure(envelope, stderr) == named


@pytest.mark.parametrize(
    ("report", "stderr", "failure"),
    [
        pytest.param(
            {"start": {}, "slow_read": _SLOW}, b"", _SLOW, id="the-report-names-a-slow-read"
        ),
        pytest.param(
            {"start": {}, "slow_read": None},
            f"{_SLOW}, the program's own line\n".encode(),
            None,
            id="the-programs-own-line-like-a-slow-read",
        ),
    ],
)
def test_a_childs_report_names_its_slow_read_and_its_programs_lines_drop_none(
    report: "dict[str, object]", stderr: bytes, failure: str | None
) -> None:
    """A child that exits cleanly with a report: the read its report names is why Pivot takes no
    answer of it, and a line its program wrote on stderr that starts as a slow read's does drops
    no report."""
    proc = subprocess.CompletedProcess[bytes]([], 0, b"", stderr)

    values, why = view_finder.child_report(repr(report).encode(), proc)

    assert (values, why) == ((None, failure) if failure is not None else (report, None))


# --- The shared resolver ---


@pytest.mark.parametrize("tail", ["", "/", "/.", "/child", "/../other"])
def test_the_shared_import_resolver_preserves_the_lookup_error(
    tmp_path: pathlib.Path, tail: str
) -> None:
    file = tmp_path / "file"
    file.write_text("value")
    path = str(file) + tail
    reads = view_finder.overlay(None)
    try:
        expected = os.stat(path).st_mode
    except OSError as error:
        with pytest.raises(OSError) as caught:
            reads._status(path)
        assert caught.value.errno == error.errno
    else:
        assert reads._status(path)[0] == expected


def test_each_lookup_observation_holds_the_answer_it_actually_read(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "observed_source.py"
    source.write_bytes(b"VALUE = 1\n")
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))

    found = reads.path_spec("observed_source", [str(tmp_path)])
    first = reads.read_bytes(str(source))
    source.write_bytes(b"VALUE = 2\n")
    second = reads.read_bytes(str(source))

    assert found is not None
    assert first == b"VALUE = 1\n" and second == b"VALUE = 2\n"
    assert ("listing", str(tmp_path), ("observed_source.py",)) in observed
    assert ("entry", str(source), source.stat().st_mode) in observed
    assert [answer for op, path, answer in observed if op == "bytes" and path == str(source)] == [
        b"VALUE = 1\n",
        b"VALUE = 2\n",
    ]


def test_a_changed_disk_link_is_not_hidden_by_a_resolution_cache(tmp_path: pathlib.Path) -> None:
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    alias = tmp_path / "alias.py"
    alias.symlink_to(first)
    reads = view_finder.overlay(None)

    assert reads.read_bytes(str(alias)) == b"first"
    alias.unlink()
    alias.symlink_to(second)
    assert reads.read_bytes(str(alias)) == b"second"


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its modes")
def test_a_path_on_the_way_to_a_restore_past_an_unsearchable_directory_reads_alike(
    tmp_path: pathlib.Path,
) -> None:
    """A restore leaves `locked/inner/mod.py`, where `locked` stands on the disk unsearchable, so
    the disk's lookup of `locked/inner` meets EACCES: the child reads `inner` as the directory
    the restore makes on its way, and `mod.py` as the file it leaves, as the parent's view reads
    them."""
    locked = tmp_path.resolve() / "locked"
    locked.mkdir()
    inner = locked / "inner"
    data = b"VALUE = 1\n"
    key = _helper_object(tmp_path / "cache", data)
    view = workspace.Foreseen.empty()
    view.restore(inner / "mod.py", _helper_restored_file(key, len(data)))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)
    with contextlib.ExitStack() as scratch:
        child = _helper_overlay(view_finder.overlay_records(stores, scratch).records)
        locked.chmod(0o600)
        try:
            with pytest.raises(PermissionError):
                os.lstat(inner)
            answers = {
                side: (reads.is_dir(str(inner)), reads.is_file(str(inner / "mod.py")))
                for side, reads in (("parent", view_finder.overlay(stores)), ("child", child))
            }
        finally:
            locked.chmod(0o700)

    assert answers == dict.fromkeys(("parent", "child"), (True, True)), answers


def _helper_parent(
    stores: lock.ForeseenStores, records: "Mapping[str, str]", observe: _Facts
) -> restored_load.Overlay:
    """The parent's overlay over the view of `stores`."""
    del records
    return view_finder.overlay(stores, observe)


def _helper_child(
    stores: lock.ForeseenStores, records: "Mapping[str, str]", observe: _Facts
) -> restored_load.Overlay:
    """A child's overlay over the `records` of the view of `stores`."""
    del stores
    return _helper_overlay(records, observe)


@pytest.mark.parametrize(
    "make",
    [pytest.param(_helper_parent, id="parent"), pytest.param(_helper_child, id="child")],
)
def test_every_fact_a_lookup_records_is_asked_again_with_its_answer(
    tmp_path: pathlib.Path,
    make: "Callable[[lock.ForeseenStores, Mapping[str, str], _Facts], restored_load.Overlay]",
) -> None:
    """A lookup of `vr_fx`, which a restore leaves in `entry` from an object the cache lacks,
    beside a link and a removed module, through a prediction's view or through the records a
    child is given: each fact it records, asked again through the view by the step that records
    it, as a memo or a kept confirmation asks it, gives the answer it recorded: an import fact by
    the overlay's step (`restored_load.Overlay.fact`), and a fact of this process's import system
    that the parent's lookup reads beside them (`fingerprint._LOOKUP_FACTS`) by
    `view_finder.lookup_fact`."""
    entry = tmp_path.resolve() / "entry"
    entry.mkdir()
    (entry / "vr_gone.py").write_text("")
    (tmp_path / "elsewhere.py").write_text("")
    (entry / "vr_link.py").symlink_to(tmp_path / "elsewhere.py")
    view = workspace.Foreseen.empty()
    view.restore(entry / "vr_fx.py", _helper_restored_file("0123456789abcdef", 10))
    view.remove([entry / "vr_gone.py"])
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)
    observed = _Facts()
    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(stores, scratch).records
        reads = make(stores, records, observed)
        for name in ("vr_fx", "vr_gone", "vr_link"):
            reads.path_spec(name, [str(entry)])
        with pytest.raises(OSError):
            reads.read_bytes(str(entry / "vr_fx.py"))

    assert ("bytes", str(entry / "vr_fx.py")) in observed, observed
    for (op, key), answer in observed.items():
        asked = (
            view_finder.lookup_fact(op, key, stores)
            if op in fingerprint._LOOKUP_FACTS
            else view_finder.overlay(stores).fact(op, key)
        )
        assert asked == answer, (op, key)


# --- Disk imports the overlay observes ---


def test_an_import_observes_returned_source_bytes_without_replacing_its_loader(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "observed_disk_import"
    source = tmp_path / f"{name}.py"
    source.write_bytes(b"VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    reads.install(importlib.machinery.PathFinder)
    try:
        loaded = importlib.import_module(name)
    finally:
        reads.close()
        monkeypatch.delitem(sys.modules, name, raising=False)

    assert type(loaded.__loader__) is importlib.machinery.SourceFileLoader
    assert ("bytes", str(source), b"VALUE = 1\n") in observed


def test_a_packages_own_resource_read_is_no_import_fact(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package's `__init__` reads its own `schema.json` through its loader
    (`pkgutil.get_data`, so `FileLoader.get_data`): code the import runs reads that file as the
    disk stands, so the overlay records the import's load of `__init__.py`, not that read."""
    package = tmp_path / "vr_respkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import pkgutil\nSCHEMA = pkgutil.get_data(__name__, 'schema.json')\n"
    )
    (package / "schema.json").write_bytes(b'{"columns": 3}\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "vr_respkg", raising=False)
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    reads.install(importlib.machinery.PathFinder)
    try:
        loaded = importlib.import_module("vr_respkg")
    finally:
        reads.close()
        monkeypatch.delitem(sys.modules, "vr_respkg", raising=False)

    read = {path for op, path, _answer in observed if op == "bytes"}
    assert loaded.SCHEMA == b'{"columns": 3}\n'
    assert str(package / "__init__.py") in read, read
    assert str(package / "schema.json") not in read, read


# --- pkgutil ---


@pytest.mark.parametrize(
    ("form", "expected_loader"),
    [
        pytest.param("source", importlib.machinery.SourceFileLoader, id="source"),
        pytest.param("bytecode", importlib.machinery.SourcelessFileLoader, id="bytecode"),
        pytest.param("archive", zipimport.zipimporter, id="archive"),
        pytest.param("restored-archive", restored_archive.Loader, id="restored-archive"),
    ],
)
def test_a_programs_own_pkgutil_keeps_its_loader_and_its_own_path_extension(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str, expected_loader: type
) -> None:
    """A module named `pkgutil` that is not the standard library's, first on the search path:
    the overlay imports it with its own loader and keeps the `extend_path` it defines, as the
    run's import does."""
    module_file = tmp_path / "pkgutil.py"
    module_file.write_text("def extend_path(path, name):\n    return ['disk']\n")
    entry = tmp_path
    if form == "bytecode":
        py_compile.compile(
            str(module_file), cfile=str(module_file.with_suffix(".pyc")), doraise=True
        )
        module_file.unlink()
    elif form in ("archive", "restored-archive"):
        entry = tmp_path / "modules.zip"
        with zipfile.ZipFile(entry, "w") as archive:
            archive.write(module_file, "pkgutil.py")
        module_file.unlink()
    records = dict[str, str]()
    if form == "restored-archive":
        records[str(entry)] = _helper_file(tmp_path / "objects", entry.read_bytes())
        entry.unlink()
    monkeypatch.syspath_prepend(str(entry))
    monkeypatch.delitem(sys.modules, "pkgutil", raising=False)
    reads = _helper_overlay(records)
    reads.install(importlib.machinery.PathFinder)
    try:
        loaded = importlib.import_module("pkgutil")
        assert type(loaded.__loader__) is expected_loader
        assert loaded.extend_path([], "missing_package") == ["disk"]
    finally:
        reads.close()
        monkeypatch.delitem(sys.modules, "pkgutil", raising=False)


@pytest.mark.parametrize(
    "observe", [pytest.param(None, id="unobserved"), pytest.param(_Facts(), id="observed")]
)
def test_a_programs_own_pkgutil_without_a_path_extension_imports(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, observe: _Facts | None
) -> None:
    """A program's own `pkgutil` that defines no `extend_path` imports under the overlay, as the
    run imports it, whether the overlay observes the imports or not."""
    (tmp_path / "pkgutil.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "pkgutil", raising=False)
    reads = _helper_overlay({}, observe)
    reads.install(importlib.machinery.PathFinder)
    try:
        loaded = importlib.import_module("pkgutil")
        assert loaded.VALUE == 1
        assert "extend_path" not in vars(loaded)
    finally:
        reads.close()
        monkeypatch.delitem(sys.modules, "pkgutil", raising=False)


# --- Checkouts: the child and the parent against the run's entries ---


@pytest.mark.parametrize(
    ("mode", "resolved"),
    [
        pytest.param(config.CheckoutMode.COPY, "placed", id="copy"),
        pytest.param(config.CheckoutMode.HARDLINK, "placed", id="hardlink"),
        pytest.param(config.CheckoutMode.SYMLINK, "object", id="symlink"),
    ],
)
def test_parent_and_child_follow_the_restored_checkout_and_alias_as_the_run_writes_it(
    tmp_path: pathlib.Path, mode: config.CheckoutMode, resolved: str
) -> None:
    """A copy or a hard link stands at its own path; a symlink checkout resolves to the cache
    object it names. The child and the parent both read so, and the object's bytes."""
    cache_root = tmp_path / "cache"
    key = "1234567890abcdef"
    object_file = cache_root / key[:2] / key[2:]
    object_file.parent.mkdir(parents=True)
    object_file.write_bytes(b"VALUE = 1\n")
    placed = tmp_path / "package" / "values.py"
    view = workspace.Foreseen.empty()
    entry = restore_record.Restored(
        pivot_types.FileHash(hash=key, isexec=False),
        None,
        size=10,
        checkouts={"": restore_record.Checkout(mode, object_file)},
    )
    view.restore(placed, entry)
    stores = lock.ForeseenStores(cache.Published(cache_root), view)
    expected = {"placed": str(placed), "object": str(object_file)}[resolved]
    with contextlib.ExitStack() as scratch:
        held = view_finder.overlay_records(stores, scratch)
        for reads in (view_finder.overlay(stores), _helper_overlay(held.records)):
            assert reads.realpath(str(placed)) == expected
            assert reads.is_file(str(placed))
            assert reads.read_bytes(str(placed)) == b"VALUE = 1\n"
            assert reads.realpath(str(object_file)) == str(object_file)


@pytest.mark.parametrize("standing", [False, True], ids=["projected-tree", "standing-tree"])
def test_parent_and_child_follow_a_whole_directory_checkout_to_its_tree(
    tmp_path: pathlib.Path, standing: bool
) -> None:
    """A directory checked out as a symlink to the cache's whole tree resolves to that tree,
    which holds the listing's files and empty directories, whether the tree stands or the run's
    restore makes it; the child and the parent both read so."""
    key = "1234567890abcdef"
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    object_file = cache_root / key[:2] / key[2:]
    object_file.parent.mkdir()
    object_file.write_bytes(b"VALUE = 1\n")
    target = tmp_path / "cached-tree"
    if standing:
        target.mkdir()
        (target / "values.py").write_bytes(b"VALUE = 1\n")
        (target / "empty").mkdir()
    members = listing.DirListing(
        files=[pivot_types.DirManifestEntry(relpath="values.py", hash=key, size=10, isexec=False)],
        empty_dirs=["empty"],
    )
    root = tmp_path / "package"
    view = workspace.Foreseen.empty()
    view.restore(
        root,
        restore_record.Restored(
            pivot_types.DirHash(hash="fedcba9876543210", size=10, nfiles=1),
            members,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, target)},
        ),
    )
    stores = lock.ForeseenStores(cache.Published(cache_root), view)
    with contextlib.ExitStack() as scratch:
        held = view_finder.overlay_records(stores, scratch)
        for reads in (view_finder.overlay(stores), _helper_overlay(held.records)):
            assert reads.realpath(str(root)) == str(target)
            assert reads.realpath(str(root / "empty")) == str(target / "empty")
            for path in (root, root / "empty", target, target / "empty"):
                assert reads.is_dir(str(path)), path
            assert sorted(reads.listdir(str(root))) == ["empty", "values.py"]
            assert reads.listdir(str(target / "empty")) == []
            for path in (root / "values.py", target / "values.py"):
                assert reads.realpath(str(path)) == str(target / "values.py")
                assert reads.read_bytes(str(path)) == b"VALUE = 1\n"


@pytest.mark.parametrize(
    "object_mode",
    [
        pytest.param(0o444, id="the-mode-pivot-publishes"),
        pytest.param(0o644, id="a-mode-set-outside-pivot"),
    ],
)
def test_a_hard_linked_restore_is_recorded_with_its_objects_own_mode(
    tmp_path: pathlib.Path, object_mode: int
) -> None:
    """A restore hard-links `values.py` to its cache object: the restored file is that object's
    own inode, so the parent and the child each record its entry with the object's mode, the
    one Pivot publishes it with or one something outside Pivot gave it, as the run's worker
    reads it once the restore ran."""
    cache_root = tmp_path / "cache"
    key = "1234567890abcdef"
    object_file = cache_root / key[:2] / key[2:]
    object_file.parent.mkdir(parents=True)
    object_file.write_bytes(b"VALUE = 1\n")
    object_file.chmod(object_mode)
    placed = tmp_path / "package" / "values.py"
    view = workspace.Foreseen.empty()
    view.restore(
        placed,
        restore_record.Restored(
            pivot_types.FileHash(hash=key, isexec=False),
            None,
            size=10,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.HARDLINK, object_file)},
        ),
    )
    stores = lock.ForeseenStores(cache.Published(cache_root), view)
    parent, child = _Facts(), _Facts()
    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(stores, scratch).records
        for reads in (view_finder.overlay(stores, parent), _helper_overlay(records, child)):
            assert reads.is_file(str(placed))
    placed.parent.mkdir()
    os.link(object_file, placed)

    assert parent["entry", str(placed)] == child["entry", str(placed)] == placed.lstat().st_mode, (
        parent["entry", str(placed)],
        child["entry", str(placed)],
    )


# --- The record codec ---


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("r", id="a-bare-letter"),
        pytest.param("b56414c5545", id="a-bare-payload"),
        pytest.param(restored_records.record(0o100444), id="a-file-with-no-payload"),
    ],
)
def test_a_record_record_did_not_write_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="record"):
        restored_records.RecordsBackend({"/vr/value.py": value}, path_walk)


# --- Observers and monitoring ---


def test_a_failed_observer_install_restores_the_importer_and_preserves_the_error(
    mocker: "MockerFixture",
) -> None:
    previous = vars(importlib.machinery.PathFinder)["_path_importer_cache"]
    reads = _helper_overlay({}, lambda _op, _path, _answer: None)
    error = RuntimeError("registration refused")
    mocker.patch.object(sys.monitoring, "register_callback", side_effect=error)

    with pytest.raises(RuntimeError) as caught:
        reads.install(importlib.machinery.PathFinder, 5)

    assert vars(importlib.machinery.PathFinder)["_path_importer_cache"] is previous
    assert reads._tool is None
    assert caught.value is error


@pytest.mark.parametrize("installed", [False, True], ids=["parent", "child"])
def test_an_unchanged_archive_keeps_zipimports_loader_and_records_its_bytes(
    tmp_path: pathlib.Path, installed: bool
) -> None:
    """zipimport's own finder of an archive no write changes answers, and its loader runs the
    module and reads its members, as a worker's does; the overlay records the archive's bytes as
    one fact, which asked again gives the same answer."""
    archive = tmp_path / "native.zip"
    source = b"VALUE = 1\n"
    with zipfile.ZipFile(archive, "w") as opened:
        opened.writestr("observed_archive.py", source)
    native = zipimport.zipimporter(str(archive))
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    if installed:
        reads.install(importlib.machinery.PathFinder)
    try:
        found = reads.entry_spec(str(archive), "observed_archive", native)
        again = reads.entry_spec(str(archive), "observed_archive", native)
        assert found is not None and found.loader is native
        assert again is not None and again.loader is native
    finally:
        reads.close()

    data = archive.read_bytes()
    content = [
        (op, answer)
        for op, key, answer in observed
        if key.startswith(str(archive)) and op not in ("entry", "search")
    ]
    assert content == [("bytes", data)]
    assert view_finder.overlay(None).fact("bytes", str(archive)) == data


@pytest.mark.parametrize("state", ["restored", "removed"])
def test_a_native_archive_finder_reads_the_view_instead_of_its_older_disk_archive(
    tmp_path: pathlib.Path, state: str
) -> None:
    archive = tmp_path / "native.zip"
    with zipfile.ZipFile(archive, "w") as opened:
        opened.writestr("observed_archive.py", b"VALUE = 'disk'\n")
    native = zipimport.zipimporter(str(archive))
    replacement = tmp_path / "replacement.zip"
    with zipfile.ZipFile(replacement, "w") as opened:
        opened.writestr("observed_archive.py", b"VALUE = 'restored'\n")
    marker = (
        restored_records.record(0)
        if state == "removed"
        else _helper_file(tmp_path / "objects", replacement.read_bytes())
    )
    reads = _helper_overlay({str(archive): marker})

    found = reads.entry_spec(str(archive), "observed_archive", native)

    if state == "removed":
        assert found is None
    else:
        assert found is not None and isinstance(found.loader, restored_archive.Loader)
        loaded = importlib.util.module_from_spec(found)
        found.loader.exec_module(loaded)
        assert loaded.VALUE == "restored"


def _helper_hooked_archive(value: str) -> bytes:
    """An archive holding `vr_hooked.py`, which sets `VALUE` to `value`."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("vr_hooked.py", f"VALUE = {value!r}\n")
    return held.getvalue()


def _helper_parent_archive_answer(
    archive: pathlib.Path, records: "Mapping[str, str]", held: object
) -> tuple[object, ...]:
    """What a parent's lookup of `vr_hooked` through the search path entry `archive`, over the
    run's writes `records`, gives where `held` is the entry's finder (None: no finder is held,
    so the path hooks make one): the class of the loader it finds, the origin, the module's
    source as that loader reads it, the facts it records of `archive`, and what it asks as it
    is, by kind."""
    facts = _Facts()
    asked = list[str]()
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend(records, path_walk),
        path_walk,
        restored_archive,
        observe=facts,
        importer=lambda _entry: held,
        asked=lambda consult, _held, _name, _search: asked.append(consult),
        lookups=archive_scope,
    )
    with view_finder._zip_directories_kept():
        found = overlay.path_spec("vr_hooked", [str(archive)])
    assert found is not None
    loader = found.loader
    assert isinstance(loader, zipimport.zipimporter), loader
    return (
        type(loader),
        found.origin,
        loader.get_source("vr_hooked"),
        {key: answer for key, answer in facts.items() if key[1] == str(archive)},
        asked,
    )


def test_an_untouched_archive_the_path_hooks_take_is_asked_of_zipimports_finder_as_a_held_one(
    tmp_path: pathlib.Path,
) -> None:
    """A parent's lookup of `vr_hooked` through the search path entry of `lib.zip`, which the
    run's writes leave untouched and for which no finder is held, so zipimport's path hook takes
    it, asks the finder that hook makes as it asks a zipimporter held for the entry: zipimport's
    own loader, not Pivot's, which reads the disk, gives what the held finder's lookup gives and
    the lookup records what that one records: the module's origin and source, and the archive's
    entry and bytes. No code of the program's can run in that lookup, so, unlike the held
    finder's, it asks nothing as it is and holds as the facts it records say."""
    archive = tmp_path / "lib.zip"
    archive.write_bytes(_helper_hooked_archive("disk"))

    hooked = _helper_parent_archive_answer(archive, {}, None)
    held = _helper_parent_archive_answer(archive, {}, zipimport.zipimporter(str(archive)))

    assert hooked[:4] == held[:4]
    assert hooked[:3] == (zipimport.zipimporter, str(archive / "vr_hooked.py"), "VALUE = 'disk'\n")
    assert (hooked[4], held[4]) == ([], ["zipimporter"])


def test_a_touched_archive_the_path_hooks_take_keeps_pivots_loader_of_the_restored_members(
    tmp_path: pathlib.Path,
) -> None:
    """A parent's lookup of `vr_hooked` through the search path entry of `lib.zip`, which the
    run's writes restore with other bytes and for which no finder is held, so zipimport's path
    hook takes it, reads the archive the writes leave: Pivot's loader of the restored members
    gives the restored module's source."""
    archive = tmp_path / "lib.zip"
    archive.write_bytes(_helper_hooked_archive("disk"))
    restored = _helper_file(tmp_path / "objects", _helper_hooked_archive("restored"))

    found = _helper_parent_archive_answer(archive, {str(archive): restored}, None)

    assert found[:3] == (
        restored_archive.Loader,
        str(archive / "vr_hooked.py"),
        "VALUE = 'restored'\n",
    )


# The import system's bootstrap, whose `spec_from_loader` zipimport's `find_spec` hands its finder
_BOOTSTRAP = sys.modules["_frozen_importlib"]


def _helper_find_spec_handed_on(patch: pytest.MonkeyPatch) -> None:
    """The program's own `zipimporter.find_spec`, which hands each lookup to zipimport's."""
    own = vars(zipimport.zipimporter)["find_spec"]
    patch.setattr(zipimport.zipimporter, "find_spec", functools.partialmethod(own))


def _helper_spec_from_loader_handed_on(patch: pytest.MonkeyPatch) -> None:
    """The program's own `spec_from_loader` of the import system, which hands each call to
    Python's."""
    patch.setattr(_BOOTSTRAP, "spec_from_loader", functools.partial(_BOOTSTRAP.spec_from_loader))


def _helper_compile_handed_on(patch: pytest.MonkeyPatch) -> None:
    """The program's own `zipimport._compile_source`, off the data path, which hands each
    compile to zipimport's."""
    patch.setattr(
        zipimport, "_compile_source", functools.partial(vars(zipimport)["_compile_source"])
    )


@pytest.mark.parametrize(
    "replace",
    [
        pytest.param(_helper_find_spec_handed_on, id="zipimporter-find-spec"),
        pytest.param(_helper_spec_from_loader_handed_on, id="spec-from-loader"),
        pytest.param(_helper_compile_handed_on, id="zipimport-compile-source"),
    ],
)
def test_a_hooked_lookup_of_an_untouched_archive_reads_a_table_of_its_own_where_program_code_runs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    replace: "Callable[[pytest.MonkeyPatch], None]",
) -> None:
    """The program replaced code a lookup through zipimport's own finder runs: zipimport's
    `find_spec`, the import system's `spec_from_loader`, or a zipimport function off the data
    path, each handing on to Python's own. A parent's lookup of `vr_hooked` through the search
    path entry of `lib.zip`, which the run's writes leave untouched and for which no finder is
    held, reads the archive with Pivot's own loader, through a table of the lookup's own, which
    no edit that code makes through the finder reaches past the lookup, and gives the archive's
    module as it stands."""
    archive = tmp_path / "lib.zip"
    archive.write_bytes(_helper_hooked_archive("disk"))
    replace(monkeypatch)

    found = _helper_parent_archive_answer(archive, {}, None)

    assert found[:3] == (
        restored_archive.Loader,
        str(archive / "vr_hooked.py"),
        "VALUE = 'disk'\n",
    )


def _helper_members_archive(members: "Mapping[str, str]") -> bytes:
    """An archive holding each module of `members`, by name, with its source."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        for name, source in members.items():
            archive.writestr(f"{name}.py", source)
    return held.getvalue()


# What a new worker's import system gives for each module of `_CHANGED_MEMBERS` through the search
# path entry `sys.argv[1]`: its origin and source, None where it finds none, or the error
_NEW_WORKER_READ = """
import importlib.machinery, json, sys
found = {}
for name in sys.argv[2:]:
    try:
        spec = importlib.machinery.PathFinder.find_spec(name, [sys.argv[1]])
        found[name] = None if spec is None else [spec.origin, spec.loader.get_source(name)]
    except Exception as error:
        found[name] = f"{type(error).__name__}: {error}"
print(json.dumps(found))
"""
_CHANGED_MEMBERS = ("vr_gone", "vr_kept", "vr_added")


def _helper_new_worker_answers(archive: pathlib.Path) -> dict[str, object]:
    """What a new worker's import system, in an interpreter of its own, gives for each module of
    `_CHANGED_MEMBERS` through the search path entry of `archive`."""
    done = subprocess.run(
        [sys.executable, "-c", _NEW_WORKER_READ, str(archive), *_CHANGED_MEMBERS],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(done.stdout)


def _helper_parent_answers(archive: pathlib.Path) -> tuple[dict[str, object], set[type]]:
    """What a parent's lookup through the search path entry of `archive`, which the run's writes
    leave untouched and for which no finder is held, gives for each module of `_CHANGED_MEMBERS`,
    in the new worker's form (`_helper_new_worker_answers`), and the class of each loader it
    finds."""
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend({}, path_walk),
        path_walk,
        restored_archive,
        importer=lambda _entry: None,
        lookups=archive_scope,
    )
    found = dict[str, object]()
    kinds = set[type]()
    for name in _CHANGED_MEMBERS:
        try:
            with view_finder._zip_directories_kept():
                spec = overlay.path_spec(name, [str(archive)])
            if spec is None:
                found[name] = None
                continue
            loader = spec.loader
            assert isinstance(loader, zipimport.zipimporter), loader
            kinds.add(type(loader))
            found[name] = [spec.origin, loader.get_source(name)]
        except Exception as error:  # noqa: BLE001 - the error is the answer compared
            found[name] = f"{type(error).__name__}: {error}"
    return found, kinds


@pytest.mark.parametrize(
    ("changed", "kind"),
    [
        pytest.param(True, restored_archive.Loader, id="changed"),
        pytest.param(False, zipimport.zipimporter, id="unchanged"),
    ],
)
def test_an_untouched_archive_zipimport_cached_reads_as_a_new_worker_reads_it_now(
    tmp_path: pathlib.Path, mocker: "MockerFixture", changed: bool, kind: type
) -> None:
    """The program's own import in Pivot's process cached `lib.zip`'s directory in zipimport's
    cache, outside any lookup, and the archive then changed on disk outside any run (a module
    removed, one rewritten longer, one added), or did not. A parent's lookup through its search
    path entry, which the run's writes leave untouched and for which no finder is held, gives
    for each module what a new worker's import system gives, which reads the archive as it
    stands: the cached directory, read from bytes the archive no longer holds, is not read, and
    the lookup reads the archive with Pivot's own loader; while that directory still matches the
    archive, the lookup asks zipimport's finder, whose loader is zipimport's own."""
    archive = tmp_path / "lib.zip"
    before = {"vr_gone": "VALUE = 'gone'\n", "vr_kept": "VALUE = 'kept'\n"}
    archive.write_bytes(_helper_members_archive(before))
    cache = cast("dict[str, object]", vars(zipimport)["_zip_directory_cache"])
    mocker.patch.dict(cache)
    zipimport.zipimporter(str(archive))
    if changed:
        archive.write_bytes(
            _helper_members_archive(
                {"vr_kept": "VALUE = 'kept, rewritten longer'\n", "vr_added": "VALUE = 'added'\n"}
            )
        )

    predicted, kinds = _helper_parent_answers(archive)

    assert predicted == _helper_new_worker_answers(archive)
    assert kinds == {kind}


def _helper_held_module_archive(value: str) -> bytes:
    """An archive holding `vr_held.py`, which sets `VALUE` to `value`, and `sub/vr_held.py`,
    which sets it to `sub-<value>`."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("vr_held.py", f"VALUE = {value!r}\n")
        archive.writestr("sub/vr_held.py", f"VALUE = 'sub-{value}'\n")
    return held.getvalue()


def _helper_archive_writes(
    root: pathlib.Path, write: str
) -> "tuple[workspace.Foreseen, Callable[[], None]]":
    """A prediction's view of a stage's write `write` to `<root>/lib.zip`, and that write as the
    run makes it: a restore, checked out as a link to its object in `<root>/cache`, with the
    bytes `lib.zip` holds or with other bytes that still hold `vr_held.py`; a removal; or a
    directory in its place with a restored `vr_held.py`."""
    archive = root / "lib.zip"
    view = workspace.Foreseen.empty()
    if write == "removed":
        view.remove([archive])
        return view, archive.unlink
    if write == "directory":
        view.remove([archive])
        placed, data = archive / "vr_held.py", b"VALUE = 'directory'\n"
    else:
        placed = archive
        data = _helper_held_module_archive("before" if write == "same-bytes" else "after")
    key = _helper_object(root / "cache", data)
    view.restore(placed, _helper_restored_link(root, key, len(data)))

    def written() -> None:
        archive.unlink()
        placed.parent.mkdir(exist_ok=True)
        placed.symlink_to(cache.get_cache_path(root / "cache", key))

    return view, written


def _helper_path_answer(
    overlay: restored_load.Overlay | None, entry: str
) -> tuple[str | None, object] | None:
    """The origin of the spec the lookup of `vr_held` in the search path `[entry]` gives, through
    `overlay` or, for None, the import system's own (`PathFinder`), and the `VALUE` of the module
    its loader runs, with `overlay` installed; None for no spec."""
    if overlay is None:
        found = importlib.machinery.PathFinder.find_spec("vr_held", [entry])
    else:
        found = overlay.path_spec("vr_held", [entry])
    if found is None:
        return None
    assert found.loader is not None
    module = importlib.util.module_from_spec(found)
    with contextlib.nullcontext() if overlay is None else _helper_installed(overlay):
        found.loader.exec_module(module)
    return found.origin, vars(module)["VALUE"]


@pytest.mark.parametrize("through", ["child", "parent"])
@pytest.mark.parametrize(
    ("finder", "write", "expected"),
    [
        pytest.param("held", "same-bytes", "before", id="held-same-bytes"),
        pytest.param("held", "changed-bytes", "after", id="held-changed-bytes"),
        pytest.param("held-inside", "changed-bytes", "sub-after", id="held-inside-changed-bytes"),
        pytest.param("held", "removed", None, id="held-removed"),
        pytest.param("held", "directory", None, id="held-made-a-directory"),
        pytest.param("hooks", "directory", "directory", id="hooks-made-a-directory"),
    ],
)
def test_a_held_archive_finder_no_hook_makes_reads_the_archive_the_writes_leave(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    through: str,
    finder: str,
    write: str,
    expected: str | None,
) -> None:
    """Startup holds zipimport's finder of `lib.zip`, or of its directory `sub`, for the search
    path entry `entry`, a directory holding another `vr_held.py`, and no path hook makes that
    finder for `entry`. A stage restores `lib.zip`, removes it or makes it a directory: the run's
    import asks the held finder, which reads `lib.zip` again once the run drops its caches
    (`importlib.invalidate_caches`), and finds nothing where no archive stands there. The run's
    lookup, which notes each fact it reads as a confirming interpreter's does, and a
    prediction's, through the parent's view or a child's records, answer as the import system's
    own lookup then does. For the entry `lib.zip` itself, whose finder zipimport's hook makes,
    each answers as a new worker's hooks do."""
    root = tmp_path.resolve()
    archive = root / "lib.zip"
    archive.write_bytes(_helper_held_module_archive("before"))
    (root / "entry").mkdir()
    (root / "entry" / "vr_held.py").write_text("VALUE = 'entry'\n")
    inside = "sub" if finder == "held-inside" else ""
    entry = str(archive if finder == "hooks" else root / "entry")
    started = {key: held for key, held in sys.path_importer_cache.items() if key != entry}
    if finder != "hooks":
        started[entry] = zipimport.zipimporter(str(archive / inside))
    view, run_write = _helper_archive_writes(root, write)
    stores = lock.ForeseenStores(cache.Published(root / "cache"), view)

    monkeypatch.setattr(sys, "path_importer_cache", dict(started))
    with contextlib.ExitStack() as scratch:
        if through == "parent":
            predicted = _helper_path_answer(view_finder.overlay(stores), entry)
        else:
            records = view_finder.overlay_records(stores, scratch).records
            predicted = _helper_path_answer(_helper_overlay(records), entry)
    run_write()
    monkeypatch.setattr(sys, "path_importer_cache", dict(started))
    importlib.invalidate_caches()
    facts = list[tuple[str, str, object]]()

    def observe(op: str, path: str, answer: object) -> None:
        facts.append((op, path, answer))

    if through == "parent":
        reads = view_finder.overlay(None, observe)
    else:
        reads = _helper_overlay({}, observe)
    ran = _helper_path_answer(reads, entry)
    imported = _helper_path_answer(None, entry)

    answer = None if expected is None else (str(archive / inside / "vr_held.py"), expected)
    assert imported == answer
    assert {"predicted": predicted, "ran": ran} == {"predicted": imported, "ran": imported}


class _TextEntryFinder:
    """A path entry finder of a hook of its own, whose answer comes from no file."""

    def find_spec(self, name: str, target: object = None) -> importlib.machinery.ModuleSpec | None:
        del target
        return importlib.util.spec_from_loader(name, None, origin="vr-table")


@pytest.mark.parametrize(
    ("entry", "first", "origin"),
    [
        pytest.param("vr-hooked-entry", False, "vr-table", id="a-hook-keyed-on-an-entrys-text"),
        pytest.param("native.zip", True, "vr-table", id="a-hook-asked-before-zipimport"),
        pytest.param("native.zip", False, "native.zip/vr_hk.py", id="zipimports-hook-control"),
    ],
)
def test_an_entry_no_held_finder_takes_is_asked_of_each_hook_in_the_import_systems_order(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    first: bool,
    origin: str,
) -> None:
    """A new worker asks `sys.path_hooks` in order for a search path entry: a hook keyed on an
    entry's text, which names no directory, takes it after Python's own hooks refuse it, and a
    hook before zipimport's takes an archive first; else zipimport's takes the archive."""
    monkeypatch.chdir(tmp_path)
    with zipfile.ZipFile(tmp_path / "native.zip", "w") as opened:
        opened.writestr("vr_hk.py", b"VALUE = 1\n")
    asked = list[tuple[str, object]]()

    def hook(path: str) -> _TextEntryFinder:
        if path != entry:
            raise ImportError(path)
        return _TextEntryFinder()

    hooks = [hook, *sys.path_hooks] if first else [*sys.path_hooks, hook]
    monkeypatch.setattr(sys, "path_hooks", hooks)
    reads = restored_load.Overlay(
        restored_records.RecordsBackend({}, path_walk),
        path_walk,
        restored_archive,
        asked=lambda consult, held, _name, _search: asked.append((consult, held)),
    )

    found = reads.entry_spec(entry, "vr_hk", None)

    assert found is not None
    assert found.origin == origin
    assert (("path hook", hook) in asked) is (origin == "vr-table")


@pytest.mark.parametrize("observing", [False, True])
def test_an_overlay_takes_no_monitoring_tool(mocker: "MockerFixture", observing: bool) -> None:
    ids = mocker.spy(sys.monitoring, "use_tool_id")
    reads = _helper_overlay({}, (lambda _op, _path, _answer: None) if observing else None)
    previous = vars(importlib.machinery.PathFinder)["_path_importer_cache"]
    reads.install(importlib.machinery.PathFinder)
    try:
        assert ids.call_count == 0
    finally:
        reads.close()
    assert vars(importlib.machinery.PathFinder)["_path_importer_cache"] is previous


def test_an_unobserved_overlay_wraps_no_import_once_pkgutil_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pkgutil", pkgutil)
    original = vars(restored_load._bootstrap)["_find_and_load_unlocked"]
    reads = _helper_overlay({})
    reads.install(importlib.machinery.PathFinder)
    try:
        assert vars(restored_load._bootstrap)["_find_and_load_unlocked"] is original
        assert pkgutil.extend_path == reads.extend_path
    finally:
        reads.close()
    assert vars(restored_load._bootstrap)["_find_and_load_unlocked"] is original


@pytest.mark.parametrize("replaced", [False, True], ids=["own-wrapper", "replaced-since"])
def test_an_unobserved_overlay_unwraps_the_import_as_soon_as_pkgutil_is_patched(
    monkeypatch: pytest.MonkeyPatch, replaced: bool
) -> None:
    monkeypatch.delitem(sys.modules, "pkgutil")
    original = vars(restored_load._bootstrap)["_find_and_load_unlocked"]
    reads = _helper_overlay({})
    reads.install(importlib.machinery.PathFinder)
    try:
        wrapper = vars(restored_load._bootstrap)["_find_and_load_unlocked"]
        assert wrapper is not original
        if replaced:
            replacement = functools.partial(original)
            vars(restored_load._bootstrap)["_find_and_load_unlocked"] = replacement
            try:
                reads.close()
                assert vars(restored_load._bootstrap)["_find_and_load_unlocked"] is replacement
            finally:
                vars(restored_load._bootstrap)["_find_and_load_unlocked"] = original
            return
        loaded = importlib.import_module("pkgutil")
        assert vars(restored_load._bootstrap)["_find_and_load_unlocked"] is original
        assert loaded.extend_path == reads.extend_path
    finally:
        reads.close()
    assert vars(restored_load._bootstrap)["_find_and_load_unlocked"] is original


def test_a_borrowed_tool_keeps_its_owners_events_and_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "pkgutil")
    monitoring = sys.monitoring
    tool = next(i for i in range(6) if monitoring.get_tool(i) is None)
    code = restored_load._bootstrap._find_and_load_unlocked.__code__
    started = list[object]()

    def owner(code: object, _offset: int) -> None:
        started.append(code)

    monitoring.use_tool_id(tool, "owner")
    try:
        monitoring.register_callback(tool, monitoring.events.PY_START, owner)
        monitoring.set_local_events(tool, code, monitoring.events.PY_START)
        reads = _helper_overlay({})
        reads.install(importlib.machinery.PathFinder, tool)
        try:
            assert monitoring.get_local_events(tool, code) == (
                monitoring.events.PY_START | monitoring.events.PY_RETURN
            )
        finally:
            reads.close()

        assert monitoring.get_tool(tool) == "owner"
        assert monitoring.get_local_events(tool, code) == monitoring.events.PY_START
        assert monitoring.get_events(tool) == monitoring.events.NO_EVENTS
        assert monitoring.register_callback(tool, monitoring.events.PY_START, None) is owner
        assert monitoring.register_callback(tool, monitoring.events.PY_RETURN, None) is None
    finally:
        monitoring.set_local_events(tool, code, monitoring.events.NO_EVENTS)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)


def _helper_directory_importer(root: pathlib.Path, form: str, left: str) -> object:
    """The class and path of the importer `pkgutil.get_importer` gives for the directory
    `root`/entry: in the run (`form` "ran"), where the run's writes made the directory with a
    module in it (`left` "made") or removed it (`left` "removed"), and a new worker holds no
    finder for it; and in a child whose overlay over those writes is installed (`form` "child"),
    where the directory did not stand before the run, or stood with Python's filesystem finder
    held for it."""
    root.mkdir()
    entry = root / "entry"
    records: dict[str, str] = {}
    if left == "made" and form == "ran":
        entry.mkdir()
        (entry / "rr_made.py").write_bytes(b"")
    if left == "made" and form == "child":
        records = {
            str(entry): restored_records.record(0o040755),
            str(entry / "rr_made.py"): _helper_file(root / "objects", b""),
        }
    if left == "removed" and form == "child":
        entry.mkdir()
        pkgutil.get_importer(str(entry))
        records = {str(entry): restored_records.record(0)}
    if form == "ran":
        importer = pkgutil.get_importer(str(entry))
    else:
        with _helper_installed(_helper_overlay(records)):
            importer = pkgutil.get_importer(str(entry))
    path = getattr(importer, "path", None)
    return type(importer).__name__, None if path is None else str(path).replace(str(root), "<root>")


@pytest.mark.parametrize(
    ("left", "expected"),
    [
        pytest.param("made", ("FileFinder", "<root>/entry"), id="a-directory-the-writes-make"),
        pytest.param(
            "removed", ("NoneType", None), id="a-held-finders-directory-the-writes-remove"
        ),
    ],
)
def test_pkgutils_importer_of_a_directory_follows_the_runs_writes_in_a_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, left: str, expected: object
) -> None:
    """In a child whose overlay is installed, `pkgutil.get_importer` of a directory the run's
    writes make gives Python's filesystem finder of it, and of a directory they remove, whose
    filesystem finder is held, gives none, as the run's new worker does. (`pkgutil`'s listing of a
    plain directory reads the disk as it stood: the accepted file-read case.)"""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    predicted = _helper_directory_importer(tmp_path / "child", "child", left)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    ran = _helper_directory_importer(tmp_path / "ran", "ran", left)

    assert ran == expected
    assert predicted == ran
