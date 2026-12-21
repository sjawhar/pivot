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
import os
import pathlib
import pkgutil
import py_compile
import subprocess
import sys
import types
import zipfile
import zipimport
from typing import TYPE_CHECKING, cast, override

import pytest
import xxhash

from pivot import (
    config,
    fingerprint,
    import_origin,
    loaded_source,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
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
        view_finder.asked(changes.objects) as ask,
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
        with view_finder.asked(changes.objects) as ask:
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
        with view_finder.asked(changes.objects) as ask:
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
        view_finder.asked(view_finder.ObjectBytes(published, frozenset({key})))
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


@pytest.mark.parametrize(
    ("message", "limited"),
    [
        pytest.param(
            "/proc/self/fd/5: failed to map segment from shared object: Operation not permitted",
            True,
            id="the-scratch-copy-refused",
        ),
        pytest.param(
            "dynamic module does not define module export function (PyInit__native)",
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
    limited: bool,
) -> None:
    """`import_origin.report_worker_origins`, made in this process, for `vr_px.sub`: it imports
    `vr_px`, whose `__init__` imports the restored extension `vr_px._native`, created from its
    private copy. Where the platform refuses that copy, the report names the limit whatever the
    origin it reports, so the parent names it whatever the interpreter's exit status
    (`restored_load.named_limit`); a broken extension names none."""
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
    stdin = "\0".join(["1", "vr_px.sub", *restored_records.fields(records, None), str(root / "a")])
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
    read_fd, write_fd = os.pipe()
    try:
        import_origin.report_worker_origins(
            write_fd, restored_load, restored_records, path_walk, restored_archive
        )
    finally:
        for name in ("vr_px", "vr_px._native", "vr_px.sub"):
            sys.modules.pop(name, None)
    with os.fdopen(read_fd) as report:
        envelope = cast("dict[str, object]", ast.literal_eval(report.read()))

    origin = cast("dict[str, tuple[tuple[str, ...], bool]]", envelope["origins"])["vr_px.sub"][0]
    assert origin[0] == "unknown", origin
    named = restored_load.named_limit(envelope, b"")
    assert (named is not None) is limited, envelope
    if limited:
        assert named is not None and named.startswith(restored_load.PLATFORM_LIMIT_PREFIX)


def test_the_confirming_interpreter_reports_a_disk_read_by_its_hash_the_parent_reads_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`import_origin.report_worker_origins`, made in this process, imports `vr_hashed`, whose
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
    stdin = "\0".join(["1", "vr_hashed.sub", *restored_records.fields({}, None), str(root / "a")])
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
    read_fd, write_fd = os.pipe()
    try:
        import_origin.report_worker_origins(
            write_fd, restored_load, restored_records, path_walk, restored_archive
        )
    finally:
        for name in ("vr_hashed", "vr_hashed.sub"):
            sys.modules.pop(name, None)
    with os.fdopen(read_fd) as report:
        envelope = cast("dict[str, object]", ast.literal_eval(report.read()))
    observed = cast("tuple[tuple[str, str, object], ...]", envelope["observed"])

    assert ("bytes", str(init), restored_load.read_answer(init.read_bytes())) in observed
    assert not any(isinstance(answer, bytes) for _op, _key, answer in observed), observed
    answers, changed = loaded_source._disk_bytes(observed, None)
    assert ("bytes", str(init), init.read_bytes()) in answers
    assert changed == ()
    init.write_bytes(b"VALUE = 2\n" * 64)
    assert loaded_source._disk_bytes(observed, None)[1] == (("bytes", str(init)),)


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
        pytest.param({"origins": {}}, b"exit\n", None, id="none"),
    ],
)
def test_one_parser_names_a_childs_platform_limit(
    envelope: "dict[str, object] | None", stderr: bytes, named: str | None
) -> None:
    assert restored_load.named_limit(envelope, stderr) == named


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


@pytest.mark.parametrize("fail", ["exhausted", "registration"])
def test_a_failed_observer_install_restores_the_importer_and_preserves_the_error(
    mocker: "MockerFixture", fail: str
) -> None:
    previous = vars(importlib.machinery.PathFinder)["_path_importer_cache"]
    reads = _helper_overlay({}, lambda _op, _path, _answer: None)
    error = RuntimeError("registration refused")
    if fail == "exhausted":
        mocker.patch.object(sys.monitoring, "get_tool", return_value="in use")
    else:
        mocker.patch.object(sys.monitoring, "register_callback", side_effect=error)

    with pytest.raises(RuntimeError) as caught:
        reads.install(importlib.machinery.PathFinder)

    assert vars(importlib.machinery.PathFinder)["_path_importer_cache"] is previous
    assert reads._tool is None
    if fail == "registration":
        assert caught.value is error
    else:
        assert "tool id" in str(caught.value), caught.value


@pytest.mark.parametrize("installed", [False, True], ids=["parent", "child"])
def test_an_unchanged_archive_keeps_native_lookup_and_observes_its_actual_table_and_bytes(
    tmp_path: pathlib.Path, installed: bool
) -> None:
    """zipimport's own finder of an archive no write changes answers; the overlay records the
    table it lists, each entry without the path it joins to the archive's name, and, once
    installed, the member bytes its loader reads, each asked again with the same answer."""
    archive = tmp_path / "native.zip"
    source = b"VALUE = 1\n"
    with zipfile.ZipFile(archive, "w") as opened:
        opened.writestr("observed_archive.py", source)
    native = zipimport.zipimporter(str(archive))
    table = cast("dict[str, restored_archive.TocEntry]", vars(type(native))["_get_files"](native))
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    if installed:
        reads.install(importlib.machinery.PathFinder)
    try:
        found = reads.entry_spec(str(archive), "observed_archive", native)
        assert found is not None and found.loader is native
        expected = tuple(sorted((name, entry[1:]) for name, entry in table.items()))
        assert ("archive-directory", str(archive), expected) in observed
        if installed:
            loaded = importlib.util.module_from_spec(found)
            native.exec_module(loaded)
            assert loaded.VALUE == 1
            members = [key for op, key, answer in observed if op == "archive-member"]
            assert {answer for op, _key, answer in observed if op == "archive-member"} == {source}
            assert view_finder.overlay(None).fact("archive-member", members[0]) == source
        assert view_finder.overlay(None).fact("archive-directory", str(archive)) == expected
    finally:
        reads.close()


def test_a_native_archive_member_failure_keeps_the_consumed_table_entry(
    tmp_path: pathlib.Path,
) -> None:
    """zipimport reads a member through the table entry it holds; the archive's bytes changed
    since. The overlay records that read's failure, and asking the read again at the same entry
    fails alike."""
    archive = tmp_path / "native.zip"
    with zipfile.ZipFile(archive, "w") as opened:
        opened.writestr("observed_archive.py", b"VALUE = 1\n")
    native = zipimport.zipimporter(str(archive))
    vars(type(native))["_get_files"](native)
    archive.write_bytes(b"not a local header" + bytes(32))
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    reads.install(importlib.machinery.PathFinder)
    try:
        with pytest.raises(zipimport.ZipImportError):
            native.get_code("observed_archive")
    finally:
        reads.close()

    members = [(key, answer) for op, key, answer in observed if op == "archive-member"]
    assert [answer for _key, answer in members] == [("error", "ZipImportError", None)]
    assert view_finder.overlay(None).fact("archive-member", members[0][0]) == members[0][1]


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


def test_a_native_archive_table_observation_is_frozen_before_the_table_changes(
    tmp_path: pathlib.Path,
) -> None:
    archive = tmp_path / "native.zip"
    with zipfile.ZipFile(archive, "w") as opened:
        opened.writestr("observed_archive.py", b"VALUE = 1\n")
    native = zipimport.zipimporter(str(archive))
    table = cast("dict[str, restored_archive.TocEntry]", vars(type(native))["_get_files"](native))
    expected = tuple(sorted((name, entry[1:]) for name, entry in table.items()))
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    reads.install(importlib.machinery.PathFinder)
    try:
        vars(type(native))["_get_files"](native)
        table.clear()
        vars(type(native))["_get_files"](native)
        assert ("archive-directory", str(archive), expected) in observed
        assert ("archive-directory", str(archive), ()) in observed
    finally:
        reads.close()


def test_an_overlay_that_observes_nothing_takes_no_monitoring_tool(
    mocker: "MockerFixture",
) -> None:
    ids = mocker.spy(sys.monitoring, "use_tool_id")
    reads = _helper_overlay({})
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
