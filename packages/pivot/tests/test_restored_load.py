"""The shared import lookup of predictions (`restored_load.Overlay`) over a child's records of the
run's earlier writes (`restored_records`) and over the parent's view (`view_finder`): restored
modules run as the same files' ordinary imports run, the child and the parent read one answer
for each path, and the facts a lookup reads are the ones its run reads."""

import ast
import contextlib
import functools
import importlib
import importlib.abc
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
from typing import TYPE_CHECKING, cast, final, override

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

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pytest_mock import MockerFixture

_EXTENSION = importlib.machinery.EXTENSION_SUFFIXES[0]


def _helper_overlay(
    records: "Mapping[str, str]", observe: "Callable[[str, str, object], None] | None" = None
) -> restored_load.Overlay:
    """A child's overlay over `records`."""
    return restored_load.Overlay(
        restored_records.RecordsBackend(records),
        path_walk.resolve_path,
        restored_archive,
        observe=observe,
    )


class _Facts(dict[tuple[str, str], object]):
    """The first answer of each fact a lookup records, by its kind and key."""

    def __call__(self, op: str, path: str, answer: object) -> None:
        self.setdefault((op, path), answer)


def _helper_file(data: bytes) -> str:
    """The record of a read-only file a restore leaves holding `data`."""
    return restored_records.record(
        0o100444, restored_records.bytes_payload(xxhash.xxh64(data).hexdigest(), data)
    )


def _helper_object(cache_dir: pathlib.Path, data: bytes) -> str:
    """Put an object holding `data` in the cache at `cache_dir`; its key."""
    key = xxhash.xxh64(data).hexdigest()
    held = cache.get_cache_path(cache_dir, key)
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_bytes(data)
    return key


def _helper_restored_file(key: str, size: int) -> restore_record.Restored:
    return restore_record.Restored(pivot_types.FileHash(hash=key, isexec=False), None, size=size)


@final
class _SourceFinder(importlib.abc.MetaPathFinder):
    def __init__(self, name: str, path: pathlib.Path, source: bytes) -> None:
        self.name = name
        self.path = path
        self.backend = restored_records.RecordsBackend({str(path): _helper_file(source)})

    @override
    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: "types.ModuleType | None" = None,
    ) -> "importlib.machinery.ModuleSpec | None":
        if fullname != self.name:
            return None
        return restored_load.spec(fullname, str(self.path), self.backend, str(self.path))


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
    if form == "disk":
        path.write_bytes(_SOURCE)
        monkeypatch.syspath_prepend(str(tmp_path))
    else:
        monkeypatch.setattr(sys, "meta_path", [_SourceFinder(name, path, _SOURCE), *sys.meta_path])
    monkeypatch.delitem(sys.modules, name, raising=False)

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
    if form == "disk":
        path.write_bytes(source)
        monkeypatch.syspath_prepend(str(tmp_path))
    else:
        monkeypatch.setattr(sys, "meta_path", [_SourceFinder(name, path, source), *sys.meta_path])
    monkeypatch.delitem(sys.modules, name, raising=False)

    with pytest.raises(SyntaxError) as caught:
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
        "restored": _helper_file(b"VALUE = 'restored'\n"),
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
    published = lock.ForeseenStores.apart(tmp_path / "cache")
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
    stores = lock.ForeseenStores.apart(tmp_path / "cache", view=view)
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
    stores = lock.ForeseenStores.apart(tmp_path / "cache", view=view)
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


def _helper_download(
    tmp_path: pathlib.Path, name: str, data: bytes
) -> tuple[pathlib.Path, lock.ForeseenStores]:
    """A view restoring `<tmp_path>/proj/<name>` from an object of `data` that only a download
    of the run publishes, with the stores the prediction reads it through."""
    key = xxhash.xxh64(data).hexdigest()
    published = cache.Published(tmp_path / "cache", read_object=lambda _key: data)
    published.add_row([key], {})
    placed = tmp_path / "proj" / name
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(data)))
    return placed, lock.ForeseenStores(published, view)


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
            lock.ForeseenStores.apart(tmp_path / "cache", view=view), scratch
        ).records
        child = _helper_overlay(records)

        assert len(records[str(placed)]) < 1024, len(records[str(placed)])
        assert child.read_bytes(str(placed)) == data


@pytest.mark.parametrize(
    ("name", "entries"),
    [
        pytest.param("gen_mod.py", (), id="a-module-file"),
        pytest.param("gen_pkg.pkg", (), id="a-pkg-file"),
        pytest.param("lib.whl", ("lib.whl",), id="an-archive-at-a-search-path-entry"),
        pytest.param("lib.whl", ("lib.whl/inner",), id="an-archive-above-a-search-path-entry"),
    ],
)
def test_a_file_an_import_reads_that_only_a_download_publishes_sends_its_bytes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str, entries: tuple[str, ...]
) -> None:
    """The cache lacks the object, which a download of the run publishes: the record of a file
    the child's imports can read, a module, a `.pkg` file or an archive at or above a search
    path entry, carries its bytes."""
    data = b"VALUE = 1\n"
    placed, stores = _helper_download(tmp_path, name, data)
    for entry in entries:
        monkeypatch.syspath_prepend(str(placed.parent / entry))

    with contextlib.ExitStack() as scratch:
        child = restored_records.RecordsBackend(
            view_finder.overlay_records(stores, scratch).records
        )

        assert child.digest(str(placed)) == xxhash.xxh64(data).hexdigest()
        assert child.read_bytes(str(placed)) == data


def test_a_data_file_only_a_download_publishes_sends_its_digest_alone(
    tmp_path: pathlib.Path,
) -> None:
    """The cache lacks the object of a restored `table.csv`, which a download of the run
    publishes: its record names the object alone, whose bytes no import of the child reads."""
    data = b"a,b\n1,2\n"
    placed, stores = _helper_download(tmp_path, "table.csv", data)

    with contextlib.ExitStack() as scratch:
        child = restored_records.RecordsBackend(
            view_finder.overlay_records(stores, scratch).records
        )

        assert child.digest(str(placed)) == xxhash.xxh64(data).hexdigest()
        with pytest.raises(OSError, match="could not read"):
            child.read_bytes(str(placed))


_CARRIED = b"VALUE = 'carried'\n" * 64
_CARRIED_DIGEST = xxhash.xxh64(_CARRIED).hexdigest()
_OTHER = b"VALUE = 'other'\n" * 64


@pytest.mark.parametrize(
    ("again", "started"),
    [
        pytest.param(
            restored_records.bytes_payload(_CARRIED_DIGEST, _CARRIED), 1, id="the-same-records"
        ),
        pytest.param(
            restored_records.bytes_payload(xxhash.xxh64(_OTHER).hexdigest(), _OTHER),
            2,
            id="another-object",
        ),
        pytest.param(
            restored_records.digest_payload(_CARRIED_DIGEST), 2, id="the-same-object-not-carried"
        ),
    ],
)
def test_a_kept_confirmation_is_keyed_by_a_carried_files_digest_not_its_bytes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    again: str,
    started: int,
) -> None:
    """The records given an interpreter that confirms `vr_kept` carry the bytes of `gen_mod.py`,
    a module only a download of the run publishes. The kept confirmation's key names that
    object by its digest, without its bytes; the same records reuse it, and a record of another
    object, or of the same one without its bytes, starts an interpreter again."""
    root = tmp_path.resolve()
    (root / "disk").mkdir()
    (root / "disk" / "vr_kept.py").write_text("VALUE = 1\n")
    placed = str(root / "proj" / "gen_mod.py")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [str(root / "disk"), *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    spawned = mocker.spy(subprocess, "run")
    carried = restored_records.bytes_payload(_CARRIED_DIGEST, _CARRIED)

    first, failure = loaded_source._confirm(
        ["vr_kept"], {placed: restored_records.record(0o100444, carried)}, ()
    )
    assert failure is None
    keys = repr(list(loaded_source._confirmed))
    second, failure = loaded_source._confirm(
        ["vr_kept"], {placed: restored_records.record(0o100444, again)}, ()
    )

    assert failure is None
    assert first == second == {"vr_kept": (("file", str(root / "disk" / "vr_kept.py")), False)}
    assert _CARRIED_DIGEST in keys and _CARRIED.hex() not in keys, (
        "the key names the carried file by its digest, without its bytes"
    )
    assert spawned.call_count == started


@pytest.mark.parametrize(
    "suffix",
    [pytest.param(_EXTENSION, id="an-extension-module"), pytest.param(".py", id="a-source-file")],
)
def test_a_restored_module_file_is_recorded_alike_by_the_parent_and_the_child(
    tmp_path: pathlib.Path, suffix: str
) -> None:
    """A restored module file the child locates, an extension module (which the child creates
    from its private copy) as a source file: the parent and the child record its bytes as one
    answer, its object's digest."""
    data = b"\x7fELF not a real extension, never loaded by a lookup\n"
    key = _helper_object(tmp_path / "cache", data)
    project = tmp_path / "proj"
    placed = project / f"fastmod{suffix}"
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(data)))
    stores = lock.ForeseenStores.apart(tmp_path / "cache", view=view)
    parent, child = _Facts(), _Facts()

    view_finder.path_spec("fastmod", [str(project)], stores, observe=parent)
    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(stores, scratch).records
        found = _helper_overlay(records, child).path_spec("fastmod", [str(project)])

    assert found is not None and found.origin == str(placed), found
    assert parent["bytes", str(placed)] == child["bytes", str(placed)] == key, (parent, child)


@pytest.mark.parametrize(
    "suffix",
    [pytest.param(_EXTENSION, id="an-extension-module"), pytest.param(".py", id="a-source-file")],
)
def test_a_restored_module_file_an_editable_install_maps_is_recorded_alike_by_parent_and_child(
    tmp_path: pathlib.Path, suffix: str
) -> None:
    """setuptools' editable finder maps `fastmod` to `proj/fastmod`, where a restore leaves a
    module file, an extension module (which the child creates from its private copy) as a
    source file: through the editable lookup (`Overlay.editable_spec`), the parent and the
    child record its bytes as one answer, its object's digest."""
    data = b"\x7fELF not a real extension, never loaded by a lookup\n"
    key = _helper_object(tmp_path / "cache", data)
    project = tmp_path / "proj"
    placed = project / f"fastmod{suffix}"
    view = workspace.Foreseen.empty()
    view.restore(placed, _helper_restored_file(key, len(data)))
    stores = lock.ForeseenStores.apart(tmp_path / "cache", view=view)
    mapping = {"fastmod": str(project / "fastmod")}
    parent, child = _Facts(), _Facts()

    found = [view_finder.overlay(stores, parent).editable_spec(mapping, "fastmod")]
    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(stores, scratch).records
        found.append(_helper_overlay(records, child).editable_spec(mapping, "fastmod"))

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
        backend = restored_records.RecordsBackend(
            {
                origin: restored_records.record(
                    0o100555, restored_records.extension_payload("0" * 16, "/proc/self/fd/5")
                )
            }
        )
        found = restored_load.spec(name, origin, backend, origin)
        with pytest.raises(ImportError) as caught:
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
    backend = restored_records.RecordsBackend(
        {
            origin: restored_records.record(
                0o100555, restored_records.extension_payload("0" * 16, "/proc/self/fd/5")
            )
        }
    )
    found = restored_load.spec("broken", origin, backend, origin)

    with pytest.raises(ImportError) as caught:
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
    stdin = "\0".join(["1", "vr_px.sub", *restored_records.fields(records), str(root / "a")])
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


def test_a_path_on_the_way_to_a_restore_past_an_unsearchable_directory_reads_alike(
    tmp_path: pathlib.Path,
) -> None:
    """A restore leaves `locked/inner/mod.py`, where `locked` stands on the disk unsearchable, so
    the disk's lookup of `locked/inner` meets EACCES: the child reads `inner` as the directory
    the restore makes on its way, as the parent's view reads it."""
    locked = tmp_path.resolve() / "locked"
    locked.mkdir()
    inner = locked / "inner"
    data = b"VALUE = 1\n"
    key = _helper_object(tmp_path / "cache", data)
    view = workspace.Foreseen.empty()
    view.restore(inner / "mod.py", _helper_restored_file(key, len(data)))
    stores = lock.ForeseenStores.apart(tmp_path / "cache", view=view)
    with contextlib.ExitStack() as scratch:
        child = _helper_overlay(view_finder.overlay_records(stores, scratch).records)
        locked.chmod(0o600)
        try:
            answers = {
                side: (reads.is_dir(str(inner)), reads.is_file(str(inner / "mod.py")))
                for side, reads in (("parent", view_finder.overlay(stores)), ("child", child))
            }
        finally:
            locked.chmod(0o700)

    assert answers["child"] == answers["parent"], answers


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
    stores = lock.ForeseenStores.apart(tmp_path / "cache", view=view)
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
        records[str(entry)] = _helper_file(entry.read_bytes())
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
    stores = lock.ForeseenStores.apart(cache_root, view=view)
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
    stores = lock.ForeseenStores.apart(cache_root, view=view)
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
    stores = lock.ForeseenStores.apart(cache_root, view=view)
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
        restored_records.RecordsBackend({"/vr/value.py": value})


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
        restored_records.record(0) if state == "removed" else _helper_file(replacement.read_bytes())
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
