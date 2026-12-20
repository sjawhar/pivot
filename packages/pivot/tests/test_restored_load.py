"""Restored source imports offer the source that the same file's ordinary import offers."""

import contextlib
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import pkgutil
import py_compile
import sys
import zipfile
import zipimport
from typing import TYPE_CHECKING, cast, final, override

import pytest

from pivot import config, restored_archive, restored_load, view_finder
from pivot import types as pivot_types
from pivot.storage import listing, lock, restore_record, workspace

if TYPE_CHECKING:
    import types

    from pytest_mock import MockerFixture


@final
class _SourceFinder(importlib.abc.MetaPathFinder):
    def __init__(self, name: str, path: pathlib.Path, source: bytes) -> None:
        self.name = name
        self.path = path
        self.source = source

    @override
    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: "types.ModuleType | None" = None,
    ) -> "importlib.machinery.ModuleSpec | None":
        if fullname != self.name:
            return None
        return restored_load.spec(fullname, str(self.path), restored_load.payload(self.source))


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


def test_a_copied_view_keeps_only_its_final_changed_entries(tmp_path: pathlib.Path) -> None:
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
    kept = copied.changed_entries()

    view.remove([link / "value.py"])

    assert kept == workspace.ChangedEntries((), ((directory / "value.py", second),))
    assert copied.changed_entries() == kept
    assert view.changed_entries() == workspace.ChangedEntries((directory / "value.py",), ())
    assert kept.restored[0][1].checkouts[""].target == tmp_path / "object"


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
        "restored": restored_load.payload(b"VALUE = 'restored'\n"),
        "removed": restored_load.REMOVED,
    }
    records = {} if state == "kept" else {str(target): marker[state]}
    overlay = restored_load.Overlay(restored_load.RecordsBackend(records))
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

    assert changed.records == {str(package / "sub"): restored_load.record(0o040755)}
    assert changed.fds == ()


@pytest.mark.parametrize("suffix", [".custom", ".py"])
def test_a_changed_file_keeps_the_filesystem_finders_suffix_table(
    tmp_path: pathlib.Path, suffix: str
) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.custom").write_text("VALUE = 'custom'\n")
    overlay = restored_load.Overlay(
        restored_load.RecordsBackend(
            {str(package / "__init__.py"): restored_load.payload(b"VALUE = 'restored'\n")}
        )
    )
    finder = importlib.machinery.FileFinder(
        str(tmp_path), (importlib.machinery.SourceFileLoader, [suffix])
    )

    found = overlay.entry_spec(str(tmp_path), "pkg", finder)

    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    expected = "custom" if suffix == ".custom" else "restored"
    assert expected == module.VALUE


def test_a_scratch_extension_location_failure_is_named_once(
    tmp_path: pathlib.Path, mocker: "MockerFixture", capsys: pytest.CaptureFixture[str]
) -> None:
    error = ImportError(
        "/proc/self/fd/5: failed to map segment from shared object: Operation not permitted"
    )
    mocker.patch("_imp.create_dynamic", autospec=True, side_effect=error)
    mocker.patch.object(restored_load, "_extension_limit_named", False)
    for name in ("first", "second"):
        found = restored_load.spec(
            name, str(tmp_path / f"{name}.so"), restored_load.extension_payload("/proc/self/fd/5")
        )
        with pytest.raises(ImportError) as caught:
            importlib.util.module_from_spec(found)
        assert caught.value is error

    message = capsys.readouterr().err
    assert message.count("Pivot prediction platform limit:") == 1
    assert "the run loads it from the workspace instead" in message


def test_a_broken_extension_is_not_named_as_a_scratch_location_limit(
    tmp_path: pathlib.Path, mocker: "MockerFixture", capsys: pytest.CaptureFixture[str]
) -> None:
    error = ImportError("dynamic module does not define module export function (PyInit_broken)")
    mocker.patch("_imp.create_dynamic", autospec=True, side_effect=error)
    found = restored_load.spec(
        "broken", str(tmp_path / "broken.so"), restored_load.extension_payload("/proc/self/fd/5")
    )

    with pytest.raises(ImportError) as caught:
        importlib.util.module_from_spec(found)

    assert caught.value is error
    assert capsys.readouterr().err == ""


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


@pytest.mark.parametrize("form", ["source", "bytecode", "archive", "restored-archive"])
def test_pkgutil_keeps_its_real_loader_when_its_path_extension_is_overlaid(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    module_file = tmp_path / "pkgutil.py"
    module_file.write_text("def extend_path(path, name):\n    return ['disk']\n")
    entry = tmp_path
    expected_loader = importlib.machinery.SourceFileLoader
    if form == "bytecode":
        py_compile.compile(
            str(module_file), cfile=str(module_file.with_suffix(".pyc")), doraise=True
        )
        module_file.unlink()
        expected_loader = importlib.machinery.SourcelessFileLoader
    elif form in ("archive", "restored-archive"):
        entry = tmp_path / "modules.zip"
        with zipfile.ZipFile(entry, "w") as archive:
            archive.write(module_file, "pkgutil.py")
        module_file.unlink()
    records = dict[str, str]()
    if form == "restored-archive":
        records[str(entry)] = restored_load.record(
            0o100444, restored_load.payload(entry.read_bytes())
        )
        entry.unlink()
    monkeypatch.syspath_prepend(str(entry))
    monkeypatch.delitem(sys.modules, "pkgutil", raising=False)
    reads = restored_load.Overlay(
        restored_load.RecordsBackend(records), archive_spec=restored_archive.spec
    )
    reads.install(importlib.machinery.PathFinder)
    try:
        loaded = importlib.import_module("pkgutil")
        assert loaded.extend_path([], "missing_package") == []
        if form == "archive":
            assert type(loaded.__loader__) is zipimport.zipimporter
        elif form == "restored-archive":
            assert type(loaded.__loader__) is restored_archive.Loader
        else:
            assert type(loaded.__loader__) is expected_loader
    finally:
        reads.close()
        monkeypatch.delitem(sys.modules, "pkgutil", raising=False)


@pytest.mark.parametrize(
    "mode", [config.CheckoutMode.COPY, config.CheckoutMode.HARDLINK, config.CheckoutMode.SYMLINK]
)
def test_parent_and_child_follow_the_same_restored_checkout_and_alias(
    tmp_path: pathlib.Path, mode: config.CheckoutMode
) -> None:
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
    parent = view_finder.overlay(stores)
    with contextlib.ExitStack() as scratch:
        held = view_finder.overlay_records(stores, scratch)
        child = restored_load.Overlay(restored_load.RecordsBackend(held.records))
        assert child.realpath(str(placed)) == parent.realpath(str(placed))
        assert child.is_file(str(placed)) == parent.is_file(str(placed))
        assert child.read_bytes(str(placed)) == parent.read_bytes(str(placed)) == b"VALUE = 1\n"
        assert child.realpath(str(object_file)) == parent.realpath(str(object_file))


@pytest.mark.parametrize("fail", ["exhausted", "registration"])
def test_a_failed_observer_install_restores_the_importer_and_preserves_the_error(
    mocker: "MockerFixture", fail: str
) -> None:
    previous = vars(importlib.machinery.PathFinder)["_path_importer_cache"]
    reads = restored_load.Overlay(
        restored_load.RecordsBackend({}), observe=lambda _op, _path, _answer: None
    )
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
        assert str(caught.value) == "every sys.monitoring tool id is in use"


@pytest.mark.parametrize("standing", [False, True], ids=["projected-tree", "standing-tree"])
def test_parent_and_child_follow_the_same_whole_directory_checkout(
    tmp_path: pathlib.Path, standing: bool
) -> None:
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
    parent = view_finder.overlay(stores)
    with contextlib.ExitStack() as scratch:
        held = view_finder.overlay_records(stores, scratch)
        child = restored_load.Overlay(restored_load.RecordsBackend(held.records))
        for path in (root, root / "empty", target, target / "empty"):
            assert child.realpath(str(path)) == parent.realpath(str(path))
            assert child.is_dir(str(path)) == parent.is_dir(str(path))
            assert sorted(child.listdir(str(path))) == sorted(parent.listdir(str(path)))
        for path in (root / "values.py", target / "values.py"):
            assert child.realpath(str(path)) == parent.realpath(str(path))
            assert child.read_bytes(str(path)) == parent.read_bytes(str(path)) == b"VALUE = 1\n"


@pytest.mark.parametrize("installed", [False, True], ids=["parent", "child"])
def test_an_unchanged_archive_keeps_native_lookup_and_observes_its_actual_table_and_bytes(
    tmp_path: pathlib.Path, installed: bool
) -> None:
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
        assert (
            "archive-directory",
            repr((str(archive), str(archive))),
            tuple(sorted(table.items())),
        ) in observed
        if installed:
            loaded = importlib.util.module_from_spec(found)
            native.exec_module(loaded)
            assert loaded.VALUE == 1
            assert (
                "archive-member",
                repr((str(archive), table["observed_archive.py"])),
                source,
            ) in observed
    finally:
        reads.close()


def test_a_native_archive_member_failure_keeps_the_consumed_table_entry(
    tmp_path: pathlib.Path,
) -> None:
    archive = tmp_path / "native.zip"
    with zipfile.ZipFile(archive, "w") as opened:
        opened.writestr("observed_archive.py", b"VALUE = 1\n")
    native = zipimport.zipimporter(str(archive))
    toc = cast("dict[str, restored_archive.TocEntry]", vars(type(native))["_get_files"](native))[
        "observed_archive.py"
    ]
    archive.write_bytes(b"not a local header" + bytes(32))
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    reads.install(importlib.machinery.PathFinder)
    try:
        with pytest.raises(zipimport.ZipImportError):
            native.get_code("observed_archive")
        assert (
            "archive-member",
            repr((str(archive), toc)),
            ("error", "ZipImportError", None),
        ) in observed
    finally:
        reads.close()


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
        restored_load.REMOVED
        if state == "removed"
        else restored_load.record(0o100444, restored_load.payload(replacement.read_bytes()))
    )
    reads = restored_load.Overlay(
        restored_load.RecordsBackend({str(archive): marker}),
        archive_spec=restored_archive.spec,
    )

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
    expected = tuple(sorted(table.items()))
    observed = list[tuple[str, str, object]]()
    reads = view_finder.overlay(None, lambda op, path, answer: observed.append((op, path, answer)))
    reads.install(importlib.machinery.PathFinder)
    try:
        vars(type(native))["_get_files"](native)
        table.clear()
        vars(type(native))["_get_files"](native)
        key = repr((str(archive), str(archive)))
        assert ("archive-directory", key, expected) in observed
        assert ("archive-directory", key, ()) in observed
    finally:
        reads.close()


def test_an_overlay_that_observes_nothing_takes_no_monitoring_tool(
    mocker: "MockerFixture",
) -> None:
    ids = mocker.spy(sys.monitoring, "use_tool_id")
    reads = restored_load.Overlay(restored_load.RecordsBackend({}))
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
    reads = restored_load.Overlay(restored_load.RecordsBackend({}))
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
    reads = restored_load.Overlay(restored_load.RecordsBackend({}))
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
        reads = restored_load.Overlay(restored_load.RecordsBackend({}))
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
