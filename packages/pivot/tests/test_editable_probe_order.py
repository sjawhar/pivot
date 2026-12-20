import contextlib
import importlib
import importlib.machinery
import pathlib
import pkgutil
import sys
from typing import cast

import pytest

from pivot import path_walk, restored_archive, restored_load, restored_records, types, view_finder
from pivot.storage import cache, lock, restore_record, workspace
from tests import editable_finders


@pytest.mark.parametrize(
    "form", ["unrecognised-first", "first-removed-second-present", "first-absent-second-restored"]
)
def test_each_editable_finder_keeps_its_own_answer_in_meta_path_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    first_file = tmp_path / "first" / "probe_order_mod.py"
    second_file = tmp_path / "second" / "probe_order_mod.py"
    for file in (first_file, second_file):
        file.parent.mkdir()
        file.write_text("VALUE = 1\n")
    first = editable_finders.install_setuptools(
        monkeypatch, "order_first", {"probe_order_mod": str(first_file.with_suffix(""))}
    )
    second = editable_finders.install_setuptools(
        monkeypatch, "order_second", {"probe_order_mod": str(second_file.with_suffix(""))}
    )
    if form == "unrecognised-first":
        monkeypatch.setattr(first._EditableFinder, "__module__", "vendored_order_finder")
        monkeypatch.setitem(sys.modules, "vendored_order_finder", first)
    monkeypatch.setattr(
        sys,
        "meta_path",
        [importlib.machinery.PathFinder, first._EditableFinder, second._EditableFinder],
    )
    view = workspace.Foreseen.empty()
    files = tmp_path / "cache" / "files"
    object_path = cache.get_cache_path(files, "0123456789abcdef")
    object_path.parent.mkdir(parents=True)
    object_path.write_bytes(b"VALUE = 2\n")
    if form == "first-absent-second-restored":
        first_file.unlink()
        second_file.unlink()
        view.restore(
            second_file,
            restore_record.Restored(
                types.FileHash(hash="0123456789abcdef", isexec=False), None, size=1
            ),
        )
    else:
        view.remove([second_file if form == "unrecognised-first" else first_file])
    path_finder = importlib.machinery.PathFinder
    monkeypatch.setattr(
        path_finder, "_path_importer_cache", vars(path_finder)["_path_importer_cache"]
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    for finder in (first._EditableFinder, second._EditableFinder):
        monkeypatch.setattr(finder, "find_spec", cast("object", vars(finder)["find_spec"]))
    with contextlib.ExitStack() as scratch:
        changes = view_finder.overlay_records(
            lock.ForeseenStores(cache.Published(files), view), scratch
        )
        overlay = restored_load.Overlay(
            restored_records.RecordsBackend(changes.records),
            path_walk.resolve_path,
            restored_archive,
        )
        try:
            overlay.install(path_finder)
            monkeypatch.setitem(sys.modules, "probe_order_mod", None)
            del sys.modules["probe_order_mod"]
            found = importlib.import_module("probe_order_mod")
        finally:
            overlay.close()

    value: object = found.VALUE
    assert found.__file__ == str(first_file if form == "unrecognised-first" else second_file)
    assert value == (2 if form == "first-absent-second-restored" else 1)
    if form == "first-absent-second-restored":
        assert str(second_file) in changes.records
