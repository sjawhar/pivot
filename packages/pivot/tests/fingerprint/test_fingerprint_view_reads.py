"""Each workspace read a stage's fingerprint makes goes through the view of its stage scope
(`fingerprint.stage_fingerprint_scope`): the disk for the run, or a prediction's view of the run's
earlier writes. A module a body import names is located through it (`view_finder.path_spec`,
`loaded_source.find_worker_spec`), a function's file is resolved through it
(`fingerprint._portable_path`), and each such read is kept with its answer
(`SourceEvidence.located`), so a memo of the fingerprint asks it again on the disk once the run's
writes ran (`SourceEvidence.reusable`) or through a prediction's view (`holds_through`); an
answer read through a prediction's view reaches no other stage's computation, no manifest-cache
or AST-hash row and no cache of the import system; and the run's pass memo of a read gives way to
the run's own later write (`run_writes.disk_written`)."""

import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import shutil
import sys
import zipfile
import zipimport
from typing import TYPE_CHECKING, override

import click.testing
import pytest
from tests import helpers
from tests.fingerprint import setuptools_editable

from pivot import (
    config,
    discovery,
    exceptions,
    fingerprint,
    import_origin,
    loaded_source,
    types,
    view_finder,
)
from pivot.executor import tracked_restore
from pivot.storage import (
    cache,
    listing,
    removal,
    restore_record,
    run_writes,
    stage_files,
    state,
    track,
    workspace,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_MODULE = "view_read_mod"
_FILE = restore_record.Restored(
    types.FileHash(hash="0123456789abcdef", isexec=False), None, size=10
)
_PACKAGE = restore_record.Restored(
    types.DirHash(hash="fedcba9876543210", size=10, nfiles=1),
    listing.DirListing(
        files=[
            types.DirManifestEntry(
                relpath="__init__.py", hash="aaaaaaaaaaaaaaaa", size=10, isexec=False
            )
        ],
        empty_dirs=[],
    ),
)


def _helper_stage() -> int:
    return 1


@pytest.fixture
def search(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A directory first on `sys.path`, which holds no module named `_MODULE` yet."""
    directory = tmp_path.resolve() / "search"
    directory.mkdir()
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.delitem(sys.modules, _MODULE, raising=False)
    return directory


@pytest.fixture
def link(tmp_path: pathlib.Path) -> pathlib.Path:
    """`data/x/helpers.py`, a link to `lib/helpers.py`, under the resolved `tmp_path`."""
    root = tmp_path.resolve()
    (root / "lib").mkdir()
    (root / "lib" / "helpers.py").write_text("def double(text):\n    return text + text\n")
    placed = root / "data" / "x" / "helpers.py"
    placed.parent.mkdir(parents=True)
    placed.symlink_to("../../lib/helpers.py")
    return placed


def _helper_removed(path: pathlib.Path) -> workspace.Foreseen:
    view = workspace.Foreseen.empty()
    view.remove([path])
    return view


@pytest.mark.parametrize(
    ("entry", "restored", "origin"),
    [
        pytest.param(f"{_MODULE}.py", _FILE, f"{_MODULE}.py", id="file"),
        pytest.param(_MODULE, _PACKAGE, f"{_MODULE}/__init__.py", id="package"),
    ],
)
def test_a_module_a_restore_leaves_is_located_through_the_view(
    search: pathlib.Path, entry: str, restored: restore_record.Restored, origin: str
) -> None:
    """A module file or package directory the run's restore leaves, absent on the disk, is the
    user module the finder locates through the view, for the walk and for a worker alike; the
    disk locates none."""
    view = workspace.Foreseen.empty()
    view.restore(search / entry, restored)

    spec = view_finder.path_spec(_MODULE, [str(search)], view)

    assert spec is not None and spec.origin == str(search / origin), spec
    assert fingerprint._is_user_module_name(_MODULE, view)
    assert not fingerprint._is_user_module_name(_MODULE)
    assert loaded_source.find_worker_spec(_MODULE, view) == loaded_source.WorkerSpec(
        ("file", str(search / origin)), str(search / origin)
    )
    assert loaded_source.find_worker_spec(_MODULE, workspace.DISK) == loaded_source.WorkerSpec(
        None, None
    )


@pytest.mark.parametrize(
    "removed", [pytest.param(".", id="file"), pytest.param("..", id="its-directory")]
)
def test_a_module_the_run_removes_is_not_located_through_the_view(
    search: pathlib.Path, removed: str
) -> None:
    """A module file on the disk that the run's removal deletes, by itself or with the directory
    above it, is no module through the view; the disk locates it."""
    (search / f"{_MODULE}.py").write_text("VALUE = 1\n")
    importlib.invalidate_caches()
    gone = search / f"{_MODULE}.py" if removed == "." else search
    view = _helper_removed(gone)

    assert fingerprint._is_user_module_name(_MODULE)
    assert not fingerprint._is_user_module_name(_MODULE, view)
    assert loaded_source.find_worker_spec(_MODULE, view) == loaded_source.WorkerSpec(None, None)


def test_a_dangling_link_a_restore_makes_whole_is_located_through_the_view(
    search: pathlib.Path,
) -> None:
    """A module file that is a link to a file the run's restore writes, dangling on the disk, is
    the user module the finder locates through the view, by the link, for the walk and for a
    worker, whose origin is the restored target; the disk locates none."""
    target = search.parent / "data" / f"{_MODULE}.py"
    (search / f"{_MODULE}.py").symlink_to(f"../data/{_MODULE}.py")
    importlib.invalidate_caches()
    view = workspace.Foreseen.empty()
    view.restore(target, _FILE)

    spec = view_finder.path_spec(_MODULE, [str(search)], view)

    assert spec is not None and spec.origin == str(search / f"{_MODULE}.py"), spec
    assert fingerprint._is_user_module_name(_MODULE, view)
    assert not fingerprint._is_user_module_name(_MODULE)
    assert loaded_source.find_worker_spec(_MODULE, view) == loaded_source.WorkerSpec(
        ("file", str(target)), str(search / f"{_MODULE}.py")
    )
    assert loaded_source.find_worker_spec(_MODULE, workspace.DISK) == loaded_source.WorkerSpec(
        None, None
    )


def test_a_view_that_touches_no_entry_of_the_module_answers_as_the_disk(
    search: pathlib.Path,
) -> None:
    """Where the run's writes touch nothing the finder reads for the module (a restore and a
    removal elsewhere in its directory), the view's answer is the disk finder's own."""
    (search / _MODULE).mkdir()
    (search / _MODULE / "__init__.py").write_text("VALUE = 1\n")
    (search / "other.txt").write_text("x\n")
    importlib.invalidate_caches()
    view = _helper_removed(search / "other.txt")
    view.restore(search / "data.txt", _FILE)

    found = view_finder.path_spec(_MODULE, [str(search)], view)
    on_disk = importlib.machinery.PathFinder.find_spec(_MODULE, [str(search)])

    assert found is not None and on_disk is not None
    assert (found.origin, found.submodule_search_locations) == (
        on_disk.origin,
        on_disk.submodule_search_locations,
    )


def test_a_function_file_reached_through_a_removed_link_is_named_by_the_link(
    link: pathlib.Path,
) -> None:
    """A function's file, spelled through a link the run's start removes with the directory
    that holds it, is named by the link's own path through the view, and by its target on the
    disk."""
    root = link.parents[2]
    view = _helper_removed(link.parent)

    with fingerprint.stage_fingerprint_scope("p/s"):
        on_disk = fingerprint._portable_path(str(link), root)
    with fingerprint.stage_fingerprint_scope("p/s", view):
        foreseen = fingerprint._portable_path(str(link), root)

    assert (on_disk, foreseen) == ("lib/helpers.py", "data/x/helpers.py")


def test_an_answer_read_through_a_view_stays_in_its_stage_computation(
    link: pathlib.Path,
) -> None:
    """Inside one fingerprint pass, a stage fingerprinted through a prediction's view between two
    on the disk resolves through its view, and neither disk stage takes its answer."""
    root = link.parents[2]
    view = _helper_removed(link.parent)

    with fingerprint.fingerprint_pass():
        with fingerprint.stage_fingerprint_scope("p/a"):
            first = fingerprint._portable_path(str(link), root)
        with fingerprint.stage_fingerprint_scope("p/b", view):
            foreseen = fingerprint._portable_path(str(link), root)
        with fingerprint.stage_fingerprint_scope("p/c"):
            again = fingerprint._portable_path(str(link), root)

    assert (first, foreseen, again) == ("lib/helpers.py", "data/x/helpers.py", "lib/helpers.py")


def test_a_fingerprint_memo_asks_its_workspace_reads_again(link: pathlib.Path) -> None:
    """The evidence of a fingerprint keeps each workspace read with its answer: it holds on the
    disk as it was and fails through a view that removes the link; once the link is gone from
    the disk, the memo is no longer reusable."""
    root = link.parents[2]
    with fingerprint.stage_fingerprint_scope("p/s") as scope:
        fingerprint._portable_path(str(link), root)
    evidence = scope["source_evidence"]

    assert evidence.located == {("path", str(link)): str(root / "lib" / "helpers.py")}
    assert evidence.holds_through(workspace.DISK)
    assert not evidence.holds_through(_helper_removed(link.parent))
    assert evidence.reusable()
    shutil.rmtree(link.parent)
    assert not evidence.reusable()


def test_a_failed_fingerprint_keeps_the_workspace_reads_it_made(search: pathlib.Path) -> None:
    """A fingerprint that raises keeps the workspace reads it made for its caller
    (`failed_attempt_located`), which a prediction asks through its view: a module the run
    removes answers otherwise there."""
    (search / f"{_MODULE}.py").write_text("VALUE = 1\n")
    importlib.invalidate_caches()

    with (
        fingerprint.failed_attempt_located() as failed,
        pytest.raises(RuntimeError, match="refused"),
        fingerprint.source_evidence(),
    ):
        assert fingerprint._locates_user_module(_MODULE)
        raise RuntimeError("refused")

    assert failed == {("user", _MODULE): True}
    assert fingerprint.located_hold(failed, workspace.DISK)
    assert not fingerprint.located_hold(failed, _helper_removed(search / f"{_MODULE}.py"))


@pytest.mark.usefixtures("same_stat_project")
def test_a_manifest_read_through_a_view_queues_no_cache_row() -> None:
    """A stage's manifest computed through a prediction's view is kept out of the manifest
    cache, which the run and every other computation read; the same computation on the disk
    queues its row."""
    with fingerprint.stage_fingerprint_scope("t/s", workspace.Foreseen.empty()):
        fingerprint.get_stage_fingerprint_cached("t/s", _helper_stage)
    assert not any(fingerprint._pending_manifest_writes.values())

    with fingerprint.stage_fingerprint_scope("t/s"):
        fingerprint.get_stage_fingerprint_cached("t/s", _helper_stage)
    assert any(fingerprint._pending_manifest_writes.values())


def test_a_function_hashed_through_a_view_queues_no_ast_row(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project function's AST hash computed through a prediction's view queues no persistent
    row, whose key's digest that view reads; the same hash on the disk queues its row."""
    module_file = same_stat_project / "vr_ast_stage.py"
    module_file.write_text("def vr_ast_stage():\n    return 42\n")
    spec = importlib.util.spec_from_file_location(
        "vr_ast_stage",
        module_file,
        loader=discovery._ProjectSourceLoader("vr_ast_stage", str(module_file)),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vr_ast_stage", module)
    spec.loader.exec_module(module)

    with fingerprint.stage_fingerprint_scope("t/s", workspace.Foreseen.empty()):
        fingerprint.hash_function_ast(module.vr_ast_stage)
    assert not any(fingerprint._pending_ast_writes.values())

    fingerprint._hash_function_ast_cache.clear()
    with fingerprint.stage_fingerprint_scope("t/s"):
        fingerprint.hash_function_ast(module.vr_ast_stage)
    assert any(fingerprint._pending_ast_writes.values())


def test_a_function_hashed_through_a_view_reads_no_ast_row(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project function's AST hash computed through a prediction's view reads no persistent
    row, whose key's digest that view reads, so no hash a row holds reaches the memory cache the
    run takes by function; the same hash on the disk reads its row."""
    module_file = same_stat_project / "vr_ast_read.py"
    module_file.write_text("def vr_ast_read():\n    return 42\n")
    spec = importlib.util.spec_from_file_location(
        "vr_ast_read",
        module_file,
        loader=discovery._ProjectSourceLoader("vr_ast_read", str(module_file)),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vr_ast_read", module)
    spec.loader.exec_module(module)
    asked = list[str]()

    class _Rows:
        def get_ast_hash(self, rel_path: str, *key: object) -> str:
            del key
            asked.append(rel_path)
            return "row-hash"

    monkeypatch.setattr(fingerprint, "_get_state_db", _Rows)

    with fingerprint.stage_fingerprint_scope("t/s", workspace.Foreseen.empty()):
        through_view = fingerprint.hash_function_ast(module.vr_ast_read)
    assert asked == []
    assert through_view != "row-hash"

    fingerprint._hash_function_ast_cache.clear()
    with fingerprint.stage_fingerprint_scope("t/s"):
        on_disk = fingerprint.hash_function_ast(module.vr_ast_read)
    assert asked == ["vr_ast_read.py"]
    assert on_disk == "row-hash"


def _helper_package(*names: str) -> restore_record.Restored:
    """A restored directory holding the files ``names``."""
    return restore_record.Restored(
        types.DirHash(hash="fedcba9876543210", size=10 * len(names), nfiles=len(names)),
        listing.DirListing(
            files=[
                types.DirManifestEntry(relpath=name, hash="aaaaaaaaaaaaaaaa", size=10, isexec=False)
                for name in names
            ],
            empty_dirs=[],
        ),
    )


def _helper_importer_cache() -> dict[str, object]:
    return dict(sys.path_importer_cache)


def test_a_lookup_through_a_view_leaves_the_import_caches_as_it_found_them(
    search: pathlib.Path,
) -> None:
    """A module found through a view in a package its restore leaves (``gen.sub``), a module in
    a search path entry it restores, and a name found nowhere, each for the walk and for a
    worker, add no finder to `sys.path_importer_cache` and change none it holds, so the run's
    lookups after the restore find no finder that misses the restored directories."""
    entry = search.parent / "gen"
    view = workspace.Foreseen.empty()
    view.restore(search / "gen", _helper_package("__init__.py", "sub.py"))
    view.restore(entry / f"{_MODULE}.py", _FILE)
    before = _helper_importer_cache()

    found = view_finder.path_spec(_MODULE, [str(entry), str(search)], view)
    walked = [fingerprint._is_user_module_name(name, view) for name in ("gen.sub", "absent_mod")]
    worker = loaded_source.find_worker_spec("gen.sub", view)

    assert found is not None and found.origin == str(entry / f"{_MODULE}.py"), found
    assert walked == [True, False]
    assert worker.origin == ("file", str(search / "gen" / "sub.py")), worker
    after = _helper_importer_cache()
    assert after.keys() == before.keys(), set(after.keys()) ^ set(before.keys())
    assert all(after[key] is before[key] for key in before)


def test_an_attempt_after_a_run_removal_takes_no_memo_of_the_removed_module(
    search: pathlib.Path,
) -> None:
    """Inside one fingerprint pass, a memo entry made while a module stood, taken after the run
    removed it, gives way to the removal (`run_writes.disk_written`), so an attempt never pairs
    the entry's old answer with the new one a read beside it gets, and `until_current` returns
    after one attempt instead of retrying without end."""
    module = search / f"{_MODULE}.py"
    module.write_text("VALUE = 1\n")
    importlib.invalidate_caches()
    attempts = list[int]()

    def locate() -> bool:
        return fingerprint._locates_user_module(_MODULE)

    def compute() -> tuple[bool, bool]:
        attempts.append(len(attempts))
        assert len(attempts) <= 3, "until_current retried without end"
        return fingerprint._memoized("view-read-test", _helper_stage, locate), locate()

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s"):
        assert fingerprint._memoized("view-read-test", _helper_stage, locate)
        removal.unlink(module)
        result, _evidence = fingerprint.until_current(compute)

    assert result == (False, False)
    assert len(attempts) == 1


def test_a_fingerprint_whose_read_keeps_changing_gives_up_naming_the_read(
    search: pathlib.Path,
) -> None:
    """A module removed by a write no run notes (a user's, or a worker's output) keeps an old
    memo entry beside a fresh read that answers otherwise, so every attempt sees a change:
    `until_current` gives up after a fixed number of attempts with an error that names the
    read, instead of retrying without end."""
    module = search / f"{_MODULE}.py"
    module.write_text("VALUE = 1\n")
    importlib.invalidate_caches()
    attempts = list[int]()

    def locate() -> bool:
        return fingerprint._locates_user_module(_MODULE)

    def compute() -> tuple[bool, bool]:
        attempts.append(len(attempts))
        assert len(attempts) <= 100, "until_current retried without end"
        return fingerprint._memoized("view-read-loop", _helper_stage, locate), locate()

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s"):
        assert fingerprint._memoized("view-read-loop", _helper_stage, locate)
        module.unlink()
        importlib.invalidate_caches()
        with pytest.raises(exceptions.PivotError, match=f"user {_MODULE}"):
            fingerprint.until_current(compute)

    assert len(attempts) == fingerprint._ATTEMPTS


def test_a_run_write_drops_what_its_lookups_kept_of_a_missing_directory(
    search: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The import system keeps that a search path entry names no directory (an import the
    program made before), and a worker lookup on the disk, made once per fingerprint pass, finds
    no module there; once the run writes the directory with the module in it
    (`run_writes.disk_written`), the same lookup in the same pass finds the module, as a new
    process does."""
    entry = search.parent / "gen"
    monkeypatch.syspath_prepend(str(entry))
    assert importlib.machinery.PathFinder.find_spec(_MODULE, [str(entry)]) is None
    assert sys.path_importer_cache[str(entry)] is None
    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s"):
        assert loaded_source.worker_spec(_MODULE).origin is None
        entry.mkdir()
        (entry / f"{_MODULE}.py").write_text("VALUE = 1\n")
        run_writes.disk_written()
        found = loaded_source.worker_spec(_MODULE).origin
    assert found == ("file", str(entry / f"{_MODULE}.py"))


def test_a_loaded_namespace_package_has_the_portions_the_run_computes_after_its_write(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loaded namespace package whose new portion a restore of the run makes has that portion
    through the prediction's view, so a module in it is found there; the run, once it wrote the
    portion, computes the package's portions again and finds the module too."""
    first = tmp_path.resolve() / "first"
    second = tmp_path.resolve() / "second"
    (first / "vr_ns").mkdir(parents=True)
    (first / "vr_ns" / "a.py").write_text("VALUE = 1\n")
    second.mkdir()
    monkeypatch.syspath_prepend(str(second))
    monkeypatch.syspath_prepend(str(first))
    monkeypatch.setitem(sys.modules, "vr_ns", None)
    del sys.modules["vr_ns"]
    importlib.import_module("vr_ns")
    view = workspace.Foreseen.empty()
    view.restore(second / "vr_ns", _helper_package("b.py"))

    assert fingerprint._is_user_module_name("vr_ns.b", view)
    assert not fingerprint._is_user_module_name("vr_ns.b")
    (second / "vr_ns").mkdir()
    (second / "vr_ns" / "b.py").write_text("VALUE = 2\n")
    run_writes.disk_written()
    assert fingerprint._is_user_module_name("vr_ns.b")


def test_a_module_under_an_unimported_namespace_package_is_found_in_its_portions(
    tmp_path: pathlib.Path,
) -> None:
    """A dotted name under namespace packages this process never imported is found where an
    import would find it, each package's portions read from its parent's directories, not from
    `sys.modules`, on the disk and through a view that restores it."""
    root = tmp_path.resolve()
    package = root / "vr_data" / "p" / "u" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    name = "vr_data.p.u.pkg"
    assert "vr_data" not in sys.modules

    spec = import_origin.find_spec(name, [str(root)])

    assert spec is not None and spec.origin == str(package / "__init__.py"), spec
    shutil.rmtree(package)
    view = workspace.Foreseen.empty()
    view.restore(package, _helper_package("__init__.py"))
    found = import_origin.find_spec(
        name,
        [str(root)],
        path_finder=lambda fullname, path: view_finder.path_spec(fullname, path, view),
    )
    assert found is not None and found.origin == str(package / "__init__.py"), found


def test_a_namespace_package_in_a_zip_archive_is_found_in_its_portion(
    tmp_path: pathlib.Path,
) -> None:
    """A namespace package inside a zip archive on the search path, a module in it and a nested
    namespace package are found where an import finds them: zipimport's finder reports the
    package's portion inside the archive, which the lookup keeps, on the disk and through a view
    that touches none of it."""
    archive = tmp_path.resolve() / "lib.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("vr_zns/", "")
        zipped.writestr("vr_zns/mod.py", "VALUE = 1\n")
        zipped.writestr("vr_zns/inner/", "")
        zipped.writestr("vr_zns/inner/deep.py", "VALUE = 2\n")
    view = workspace.Foreseen.empty()

    for path_finder in (
        import_origin.path_spec,
        functools.partial(view_finder.path_spec, view=view),
    ):
        namespace = import_origin.find_spec("vr_zns", [str(archive)], path_finder=path_finder)
        module = import_origin.find_spec("vr_zns.mod", [str(archive)], path_finder=path_finder)
        deep = import_origin.find_spec("vr_zns.inner.deep", [str(archive)], path_finder=path_finder)

        assert namespace is not None
        assert namespace.submodule_search_locations == [str(archive / "vr_zns")]
        assert module is not None and module.origin == str(archive / "vr_zns" / "mod.py")
        assert deep is not None and deep.origin == str(archive / "vr_zns" / "inner" / "deep.py")


class _TableFinder:
    """A search path entry finder of a third-party path hook, answering from a table of its own
    and reading no file."""

    table: dict[str, str]

    def __init__(self, table: dict[str, str]) -> None:
        self.table = table

    def find_spec(
        self, fullname: str, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        del target
        if fullname not in self.table:
            return None
        return importlib.util.spec_from_file_location(fullname, self.table[fullname])


def test_discoverys_recorder_is_not_asked_by_a_lookup_through_a_view(
    search: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Discovery's recording finder on `sys.meta_path`, Pivot's own, which only asks the finders
    after it, is passed over by the worker's lookup, so a module a restore leaves is found
    through the view by Python's filesystem finder after it."""

    def refuse(*args: object) -> None:
        raise AssertionError(f"the recorder was asked: {args}")

    monkeypatch.setattr(discovery._RecordingFinder, "find_spec", refuse)
    monkeypatch.setattr(sys, "meta_path", [discovery._recording_finder, *sys.meta_path])
    view = workspace.Foreseen.empty()
    view.restore(search / f"{_MODULE}.py", _FILE)

    worker = loaded_source.find_worker_spec(_MODULE, view)

    assert worker.origin == ("file", str(search / f"{_MODULE}.py"))


def test_an_entry_another_finder_takes_is_asked_as_it_is_through_a_view(
    search: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search path entry that a third-party path hook ahead of Python's takes is answered by
    that hook's finder as it answers, through a view that restores a module file in the entry's
    directory too: only Python's own filesystem finder reads the directory through the view."""
    elsewhere = search.parent / "elsewhere.py"
    finder = _TableFinder({"vr_tabled": str(elsewhere)})

    def hook(entry: str) -> _TableFinder:
        if entry != str(search):
            raise ImportError(entry)
        return finder

    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(search), None)
    view = workspace.Foreseen.empty()
    view.restore(search / f"{_MODULE}.py", _FILE)

    assert view_finder.path_spec(_MODULE, [str(search)], view) is None
    tabled = view_finder.path_spec("vr_tabled", [str(search)], view)
    assert tabled is not None and tabled.origin == str(elsewhere)
    assert str(search) not in sys.path_importer_cache


class _OwnFinder(importlib.machinery.FileFinder):
    """A subclass of Python's filesystem finder with a `find_spec` of its own, which finds
    nothing."""

    @override
    def find_spec(
        self, fullname: str, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        del fullname, target
        return None


@pytest.mark.parametrize(
    ("finder", "found"),
    [
        pytest.param("nbpy", True, id="filesystem-finder-with-nbpy"),
        pytest.param("default", False, id="default-filesystem-finder"),
        pytest.param("own", False, id="subclass-with-its-own-find-spec"),
    ],
)
def test_a_filesystem_finder_reads_its_own_suffixes_through_a_view(
    search: pathlib.Path, monkeypatch: pytest.MonkeyPatch, finder: str, found: bool
) -> None:
    """A path hook ahead of Python's makes a filesystem finder that also loads `.nbpy` files;
    through a view that restores `view_read_mod.nbpy` in the entry's directory, that finder finds
    the restored file, as the run's finder does once the restore wrote it. Python's default
    finder does not take the suffix, and a subclass with a `find_spec` of its own is asked as it
    is, so neither finds it."""
    details = [
        (importlib.machinery.SourceFileLoader, importlib.machinery.SOURCE_SUFFIXES),
        (importlib.machinery.SourceFileLoader, [".nbpy"]),
    ]

    def own(entry: str) -> importlib.abc.PathEntryFinder:
        return _OwnFinder(entry, *details)

    made: dict[str, Callable[[str], importlib.abc.PathEntryFinder]] = {
        "nbpy": importlib.machinery.FileFinder.path_hook(*details),
        "default": importlib.machinery.FileFinder.path_hook(details[0]),
        "own": own,
    }

    def hook(entry: str) -> importlib.abc.PathEntryFinder:
        if entry != str(search):
            raise ImportError(entry)
        return made[finder](entry)

    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(search), None)
    view = workspace.Foreseen.empty()
    view.restore(search / f"{_MODULE}.nbpy", _FILE)

    spec = view_finder.path_spec(_MODULE, [str(search)], view)

    if found:
        assert spec is not None and spec.origin == str(search / f"{_MODULE}.nbpy")
    else:
        assert spec is None
    assert view_finder.path_spec(_MODULE, [str(search)], workspace.DISK) is None


def test_a_suffix_added_after_import_is_tried_through_a_view(
    search: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source suffix a program adds to `importlib.machinery.SOURCE_SUFFIXES` after Pivot was
    imported is tried through a view, as Python's default finder tries it once it makes a finder
    after the addition: a restored package directory holding `view_read_mod.vrpy` is found."""
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    entry = search / "restored"
    view = workspace.Foreseen.empty()
    view.restore(entry, _helper_package(f"{_MODULE}.vrpy"))
    suffixes = importlib.machinery.SOURCE_SUFFIXES
    suffixes.append(".vrpy")
    try:
        spec = view_finder.path_spec(_MODULE, [str(entry)], view)
    finally:
        suffixes.remove(".vrpy")

    assert spec is not None and spec.origin == str(entry / f"{_MODULE}.vrpy")


def _helper_archive(path: pathlib.Path) -> bytes:
    """A zip archive at `path` holding module `vr_zmod`, and namespace package `vr_zns` with
    module `vr_zns.mod`; its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("vr_zmod.py", "VALUE = 1\n")
        archive.writestr("vr_zns/", "")
        archive.writestr("vr_zns/mod.py", "VALUE = 2\n")
    return path.read_bytes()


@pytest.mark.parametrize(
    "through_view", [pytest.param(True, id="ZR1-restored"), pytest.param(False, id="ZR0-disk")]
)
def test_a_zip_archive_a_restore_leaves_is_read_from_its_object_through_the_view(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, through_view: bool
) -> None:
    """A zip archive on the search path that the run's start restores, absent on the disk: through
    the prediction's view zipimport reads the cache object the restore checks out, and names each
    module and namespace portion under the entry's own path, as the run's zipimporter finds them
    in the restored file; on the disk before the restore nothing is found. zipimport's cache of
    the object is left as it was found."""
    entry = tmp_path.resolve() / "search" / "lib.zip"
    entry.parent.mkdir()
    target = tmp_path.resolve() / "cache" / "ab" / "cdef"
    size = len(_helper_archive(target))
    view = workspace.Foreseen.empty()
    view.restore(
        entry,
        restore_record.Restored(
            types.FileHash(hash="abcdef0123456789", isexec=False),
            None,
            size=size,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.COPY, target)},
        ),
    )
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    held = dict(vars(zipimport)["_zip_directory_cache"])
    lookup = functools.partial(view_finder.path_spec, view=view if through_view else workspace.DISK)

    module = import_origin.find_spec("vr_zmod", [str(entry)], path_finder=lookup)
    nested = import_origin.find_spec("vr_zns.mod", [str(entry)], path_finder=lookup)

    if through_view:
        assert module is not None and module.origin == str(entry / "vr_zmod.py")
        assert nested is not None and nested.origin == str(entry / "vr_zns" / "mod.py")
    else:
        assert module is None
        assert nested is None
    assert dict(vars(zipimport)["_zip_directory_cache"]) == held


@pytest.mark.parametrize(
    "removed", [pytest.param(True, id="ZM1-removed"), pytest.param(False, id="ZM0-kept")]
)
def test_a_zip_archive_a_removal_deletes_has_no_finder_through_the_view(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, removed: bool
) -> None:
    """A zip archive on the search path that a removal of the run's deletes has no finder through
    the prediction's view, as the run's lookup after the removal finds none; one the view leaves
    is asked as zipimport finds its modules on the disk."""
    entry = tmp_path.resolve() / "search" / "lib.zip"
    _helper_archive(entry)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    view = _helper_removed(entry if removed else tmp_path.resolve() / "elsewhere")

    spec = view_finder.path_spec("vr_zmod", [str(entry)], view)

    if removed:
        assert spec is None
    else:
        assert spec is not None and spec.origin == str(entry / "vr_zmod.py")


@pytest.mark.parametrize(
    ("removed", "portions"),
    [
        pytest.param("second/vr_held_ns", ("first",), id="VN1-portion-removed"),
        pytest.param("other/data", ("first", "second"), id="VN0-no-portion-touched"),
    ],
)
def test_a_held_namespace_package_has_the_portions_the_run_computes_after_its_write(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, removed: str, portions: tuple[str]
) -> None:
    """A program held namespace package `vr_held_ns`, with portions in `first` and `second`,
    before it ran Pivot, and a stage covers it. Where a write of the run before the stage
    removes a portion, the prediction compares the worker's place with the portions the run
    computes again after that write, as the run does, so neither refuses the stage; where the
    write touches no portion, both keep the portions the program loaded."""
    root = tmp_path.resolve()
    for directory in ("first/vr_held_ns", "second/vr_held_ns", "other/data"):
        (root / directory).mkdir(parents=True)
    monkeypatch.syspath_prepend(str(root / "second"))
    monkeypatch.syspath_prepend(str(root / "first"))
    spec = importlib.machinery.PathFinder.find_spec(
        "vr_held_ns", [str(root / "first"), str(root / "second")]
    )
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vr_held_ns", module)
    monkeypatch.setattr(loaded_source, "_held", {"vr_held_ns": module})
    manifest = {"module:vr_held_ns": ""}
    worker = ("namespace", *(str(root / portion / "vr_held_ns") for portion in portions))

    with fingerprint.stage_fingerprint_scope("p/s", _helper_removed(root / removed)):
        assert loaded_source.worker_origin("vr_held_ns") == worker
        loaded_source.check_worker_imports(manifest, ())
    removal.clear_path(root / removed)
    with fingerprint.stage_fingerprint_scope("p/s"):
        assert loaded_source.worker_origin("vr_held_ns") == worker
        loaded_source.check_worker_imports(manifest, ())


def _helper_editable(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> pathlib.Path:
    """setuptools' editable finder installed in this process, mapping top-level `name` to
    `src/<name>` under `root`, outside `sys.path`; that path."""
    mapped = root / "src" / name
    mapped.parent.mkdir(parents=True, exist_ok=True)
    setuptools_editable.install(monkeypatch, "vr_edit", {name: str(mapped)})
    monkeypatch.delitem(sys.modules, name, raising=False)
    return mapped


@pytest.mark.parametrize(
    ("form", "lookup", "on_disk", "through_view"),
    [
        pytest.param("restored-module", "vr_edit_mod", False, True, id="restored-module"),
        pytest.param("restored-package", "vr_edit_pkg.sub", False, True, id="restored-package"),
        pytest.param("removed-module", "vr_edit_mod", True, False, id="removed-module"),
    ],
)
def test_a_module_setuptools_editable_finder_maps_is_located_through_the_view(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    form: str,
    lookup: str,
    on_disk: bool,
    through_view: bool,
) -> None:
    """A module that only setuptools' editable finder maps is located through a view from the
    finder's own table, each path it tries read through the view, for the walk and for a
    worker: a module file a restore of the run's earlier writes leaves (the start's), a package
    directory one leaves with a submodule in it (as an earlier stage's restore of its directory
    output does), and a module file one removes; the disk answers as the finder does."""
    root = tmp_path.resolve()
    top = lookup.partition(".")[0]
    mapped = _helper_editable(root, monkeypatch, top)
    view = workspace.Foreseen.empty()
    if form == "restored-module":
        view.restore(mapped.with_suffix(".py"), _FILE)
        origin = mapped.with_suffix(".py")
    elif form == "restored-package":
        view.restore(mapped, _helper_package("__init__.py", "sub.py"))
        origin = mapped / "sub.py"
    else:
        mapped.with_suffix(".py").write_text("VALUE = 1\n")
        view = _helper_removed(mapped.with_suffix(".py"))
        origin = mapped.with_suffix(".py")

    assert fingerprint._is_user_module_name(lookup) == on_disk
    assert fingerprint._is_user_module_name(lookup, view) == through_view
    worker = loaded_source.find_worker_spec(lookup, view).origin
    assert worker == (("file", str(origin)) if through_view else None), worker


def test_an_editable_finder_whose_table_is_not_recognised_is_asked_as_it_is(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """setuptools' editable finder whose table holds a name that is not a string is asked as it
    is through a view, reading the disk, with no failure: the module file a restore of the run
    leaves is not found."""
    root = tmp_path.resolve()
    mapped = _helper_editable(root, monkeypatch, "vr_edit_mod")
    module = sys.modules[setuptools_editable.module_name("vr_edit")]
    monkeypatch.setattr(module, "MAPPING", {**module.MAPPING, 0: str(mapped)})
    view = workspace.Foreseen.empty()
    view.restore(mapped.with_suffix(".py"), _FILE)

    assert not fingerprint._is_user_module_name("vr_edit_mod", view)
    assert loaded_source.find_worker_spec("vr_edit_mod", view).origin is None


def test_a_module_setuptools_namespace_finder_reaches_is_found_by_the_worker_lookup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """setuptools' editable finder for a namespace layout (the package mapped to a directory
    with no `__init__`, it and its subpackage named in `NAMESPACES`) puts its path hook and a
    relative placeholder entry on `sys.path`. A worker keeps that entry as `sys.path` holds it,
    so the hook takes it there: the worker lookup finds a module under the nested namespace
    package, as the user-module lookup does."""
    impl = tmp_path.resolve() / "nsroot" / "ns_impl"
    (impl / "sub").mkdir(parents=True)
    (impl / "sub" / "mod.py").write_text("VALUE = 1\n")
    module = setuptools_editable.install(
        monkeypatch, "vr_ens", {"vr_ens": str(impl)}, {"vr_ens": [], "vr_ens.sub": []}
    )
    for name in ("vr_ens", "vr_ens.sub", "vr_ens.sub.mod"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    assert module.PATH_PLACEHOLDER in loaded_source.worker_path()
    assert fingerprint._is_user_module_name("vr_ens.sub.mod")
    worker = loaded_source.find_worker_spec("vr_ens.sub.mod", workspace.DISK)
    assert worker.origin == ("file", str(impl / "sub" / "mod.py"))


def test_a_cached_manifest_whose_recorded_lookup_now_answers_otherwise_misses(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage body imports `vr_lp.extra_mod`, a module the walk looks for in the directories
    of the loaded package `vr_lp`, one of which the program added, where a worker's lookup
    never searches. While the module is absent, the walk records it by name and its row records
    that lookup's answer. Once the module stands there, a reuse of the row asks the lookup
    again: it now locates a user module, so the row misses and the walk refuses the body
    import, though the worker's origin of the name, none, did not change."""
    root = same_stat_project
    (root / "vr_lp").mkdir()
    (root / "vr_lp" / "__init__.py").write_text("")
    (root / "extra").mkdir()
    monkeypatch.syspath_prepend(str(root))
    for name in ("vr_lp", "vr_lp.extra_mod", "vr_reuse_stage"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    package = importlib.import_module("vr_lp")
    monkeypatch.setitem(sys.modules, "vr_lp", package)
    package.__path__.append(str(root / "extra"))
    module_file = root / "vr_reuse_stage.py"
    module_file.write_text("def vr_reuse_stage():\n    import vr_lp.extra_mod\n    return 1\n")
    spec = importlib.util.spec_from_file_location(
        "vr_reuse_stage",
        module_file,
        loader=discovery._ProjectSourceLoader("vr_reuse_stage", str(module_file)),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vr_reuse_stage", module)
    spec.loader.exec_module(module)

    with fingerprint.stage_fingerprint_scope("t/s"):
        manifest = fingerprint.get_stage_fingerprint_cached("t/s", module.vr_reuse_stage)
    assert "byname:vr_lp.extra_mod" in manifest
    fingerprint.flush_manifest_cache()
    (root / "extra" / "extra_mod.py").write_text("VALUE = 1\n")
    run_writes.disk_written()

    assert loaded_source.find_worker_spec("vr_lp.extra_mod", workspace.DISK).origin is None
    with (
        pytest.raises(exceptions.StageDefinitionError, match="vr_lp.extra_mod"),
        fingerprint.stage_fingerprint_scope("t/s"),
    ):
        fingerprint.get_stage_fingerprint_cached("t/s", module.vr_reuse_stage)


def test_a_tracked_restore_lets_the_runs_next_lookup_find_the_module(
    pipeline_dir: pathlib.Path, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside one fingerprint pass, a worker lookup made while a tracked package was missing
    gives way to the run's restore of it (`tracked_restore.restore_tracked`), so the next lookup
    finds the package."""
    package = pipeline_dir / "vr_tracked_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 1\n")
    helpers.track_then_remove(runner, pipeline_dir, package.name)
    record = track.read_pvt_file(track.get_pvt_path(package))
    assert record is not None
    monkeypatch.syspath_prepend(str(pipeline_dir))
    monkeypatch.delitem(sys.modules, package.name, raising=False)
    state_dir = pipeline_dir / ".pivot"

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s"):
        assert loaded_source.worker_spec(package.name).origin is None
        outcome = tracked_restore.restore_tracked(
            package,
            record,
            state_dir / "cache" / "files",
            pipeline_dir,
            state_dir,
            [],
            tolerate_missing=False,
        )
        found = loaded_source.worker_spec(package.name).origin

    assert outcome is tracked_restore.Outcome.RESTORED
    assert found == ("file", os.path.realpath(package / "__init__.py"))


def test_a_stage_output_restore_lets_the_runs_next_lookup_find_the_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside one fingerprint pass, a worker lookup made while a stage's directory output, a
    package, was missing gives way to the run's restore of it from the cache
    (`stage_files.restore_outputs_to_hashes`), so the next lookup finds the package."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    package = store.prepare_output(ref)
    (package / "__init__.py").write_text("VALUE = 1\n")
    record = helpers.commit_output(store, ref, package)
    cache.remove_output(package)
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.delitem(sys.modules, package.name, raising=False)

    with (
        state.StateDB(tmp_path / ".pivot") as state_db,
        fingerprint.fingerprint_pass(),
        fingerprint.stage_fingerprint_scope("p/s"),
    ):
        assert loaded_source.worker_spec(package.name).origin is None
        restored = stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: record},
            state_db,
            report_changes=True,
            published=cache.Published(store.cache_dir),
            through=workspace.DISK,
        )
        found = loaded_source.worker_spec(package.name).origin

    assert restored.outputs_restored
    assert found == ("file", os.path.realpath(package / "__init__.py"))


def test_a_single_file_restore_lets_the_runs_next_lookup_find_what_it_made(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage's single-file output restored where nothing stood, renamed into place with no
    directory replaced and nothing removed, so the restore's own note is the run's only one
    (`stage_files.restore_outputs_to_hashes`): the worker lookup the pass made before it gives
    way, and the next lookup finds the directory the restore made to hold the file, a namespace
    package. A stage's file output always takes its loader's suffix, so the module the restore
    makes findable is that directory, not the file."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    store = helpers.workspace_store(tmp_path, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, _MODULE)
    output = store.prepare_output(ref)
    output.write_text("VALUE = 1\n")
    record = helpers.commit_output(store, ref, output)
    package = output.parent
    shutil.rmtree(package)
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.delitem(sys.modules, package.name, raising=False)

    with (
        state.StateDB(tmp_path / ".pivot") as state_db,
        fingerprint.fingerprint_pass(),
        fingerprint.stage_fingerprint_scope("p/s"),
    ):
        assert loaded_source.worker_spec(package.name).origin is None
        restored = stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: record},
            state_db,
            report_changes=True,
            published=cache.Published(store.cache_dir),
            through=workspace.DISK,
        )
        found = loaded_source.worker_spec(package.name).origin

    assert restored.outputs_restored
    assert output.read_text() == "VALUE = 1\n"
    assert found == ("namespace", os.path.realpath(package))


def test_a_code_objects_file_name_is_read_through_the_view(tmp_path: pathlib.Path) -> None:
    """Whether a code object's file name names a user source file is read where the stage reads
    the workspace: a file a restore of the run's earlier writes leaves stands through the
    prediction's view while the disk lacks it, and the run, once it wrote the file, finds it,
    past the answer a lookup of the same name made on the disk before that write."""
    source = tmp_path.resolve() / "vr_exec_src.py"
    view = workspace.Foreseen.empty()
    view.restore(source, _FILE)

    with fingerprint.stage_fingerprint_scope("p/s", view):
        assert fingerprint._is_user_source_file(str(source))
    assert not fingerprint._is_user_source_file(str(source))
    source.write_text("VALUE = 1\n")
    run_writes.disk_written()
    assert fingerprint._is_user_source_file(str(source))


def test_a_sourceless_function_is_named_by_its_file_as_the_view_holds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function a class with no source holds, compiled with the name of a library file, is
    named by that file where it stands and by its code where none does: through a prediction's
    view that restores the file, by the file, as the run names it after the restore; on the disk
    before the restore, by its code."""
    filename = tmp_path.resolve() / "site-packages" / "vr_lib_gen.py"
    filename.parent.mkdir()
    module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("vr_lib_gen", None))
    module.__file__ = str(filename)
    monkeypatch.setitem(sys.modules, "vr_lib_gen", module)
    exec(compile("def made():\n    return 1\n", str(filename), "exec"), vars(module))
    view = workspace.Foreseen.empty()
    view.restore(filename, _FILE)
    builder = fingerprint._FormBuilder()

    with fingerprint.stage_fingerprint_scope("p/s", view):
        assert fingerprint._sourceless_function_form(module.made, builder)[0] == "external"
    assert fingerprint._sourceless_function_form(module.made, builder)[0] == "code"
