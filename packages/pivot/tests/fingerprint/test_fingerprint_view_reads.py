"""Each workspace read a stage's fingerprint makes goes through the view of its stage scope
(`fingerprint.stage_fingerprint_scope`): the disk for the run, or a prediction's view of the run's
earlier writes. A module a body import names is located through it (`view_finder.path_spec`,
`loaded_source.find_worker_spec`), a function's file is resolved through it
(`fingerprint._portable_path`), and each such read is kept with its answer
(`SourceEvidence.located`), so a memo of the fingerprint asks it again on the disk once the run's
writes ran (`SourceEvidence.reusable`) or through a prediction's view (`holds_through`); an
answer read through a prediction's view reaches no computation on the disk, no manifest-cache or
AST-hash row and no cache of the import system, and later reads through the same view take it
while the view, the run's writes and the walk's cache model stay as they were
(`workspace.Foreseen.answers`); and the run's pass memo of a read gives way to the run's own later
write (`run_writes.disk_written`)."""

import ast
import contextlib
import copy
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import io
import marshal
import os
import pathlib
import pkgutil
import shutil
import sys
import time
import zipfile
import zipimport
from typing import TYPE_CHECKING, Literal, cast, override

import click.testing
import pytest
import xxhash
from tests import conftest, editable_finders, helpers
from tests.fingerprint import source_races

from pivot import (
    api,
    config,
    discovery,
    exceptions,
    fingerprint,
    import_origin,
    loaded_source,
    origin_processes,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    stage_code,
    types,
    view_finder,
)
from pivot.executor import tracked_restore
from pivot.storage import (
    cache,
    disk,
    listing,
    lock,
    removal,
    restore_record,
    run_writes,
    stage_files,
    state,
    track,
    workspace,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

    from pytest_mock import MockerFixture

    from pivot import compose, state_dir

pytestmark = pytest.mark.usefixtures("fact_check")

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


def _helper_foresee(view: workspace.Foreseen) -> lock.ForeseenStores:
    return lock.ForeseenStores(cache.Published(None), view)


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

    spec = view_finder.path_spec(_MODULE, [str(search)], _helper_foresee(view))

    assert spec is not None and spec.origin == str(search / origin), spec
    assert fingerprint._is_user_module_name(_MODULE, foresee=_helper_foresee(view))
    assert not fingerprint._is_user_module_name(_MODULE, foresee=None)
    assert loaded_source.find_worker_spec(
        _MODULE, _helper_foresee(view)
    ) == loaded_source.WorkerSpec(("file", str(search / origin)), str(search / origin))
    assert loaded_source.find_worker_spec(_MODULE, None) == loaded_source.WorkerSpec(None, None)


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

    assert fingerprint._is_user_module_name(_MODULE, foresee=None)
    assert not fingerprint._is_user_module_name(_MODULE, foresee=_helper_foresee(view))
    assert loaded_source.find_worker_spec(
        _MODULE, _helper_foresee(view)
    ) == loaded_source.WorkerSpec(None, None)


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

    spec = view_finder.path_spec(_MODULE, [str(search)], _helper_foresee(view))

    assert spec is not None and spec.origin == str(search / f"{_MODULE}.py"), spec
    assert fingerprint._is_user_module_name(_MODULE, foresee=_helper_foresee(view))
    assert not fingerprint._is_user_module_name(_MODULE, foresee=None)
    assert loaded_source.find_worker_spec(
        _MODULE, _helper_foresee(view)
    ) == loaded_source.WorkerSpec(("file", str(target)), str(search / f"{_MODULE}.py"))
    assert loaded_source.find_worker_spec(_MODULE, None) == loaded_source.WorkerSpec(None, None)


@pytest.mark.parametrize(
    ("restored", "spelling", "digest"),
    [
        pytest.param(False, "", xxhash.xxh64(b"VALUE = 1\n").hexdigest(), id="disk-file"),
        pytest.param(False, "/", None, id="disk-file-spelled-as-a-directory"),
        pytest.param(True, "", "0123456789abcdef", id="restored-file"),
        pytest.param(True, "/", None, id="restored-file-spelled-as-a-directory"),
    ],
)
def test_a_source_digest_reads_the_file_by_the_spelling_it_is_given(
    search: pathlib.Path, restored: bool, spelling: str, digest: str | None
) -> None:
    """The digest a fingerprint takes of a source file (`("digest", <file>)`, read through the
    stage's view) reads the file by the name it is given, as `open` does: a name that ends in a
    slash spells a directory, so a regular file there gives no digest (`ENOTDIR`), on the disk
    and where a restore of the run's earlier writes leaves the file. A class's source file comes
    from `inspect.getsourcefile`, which hands on its module's `__file__` as that module holds
    it."""
    source = search / f"{_MODULE}.py"
    source.write_text("VALUE = 1\n")
    view = workspace.Foreseen.empty()
    if restored:
        view.restore(source, _FILE)

    with fingerprint.stage_fingerprint_scope("p/s", _helper_foresee(view)):
        found = fingerprint.located(("digest", str(source) + spelling))

    assert found == digest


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

    found = view_finder.path_spec(_MODULE, [str(search)], _helper_foresee(view))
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

    with fingerprint.stage_fingerprint_scope("p/s", None):
        on_disk = fingerprint._portable_path(str(link), root)
    with fingerprint.stage_fingerprint_scope("p/s", _helper_foresee(view)):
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
        with fingerprint.stage_fingerprint_scope("p/a", None):
            first = fingerprint._portable_path(str(link), root)
        with fingerprint.stage_fingerprint_scope("p/b", _helper_foresee(view)):
            foreseen = fingerprint._portable_path(str(link), root)
        with fingerprint.stage_fingerprint_scope("p/c", None):
            again = fingerprint._portable_path(str(link), root)

    assert (first, foreseen, again) == ("lib/helpers.py", "data/x/helpers.py", "lib/helpers.py")


def _helper_relative_to(path: str, root: str) -> str | None:
    """`str(pathlib.PurePosixPath(path).relative_to(root))`, None where it raises `ValueError`."""
    try:
        return str(pathlib.PurePosixPath(path).relative_to(root))
    except ValueError:
        return None


@pytest.mark.parametrize(
    ("path", "root"),
    [
        pytest.param("/", "/", id="slash-root-itself"),
        pytest.param("/a/b", "/", id="under-slash-root"),
        pytest.param("//a", "/", id="double-slash-path-under-slash-root"),
        pytest.param("//", "//", id="double-slash-root-itself"),
        pytest.param("//a/b", "//", id="under-double-slash-root"),
        pytest.param("/a", "//", id="slash-path-under-double-slash-root"),
        pytest.param(".", ".", id="dot-root-itself"),
        pytest.param("a/b", ".", id="relative-under-dot-root"),
        pytest.param("/a", ".", id="absolute-under-dot-root"),
        pytest.param("/a", "/a", id="path-equal-to-root"),
        pytest.param("/ab", "/a", id="sibling-sharing-a-prefix"),
        pytest.param("/a/b/c", "/a", id="nested"),
        pytest.param("/a", "/a/b", id="parent-of-root"),
        pytest.param("a/b", "a", id="relative-under-relative-root"),
        pytest.param("ab", "a", id="relative-sibling-sharing-a-prefix"),
        pytest.param("../x", "..", id="under-a-parent-reference"),
    ],
)
def test_relative_text_answers_as_pathlib_relative_to(path: str, root: str) -> None:
    """`fingerprint.relative_text`, which names a function's file relative to the project root
    (`_portable_path`, `_get_func_source_info`) and finds whether the stage's module lies in it
    (`stage_code.used_modules`), gives on the texts of two paths what `relative_to` gives, and
    None where `relative_to` raises `ValueError`."""
    assert fingerprint.relative_text(path, root) == _helper_relative_to(path, root), (path, root)


def _helper_view_paths(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """A file and a directory on the disk, under the resolved `tmp_path`."""
    root = tmp_path.resolve()
    (root / "kept.txt").write_text("kept\n")
    (root / "d").mkdir()
    return root / "kept.txt", root / "d"


# Each mutator of a prediction's view, applied with a change: a new write bit, a removal, a
# restore, a time set, a changed hash, and a stage's effects.
_VIEW_MUTATORS: dict[str, "Callable[[workspace.Foreseen, pathlib.Path, pathlib.Path], None]"] = {
    "add_bits": lambda view, _file, directory: view.add_bits([directory]),
    "apply": lambda view, file, _directory: view.apply(
        workspace.Effects([view.removal(file)], set[pathlib.Path]())
    ),
    "keep_write_bit": lambda view, _file, directory: view.keep_write_bit(directory),
    "record_changed": lambda view, file, _directory: view.record_changed(
        os.stat(file), "fedcba9876543210"
    ),
    "remove": lambda view, file, _directory: view.remove([file]),
    "restore": lambda view, _file, directory: view.restore(directory / "restored.py", _FILE),
    "set_times": lambda view, file, _directory: view.set_times(view.time_set(file)),
}


def _helper_counted_stands(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each file a `stands` read asks about, in order, once the read is asked."""
    asked = list[str]()
    real = fingerprint._stands

    def counting(file: str, view: "state_dir.View") -> bool:
        asked.append(file)
        return real(file, view)

    monkeypatch.setattr(fingerprint, "_stands", counting)
    return asked


def test_every_public_method_of_a_view_is_read_only_or_a_tested_mutator() -> None:
    """A method added to a prediction's view is marked as changing no answer
    (`Foreseen.READ_ONLY`) or applied below as a mutator, which must drop the answers the view
    keeps, so no change of the view can leave an old answer standing."""
    public = {
        name
        for name, member in inspect.getmembers(workspace.Foreseen)
        if not name.startswith("_") and callable(member)
    }

    assert not workspace.Foreseen.READ_ONLY & _VIEW_MUTATORS.keys()
    assert public == workspace.Foreseen.READ_ONLY | _VIEW_MUTATORS.keys()


@pytest.mark.parametrize("mutator", sorted(_VIEW_MUTATORS))
def test_each_change_of_a_view_makes_its_next_read_ask_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mutator: str
) -> None:
    """A read through a prediction's view is asked once while the view stays as it was, and once
    more after any change of the view, whatever the change touches."""
    file, directory = _helper_view_paths(tmp_path)
    asked = _helper_counted_stands(monkeypatch)
    view = workspace.Foreseen.empty()
    foresee = _helper_foresee(view)
    read = ("stands", str(file))

    assert fingerprint._answer(read, foresee) is True
    assert fingerprint._answer(read, foresee) is True
    assert asked == [str(file)]
    _VIEW_MUTATORS[mutator](view, file, directory)
    fingerprint._answer(read, foresee)

    assert asked == [str(file), str(file)]


@pytest.mark.parametrize("change", ["run write", "cache model row", "cache model index"])
def test_a_run_write_or_a_change_of_the_cache_model_makes_a_view_read_ask_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A view's answers rest on the disk and on the walk's model of the cache too: a write of the
    run (`run_writes.disk_written`) and each addition to the model make the next read ask again."""
    file, _directory = _helper_view_paths(tmp_path)
    asked = _helper_counted_stands(monkeypatch)
    foresee = _helper_foresee(workspace.Foreseen.empty())
    read = ("stands", str(file))
    fingerprint._answer(read, foresee)

    match change:
        case "run write":
            run_writes.disk_written()
        case "cache model row":
            foresee.published.add_row(["0123456789abcdef"], {})
        case _:
            foresee.published.add_index(
                {"name": "origin", "url": "s3://bucket", "hashes": ["0123456789abcdef"]}
            )
    fingerprint._answer(read, foresee)

    assert asked == [str(file), str(file)]


@pytest.mark.parametrize("mutator", sorted(_VIEW_MUTATORS))
def test_a_view_answers_as_a_read_made_now_after_each_change_of_a_trial_of_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mutator: str
) -> None:
    """A trial of a view shares its record of writes and its count of changes (`Foreseen.trial`):
    whatever a mutator applied to the trial changes, the view's kept answers give way to it, so
    its next read is asked again, also where the change leaves that read's answer as it was, and
    the view answers as a read made now does."""
    file, directory = _helper_view_paths(tmp_path)
    view = workspace.Foreseen.empty()
    foresee = _helper_foresee(view)
    reads: list[tuple[Literal["stands", "file"], str]] = [
        ("stands", str(file)),
        ("file", str(file)),
        ("stands", str(directory / "restored.py")),
    ]
    for read in reads:
        fingerprint._answer(read, foresee)
    asked = _helper_counted_stands(monkeypatch)

    _VIEW_MUTATORS[mutator](view.trial(), file, directory)
    answers = [fingerprint._answer(read, foresee) for read in reads]
    asked_again = list(asked)

    assert asked_again == [str(file), str(directory / "restored.py")]
    assert answers == [fingerprint._ask(read, foresee, None) for read in reads]


def test_a_module_lookup_a_view_keeps_gives_its_import_facts_again(search: pathlib.Path) -> None:
    """A worker's module lookup that a later read through the same view takes gives that read the
    import facts its ask observed, so each stage that takes it records them as its own."""
    (search / f"{_MODULE}.py").write_text("VALUE = 1\n")
    importlib.invalidate_caches()
    foresee = _helper_foresee(workspace.Foreseen.empty())
    first = list[tuple[str, str, object]]()
    again = list[tuple[str, str, object]]()

    asked = fingerprint._answer(
        ("worker", _MODULE),
        foresee,
        observe=lambda op, path, found: first.append((op, path, found)),
    )
    kept = fingerprint._answer(
        ("worker", _MODULE),
        foresee,
        observe=lambda op, path, found: again.append((op, path, found)),
    )

    assert kept == asked
    assert first
    assert again == first


def test_a_fingerprint_memo_asks_its_workspace_reads_again(link: pathlib.Path) -> None:
    """The evidence of a fingerprint keeps each workspace read with its answer: it holds on the
    disk as it was and fails through a view that removes the link; once the link is gone from
    the disk, the memo is no longer reusable."""
    root = link.parents[2]
    with fingerprint.stage_fingerprint_scope("p/s", None) as scope:
        fingerprint._portable_path(str(link), root)
    evidence = scope["source_evidence"]

    assert evidence.located == {("path", str(link)): str(root / "lib" / "helpers.py")}
    assert evidence.holds_through(None)
    assert not evidence.holds_through(_helper_foresee(_helper_removed(link.parent)))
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

    assert failed[("user", _MODULE)] is True
    assert fingerprint.located_hold(failed, None)
    assert not fingerprint.located_hold(
        failed, _helper_foresee(_helper_removed(search / f"{_MODULE}.py"))
    )


@pytest.mark.usefixtures("same_stat_project")
def test_a_manifest_read_through_a_view_queues_no_cache_row() -> None:
    """A stage's manifest computed through a prediction's view is kept out of the manifest
    cache, which the run and every other computation read; the same computation on the disk
    queues its row."""
    with fingerprint.stage_fingerprint_scope("t/s", lock.ForeseenStores.empty(None)):
        fingerprint.get_stage_fingerprint_cached("t/s", _helper_stage)
    assert not any(fingerprint._pending_manifest_writes.values())

    with fingerprint.stage_fingerprint_scope("t/s", None):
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

    with fingerprint.stage_fingerprint_scope("t/s", lock.ForeseenStores.empty(None)):
        fingerprint.hash_function_ast(module.vr_ast_stage)
    assert not any(fingerprint._pending_ast_writes.values())

    fingerprint._hash_function_ast_cache.clear()
    with fingerprint.stage_fingerprint_scope("t/s", None):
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

    with fingerprint.stage_fingerprint_scope("t/s", lock.ForeseenStores.empty(None)):
        through_view = fingerprint.hash_function_ast(module.vr_ast_read)
    assert asked == []
    assert through_view != "row-hash"

    fingerprint._hash_function_ast_cache.clear()
    with fingerprint.stage_fingerprint_scope("t/s", None):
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

    found = view_finder.path_spec(_MODULE, [str(entry), str(search)], _helper_foresee(view))
    walked = [
        fingerprint._is_user_module_name(name, foresee=_helper_foresee(view))
        for name in ("gen.sub", "absent_mod")
    ]
    worker = loaded_source.find_worker_spec("gen.sub", _helper_foresee(view))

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

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", None):
        assert fingerprint._memoized("view-read-test", _helper_stage, locate)
        removal.unlink(module)
        result, _evidence = fingerprint.until_current(compute)

    assert result == (False, False)
    assert len(attempts) == 1


def test_a_fingerprint_whose_read_keeps_changing_gives_up_naming_the_read(
    search: pathlib.Path,
) -> None:
    """A module that a writer no run notes (a user's, or a worker's output) keeps adding and
    removing while the fingerprint reads it answers otherwise, made again once each attempt
    ends, than the attempt read it: `until_current` gives up after a fixed number of attempts
    with an error that names the read, instead of retrying without end."""
    module = search / f"{_MODULE}.py"
    attempts = list[int]()

    def compute() -> tuple[bool, bool]:
        attempts.append(len(attempts))
        assert len(attempts) <= 100, "until_current retried without end"
        module.write_text("VALUE = 1\n")
        importlib.invalidate_caches()
        first = fingerprint._locates_user_module(_MODULE)
        module.unlink()
        importlib.invalidate_caches()
        return first, fingerprint._locates_user_module(_MODULE)

    with (
        fingerprint.stage_fingerprint_scope("p/s", None),
        pytest.raises(exceptions.PivotError, match=f"user {_MODULE}"),
    ):
        fingerprint.until_current(compute)

    assert len(attempts) == fingerprint._ATTEMPTS


def test_a_folder_made_once_between_two_reads_of_a_view_costs_one_retry(
    search: pathlib.Path,
) -> None:
    """A stage's process makes the first folder of its output beside the project's modules, which
    the run notes only once that process returns. A prediction's view then still holds a module
    lookup, with the listing it read, from before: the next module's lookup lists the new folder.
    One more attempt reads both anew, instead of eight that each meet the kept listing."""
    for name in (_MODULE, f"{_MODULE}_other"):
        (search / f"{name}.py").write_text("VALUE = 1\n")
    importlib.invalidate_caches()
    foresee = lock.ForeseenStores.empty(None)
    attempts = list[int]()

    def compute() -> tuple[bool, bool]:
        attempts.append(len(attempts))
        return (
            fingerprint._locates_user_module(_MODULE),
            fingerprint._locates_user_module(f"{_MODULE}_other"),
        )

    with fingerprint.stage_fingerprint_scope("p/s", foresee):
        assert fingerprint._locates_user_module(_MODULE)
        (search / "data").mkdir()
        result, _evidence = fingerprint.until_current(compute)

    assert result == (True, True)
    assert len(attempts) == 2


def test_a_cached_verdict_whose_file_a_user_removed_is_made_again(tmp_path: pathlib.Path) -> None:
    """A verdict the user-code cache keeps on the disk rests on whether a file stands at the
    function's code name. Once a user (no write of the run) removes the file, the next pass
    makes the verdict again as its own read of the file gives it: the cache's old answer
    beside that read would make every attempt see a change, and the fingerprint give up."""
    source = tmp_path.resolve() / "gen_src.py"
    source.write_text("def op():\n    return 1\n")
    namespace: dict[str, object] = {"__name__": "vr_gen_src"}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    op = namespace["op"]
    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", None):
        assert fingerprint.is_user_code(op)
    source.unlink()

    def compute() -> tuple[bool, bool]:
        return fingerprint.is_user_code(op), fingerprint._is_user_source_file(str(source))

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", None):
        assert fingerprint.until_current(compute)[0] == (False, False)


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
    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", None):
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

    assert fingerprint._is_user_module_name("vr_ns.b", foresee=_helper_foresee(view))
    assert not fingerprint._is_user_module_name("vr_ns.b", foresee=None)
    (second / "vr_ns").mkdir()
    (second / "vr_ns" / "b.py").write_text("VALUE = 2\n")
    run_writes.disk_written()
    assert fingerprint._is_user_module_name("vr_ns.b", foresee=None)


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

    spec = import_origin.find_spec(
        name, [str(root)], path_finder=functools.partial(view_finder.path_spec, foresee=None)
    )

    assert spec is not None and spec.origin == str(package / "__init__.py"), spec
    shutil.rmtree(package)
    view = workspace.Foreseen.empty()
    view.restore(package, _helper_package("__init__.py"))
    found = import_origin.find_spec(
        name,
        [str(root)],
        path_finder=functools.partial(view_finder.path_spec, foresee=_helper_foresee(view)),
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

    oracle = importlib.machinery.PathFinder.find_spec("vr_zns", [str(archive)])
    assert oracle is not None and oracle.submodule_search_locations is not None
    for foresee in (None, _helper_foresee(view)):
        path_finder = functools.partial(view_finder.path_spec, foresee=foresee)
        namespace = import_origin.find_spec("vr_zns", [str(archive)], path_finder=path_finder)
        module = import_origin.find_spec("vr_zns.mod", [str(archive)], path_finder=path_finder)
        deep = import_origin.find_spec("vr_zns.inner.deep", [str(archive)], path_finder=path_finder)

        assert namespace is not None
        assert namespace.submodule_search_locations == list(oracle.submodule_search_locations)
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

    worker = loaded_source.find_worker_spec(_MODULE, _helper_foresee(view))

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

    assert view_finder.path_spec(_MODULE, [str(search)], _helper_foresee(view)) is None
    tabled = view_finder.path_spec("vr_tabled", [str(search)], _helper_foresee(view))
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

    spec = view_finder.path_spec(_MODULE, [str(search)], _helper_foresee(view))

    if found:
        assert spec is not None and spec.origin == str(search / f"{_MODULE}.nbpy")
    else:
        assert spec is None
    assert view_finder.path_spec(_MODULE, [str(search)], None) is None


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
        spec = view_finder.path_spec(_MODULE, [str(entry)], _helper_foresee(view))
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
    cache_root = tmp_path.resolve() / "cache"
    target = cache.get_cache_path(cache_root, "abcdef0123456789")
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
    lookup = functools.partial(
        view_finder.path_spec,
        foresee=lock.ForeseenStores(cache.Published(cache_root), view) if through_view else None,
    )

    module = import_origin.find_spec("vr_zmod", [str(entry)], path_finder=lookup)
    nested = import_origin.find_spec("vr_zns.mod", [str(entry)], path_finder=lookup)

    if through_view:
        assert module is not None and module.origin == str(entry / "vr_zmod.py")
        assert nested is not None and nested.origin == str(entry / "vr_zns" / "mod.py")
    else:
        assert module is None
        assert nested is None
    assert dict(vars(zipimport)["_zip_directory_cache"]) == held


def _helper_turned_entry(
    tmp_path: pathlib.Path, on_disk: str
) -> tuple[pathlib.Path, lock.ForeseenStores, str, str]:
    """Search path entry `search/lib`, a zip archive (`on_disk` "zip") or a directory on the
    disk, and the stores of a view whose restore turns it into the other kind: the entry, the
    stores, the module the restored kind holds and the one only the disk's kind holds."""
    entry = tmp_path.resolve() / "search" / "lib"
    entry.parent.mkdir()
    cache_root = tmp_path.resolve() / "cache"
    data = _helper_archive(tmp_path / "made.zip")
    zip_hash = helpers.store_bytes(cache_root, data)
    module_hash = helpers.store_bytes(cache_root, b"VALUE = 3\n")
    archive = cache.get_cache_path(cache_root, zip_hash)
    size = len(data)
    view = workspace.Foreseen.empty()
    stores = lock.ForeseenStores(cache.Published(cache_root), view)
    if on_disk == "zip":
        shutil.copyfile(archive, entry)
        view.restore(
            entry,
            restore_record.Restored(
                types.DirHash(hash="fedcba9876543210", size=10, nfiles=1),
                listing.DirListing(
                    files=[
                        types.DirManifestEntry(
                            relpath="vr_dmod.py", hash=module_hash, size=10, isexec=False
                        )
                    ],
                    empty_dirs=[],
                ),
            ),
        )
        return entry, stores, "vr_dmod", "vr_zmod"
    entry.mkdir()
    (entry / "vr_dmod.py").write_text("VALUE = 3\n")
    view.restore(
        entry,
        restore_record.Restored(
            types.FileHash(hash=zip_hash, isexec=False),
            None,
            size=size,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.COPY, archive)},
        ),
    )
    return entry, stores, "vr_zmod", "vr_dmod"


@pytest.mark.parametrize(
    ("on_disk", "through_view"),
    [
        pytest.param("zip", True, id="ZK1-zip-restored-as-directory"),
        pytest.param("directory", True, id="ZK2-directory-restored-as-zip"),
        pytest.param("zip", False, id="ZK0-zip-on-the-disk"),
    ],
)
def test_a_search_path_entry_a_restore_turns_into_the_other_kind_is_read_as_that_kind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, on_disk: str, through_view: bool
) -> None:
    """A search path entry that is a zip archive on the disk, which the run's start replaces with a
    restored directory, is searched as that directory through the view, and one that is a
    directory replaced with a restored zip archive is read as that archive, as a new worker's
    path hooks take the entry once the restore ran. On the disk the zip archive is read."""
    entry, stores, found, absent = _helper_turned_entry(tmp_path, on_disk)
    if not through_view:
        found, absent = "vr_zmod", "vr_dmod"
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    held = dict(vars(zipimport)["_zip_directory_cache"])
    lookup = functools.partial(view_finder.path_spec, foresee=stores if through_view else None)

    spec = import_origin.find_spec(found, [str(entry)], path_finder=lookup)

    assert spec is not None and spec.origin == str(entry / f"{found}.py")
    assert import_origin.find_spec(absent, [str(entry)], path_finder=lookup) is None
    assert dict(vars(zipimport)["_zip_directory_cache"]) == held


@pytest.mark.parametrize(
    "on_disk",
    [
        pytest.param("zip", id="ZK1C-zip-restored-as-directory"),
        pytest.param("directory", id="ZK2C-directory-restored-as-zip"),
    ],
)
def test_a_child_reads_a_search_path_entry_a_restore_turns_into_the_other_kind_as_that_kind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, on_disk: str
) -> None:
    """ZK1 and ZK2 in a child: its overlay, installed over the import system's path finder with
    the records of the prediction's view, wraps the finder the disk's entry has (zipimport's or
    Python's filesystem finder) and reads the entry as the restored kind."""
    entry, stores, found, absent = _helper_turned_entry(tmp_path, on_disk)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    path_finder = importlib.machinery.PathFinder
    monkeypatch.setattr(
        path_finder, "_path_importer_cache", vars(path_finder)["_path_importer_cache"]
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    with contextlib.ExitStack() as scratch:
        child = restored_load.Overlay(
            restored_records.RecordsBackend(
                view_finder.overlay_records(stores, scratch).records, path_walk
            ),
            path_walk,
            restored_archive,
        )
        child.install(path_finder)
        try:
            spec = path_finder.find_spec(found, [str(entry)])
            missing = path_finder.find_spec(absent, [str(entry)])
        finally:
            child.close()

    assert spec is not None and spec.origin == str(entry / f"{found}.py"), spec
    assert missing is None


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

    spec = view_finder.path_spec("vr_zmod", [str(entry)], _helper_foresee(view))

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

    with fingerprint.stage_fingerprint_scope(
        "p/s", _helper_foresee(_helper_removed(root / removed))
    ):
        assert loaded_source.worker_origin("vr_held_ns") == worker
        loaded_source.check_worker_imports(manifest, ())
    removal.clear_path(root / removed)
    with fingerprint.stage_fingerprint_scope("p/s", None):
        assert loaded_source.worker_origin("vr_held_ns") == worker
        loaded_source.check_worker_imports(manifest, ())


def test_a_relative_search_path_entry_is_looked_up_in_the_working_directory_through_a_view(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`sys.path_importer_cache` holds a finder of the relative entry `src` made where `a` was
    the working directory. Once it is `b`, a new worker makes its own finder of `src` there, so
    the lookup through a prediction's view finds `b/src/vr_rel.py`, not `a`'s."""
    root = tmp_path.resolve()
    for directory in ("a", "b"):
        (root / directory / "src").mkdir(parents=True)
        (root / directory / "src" / "vr_rel.py").write_text("")
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.chdir(root / "a")
    held = importlib.machinery.PathFinder.find_spec("vr_rel", ["src"])
    assert held is not None and held.origin == str(root / "a" / "src" / "vr_rel.py"), held
    monkeypatch.chdir(root / "b")

    spec = view_finder.path_spec("vr_rel", ["src"], _helper_foresee(workspace.Foreseen.empty()))

    assert spec is not None and spec.origin == str(root / "b" / "src" / "vr_rel.py"), spec


def test_a_held_namespace_package_whose_portions_the_writes_all_remove_keeps_those_it_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program held namespace package `vr_gone_ns`, with portions in `first` and `second`;
    since, `third/vr_gone_ns` was made on the disk, which the package's portions do not hold
    until the import caches change. The run's writes remove all three: once they ran, the
    package computes its portions again, finds none, and keeps those it held. Through the
    prediction's view it keeps them too, never asking the disk, where `third` holds one."""
    root = tmp_path.resolve()
    for directory in ("first/vr_gone_ns", "second/vr_gone_ns", "third"):
        (root / directory).mkdir(parents=True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    entries = [str(root / directory) for directory in ("first", "second", "third")]
    monkeypatch.setattr(sys, "path", [*entries, *sys.path])
    module = _helper_held_namespace(monkeypatch, "vr_gone_ns", entries)
    held = list(module.__path__)
    (root / "third" / "vr_gone_ns").mkdir()
    portions = [pathlib.Path(entry) / "vr_gone_ns" for entry in entries]
    view = workspace.Foreseen.empty()
    view.remove(portions)

    predicted = view_finder.namespace_spec("vr_gone_ns", None, _helper_foresee(view))
    for portion in portions:
        portion.rmdir()
    importlib.invalidate_caches()

    assert predicted.submodule_search_locations == list(module.__path__) == held


def _helper_editable(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> pathlib.Path:
    """setuptools' editable finder installed in this process, mapping top-level `name` to
    `src/<name>` under `root`, outside `sys.path`; that path."""
    mapped = root / "src" / name
    mapped.parent.mkdir(parents=True, exist_ok=True)
    editable_finders.install_setuptools(monkeypatch, "vr_edit", {name: str(mapped)})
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

    assert fingerprint._is_user_module_name(lookup, foresee=None) == on_disk
    assert fingerprint._is_user_module_name(lookup, foresee=_helper_foresee(view)) == through_view
    worker = loaded_source.find_worker_spec(lookup, _helper_foresee(view)).origin
    assert worker == (("file", str(origin)) if through_view else None), worker


def test_an_editable_finder_whose_table_is_not_recognised_is_asked_as_it_is(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """setuptools' editable finder whose table holds a name that is not a string is asked as it
    is through a view, reading the disk, with no failure: the module file a restore of the run
    leaves is not found."""
    root = tmp_path.resolve()
    mapped = _helper_editable(root, monkeypatch, "vr_edit_mod")
    module = sys.modules[editable_finders.setuptools_module("vr_edit")]
    monkeypatch.setattr(module, "MAPPING", {**module.MAPPING, 0: str(mapped)})
    view = workspace.Foreseen.empty()
    view.restore(mapped.with_suffix(".py"), _FILE)

    assert not fingerprint._is_user_module_name("vr_edit_mod", foresee=_helper_foresee(view))
    assert loaded_source.find_worker_spec("vr_edit_mod", _helper_foresee(view)).origin is None


def _helper_first_removed(
    view: workspace.Foreseen, first: pathlib.Path, second: pathlib.Path
) -> None:
    """The run removes `first`; `second` stands."""
    del second
    view.remove([first])


def _helper_second_restored(
    view: workspace.Foreseen, first: pathlib.Path, second: pathlib.Path
) -> None:
    """Neither stands on the disk; the run restores `second`."""
    first.unlink()
    second.unlink()
    view.restore(second, _FILE)


def _helper_both_standing(
    view: workspace.Foreseen, first: pathlib.Path, second: pathlib.Path
) -> None:
    """Both stand; the run writes neither."""
    del view, first, second


def _helper_first_restored(
    view: workspace.Foreseen, first: pathlib.Path, second: pathlib.Path
) -> None:
    """`first` is absent on the disk and the run restores it; `second` stands."""
    del second
    first.unlink()
    view.restore(first, _FILE)


@pytest.mark.parametrize(
    ("write", "found"),
    [
        pytest.param(_helper_first_removed, "second", id="first-removed-second-present"),
        pytest.param(_helper_second_restored, "second", id="first-absent-second-restored"),
        pytest.param(_helper_both_standing, "first", id="both-present-first-found"),
        pytest.param(_helper_first_restored, "first", id="first-restored-second-present"),
    ],
)
def test_the_parent_asks_two_editable_finders_in_order_each_none_falling_through(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    write: "Callable[[workspace.Foreseen, pathlib.Path, pathlib.Path], None]",
    found: str,
) -> None:
    """Two recognised setuptools editable finders map `vr_two_mod`, the first to `first`, the
    second to `second`. Where the first one's file stands as the run's writes leave it (both
    stand, or a restore leaves the first's), the parent's lookup through the view
    (`view_finder.find_spec`) finds it, asking the finders in `sys.meta_path` order; where the
    writes remove it, or it is absent and a restore leaves the second's, it takes the first
    one's None as no answer and finds the second one's file, as the run's import does."""
    first_file = tmp_path / "first" / "vr_two_mod.py"
    second_file = tmp_path / "second" / "vr_two_mod.py"
    for file in (first_file, second_file):
        file.parent.mkdir()
        file.write_text("VALUE = 1\n")
    first = editable_finders.install_setuptools(
        monkeypatch, "vr_two_first", {"vr_two_mod": str(first_file.with_suffix(""))}
    )
    second = editable_finders.install_setuptools(
        monkeypatch, "vr_two_second", {"vr_two_mod": str(second_file.with_suffix(""))}
    )
    monkeypatch.setattr(
        sys,
        "meta_path",
        [importlib.machinery.PathFinder, first._EditableFinder, second._EditableFinder],
    )
    monkeypatch.delitem(sys.modules, "vr_two_mod", raising=False)
    view = workspace.Foreseen.empty()
    write(view, first_file, second_file)

    spec = view_finder.find_spec("vr_two_mod", [], _helper_foresee(view))

    assert spec is not None and spec.origin == str(tmp_path / found / "vr_two_mod.py"), spec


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
    module = editable_finders.install_setuptools(
        monkeypatch, "vr_ens", {"vr_ens": str(impl)}, {"vr_ens": [], "vr_ens.sub": []}
    )
    for name in ("vr_ens", "vr_ens.sub", "vr_ens.sub.mod"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    assert module.PATH_PLACEHOLDER in loaded_source.worker_path()
    assert fingerprint._is_user_module_name("vr_ens.sub.mod", foresee=None)
    worker = loaded_source.find_worker_spec("vr_ens.sub.mod", None)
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

    with fingerprint.stage_fingerprint_scope("t/s", None):
        manifest = fingerprint.get_stage_fingerprint_cached("t/s", module.vr_reuse_stage)
    assert "byname:vr_lp.extra_mod" in manifest
    fingerprint.flush_manifest_cache()
    (root / "extra" / "extra_mod.py").write_text("VALUE = 1\n")
    run_writes.disk_written()

    assert loaded_source.find_worker_spec("vr_lp.extra_mod", None).origin is None
    with (
        pytest.raises(exceptions.StageDefinitionError, match="vr_lp.extra_mod"),
        fingerprint.stage_fingerprint_scope("t/s", None),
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

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", None):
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
        fingerprint.stage_fingerprint_scope("p/s", None),
    ):
        assert loaded_source.worker_spec(package.name).origin is None
        restored = stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: record},
            state_db,
            report_changes=True,
            published=cache.Published(store.cache_dir),
            through=disk.DISK,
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
        fingerprint.stage_fingerprint_scope("p/s", None),
    ):
        assert loaded_source.worker_spec(package.name).origin is None
        restored = stage_files.restore_outputs_to_hashes(
            store,
            [ref],
            {ref.identity: record},
            state_db,
            report_changes=True,
            published=cache.Published(store.cache_dir),
            through=disk.DISK,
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

    with fingerprint.stage_fingerprint_scope("p/s", _helper_foresee(view)):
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

    with fingerprint.stage_fingerprint_scope("p/s", _helper_foresee(view)):
        assert fingerprint._sourceless_function_form(module.made, builder)[0] == "external"
    assert fingerprint._sourceless_function_form(module.made, builder)[0] == "code"


def _helper_sourceless_class(source: pathlib.Path) -> type:
    """A class with no source of its own that holds `op`, a function compiled under the file name
    `source` in globals no module holds."""
    namespace: dict[str, object] = {"__name__": "vr_gen_src"}
    exec(compile("def op():\n    return 1\n", str(source), "exec"), namespace)
    return type("VrMade", (), {"op": namespace["op"], "__module__": "vr_gen_src"})


@pytest.mark.parametrize(
    "view_first", [pytest.param(True, id="view-first"), pytest.param(False, id="disk-first")]
)
def test_a_hash_and_a_verdict_read_through_a_view_reach_no_disk_computation(
    tmp_path: pathlib.Path, view_first: bool
) -> None:
    """A class with no source holds a function compiled under the name of a file that a restore
    of the run's leaves and the disk lacks. Its hash and the function's verdict as user code,
    read through the prediction's view, differ from the disk's; in one process, in either order,
    each answers as a fresh computation does, so neither memory cache carries one into the
    other."""
    source = tmp_path.resolve() / "gen_src.py"
    view = workspace.Foreseen.empty()
    view.restore(source, _FILE)
    made = _helper_sourceless_class(source)

    def answers(scope: workspace.Foreseen | None, target: type) -> tuple[str, bool]:
        with fingerprint.stage_fingerprint_scope(
            "p/s", None if scope is None else _helper_foresee(scope)
        ):
            return fingerprint.hash_function_ast(target), fingerprint.is_user_code(
                vars(target)["op"]
            )

    order = (view, None) if view_first else (None, view)
    first, second = (answers(scope, made) for scope in order)
    fresh_first, fresh_second = (
        answers(scope, _helper_sourceless_class(source)) for scope in order
    )

    assert (first, second) == (fresh_first, fresh_second)
    viewed, disk = (first, second) if view_first else (second, first)
    assert viewed[1] and not disk[1]
    assert viewed[0] != disk[0]


class _NoLoaderFinder:
    """A search path entry finder of a third-party hook that answers a spec with no loader and
    the location list `locations`."""

    locations: list[str] | None

    def __init__(self, locations: list[str] | None) -> None:
        self.locations = locations

    def find_spec(
        self, fullname: str, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        del target
        spec = importlib.machinery.ModuleSpec(fullname, None)
        spec.submodule_search_locations = self.locations
        return spec


@pytest.mark.parametrize(
    "locations", [pytest.param(None, id="no-list"), pytest.param([], id="empty-list")]
)
def test_a_spec_missing_its_loader_is_looked_up_as_the_import_system_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, locations: list[str] | None
) -> None:
    """A search path entry whose finder answers a spec with no loader, ahead of a directory that
    holds the module. With no location list the lookup raises `ImportError`, as `PathFinder`
    raises it for the import, and a worker's predicted origin is unknown; with an empty one it
    goes on to the directory, as `PathFinder` does."""
    hooked = tmp_path.resolve() / "hooked"
    hooked.mkdir()
    library = tmp_path.resolve() / "libdir"
    library.mkdir()
    (library / "vr_badns.py").write_text("VALUE = 1\n")

    def hook(entry: str) -> _NoLoaderFinder:
        if entry != str(hooked):
            raise ImportError(entry)
        return _NoLoaderFinder(locations)

    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(hooked), None)
    path = [str(hooked), str(library)]

    if locations is None:
        with pytest.raises(ImportError, match="spec missing loader"):
            importlib.machinery.PathFinder.find_spec("vr_badns", path)
        sys.path_importer_cache.pop(str(hooked), None)
        with pytest.raises(ImportError, match="spec missing loader"):
            view_finder.path_spec("vr_badns", path, None)
        origin: object = ("unknown", "ImportError: spec missing loader")
    else:
        found = importlib.machinery.PathFinder.find_spec("vr_badns", path)
        assert found is not None
        assert found.origin == str(library / "vr_badns.py")
        sys.path_importer_cache.pop(str(hooked), None)
        spec = view_finder.path_spec("vr_badns", path, None)
        assert spec is not None
        assert spec.origin == found.origin
        origin = ("file", str(library / "vr_badns.py"))
    monkeypatch.setattr(sys, "path", [*path, *sys.path])
    assert loaded_source.find_worker_spec("vr_badns", None).origin == origin


def test_a_user_lookup_is_asked_once_per_pass_until_the_run_writes(
    search: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two reuses of manifest-cache rows inside one fingerprint pass that recorded the same
    user-module lookup ask it once: the pass memo keeps it, as it keeps a worker's lookup. A
    batch of the run's writes between two reuses makes the next ask it again."""
    asked = list[str]()
    real = fingerprint._is_user_module_name

    def counting(
        name: str,
        *,
        foresee: lock.ForeseenStores | None,
        observe: "Callable[[str, str, object], None] | None" = None,
    ) -> bool:
        asked.append(name)
        return real(name, foresee=foresee, observe=observe)

    monkeypatch.setattr(fingerprint, "_is_user_module_name", counting)
    del search

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", None):
        assert fingerprint._user_reads_hold([[_MODULE, False]])
        assert fingerprint._user_reads_hold([[_MODULE, False]])
        assert asked == [_MODULE]
        run_writes.disk_written()
        assert fingerprint._user_reads_hold([[_MODULE, False]])

    assert asked == [_MODULE, _MODULE]


def test_code_no_record_holds_is_judged_by_its_file_as_the_view_holds_it(
    tmp_path: pathlib.Path,
) -> None:
    """A function compiled under the name of a file that a restore of the run's leaves and the
    disk lacks, in globals no module holds. Through the view its file stands, so it is code
    whose source Pivot cannot read (a witness with no digest, which marks the stage
    `unreadable-source:`), as the run judges it once its restore wrote the file; on the disk it
    has no source file. The read is kept in the fingerprint's evidence."""
    source = tmp_path.resolve() / "gen_src.py"
    view = workspace.Foreseen.empty()
    view.restore(source, _FILE)
    namespace: dict[str, object] = {"__name__": "vr_gen_src"}
    exec(compile("def op():\n    return 1\n", str(source), "exec"), namespace)
    op = namespace["op"]

    with fingerprint.stage_fingerprint_scope("p/s", _helper_foresee(view)) as scope:
        viewed = loaded_source.source_witness(op)

    assert viewed is not None
    assert viewed.loaded.digest is None
    assert scope["source_evidence"].located[("stands", str(source))] is True
    assert loaded_source.source_witness(op) is None


_CODE_FILE_PIPELINE = (
    b"import pathlib\n\n"
    + b"from pivot import compose\n\n"
    + b"_GEN = str(pathlib.Path(__file__).resolve().parent / 'gen_src.py')\n"
    + b"_NAMESPACE = {'__name__': 'json'}\n"
    + b"exec(compile('def op():\\n    return 1\\n', _GEN, 'exec'), _NAMESPACE)\n"
    + b"op = _NAMESPACE['op']\n\n\n"
    + b"def stage() -> str:\n    return str(op())\n\n\n"
    + b"with compose.Pipeline('code') as pipeline:\n    compose.stage(stage)()\n"
)


def test_a_registered_fingerprint_is_computed_again_once_the_run_restores_a_code_file(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage calls a function compiled under the name of `gen_src.py`, which the disk lacks: the
    registry's fingerprint judges it library code. Once the run's restore writes the file, the
    registry does not reuse that fingerprint: it gives what a fresh computation gives, where
    the function is user code."""
    stage = source_races.load_stage(same_stat_project, monkeypatch, _CODE_FILE_PIPELINE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "code/stage"
    info = pipeline.get_stage(name)
    before = dict(pipeline.ensure_fingerprint(name))

    (same_stat_project / "gen_src.py").write_text("def op():\n    return 1\n")
    run_writes.disk_written()

    after = pipeline.ensure_fingerprint(name)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert after == fresh
    assert after != before


def test_a_reuse_check_inside_a_pass_takes_the_pass_answer_until_the_run_writes(
    tmp_path: pathlib.Path,
) -> None:
    """A fingerprint's evidence holds that a file stands at a code object's name. Inside a
    fingerprint pass, a re-check through the stage scope's own view takes the pass's answer:
    after a user removes the file it still holds, as every other read of that pass does, while
    a view that is not the scope's reads the disk now. Once the run notes a write, the re-check
    asks again and fails."""
    source = tmp_path.resolve() / "gen_src.py"
    source.write_text("VALUE = 1\n")
    with fingerprint.stage_fingerprint_scope("p/s", None) as scope:
        assert fingerprint._is_user_source_file(str(source))
    evidence = scope["source_evidence"]

    with fingerprint.fingerprint_pass():
        assert evidence.holds_through(None)
        source.unlink()
        assert evidence.holds_through(None)
        assert not evidence.holds_through(lock.ForeseenStores.empty(None))
        run_writes.disk_written()
        assert not evidence.holds_through(None)
    assert not evidence.holds_through(None)


# A held namespace package's parent path as the run reads it, the zipimport cache its check leaves,
# and an archive a download of the run publishes.

_PKGUTIL_INIT = "import pkgutil\n\n__path__ = pkgutil.extend_path(__path__, __name__)\n"


def _helper_held_namespace(
    monkeypatch: pytest.MonkeyPatch, name: str, path: "Sequence[str]"
) -> "ModuleType":
    """Namespace package `name`, found in the directories `path` as an import finds it, so its
    portions are the import system's own, computed again once its parent's path or the import
    caches change; held in `sys.modules` until the test ends."""
    spec = importlib.machinery.PathFinder.find_spec(name, path)
    assert spec is not None and import_origin.recomputed(spec), spec
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _helper_unconfirmed(names: list[str], changes: object, foresee: object) -> object:
    """`loaded_source._confirm`, which no case here reaches: a suspect would start an
    interpreter to confirm it."""
    del changes, foresee
    raise AssertionError(f"a confirming interpreter was started for {names}")


@pytest.mark.parametrize(
    ("write", "portions"),
    [
        pytest.param("removed", ("liba",), id="VN2-parent-portion-removed"),
        pytest.param("restored", ("liba",), id="VN2R-parent-restored-without-it"),
        pytest.param("elsewhere", ("liba", "mk"), id="VN2C-no-portion-touched"),
    ],
)
def test_a_nested_held_namespace_package_is_compared_by_the_portions_the_run_computes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, write: str, portions: tuple[str]
) -> None:
    """A program held namespace packages `vr_nest` and `vr_nest.sub`, each with portions in
    `liba` and `mk`, before it ran Pivot, and a stage covers both. A write of the run before the
    stage removes `mk/vr_nest`, or restores `mk` without it: the run computes `vr_nest.sub`'s
    portions again over its parent's as that write leaves them, so the prediction compares the
    worker's place with those, and finds no suspect; where the write touches no portion, both
    keep the portions the program loaded."""
    root = tmp_path.resolve()
    for directory in ("liba/vr_nest/sub", "mk/vr_nest/sub", "other"):
        (root / directory).mkdir(parents=True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(root / "mk"))
    monkeypatch.syspath_prepend(str(root / "liba"))
    top = _helper_held_namespace(monkeypatch, "vr_nest", [str(root / "liba"), str(root / "mk")])
    sub = _helper_held_namespace(monkeypatch, "vr_nest.sub", list(top.__path__))
    monkeypatch.setattr(loaded_source, "_held", {"vr_nest": top, "vr_nest.sub": sub})
    monkeypatch.setattr(loaded_source, "_confirm", _helper_unconfirmed)
    manifest = {"module:vr_nest": "", "module:vr_nest.sub": ""}
    worker = ("namespace", *(str(root / portion / "vr_nest" / "sub") for portion in portions))
    view = workspace.Foreseen.empty()
    if write == "removed":
        view.remove([root / "mk" / "vr_nest"])
    elif write == "restored":
        view.restore(root / "mk", _helper_package("other.txt"))
    else:
        view.remove([root / "other"])

    with fingerprint.stage_fingerprint_scope("p/s", _helper_foresee(view)):
        assert loaded_source.worker_origin("vr_nest.sub") == worker
        loaded_source.check_worker_imports(manifest, ())
    removal.clear_path(root / ("other" if write == "elsewhere" else "mk/vr_nest"))
    with fingerprint.stage_fingerprint_scope("p/s", None):
        assert loaded_source.worker_origin("vr_nest.sub") == worker
        loaded_source.check_worker_imports(manifest, ())


def _helper_extended_package(monkeypatch: pytest.MonkeyPatch, holder: pathlib.Path) -> "ModuleType":
    """Regular package `vr_pp` loaded from `holder/vr_pp/__init__.py`, which extends its
    `__path__` to each `vr_pp` directory of `sys.path` (`pkgutil.extend_path`); held in
    `sys.modules` until the test ends."""
    spec = importlib.util.spec_from_file_location(
        "vr_pp", holder / "vr_pp" / "__init__.py", submodule_search_locations=[]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vr_pp", module)
    spec.loader.exec_module(module)
    return module


def _helper_extended_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """`vr_pp` in `a` and `b`, both on `sys.path`, each `__init__` extending its `__path__`, each
    with a portion of namespace package `vr_pp.ns`; and `other`. Their resolved parent."""
    root = tmp_path.resolve()
    for portion in ("a", "b"):
        (root / portion / "vr_pp" / "ns").mkdir(parents=True)
        (root / portion / "vr_pp" / "__init__.py").write_text(_PKGUTIL_INIT)
    (root / "other").mkdir()
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(root / "b"))
    monkeypatch.syspath_prepend(str(root / "a"))
    return root


def _helper_confirming(
    monkeypatch: pytest.MonkeyPatch, fresh: dict[str, tuple[str, ...]]
) -> list[list[str]]:
    """`loaded_source._confirm`, answering for each name what an interpreter's fresh import of
    its package finds (`fresh`, read when it is asked), startup importing none, so no process
    starts; each confirmation's names, in order. A session confirms afresh."""
    asked = list[list[str]]()

    def confirm(
        names: list[str], changes: view_finder.OverlayRecords, foresee: object
    ) -> tuple[dict[str, tuple[tuple[str, ...] | None, bool]], None]:
        del changes, foresee
        asked.append(list(names))
        return {name: (fresh.get(name), False) for name in names}, None

    monkeypatch.setattr(loaded_source, "_confirm", confirm)
    monkeypatch.setattr(loaded_source, "_confirmed_held", set[tuple[tuple[object, ...], str]]())
    return asked


def _helper_extended_held(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple["ModuleType", "ModuleType"]:
    """`vr_pp` held from `a`, its `__path__` extended to `a/vr_pp` and `b/vr_pp` while its spec
    holds `a/vr_pp` alone, and namespace package `vr_pp.ns` held with its portions in both."""
    package = _helper_extended_package(monkeypatch, root / "a")
    assert package.__path__ == [str(root / "a" / "vr_pp"), str(root / "b" / "vr_pp")]
    assert package.__spec__ is not None
    assert package.__spec__.submodule_search_locations == [str(root / "a" / "vr_pp")]
    held = _helper_held_namespace(monkeypatch, "vr_pp.ns", package.__path__)
    monkeypatch.setattr(loaded_source, "_held", {"vr_pp": package, "vr_pp.ns": held})
    return package, held


def _helper_ns(root: pathlib.Path, *portions: str) -> tuple[str, ...]:
    """The origin of a namespace package `vr_pp.ns` with a portion under each of `portions`."""
    return ("namespace", *(str(root / portion / "vr_pp" / "ns") for portion in portions))


@pytest.mark.parametrize(
    ("removed", "confirmed"),
    [
        pytest.param("b/vr_pp/ns", False, id="VN3-extended-portion-removed"),
        pytest.param("other", True, id="VN3C-no-portion-touched"),
    ],
)
def test_a_held_namespace_package_in_an_extended_package_path_is_compared_by_that_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, removed: str, confirmed: bool
) -> None:
    """A program held regular package `vr_pp`, whose `__init__` extends its `__path__` to
    `a/vr_pp` and `b/vr_pp` while its spec holds `a/vr_pp` alone, and namespace package
    `vr_pp.ns`, with portions in both, before it ran Pivot; a stage covers `vr_pp.ns`. This
    process predicts a worker's place from the spec, `a/vr_pp/ns` alone. Where a write of the run
    before the stage removes `b/vr_pp/ns`, the run computes the held package's portions again
    over `vr_pp.__path__`, `a`'s alone, as the prediction does: no suspect. Where the write
    touches no portion, the held package keeps both portions; the prediction suspects it, and an
    interpreter that imports `vr_pp` as a worker does, its `__init__` run, finds both, so neither
    the prediction nor the run refuses the stage."""
    root = _helper_extended_project(tmp_path, monkeypatch)
    _helper_extended_held(root, monkeypatch)
    asked = _helper_confirming(monkeypatch, {"vr_pp.ns": _helper_ns(root, "a", "b")})
    manifest = {"module:vr_pp.ns": ""}

    with fingerprint.stage_fingerprint_scope(
        "p/s", _helper_foresee(_helper_removed(root / removed))
    ):
        assert loaded_source.worker_origin("vr_pp.ns") == _helper_ns(root, "a")
        loaded_source.check_worker_imports(manifest, ())
    assert asked == ([["vr_pp.ns"]] if confirmed else [])
    removal.clear_path(root / removed)
    with fingerprint.stage_fingerprint_scope("p/s", None):
        assert loaded_source.worker_origin("vr_pp.ns") == _helper_ns(root, "a")
        loaded_source.check_worker_imports(manifest, ())
    assert len(asked) == 2 * int(confirmed)


def _helper_restored_record(objects: pathlib.Path, data: bytes) -> str:
    """The record a child is given of a read-only file a restore leaves holding `data`, read
    from its object's file in the directory `objects`."""
    digest = xxhash.xxh64(data).hexdigest()
    objects.mkdir(parents=True, exist_ok=True)
    (objects / digest).write_bytes(data)
    return restored_records.record(
        0o100444, restored_records.file_payload(digest, str(objects / digest))
    )


def _helper_extending_init(objects: pathlib.Path) -> str:
    return _helper_restored_record(objects, _PKGUTIL_INIT.encode())


def _helper_unreadable_init(objects: pathlib.Path) -> str:
    del objects
    return restored_records.record(0o100444, restored_records.digest_payload("0" * 16))


def _helper_removed_init(objects: pathlib.Path) -> str:
    del objects
    return restored_records.record(0)


# The records of a parent `__init__` a restore leaves extending its `__path__`, one whose bytes
# no one gives the child, and one a removal deletes, each made in a directory of objects.
_CHANGED_INIT = {
    "extend": _helper_extending_init,
    "unreadable": _helper_unreadable_init,
    "removed": _helper_removed_init,
}


@pytest.mark.parametrize(
    ("init", "changed", "portions"),
    [
        pytest.param(_PKGUTIL_INIT, {}, ("a", "b"), id="extended-on-the-disk"),
        pytest.param("", {}, ("a",), id="plain-on-the-disk"),
        pytest.param("", {"a/vr_pp/__init__.py": "extend"}, ("a", "b"), id="restored-to-extend"),
        pytest.param(
            _PKGUTIL_INIT, {"a/vr_pp/__init__.py": "unreadable"}, (), id="restored-unreadable"
        ),
        pytest.param(
            "", {"a/vr_pp/__init__.py": "removed"}, ("a", "b"), id="removed-to-a-namespace"
        ),
    ],
)
def test_the_confirming_interpreter_imports_the_package_as_a_worker_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    init: str,
    changed: dict[str, str],
    portions: tuple[str, ...],
) -> None:
    """`import_origin.report_worker_origins`, made in this process and importing there
    (`import_origin.HERE`): for `vr_pp.ns` it imports `vr_pp` first, as a worker's import does,
    so an `__init__` that extends its `__path__` (`pkgutil.extend_path`) has `vr_pp.ns` found in
    both portions, and a plain one in its own; an `__init__` the parent names changed runs from
    the bytes it gives, or is absent where it names it removed (`vr_pp` is then a namespace
    package over both directories); one whose bytes the parent could not read fails the import,
    reported as unknown. `vr_pp.ns` is not marked as startup's: this process started with site's
    startup, so the reporter runs none (`test_import_origin.py` asks it in a child started with
    `-S` for a module startup imported)."""
    root = tmp_path.resolve()
    for portion in ("a", "b"):
        (root / portion / "vr_pp" / "ns").mkdir(parents=True)
    (root / "a" / "vr_pp" / "__init__.py").write_text(init)
    records = {
        str(root / file): _CHANGED_INIT[change](root / "objects")
        for file, change in changed.items()
    }
    path = [str(root / "a"), str(root / "b")]
    stdin = "\0".join(
        [
            import_origin.HERE,
            "1",
            "vr_pp.ns",
            *import_origin.environment_fields({}),
            *restored_records.fields(records, None),
            *path,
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
    for name in ("vr_pp", "vr_pp.ns"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    # A file: the test reads the report only once the reporter returned, and on a pipe a report
    # larger than the pipe holds would leave the reporter's write waiting for that read.
    report = tmp_path / "report"
    try:
        import_origin.report_worker_origins(
            os.open(report, os.O_WRONLY | os.O_CREAT | os.O_EXCL),
            restored_load,
            restored_records,
            path_walk,
            restored_archive,
            origin_processes,
        )
    finally:
        for name in ("vr_pp", "vr_pp.ns"):
            sys.modules.pop(name, None)
    envelope = cast("dict[str, object]", ast.literal_eval(report.read_text()))
    reported = cast("dict[str, tuple[object, bool]]", envelope["origins"])

    if portions:
        assert reported["vr_pp.ns"] == (_helper_ns(root, *portions), False)
    else:
        origin, at_start = cast("tuple[tuple[str, ...], bool]", reported["vr_pp.ns"])
        assert origin[0] == "unknown" and "could not read" in origin[1], origin
        assert not at_start


def _helper_custom_hook(entry: pathlib.Path, path: str) -> importlib.machinery.FileFinder:
    """Python's own `FileFinder` for `entry` alone, loading only `.custom` source files."""
    if path != str(entry):
        raise ImportError(path)
    return importlib.machinery.FileFinder(path, (importlib.machinery.SourceFileLoader, [".custom"]))


def _helper_hooked(hook: "Callable[[str], object]", entry: str) -> object:
    """The finder `hook` makes for search path entry `entry`, as an interpreter's import system
    asks each hook in turn; None where it takes no such entry."""
    try:
        return hook(entry)
    except ImportError:
        return None


@pytest.mark.parametrize(
    ("hooked", "origin"),
    [
        pytest.param(True, "__init__.custom", id="the-finders-own-suffixes"),
        pytest.param(False, "__init__.py", id="the-default-finder"),
    ],
)
def test_the_confirming_interpreter_reads_a_directory_with_its_finders_own_suffixes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, hooked: bool, origin: str
) -> None:
    """The run restores `a/vr_cs/__init__.py`. Where a path hook makes Python's own `FileFinder`
    for `a` that loads only `.custom` files, the worker never tries that file and imports
    `a/vr_cs/__init__.custom`; the confirming interpreter's lookup through the changed files
    (`restored_load.Overlay`) answers the same. With the default finder it runs the
    restored `__init__.py`."""
    entry = tmp_path.resolve() / "a"
    (entry / "vr_cs").mkdir(parents=True)
    (entry / "vr_cs" / "__init__.custom").write_text("VALUE = 1\n")
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    sys.path_importer_cache.pop(str(entry), None)
    if hooked:
        monkeypatch.setattr(
            sys, "path_hooks", [functools.partial(_helper_custom_hook, entry), *sys.path_hooks]
        )
    records = {
        str(entry / "vr_cs" / "__init__.py"): _helper_restored_record(
            tmp_path / "objects", b"VALUE = 2\n"
        )
    }
    changed = restored_load.Overlay(
        restored_records.RecordsBackend(records, path_walk), path_walk, restored_archive
    )
    finder = next(
        found for hook in sys.path_hooks if (found := _helper_hooked(hook, str(entry))) is not None
    )

    found = changed.entry_spec(str(entry), "vr_cs", finder)

    assert found is not None and found.origin == str(entry / "vr_cs" / origin), found


# The `sitecustomize` of each interpreter a test's process starts: a path hook first in
# `sys.path_hooks` that makes Python's own `FileFinder` for the entry `VR_CUSTOM_ENTRY` names,
# loading only `.custom` source files, as a `.pth` or `sitecustomize` installs one at a worker's
# start
_CUSTOM_SITE = """\
import importlib.machinery
import os
import sys

_ENTRY = os.environ["VR_CUSTOM_ENTRY"]


def _custom_only(path):
    if path != _ENTRY:
        raise ImportError(path)
    return importlib.machinery.FileFinder(path, (importlib.machinery.SourceFileLoader, [".custom"]))


sys.path_hooks.insert(0, _custom_only)
"""


@pytest.mark.parametrize(
    ("hooked", "expected"),
    [
        pytest.param(
            "a",
            functools.partial(pytest.raises, exceptions.PivotError, match="a worker would import"),
            id="the-workers-hook-reads-only-custom-files",
        ),
        pytest.param("elsewhere", contextlib.nullcontext, id="the-default-finder"),
    ],
)
def test_a_stage_is_refused_where_a_workers_startup_hook_leaves_a_restored_init_untried(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    hooked: str,
    expected: "Callable[[], contextlib.AbstractContextManager[object]]",
) -> None:
    """A program held regular package `vr_cx`, its `__path__` extended to `a/vr_cx` and
    `b/vr_cx`, and namespace package `vr_cx.ns` with a portion in each, before it ran Pivot; a
    stage covers `vr_cx.ns`. `a/vr_cx/__init__.custom` stands and does not extend; the run
    restores an extending `a/vr_cx/__init__.py`. Each interpreter starts with a path hook
    (`_CUSTOM_SITE`) that makes the finder of entry `a` (of no entry, in the control) Python's own
    `FileFinder` loading only `.custom` files. A worker then never tries the restored
    `__init__.py`: it imports `vr_cx.ns` from `a` alone while the program holds both portions,
    and the confirming interpreter, which looks the package up with that finder's own suffixes,
    refuses the stage. With the default finder it runs the restored `__init__.py`, finds both
    portions, and refuses nothing."""
    root = tmp_path.resolve()
    for portion in ("a", "b"):
        (root / portion / "vr_cx" / "ns").mkdir(parents=True)
    (root / "a" / "vr_cx" / "__init__.custom").write_text("VALUE = 1\n")
    (root / "held" / "vr_cx").mkdir(parents=True)
    (root / "held" / "vr_cx" / "__init__.py").write_text(_PKGUTIL_INIT)
    (root / "site").mkdir()
    (root / "site" / "sitecustomize.py").write_text(_CUSTOM_SITE)
    monkeypatch.setenv("PYTHONPATH", str(root / "site"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("VR_CUSTOM_ENTRY", str(root / hooked))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(root / "b"))
    monkeypatch.syspath_prepend(str(root / "a"))
    spec = importlib.util.spec_from_file_location(
        "vr_cx", root / "held" / "vr_cx" / "__init__.py", submodule_search_locations=[]
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vr_cx", package)
    spec.loader.exec_module(package)
    held = _helper_held_namespace(monkeypatch, "vr_cx.ns", package.__path__)
    assert list(held.__path__) == [str(root / portion / "vr_cx" / "ns") for portion in "ab"]
    monkeypatch.setattr(loaded_source, "_held", {"vr_cx": package, "vr_cx.ns": held})
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())
    data = _PKGUTIL_INIT.encode()
    key = xxhash.xxh64(data).hexdigest()
    stored = cache.get_cache_path(root / "cache", key)
    stored.parent.mkdir(parents=True)
    stored.write_bytes(data)
    view = workspace.Foreseen.empty()
    view.restore(
        root / "a" / "vr_cx" / "__init__.py",
        restore_record.Restored(types.FileHash(hash=key, isexec=False), None, size=len(data)),
    )

    with (
        expected(),
        fingerprint.stage_fingerprint_scope(
            "p/s", lock.ForeseenStores(cache.Published(root / "cache"), view)
        ),
    ):
        loaded_source.check_worker_imports({"module:vr_cx.ns": ""}, ())


@pytest.mark.parametrize(
    ("holder", "portions"),
    [
        pytest.param("a", ("a", "b"), id="the-package-found"),
        pytest.param("c", ("a",), id="another-package-of-that-name"),
    ],
)
def test_a_submodule_lookup_searches_the_path_of_the_package_held_from_the_file_it_finds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, holder: str, portions: tuple[str]
) -> None:
    """`import_origin.find_spec` of `vr_pp.ns` searches it in the `__path__` of the `vr_pp` this
    process holds where that package was loaded from the file the lookup finds for `vr_pp`, as a
    worker's import of it runs the same `__init__`; a `vr_pp` held from another file, `c`'s,
    lends its path nothing, and the lookup searches the found spec's directory."""
    root = _helper_extended_project(tmp_path, monkeypatch)
    (root / "c" / "vr_pp").mkdir(parents=True)
    (root / "c" / "vr_pp" / "__init__.py").write_text(_PKGUTIL_INIT)
    package = _helper_extended_package(monkeypatch, root / holder)
    assert str(root / "b" / "vr_pp") in package.__path__

    found = import_origin.find_spec(
        "vr_pp.ns",
        [str(root / "a"), str(root / "b")],
        path_finder=functools.partial(view_finder.path_spec, foresee=None),
        package_path=import_origin.loaded_path,
    )
    spec = import_origin.find_spec(
        "vr_pp.ns",
        [str(root / "a"), str(root / "b")],
        path_finder=functools.partial(view_finder.path_spec, foresee=None),
    )
    assert spec is not None

    assert found is not None
    assert import_origin.of_spec(found) == (
        "namespace",
        *(str(root / portion / "vr_pp" / "ns") for portion in portions),
    )


def test_a_held_namespace_check_leaves_zipimports_cache_as_it_found_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check of held namespace package `vr_held_ns` through a prediction's view asks whether
    a write touches a path each `sys.path` entry's finder tries (`view_finder.held_origin`). For
    an archive on `sys.path` that no import has read, the zipimporter made to ask reads its
    directory into zipimport's cache; the check drops that again, so a later import reads the
    archive as it then stands. The worker lookup, made first, leaves the cache as found too."""
    root = tmp_path.resolve()
    for directory in ("first/vr_held_ns", "second/vr_held_ns", "other"):
        (root / directory).mkdir(parents=True)
    archive = root / "unread.zip"
    _helper_archive(archive)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(str(root / "second"))
    monkeypatch.syspath_prepend(str(root / "first"))
    monkeypatch.syspath_prepend(str(archive))
    module = _helper_held_namespace(
        monkeypatch, "vr_held_ns", [str(root / "first"), str(root / "second")]
    )
    monkeypatch.setattr(loaded_source, "_held", {"vr_held_ns": module})
    monkeypatch.setattr(loaded_source, "_confirm", _helper_unconfirmed)
    held = dict(vars(zipimport)["_zip_directory_cache"])
    assert str(archive) not in held
    worker = ("namespace", str(root / "first" / "vr_held_ns"), str(root / "second" / "vr_held_ns"))

    with fingerprint.stage_fingerprint_scope(
        "p/s", _helper_foresee(_helper_removed(root / "other"))
    ):
        assert loaded_source.worker_origin("vr_held_ns") == worker
        assert dict(vars(zipimport)["_zip_directory_cache"]) == held
        loaded_source.check_worker_imports({"module:vr_held_ns": ""}, ())

    assert dict(vars(zipimport)["_zip_directory_cache"]) == held


# The time of each member of an archive below, and that of its source as a bytecode header holds it
_ZIP_TIME = (2020, 1, 2, 3, 4, 6)
_ZIP_MTIME = int(time.mktime((*_ZIP_TIME, -1, -1, -1)))
_ZIP_SOURCE = b"VALUE = 1\n"
_ZIP_HASH = "abcdef0123456789"


def _helper_pyc(
    source: bytes, *, mtime: int = _ZIP_MTIME, hashed: bool = False, magic: bytes | None = None
) -> bytes:
    """The bytecode of `source`, as `py_compile` writes it: a timestamp header (`mtime`, the
    source's size), or, `hashed`, a hash-based one whose source is checked; `magic` in place of
    this interpreter's magic number."""
    if hashed:
        header = (0b11).to_bytes(4, "little") + importlib.util.source_hash(source)
    else:
        header = (
            (0).to_bytes(4, "little")
            + mtime.to_bytes(4, "little")
            + len(source).to_bytes(4, "little")
        )
    code = marshal.dumps(compile(source, "<archive>", "exec"))
    return (importlib.util.MAGIC_NUMBER if magic is None else magic) + header + code


def _helper_zip_bytes(members: dict[str, bytes]) -> bytes:
    """A zip archive holding `members`, each stamped `_ZIP_TIME`; its bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(zipfile.ZipInfo(name, _ZIP_TIME), data)
    return buffer.getvalue()


def _helper_published(root: pathlib.Path, data: bytes | None) -> tuple[cache.Published, list[str]]:
    """The cache under `root` as the run's read of a row leaves it, where its download
    publishes object `_ZIP_HASH`, which the cache lacks, its bytes `data` read from the remote
    (None: a failed read); with the list of the objects each such read asks for."""
    asked = list[str]()

    def read(key: str) -> bytes | None:
        asked.append(key)
        return data

    published = cache.Published(root / "cache", read_object=read)
    published.add_row([_ZIP_HASH], {})
    return published, asked


def _helper_spec_shown(
    spec: importlib.machinery.ModuleSpec | None, archive: pathlib.Path
) -> tuple[object, ...] | None:
    """What a lookup answers with `spec`, each location named under `archive` alike."""
    if spec is None:
        return None

    def named(location: str) -> str:
        return location.replace(str(archive), "<archive>")

    locations = spec.submodule_search_locations
    return (
        spec.loader is None,
        None if spec.origin is None else named(spec.origin),
        spec.has_location,
        None if locations is None else [named(location) for location in locations],
    )


_OTHER_MAGIC = b"\x00\x00\r\n"


@pytest.mark.parametrize(
    ("members", "name", "inside"),
    [
        pytest.param({"vr_zm.py": _ZIP_SOURCE}, "vr_zm", "", id="source"),
        pytest.param({"vr_zp/__init__.py": _ZIP_SOURCE}, "vr_zp", "", id="package"),
        pytest.param({"vr_zb.pyc": _helper_pyc(_ZIP_SOURCE)}, "vr_zb", "", id="bytecode-alone"),
        pytest.param(
            {"vr_zq/__init__.pyc": _helper_pyc(_ZIP_SOURCE)}, "vr_zq", "", id="package-bytecode"
        ),
        pytest.param(
            {"vr_zc.py": _ZIP_SOURCE, "vr_zc.pyc": _helper_pyc(_ZIP_SOURCE)},
            "vr_zc",
            "",
            id="bytecode-of-its-source",
        ),
        pytest.param(
            {"vr_zs.py": _ZIP_SOURCE, "vr_zs.pyc": _helper_pyc(_ZIP_SOURCE, mtime=_ZIP_MTIME - 60)},
            "vr_zs",
            "",
            id="stale-bytecode",
        ),
        pytest.param(
            {"vr_zx.py": _ZIP_SOURCE, "vr_zx.pyc": _helper_pyc(_ZIP_SOURCE, magic=_OTHER_MAGIC)},
            "vr_zx",
            "",
            id="bytecode-of-another-interpreter",
        ),
        pytest.param(
            {"vr_zh.py": b"VALUE = 2\n", "vr_zh.pyc": _helper_pyc(_ZIP_SOURCE, hashed=True)},
            "vr_zh",
            "",
            id="hash-based-bytecode-of-other-source",
        ),
        pytest.param(
            {"vr_zk.py": _ZIP_SOURCE, "vr_zk.pyc": _helper_pyc(_ZIP_SOURCE, hashed=True)},
            "vr_zk",
            "",
            id="hash-based-bytecode-of-its-source",
        ),
        pytest.param(
            {"vr_zu.pyc": _helper_pyc(_ZIP_SOURCE, magic=_OTHER_MAGIC)},
            "vr_zu",
            "",
            id="no-member-taken",
        ),
        pytest.param(
            {"vr_zn/": b"", "vr_zn/m.py": _ZIP_SOURCE}, "vr_zn", "", id="namespace-portion"
        ),
        pytest.param({"sub/vr_zi.py": _ZIP_SOURCE}, "vr_zi", "sub", id="a-directory-inside"),
        pytest.param({"other.py": _ZIP_SOURCE}, "vr_za", "", id="absent"),
    ],
)
def test_an_archive_a_download_publishes_is_answered_in_memory_as_zipimport_answers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    members: dict[str, bytes],
    name: str,
    inside: str,
) -> None:
    """A zip archive on the search path that a restore of the run's leaves, whose object only a
    download of the run publishes: through the prediction's view its bytes are read from the
    remote and the lookup answers from them in memory as zipimport answers from the same
    archive on the disk, as the run's import finds it once the download ran: the first member of
    `__init__.pyc`, `__init__.py`, `.pyc` and `.py` makes the module, the first whose code
    zipimport takes gives its file, and a directory there with none is a namespace portion. No
    file is written, and zipimport's cache is left as it was found."""
    root = tmp_path.resolve()
    data = _helper_zip_bytes(members)
    disk = root / "disk" / "lib.zip"
    disk.parent.mkdir()
    disk.write_bytes(data)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    held = dict(vars(zipimport)["_zip_directory_cache"])
    try:
        expected = zipimport.zipimporter(str(disk / inside) if inside else str(disk)).find_spec(
            name
        )
    finally:
        vars(zipimport)["_zip_directory_cache"].pop(str(disk), None)
    entry = root / "search" / "lib.zip"
    view = workspace.Foreseen.empty()
    view.restore(
        entry,
        restore_record.Restored(
            types.FileHash(hash=_ZIP_HASH, isexec=False),
            None,
            size=len(data),
            checkouts={
                "": restore_record.Checkout(
                    config.CheckoutMode.COPY, cache.get_cache_path(root / "cache", _ZIP_HASH)
                )
            },
        ),
    )
    published, asked = _helper_published(root, data)

    found = view_finder.path_spec(
        name, [str(entry / inside) if inside else str(entry)], lock.ForeseenStores(published, view)
    )

    assert _helper_spec_shown(found, entry) == _helper_spec_shown(expected, disk)
    assert asked == [_ZIP_HASH]
    assert not (root / "cache").exists()
    assert dict(vars(zipimport)["_zip_directory_cache"]) == held


@pytest.mark.parametrize(
    ("form", "found"),
    [
        pytest.param("downloaded", True, id="ZR1D-member-of-a-restored-directory"),
        pytest.param("not-downloaded", False, id="ZR0-no-download-publishes-it"),
        pytest.param("failed-read", False, id="ZRF-the-remote-read-fails"),
        pytest.param("not-an-archive", False, id="ZRB-not-an-archive"),
    ],
)
def test_an_archive_in_a_restored_directory_is_read_from_the_download_that_publishes_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, form: str, found: bool
) -> None:
    """`lib.zip`, on the search path, is a file of a directory a restore of the run's leaves.
    Where a download of the run publishes its object, which the cache lacks, the lookup reads
    the object's bytes from the remote and finds module `vr_zmod` in them; where no download
    publishes it, the remote read fails, or the bytes are no archive, it finds nothing, as
    zipimport finds nothing in the file the restore would check out then."""
    root = tmp_path.resolve()
    data = (
        b"not a zip archive"
        if form == "not-an-archive"
        else _helper_zip_bytes({"vr_zmod.py": _ZIP_SOURCE})
    )
    holder = root / "data" / "p" / "gen.dat"
    target = cache.get_cache_path(root / "cache", _ZIP_HASH)
    view = workspace.Foreseen.empty()
    view.restore(
        holder,
        restore_record.Restored(
            types.DirHash(hash="fedcba9876543210", size=len(data), nfiles=1),
            listing.DirListing(
                files=[
                    types.DirManifestEntry(
                        relpath="lib.zip", hash=_ZIP_HASH, size=len(data), isexec=False
                    )
                ],
                empty_dirs=[],
            ),
            checkouts={"lib.zip": restore_record.Checkout(config.CheckoutMode.COPY, target)},
        ),
    )
    published, asked = _helper_published(root, None if form == "failed-read" else data)
    if form == "not-downloaded":
        published = cache.Published(root / "cache")
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))

    spec = view_finder.path_spec(
        "vr_zmod", [str(holder / "lib.zip")], lock.ForeseenStores(published, view)
    )

    if found:
        assert spec is not None and spec.origin == str(holder / "lib.zip" / "vr_zmod.py"), spec
    else:
        assert spec is None, spec
    assert asked == ([] if form == "not-downloaded" else [_ZIP_HASH])
    assert not target.exists()


# A worker's module lookup a memo keeps (`("worker", name)`) holds by the facts its lookup read
# (`fingerprint.located_hold`): a write between two stages that changes the lookup's answer
# changes one of those facts, and a lookup that asked a finder as it is is made again in full.


def _helper_two_stages(
    name: str, between: "Callable[[], object]"
) -> tuple[loaded_source.WorkerSpec, loaded_source.WorkerSpec, loaded_source.WorkerSpec]:
    """Inside one fingerprint pass: the worker lookup of `name` an earlier stage's memo keeps;
    `between`, a worker's write no output of it declares, inside the run's note of the writes
    it declares (`run_writes.noting`); the same memo as a later stage takes it; and, outside the
    pass, the lookup made anew on the disk."""

    def lookup() -> loaded_source.WorkerSpec:
        return loaded_source.worker_spec(name)

    with fingerprint.fingerprint_pass():
        with fingerprint.stage_fingerprint_scope("p/first", None):
            before = fingerprint._memoized("view-read-test", _helper_stage, lookup)
        with run_writes.noting():
            between()
        with fingerprint.stage_fingerprint_scope("p/second", None):
            after = fingerprint._memoized("view-read-test", _helper_stage, lookup)
    return before, after, loaded_source.find_worker_spec(name, None)


def _helper_added(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("VALUE = 1\n")


def _helper_made_a_directory(path: pathlib.Path) -> None:
    """`path`, a file, replaced by a directory of the same name: its directory lists the same
    names, and only the entry's kind changes."""
    path.unlink()
    path.mkdir()


@pytest.fixture
def entries(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The resolved `tmp_path`, whose directories `first` and `second` are first on `sys.path`,
    in that order."""
    root = tmp_path.resolve()
    for entry in ("second", "first"):
        (root / entry).mkdir()
        monkeypatch.syspath_prepend(str(root / entry))
    return root


@pytest.mark.parametrize(
    ("name", "before", "change", "changed"),
    [
        pytest.param(
            "vr_shadow",
            ["second/vr_shadow.py"],
            _helper_added,
            "first/vr_shadow.py",
            id="a-file-that-shadows-a-module",
        ),
        pytest.param(
            "vr_listed.sub",
            ["second/vr_listed/__init__.py", "second/vr_listed/sub/other.py"],
            _helper_added,
            "second/vr_listed/sub.py",
            id="a-file-added-to-a-listed-directory",
        ),
        pytest.param(
            "vr_gone",
            ["second/vr_gone.py"],
            pathlib.Path.unlink,
            "second/vr_gone.py",
            id="a-file-removed",
        ),
        pytest.param(
            "vr_portion.mod",
            ["second/vr_portion/mod.py"],
            _helper_added,
            "first/vr_portion/mod.py",
            id="a-namespace-portion-added",
        ),
        pytest.param(
            "vr_kind",
            ["first/vr_kind.py", "second/vr_kind.py"],
            _helper_made_a_directory,
            "first/vr_kind.py",
            id="a-file-replaced-by-a-directory",
        ),
    ],
)
def test_a_write_between_two_stages_changes_the_later_stages_worker_lookup(
    entries: pathlib.Path,
    name: str,
    before: list[str],
    change: "Callable[[pathlib.Path], object]",
    changed: str,
) -> None:
    """A stage writes a file no output of it declares, and the run notes the writes it declares.
    The later stage's memo of where a worker imports a module the write moves gives the new
    answer, as a lookup made anew does: the facts the memo's lookup read (the search path
    entries' listings and kinds) no longer answer as they did. The earlier lookup finds the
    module, so it asks no finder after Python's own (six's importer, which this process holds,
    would make it a lookup asked again in full)."""
    for path in before:
        _helper_added(entries / path)

    found, after, fresh = _helper_two_stages(name, functools.partial(change, entries / changed))

    assert found.origin is not None, found
    assert found != fresh, "the write must move the module a worker imports"
    assert after == fresh, after


def test_a_search_path_link_retargeted_between_two_stages_changes_the_later_stages_lookup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search path entry is a link to a directory; a stage's write points it at another
    directory holding a module of the same name. The later stage's memo resolves the module to
    the new target, as a lookup made anew does: the link's target is a fact its lookup read."""
    root = tmp_path.resolve()
    for target in ("a", "b"):
        _helper_added(root / "targets" / target / "vr_linked.py")
    entry = root / "linked"
    entry.symlink_to(root / "targets" / "a")
    monkeypatch.syspath_prepend(str(entry))

    def retarget() -> None:
        entry.unlink()
        entry.symlink_to(root / "targets" / "b")

    found, after, fresh = _helper_two_stages("vr_linked", retarget)

    assert found.origin == ("file", str(root / "targets" / "a" / "vr_linked.py")), found
    moved = loaded_source.WorkerSpec(
        ("file", str(root / "targets" / "b" / "vr_linked.py")), str(entry / "vr_linked.py")
    )
    assert after == fresh == moved, after


def _helper_other_members(entry: pathlib.Path) -> None:
    entry.write_bytes(_helper_zip_bytes({"vr_held_other.py": _ZIP_SOURCE}))


def _helper_made_a_package_directory(entry: pathlib.Path) -> None:
    entry.unlink()
    _helper_added(entry / "vr_held_arc" / "__init__.py")


@pytest.mark.parametrize(
    ("change", "origin"),
    [
        pytest.param(_helper_other_members, None, id="an-archive-rewritten-with-other-members"),
        pytest.param(
            _helper_made_a_package_directory,
            "vr_held_arc/__init__.py",
            id="an-archive-turned-into-a-directory",
        ),
    ],
)
def test_an_archive_written_between_two_stages_changes_the_later_stages_lookup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    change: "Callable[[pathlib.Path], object]",
    origin: str | None,
) -> None:
    """A search path entry the import system holds a directory's finder for (a module imported
    from it before) is now an archive holding `vr_held_arc`, which the lookup reads as zipimport
    would. A stage's write rewrites the archive with other members, or makes the entry a
    directory: the later stage's memo gives what a lookup made anew gives, since the archive's
    bytes and the entry's kind are facts its lookup read."""
    entry = tmp_path.resolve() / "held"
    entry.mkdir()
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    assert importlib.machinery.PathFinder.find_spec("vr_held_arc", [str(entry)]) is None
    entry.rmdir()
    entry.write_bytes(_helper_zip_bytes({"vr_held_arc.py": _ZIP_SOURCE}))
    monkeypatch.syspath_prepend(str(entry))

    found, after, fresh = _helper_two_stages("vr_held_arc", functools.partial(change, entry))

    assert found.origin == ("file", str(entry / "vr_held_arc.py")), found
    assert fresh.origin == (None if origin is None else ("file", str(entry / origin))), fresh
    assert after == fresh, after


def test_an_archive_zipimport_answers_as_it_is_is_looked_up_again_in_full(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """zipimport finds a module in an archive on the search path by reading the member's bytes,
    which the archive's member list does not pin (zipimport checks no checksum). A stage
    rewrites the member in place behind an unchanged list, so a worker's import now fails: the
    later stage's memo says so too, since a lookup zipimport answered as it is is made again in
    full."""
    archive = tmp_path.resolve() / "vr.zip"
    archive.write_bytes(_helper_zip_bytes({"vr_member.py": b"VALUE = 1\n"}))
    monkeypatch.syspath_prepend(str(archive))

    def rewrite() -> None:
        archive.write_bytes(archive.read_bytes().replace(b"VALUE = 1\n", b"VALUE = (\n"))

    found, after, fresh = _helper_two_stages("vr_member", rewrite)

    assert found.origin == ("file", str(archive / "vr_member.py")), found
    assert fresh.origin is not None and fresh.origin[0] == "unknown", fresh
    assert after == fresh, after


class _TableFinder(importlib.abc.MetaPathFinder):
    """A third-party finder of `sys.meta_path` that answers from a table of its own, which no
    fact of a lookup records."""

    def __init__(self, table: dict[str, str]) -> None:
        self.table: dict[str, str] = table

    @override
    def find_spec(
        self,
        fullname: str,
        path: "Sequence[str] | None" = None,
        target: "ModuleType | None" = None,
    ) -> importlib.machinery.ModuleSpec | None:
        file = self.table.get(fullname)
        return None if file is None else importlib.util.spec_from_file_location(fullname, file)


class _TablePathFinder:
    """A third-party finder of a search path entry, answering from a table of its own."""

    def __init__(self, table: dict[str, str]) -> None:
        self.table: dict[str, str] = table

    def find_spec(
        self, fullname: str, target: "ModuleType | None" = None
    ) -> importlib.machinery.ModuleSpec | None:
        file = self.table.get(fullname)
        return None if file is None else importlib.util.spec_from_file_location(fullname, file)


def _helper_finder_first(finders: "Sequence[object]", finder: object) -> list[object]:
    return [finder, *finders]


def _helper_finder_last(finders: "Sequence[object]", finder: object) -> list[object]:
    return [*finders, finder]


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(_helper_finder_first, id="asked-before-pythons-own"),
        pytest.param(_helper_finder_last, id="asked-where-pythons-own-finds-nothing"),
    ],
)
def test_a_lookup_that_asked_a_finder_as_it_is_is_made_again_in_full(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    place: "Callable[[Sequence[object], object], list[object]]",
) -> None:
    """A finder of `sys.meta_path` Pivot does not model answers from a table of its own: one
    asked first, or one asked only where Python's own finder finds nothing (as six's importer
    is). Its table changes between two stages with no write to the disk, and the later stage's
    memo gives the new answer: a lookup that asked it as it is records no fact of its answer, so
    it is made again in full."""
    root = tmp_path.resolve()
    for target in ("a", "b"):
        _helper_added(root / target / "vr_table.py")
    finder = _TableFinder({"vr_table": str(root / "a" / "vr_table.py")})
    monkeypatch.setattr(sys, "meta_path", place(sys.meta_path, finder))

    found, after, fresh = _helper_two_stages(
        "vr_table",
        functools.partial(finder.table.__setitem__, "vr_table", str(root / "b" / "vr_table.py")),
    )

    assert found.origin == ("file", str(root / "a" / "vr_table.py")), found
    moved = str(root / "b" / "vr_table.py")
    assert after == fresh == loaded_source.WorkerSpec(("file", moved), moved), after


def test_a_lookup_whose_entry_a_hook_takes_as_it_is_is_made_again_in_full(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path hook Pivot does not model takes a search path entry, whose finder answers from a
    table of its own. The table changes between two stages with no write to the disk, and the
    later stage's memo gives the new answer: a lookup that asked the hook as it is is made
    again in full."""
    root = tmp_path.resolve()
    for target in ("a", "b"):
        _helper_added(root / target / "vr_hooked.py")
    table = {"vr_hooked": str(root / "a" / "vr_hooked.py")}
    entry = str(root / "hooked")

    def hook(path: str) -> _TablePathFinder:
        if path != entry:
            raise ImportError(path)
        return _TablePathFinder(table)

    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.syspath_prepend(entry)

    found, after, fresh = _helper_two_stages(
        "vr_hooked",
        functools.partial(table.__setitem__, "vr_hooked", str(root / "b" / "vr_hooked.py")),
    )

    assert found.origin == ("file", str(root / "a" / "vr_hooked.py")), found
    assert after == fresh, after
    assert fresh.origin == ("file", str(root / "b" / "vr_hooked.py")), fresh


def _helper_search_path_entry(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _helper_added(root / "third" / "vr_system.py")
    monkeypatch.syspath_prepend(str(root / "third"))


def _helper_meta_path_finder(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _helper_added(root / "third" / "vr_system.py")
    finder = _TableFinder({"vr_system": str(root / "third" / "vr_system.py")})
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])


def _helper_sourceless_finder(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held = importlib.machinery.FileFinder(
        str(root / "second"),
        (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES),
    )
    monkeypatch.setitem(sys.path_importer_cache, str(root / "second"), held)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_helper_search_path_entry, id="a-search-path-entry-added"),
        pytest.param(_helper_meta_path_finder, id="a-meta-path-finder-added"),
        pytest.param(_helper_sourceless_finder, id="an-entrys-held-finder-replaced"),
    ],
)
def test_an_import_system_change_between_two_stages_changes_the_later_stages_lookup(
    entries: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    change: "Callable[[pathlib.Path, pytest.MonkeyPatch], None]",
) -> None:
    """Between two stages this process's import system changes with no write to the disk: a
    search path entry, a finder of `sys.meta_path`, or the finder held for an entry (one that
    loads bytecode alone). The later stage's memo gives what a lookup made anew gives: each is
    a fact the memo's lookup read."""
    _helper_added(entries / "second" / "vr_system.py")
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))

    found, after, fresh = _helper_two_stages(
        "vr_system", functools.partial(change, entries, monkeypatch)
    )

    assert found.origin == ("file", str(entries / "second" / "vr_system.py")), found
    assert found != fresh, "the change must move the module a worker imports"
    assert after == fresh, after


def test_a_worker_lookup_a_note_leaves_as_it_was_holds_by_its_facts(
    entries: pathlib.Path, fact_check: conftest.FactCheck
) -> None:
    """A note of the run's writes that changed nothing the lookup read: the later stage's memo
    takes the worker lookup by its facts, which check mode compares with the lookup made in
    full."""
    _helper_added(entries / "second" / "vr_kept.py")

    found, after, fresh = _helper_two_stages("vr_kept", lambda: None)

    assert found == after == fresh, (found, after, fresh)
    assert fact_check.compared >= 1, "check mode compared no lookup taken by its facts"


# A project as the benchmark's: its stages in a module under the project root, which read a
# built-in module and a module of the standard library by name.
_COUNTED_STAGES = "import json\nimport zlib\n\nfrom pivot import stage\n\n\n" + "".join(
    f"@stage\ndef s{index}() -> dict:\n"
    + f'    return {{"h": zlib.crc32(json.dumps({index}).encode())}}\n\n\n'
    for index in range(4)
)
_COUNTED_PIPELINE = (
    "from pivot import Pipeline\n\nfrom vr_counted import s0, s1, s2, s3\n\n"
    + 'with Pipeline("bench") as pipeline:\n'
    + "".join(f"    s{index}()\n" for index in range(4))
)


# The shape of the module virtualenv, and uv before 0.13, writes into a virtual environment's
# site-packages as `_virtualenv.py`, which its `_virtualenv.pth` imports at startup: its finder goes
# first on `sys.meta_path`, answers None for a name off `_DISTUTILS_PATCH`, and for a name on it
# asks the import system itself, once.
_VIRTUALENV = """\
import sys

_DISTUTILS_PATCH = "distutils.dist", "setuptools.dist"


class _Finder:
    fullname = None

    def find_spec(self, fullname, path, target=None):
        if fullname not in _DISTUTILS_PATCH or self.fullname is not None:
            return None
        import importlib.util

        self.fullname = fullname
        try:
            return importlib.util.find_spec(fullname)
        finally:
            self.fullname = None


sys.meta_path.insert(0, _Finder())
"""


def _helper_virtualenv(monkeypatch: pytest.MonkeyPatch) -> "ModuleType":
    """`_virtualenv` (`_VIRTUALENV`), run as its `.pth` line runs it at startup: held in
    `sys.modules`, its finder first on `sys.meta_path`, both as they stood before the test once
    it ends. A virtualenv this test runs in may hold the real one (uv before 0.13 writes it):
    its finder leaves `sys.meta_path` first, since it is not of the class the module now held
    in `sys.modules` defines, and a startup runs one `_virtualenv` alone."""
    monkeypatch.setattr(
        sys, "meta_path", [f for f in sys.meta_path if type(f).__module__ != "_virtualenv"]
    )
    module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("_virtualenv", None))
    module.__file__ = "_virtualenv.py"
    monkeypatch.setitem(sys.modules, "_virtualenv", module)
    exec(compile(_VIRTUALENV, module.__file__, "exec"), vars(module))
    return module


def _helper_as_startup_left_it(monkeypatch: pytest.MonkeyPatch) -> object:
    """`sys.meta_path` as this virtualenv's startup left it, `_distutils_hack`'s finder first."""
    del monkeypatch
    return None


def _helper_real_virtualenv(monkeypatch: pytest.MonkeyPatch) -> object:
    """`sys.meta_path` as the startup of a virtualenv uv before 0.13 made left it: the real
    `_virtualenv`'s finder on it, nothing replaced. Only such a virtualenv (CI's) runs it."""
    del monkeypatch
    if not any(type(finder).__module__ == "_virtualenv" for finder in sys.meta_path):
        pytest.skip("this virtualenv's startup ran no _virtualenv (uv 0.13 and later write none)")
    return None


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(_helper_as_startup_left_it, id="distutils-hacks-finder-first"),
        pytest.param(_helper_virtualenv, id="virtualenvs-finder-first"),
        pytest.param(_helper_real_virtualenv, id="the-real-virtualenv-finder"),
    ],
)
def test_a_note_that_changed_nothing_makes_no_worker_lookup_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    place: "Callable[[pytest.MonkeyPatch], object]",
    fact_check: conftest.FactCheck,
) -> None:
    """A run's stages, settled one at a time inside its fingerprint pass, each after a note of
    the run's writes that changed nothing a lookup reads, as each completed worker's batch
    notes them: none looks up again where a worker would import the modules it reads by name,
    since each lookup's facts answer as they did. Check mode is off, as in a run. The finder
    first on `sys.meta_path` is `_distutils_hack`'s, as in a virtualenv with setuptools, or
    `_virtualenv`'s, as in one virtualenv or uv before 0.13 made; the file's check mode took
    pytest's assertion rewriter off it."""
    fact_check.on = False
    assert any(type(finder).__module__ == "_distutils_hack" for finder in sys.meta_path)
    place(monkeypatch)
    pipeline = helpers.discover_project(
        tmp_path, monkeypatch, {"vr_counted.py": _COUNTED_STAGES}, _COUNTED_PIPELINE
    )
    root = tmp_path / "project"
    names = [f"bench/s{index}" for index in range(4)]
    lookups = mocker.spy(loaded_source, "find_worker_spec")

    with fingerprint.fingerprint_pass():
        for name in names:
            stage_code.stage_code(pipeline, pipeline.get_stage(name), root, foresee=None)
        first = lookups.call_count
        for name in names:
            run_writes.disk_written()
            stage_code.stage_code(pipeline, pipeline.get_stage(name), root, foresee=None)

    assert first > 0, "the stages must read a module a worker imports by name"
    assert lookups.call_count == first, [call.args[0] for call in lookups.call_args_list[first:]]


def test_a_name_added_to_virtualenvs_table_between_two_settles_asks_the_lookup_again(
    entries: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fact_check: conftest.FactCheck
) -> None:
    """`_virtualenv`'s finder answers None for a name its table (`_DISTUTILS_PATCH`) does not
    hold, so a lookup that asked it is taken by its facts after a note that changed nothing.
    Once the table holds the name, the finder's fact answers otherwise and the lookup is made
    again: for that name the finder asks the import system itself."""
    module = _helper_virtualenv(monkeypatch)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    _helper_added(entries / "second" / "vr_patched.py")

    def lookup() -> loaded_source.WorkerSpec:
        return loaded_source.worker_spec("vr_patched")

    with fingerprint.fingerprint_pass(), fingerprint.stage_fingerprint_scope("p/s", None):
        found = fingerprint._memoized("view-read-test", _helper_stage, lookup)
        run_writes.disk_written()
        kept = fingerprint._memoized("view-read-test", _helper_stage, lookup)
        held = fact_check.compared
        monkeypatch.setattr(module, "_DISTUTILS_PATCH", (*module._DISTUTILS_PATCH, "vr_patched"))
        run_writes.disk_written()
        after = fingerprint._memoized("view-read-test", _helper_stage, lookup)

    assert held == 1, "a lookup that asked the finder for a name off its table holds by its facts"
    assert fact_check.compared == 1, "a name added to the table must change the finder's fact"
    assert found == kept == after == loaded_source.find_worker_spec("vr_patched", None)
    assert found.origin == ("file", str(entries / "second" / "vr_patched.py")), found


def _helper_as_virtualenv_ships_it(module: "ModuleType") -> None:
    del module


def _helper_subclassed(module: "ModuleType") -> None:
    sys.meta_path[0] = type("_Sub", (module._Finder,), {})()


def _helper_own_find_spec(module: "ModuleType") -> None:
    del module
    finder = sys.meta_path[0]
    vars(finder)["find_spec"] = finder.find_spec


def _helper_list_table(module: "ModuleType") -> None:
    vars(module)["_DISTUTILS_PATCH"] = list(vars(module)["_DISTUTILS_PATCH"])


@pytest.mark.parametrize(
    ("shape", "compared"),
    [
        pytest.param(_helper_as_virtualenv_ships_it, 1, id="as-virtualenv-ships-it"),
        pytest.param(_helper_subclassed, 0, id="a-subclass"),
        pytest.param(_helper_own_find_spec, 0, id="an-instance-with-its-own-find-spec"),
        pytest.param(_helper_list_table, 0, id="a-table-that-is-no-tuple"),
    ],
)
def test_virtualenvs_finder_is_modelled_only_as_virtualenv_ships_it(
    entries: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fact_check: conftest.FactCheck,
    shape: "Callable[[ModuleType], None]",
    compared: int,
) -> None:
    """A lookup that asked `_virtualenv`'s finder holds by its facts after a note that changed
    nothing only where the finder is the one its module ships with its table: a subclass, an
    instance with a `find_spec` of its own, or a table that is not a tuple of names may answer
    otherwise, so the lookup is made again in full."""
    shape(_helper_virtualenv(monkeypatch))
    _helper_added(entries / "second" / "vr_venv.py")

    found, after, fresh = _helper_two_stages("vr_venv", lambda: None)

    assert found == after == fresh, (found, after, fresh)
    assert found.origin == ("file", str(entries / "second" / "vr_venv.py")), found
    assert fact_check.compared == compared


def _helper_resolved_target(root: pathlib.Path) -> str:
    return str(root / "mapped" / "vr_rel")


def _helper_relative_target(root: pathlib.Path) -> str:
    del root
    return "mapped/vr_rel"


@pytest.mark.parametrize(
    ("target", "compared"),
    [
        pytest.param(_helper_resolved_target, 1, id="a-resolved-path-as-setuptools-writes-it"),
        pytest.param(_helper_relative_target, 0, id="a-path-relative-to-the-working-directory"),
    ],
)
def test_an_editable_table_naming_a_relative_path_is_looked_up_again_in_full(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fact_check: conftest.FactCheck,
    target: "Callable[[pathlib.Path], str]",
    compared: int,
) -> None:
    """setuptools' editable finder maps `vr_rel` to `mapped/vr_rel`, resolved as setuptools
    writes it, or relative to the working directory, which no fact of the lookup names. After a
    note that changed nothing, a lookup through the resolved path holds by its facts; one
    through the relative path is made again in full."""
    root = tmp_path.resolve()
    _helper_added(root / "mapped" / "vr_rel.py")
    monkeypatch.chdir(root)
    editable_finders.install_setuptools(monkeypatch, "rel", {"vr_rel": target(root)})
    # Asked first, so the lookup asks no finder after it.
    sys.meta_path.insert(0, sys.meta_path.pop())

    found, after, fresh = _helper_two_stages("vr_rel", lambda: None)

    assert found == after == fresh, (found, after, fresh)
    assert found.origin == ("file", str(root / "mapped" / "vr_rel.py")), found
    assert fact_check.compared == compared


class _InstanceFinder(importlib.abc.MetaPathFinder):
    """A finder of `sys.meta_path` held as an instance, which answers for no name."""


def test_a_copied_lookup_fact_keeps_the_objects_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lookup's facts name the finders and hooks it asked by identity, `sys.meta_path`'s here,
    an instance among them. A deep copy of a memo that keeps them, as a copied registry makes,
    keeps those same objects, so the copied facts answer as the lookup's facts read again do."""
    monkeypatch.setattr(sys, "meta_path", [_InstanceFinder(), *sys.meta_path])
    fact = view_finder.lookup_fact("meta-path", "", None)

    assert copy.deepcopy(fact) == view_finder.lookup_fact("meta-path", "", None)
