"""Each workspace read a stage's fingerprint makes goes through the view of its stage scope
(`fingerprint.stage_fingerprint_scope`): the disk for the run, or a prediction's view of the run's
earlier writes. A module a body import names is located through it (`fingerprint.path_spec`,
`loaded_source.find_worker_spec`), a function's file is resolved through it
(`fingerprint._portable_path`), and each such read is kept with its answer
(`SourceEvidence.located`), so a memo of the fingerprint asks it again on the disk once the run's
writes ran (`SourceEvidence.reusable`) or through a prediction's view (`holds_through`); an
answer read through a prediction's view reaches no other stage's computation and no
manifest-cache row."""

import importlib
import importlib.machinery
import pathlib
import shutil
import sys

import pytest

from pivot import fingerprint, loaded_source, types
from pivot.storage import listing, workspace

_MODULE = "view_read_mod"
_FILE = workspace.Restored(types.FileHash(hash="0123456789abcdef", isexec=False), None, size=10)
_PACKAGE = workspace.Restored(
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
    search: pathlib.Path, entry: str, restored: workspace.Restored, origin: str
) -> None:
    """A module file or package directory the run's restore leaves, absent on the disk, is the
    user module the finder locates through the view, for the walk and for a worker alike; the
    disk locates none."""
    view = workspace.Foreseen.empty()
    view.restore(search / entry, restored)

    spec = fingerprint.path_spec(_MODULE, [str(search)], view)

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

    spec = fingerprint.path_spec(_MODULE, [str(search)], view)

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

    found = fingerprint.path_spec(_MODULE, [str(search)], view)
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
