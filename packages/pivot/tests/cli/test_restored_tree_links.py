"""Each prediction reads a user's symlink across a tree the run restores or removes as the run
reads it once its earlier writes ran: a lock linked into a directory a restore writes, and an
orphan's output that is a link the removal unlinks, whatever its target."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from pivot.storage import removal
from tests import helpers
from tests.cli import test_removal_read_view as view_tests
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

# r/a writes the directory data/r/a/tree, holding b.lock with the text of data/raw/lock.txt, and
# data/r/a/table.txt; r/b reads only the table
_LOCK_IN_TREE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Made(TypedDict):
    tree: Annotated[dict[str, str], directory]
    table: str


@stage
def a(text: str) -> Made:
    return {"tree": {"b.lock": text}, "table": "t\\n"}


@stage
def b(table: str) -> str:
    return table.upper()


with Pipeline("r") as pipeline:
    b(a(pipeline.input("lock.txt", t=str)).table)
"""

# demo/p/cut registered again with no ``pipeline.map``, writing a plot
_CUT_PLAIN_ALONE = (
    view_tests._HEADER
    + view_tests._CUT_PLAIN
    + 'with Pipeline("demo/p") as pipeline:\n'
    + '    cut(pipeline.input("plan.yaml", t=dict[str, int]))\n'
)


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, view_tests._PROJECTS)


def _helper_linked(lock_file: pathlib.Path, copy: pathlib.Path) -> None:
    """The lock becomes a user's symlink to its copy in r/a's tree."""
    lock_file.unlink()
    lock_file.symlink_to(os.path.relpath(copy, lock_file.parent))


def _helper_kept(lock_file: pathlib.Path, copy: pathlib.Path) -> None:
    """The lock stays a file of its own."""
    del lock_file, copy


def _helper_lock_in_tree_seed(directory: pathlib.Path) -> None:
    """A project in ``directory``, laid out as ``helpers.git_project`` lays it out, of
    ``_LOCK_IN_TREE``: run whole with data/raw/lock.txt holding ``first``, then r/a run again
    with it holding r/b's lock, so r/a's tree holds a copy of that lock."""
    root, _ = helpers.git_project(directory)
    raw = root / "data" / "raw" / "lock.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("first\n")
    (root / "pipeline.py").write_text(_LOCK_IN_TREE)
    agreement._seed(root)
    raw.write_bytes((root / ".pivot" / "stages" / "r" / "b.lock").read_bytes())
    agreement._seed(root, "r/a")


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(_helper_linked, id="link-into-the-tree"),
        pytest.param(_helper_kept, id="file-of-its-own-control"),
    ],
)
def test_a_lock_linked_into_a_tree_the_run_restores_is_read_as_restored(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    place: Callable[[pathlib.Path, pathlib.Path], None],
) -> None:
    """r/b's lock, .pivot/stages/r/b.lock, is a user's symlink to data/r/a/tree/b.lock, a copy
    of it in r/a's directory output (a file of its own in the control). That output is missing
    and cached, so the run restores it before r/b's lock is read, and r/b skips: each prediction
    reads the lock through the restore (``View.restored``) and skips r/b too, where a read of
    the disk before the run finds the link dangling and no lock."""
    root, _ = projects.git_project("lock-in-restored-tree", _helper_lock_in_tree_seed, tmp_path)
    raw = root / "data" / "raw" / "lock.txt"
    lock_file = root / ".pivot" / "stages" / "r" / "b.lock"
    copy = root / "data" / "r" / "a" / "tree" / "b.lock"
    assert copy.read_bytes() == lock_file.read_bytes()
    place(lock_file, copy)
    removal.clear_path(copy.parent)

    _, ran = view_tests._agreed(root)

    assert {name: seen.outcome for name, seen in ran.items()} == {
        "r/a": "restore",
        "r/b": "skip",
    }
    assert copy.read_bytes() == raw.read_bytes()


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its modes")
@pytest.mark.parametrize("mode", [0o600, 0o700], ids=["unsearchable", "searchable-control"])
def test_an_orphan_output_linked_past_a_directory_this_user_cannot_search_is_unlinked(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, mode: int
) -> None:
    """demo/p/cut was mapped over key x, and demo/p/cut@x wrote data/demo/p/cut@x.yaml; that
    output is now a user's symlink to a copy in a directory this user cannot search (can, in the
    control), and demo/p/cut is plain. The run's start removes demo/p/cut@x: it reads the entry
    itself (``lstat``) and unlinks the link, whatever lies past it. Each prediction foresees that
    removal as the run makes it, where reading the link's target refuses (``EACCES``)."""
    root = view_tests._project(projects, tmp_path, view_tests._CUT_MAPPED, {"x": 1})
    output = root / "data" / "demo" / "p" / "cut@x.yaml"
    locked = root.parent / "locked"
    locked.mkdir()
    (locked / "cut@x.yaml").write_bytes(output.read_bytes())
    output.unlink()
    output.symlink_to(locked / "cut@x.yaml")
    (root / "pipeline.py").write_text(_CUT_PLAIN_ALONE)
    locked.chmod(mode)

    predicted, ran = view_tests._agreed(root, surfaces=("api", "status", "dry_run"))
    locked.chmod(0o700)

    assert view_tests._removed(ran) == ["demo/p/cut@x"]
    assert view_tests._foreseen_removals(predicted) == dict.fromkeys(
        ("dry_run", "status"), ["demo/p/cut@x"]
    )
    assert view_tests._removal_refusals(predicted.commands["dry_run"].stderr) == []
    assert not os.path.lexists(output)
    assert (locked / "cut@x.yaml").is_file()
