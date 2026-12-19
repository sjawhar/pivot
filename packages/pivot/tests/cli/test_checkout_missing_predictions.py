"""Each prediction of a run with `--checkout-missing` gives each stage the outcome and run key
that run gives it, and refuses exactly what that run refuses before any stage: `pivot repro
--all --keep-going` with `--dry-run` and with `--explain`, `pivot repro` with `--dry-run` and
with `--explain`, and `pivot run <stage> --dry-run`.

The run first restores each missing tracked file that the cache holds. A prediction restores
nothing and decides each stage as if each such file were present with its `.pvt`'s hash, for
each way a stage reads it: the file or directory itself, a file of the directory's listing, a
subdirectory of a restored directory, a directory that holds a restored path, and a path that
reaches one through a symlink. A file the restore does not bring back stays missing, as in the
run, and so does a restored file that a removal of the run's start then deletes. A tracked file
a stage reads itself, missing, its object missing from the cache, or a FIFO in its place, is the
start-agreement grid's (``test_start_agreement``); here only the leave-out run's `--explain`,
which that grid does not run, runs on it. Each test name holds ``checkout_missing``.

The fixed cases run in the normal test job: each tree of ``_TREES`` with one leave-out
prediction and one other (``_fixed``), each prediction on a share of the trees.
``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside the fixed cases, cases 0 to N-1 of the full grid
(``_FULL``, each tree with each prediction), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1;
a range that is empty or reaches past the grid fails the run, in its coverage test
(``test_checkout_missing_fixed_cases_cover_every_tree_and_prediction``). Each case of the other
tests sets up a tree of its own, and each runs in the normal test job.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from typing import TYPE_CHECKING, NamedTuple, cast, override

import pytest
import xxhash

from pivot.storage import cache, track
from tests import helpers
from tests.cli import keep_going_agreement, map_removal_project
from tests.cli import test_dry_run_keep_going_generated as generated
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from _pytest.mark import ParameterSet


# =============================================================================
# Each prediction against its run, for each way a stage reads a restored path
# =============================================================================

# test/keep reads nothing, so a run in leave-out mode that leaves the other stage out still
# has a stage to run
_CODE = """\
import pathlib

from pivot.compose import Pipeline, stage


@stage
def keep() -> str:
    return "kept"


@stage
def read(text: str) -> str:
    return text.upper()


@stage
def listed(folder: pathlib.Path) -> str:
    return ",".join(sorted(entry.name for entry in folder.iterdir()))


with Pipeline("test") as pipeline:
    keep()
"""

_LEAVE_OUT = ("repro", "--all", "--keep-going")
_LEAVE_OUT_RUN = (*_LEAVE_OUT, "--jsonl")
_RESTORING_RUN = ("repro", "--json")
"""The run outside leave-out mode that restores, whose restored paths each case checks."""


class _Surface(NamedTuple):
    """A prediction, and the run it predicts."""

    prediction: tuple[str, ...]
    run: tuple[str, ...]
    text: bool = False
    """Whether the prediction is the text of `--explain` on stderr, not a JSON document."""


def _surfaces(stage: str) -> dict[str, _Surface]:
    """Each prediction of a run with `--checkout-missing`, by name, for a project whose stage
    of interest is ``stage``."""
    return {
        "leave_out_dry_run": _Surface((*_LEAVE_OUT, "--dry-run", "--json"), _LEAVE_OUT_RUN),
        "leave_out_explain": _Surface((*_LEAVE_OUT, "--explain"), _LEAVE_OUT_RUN, text=True),
        "dry_run": _Surface(("repro", "--dry-run", "--json"), _RESTORING_RUN),
        "explain": _Surface(("repro", "--explain"), _RESTORING_RUN, text=True),
        "run_dry_run": _Surface(("run", stage, "--dry-run", "--json"), ("run", stage, "--json")),
    }


_LEAVE_OUT_SURFACES = ("leave_out_dry_run", "leave_out_explain")
_OTHER_SURFACES = ("dry_run", "explain", "run_dry_run")


@pytest.fixture(scope="module")
def initialized(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A directory holding an empty pivot project in a git repository, ``project``, and the
    home its commands run with, ``home`` (``helpers.git_project``), made once; each test's
    projects are copies of it (``_project``)."""
    made = tmp_path_factory.mktemp("initialized")
    helpers.git_project(made)
    return made


def _project(source: pathlib.Path, directory: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy at ``directory`` of ``source``, a directory holding a project and its home, as
    the same tree (``generated._copy_tree``); its root and home."""
    generated._copy_tree(source, directory)
    return directory / "project", directory / "home"


def _entries(root: pathlib.Path) -> dict[str, str]:
    """Each entry of the workspace at project root ``root`` (``.git`` and ``.pivot``, git's and
    pivot's own state, left out), by its path relative to ``root``, with its type and
    permissions (``stat.filemode``), symlinks not followed."""
    return {
        str(path.relative_to(root)): stat.filemode(path.lstat().st_mode)
        for path in root.rglob("*")
        if path.relative_to(root).parts[0] not in (".git", ".pivot")
    }


def _write(root: pathlib.Path, relpath: str, text: str) -> pathlib.Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _track(root: pathlib.Path, home: pathlib.Path, *relpaths: str) -> None:
    helpers.ok(helpers.run_pivot(root, home, "track", *relpaths))


def _seed(root: pathlib.Path, home: pathlib.Path) -> None:
    helpers.ok(helpers.run_pivot(root, home, "repro"))


def _drop_object(root: pathlib.Path, tracked: pathlib.Path) -> None:
    """Remove the cache object of tracked file ``tracked``."""
    record = track.read_pvt_file(track.get_pvt_path(tracked))
    assert record is not None
    cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"]).unlink()


def _tracked_file(root: pathlib.Path, home: pathlib.Path) -> None:
    tracked = _write(root, "data/raw/input.txt", "a")
    _track(root, home, "data/raw/input.txt")
    _seed(root, home)
    tracked.unlink()


def _file_of_a_restored_directory(root: pathlib.Path, home: pathlib.Path) -> None:
    _write(root, "data/raw/corpus/a.txt", "a")
    _write(root, "data/raw/corpus/b.txt", "b")
    _track(root, home, "data/raw/corpus")
    _seed(root, home)
    shutil.rmtree(root / "data/raw/corpus")


def _subdirectory_of_a_restored_directory(root: pathlib.Path, home: pathlib.Path) -> None:
    _write(root, "data/raw/images/sub/a.txt", "a")
    _write(root, "data/raw/images/other.txt", "other")
    _track(root, home, "data/raw/images")
    _seed(root, home)
    shutil.rmtree(root / "data/raw/images")


def _directory_holding_a_restored_file(root: pathlib.Path, home: pathlib.Path) -> None:
    _write(root, "data/raw/dir/present.txt", "present")
    tracked = _write(root, "data/raw/dir/f.txt", "f")
    _track(root, home, "data/raw/dir/f.txt")
    _seed(root, home)
    tracked.unlink()


def _directory_holding_a_restored_directory(root: pathlib.Path, home: pathlib.Path) -> None:
    _write(root, "data/raw/outer/present.txt", "present")
    _write(root, "data/raw/outer/inner/a.txt", "a")
    _write(root, "data/raw/outer/inner/deep/b.txt", "b")
    _track(root, home, "data/raw/outer/inner")
    _seed(root, home)
    shutil.rmtree(root / "data/raw/outer/inner")


def _directory_holding_a_linked_tree(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_directory_holding_a_restored_directory`` with SYMLINK first among the checkout modes
    and the cache holding the whole tree of inner (``helpers.cache_whole_tree``): the restore
    makes inner a symlink to that tree, which the hash of outer leaves out
    (``cache.walk_artifact_members``)."""
    (root / ".pivot" / "config.yaml").write_text(
        "cache:\n  checkout_mode: [symlink, hardlink, copy]\n"
    )
    _directory_holding_a_restored_directory(root, home)
    helpers.cache_whole_tree(root, root / "data/raw/outer/inner")


def _symlink_to_a_directory_holding_a_restored_file(root: pathlib.Path, home: pathlib.Path) -> None:
    (root / "data/raw").mkdir(parents=True)
    (root / "data/raw/link").symlink_to("dir")
    _directory_holding_a_restored_file(root, home)


def _path_through_a_symlink(root: pathlib.Path, home: pathlib.Path) -> None:
    tracked = _write(root, "data/raw/inputs/x.txt", "x")
    (root / "data/raw/alias").symlink_to("inputs")
    _track(root, home, "data/raw/inputs/x.txt")
    _seed(root, home)
    tracked.unlink()


def _file_deleted_from_a_present_tracked_directory(root: pathlib.Path, home: pathlib.Path) -> None:
    """The tracked directory data/raw/d stays: the restore brings back only a tracked path
    that is missing (``storage.track.present_kind``), so a.txt stays missing."""
    _write(root, "data/raw/d/a.txt", "a")
    _write(root, "data/raw/d/b.txt", "b")
    _track(root, home, "data/raw/d")
    _seed(root, home)
    (root / "data/raw/d/a.txt").unlink()


def _tracked_file_the_cache_lacks(root: pathlib.Path, home: pathlib.Path) -> None:
    _tracked_file(root, home)
    _drop_object(root, root / "data/raw/input.txt")


def _directory_holding_a_file_the_cache_lacks(root: pathlib.Path, home: pathlib.Path) -> None:
    _directory_holding_a_restored_file(root, home)
    _drop_object(root, root / "data/raw/dir/f.txt")


def _fifo_in_a_tracked_file_s_place(root: pathlib.Path) -> None:
    """A FIFO stands where tracked file input.txt was, its object in the cache: a run outside
    leave-out mode replaces it with the object (``tracked_restore.restore_tracked``), and a run
    in leave-out mode leaves it in place and leaves its reader out."""
    helpers.occupy(root / "data/raw/input.txt", "fifo")


class _Tree(NamedTuple):
    """A project whose stage of interest reads ``read`` (``_CODE``'s ``read`` or ``listed``),
    made by ``build`` after the pipeline is written: its first run, then its changes."""

    call: str
    build: Callable[[pathlib.Path, pathlib.Path], None]
    outcome: str | None
    """The outcome the run gives the stage of interest; None where it leaves it out."""
    restored: tuple[str, ...]
    """Each tracked path that the restore of a run outside leave-out mode brings back."""
    after_copy: Callable[[pathlib.Path], None] | None = None
    """The last change, made in each project once the copies are made (``_projects``): a FIFO,
    which ``generated._copy_tree`` refuses to copy."""


_TREES = {
    "a-file-of-a-restored-directory": _Tree(
        'read(pipeline.input("corpus/a.txt", t=str))',
        _file_of_a_restored_directory,
        "skip",
        ("data/raw/corpus",),
    ),
    "a-subdirectory-of-a-restored-directory": _Tree(
        'listed(pipeline.input("images/sub", t=pathlib.Path))',
        _subdirectory_of_a_restored_directory,
        "skip",
        ("data/raw/images",),
    ),
    "a-directory-holding-a-restored-file": _Tree(
        'listed(pipeline.input("dir", t=pathlib.Path))',
        _directory_holding_a_restored_file,
        "skip",
        ("data/raw/dir/f.txt",),
    ),
    "a-directory-holding-a-restored-directory": _Tree(
        'listed(pipeline.input("outer", t=pathlib.Path))',
        _directory_holding_a_restored_directory,
        "skip",
        ("data/raw/outer/inner",),
    ),
    "a-symlink-to-a-directory-holding-a-restored-file": _Tree(
        'listed(pipeline.input("link", t=pathlib.Path))',
        _symlink_to_a_directory_holding_a_restored_file,
        "skip",
        ("data/raw/dir/f.txt",),
    ),
    "a-path-through-a-symlink-to-a-restored-file": _Tree(
        'read(pipeline.input("alias/x.txt", t=str))',
        _path_through_a_symlink,
        "skip",
        ("data/raw/inputs/x.txt",),
    ),
    "a-directory-holding-a-tree-the-restore-links": _Tree(
        'listed(pipeline.input("outer", t=pathlib.Path))',
        _directory_holding_a_linked_tree,
        "run",
        ("data/raw/outer/inner",),
    ),
    "a-file-deleted-from-a-present-tracked-directory-read-through-it": _Tree(
        'listed(pipeline.input("d", t=pathlib.Path))',
        _file_deleted_from_a_present_tracked_directory,
        "run",
        (),
    ),
    "a-file-deleted-from-a-present-tracked-directory-read-itself": _Tree(
        'read(pipeline.input("d/a.txt", t=str))',
        _file_deleted_from_a_present_tracked_directory,
        None,
        (),
    ),
    "a-directory-holding-a-file-the-cache-lacks": _Tree(
        'listed(pipeline.input("dir", t=pathlib.Path))',
        _directory_holding_a_file_the_cache_lacks,
        None,
        (),
    ),
}

# The trees the start-agreement grid sets up with --checkout-missing and compares on each
# prediction it runs (``test_start_agreement``: missing_tracked_read, object_missing and fifo on
# p/reada), but for the leave-out run's `--explain`, which it does not run
_GRID_TREES = {
    "a-tracked-file": _Tree(
        'read(pipeline.input("input.txt", t=str))', _tracked_file, "skip", ("data/raw/input.txt",)
    ),
    "a-tracked-file-the-cache-lacks": _Tree(
        'read(pipeline.input("input.txt", t=str))', _tracked_file_the_cache_lacks, None, ()
    ),
    "a-fifo-in-a-tracked-file-s-place": _Tree(
        'read(pipeline.input("input.txt", t=str))',
        _tracked_file,
        None,
        ("data/raw/input.txt",),
        _fifo_in_a_tracked_file_s_place,
    ),
}


class _Pair(NamedTuple):
    """A case of the full grid: a tree of ``_TREES`` and a prediction of ``_surfaces``, both by
    name."""

    tree: str
    surface: str

    @override
    def __str__(self) -> str:
        return f"{self.tree}:{self.surface}"


_FULL = [
    _Pair(tree, surface) for tree in _TREES for surface in (*_LEAVE_OUT_SURFACES, *_OTHER_SURFACES)
]


def _fixed() -> list[_Pair]:
    """Each tree with one leave-out prediction and one other, each list taken in turn down the
    trees: every case makes the leave-out run and the restoring run (``_RESTORING_RUN``), which
    its other checks read."""
    return [
        pair
        for index, tree in enumerate(_TREES)
        for pair in (
            _Pair(tree, _LEAVE_OUT_SURFACES[index % len(_LEAVE_OUT_SURFACES)]),
            _Pair(tree, _OTHER_SURFACES[index % len(_OTHER_SURFACES)]),
        )
    ]


def _tree_params() -> list[ParameterSet]:
    """Each tree the cases (``helpers.seeded_cases``) hold, with the predictions they run on it."""
    chosen = dict[str, list[str]]()
    for pair in helpers.seeded_cases(_FULL, _fixed()):
        chosen.setdefault(pair.tree, []).append(pair.surface)
    return [pytest.param(tree, tuple(surfaces), id=tree) for tree, surfaces in chosen.items()]


def _covered(pairs: list[_Pair]) -> set[str]:
    """What ``pairs`` hold between them: each tree and each prediction."""
    return {
        *(f"tree {pair.tree}" for pair in pairs),
        *(f"prediction {pair.surface}" for pair in pairs),
    }


def _projects(
    initialized: pathlib.Path, tmp_path: pathlib.Path, tree: _Tree, copies: int
) -> list[tuple[pathlib.Path, pathlib.Path]]:
    """The root and home of each project of ``tree``: the first, under ``tmp_path /
    "predicting"``, built as ``tree`` says, then ``copies`` copies of it, under ``tmp_path /
    "run-<n>"``, made before any prediction or run, so that each starts from the same files;
    then ``tree.after_copy`` changes each."""
    root, home = _project(initialized, tmp_path / "predicting")
    (root / "pipeline.py").write_text(f"{_CODE}    {tree.call}\n")
    tree.build(root, home)
    made = [(root, home)]
    made += [_project(root.parent, tmp_path / f"run-{index}") for index in range(copies)]
    if tree.after_copy is not None:
        for made_root, _ in made:
            tree.after_copy(made_root)
    return made


def _decisions(surface: _Surface, proc: subprocess.CompletedProcess[str]) -> dict[str, object]:
    """Each stage's outcome and run key, as a prediction that exited 0 gives them."""
    if surface.text:
        rows = agreement._text_rows(proc.stderr)
        return {name: (seen.outcome, seen.run_key) for name, seen in rows.items()}
    stages = json.loads(proc.stdout)["stages"]
    return {name: (row["outcome"], row["run_key"]) for name, row in stages.items()}


def _assert_agree(
    name: str,
    predicted: subprocess.CompletedProcess[str],
    surface: _Surface,
    ran: subprocess.CompletedProcess[str],
    roots: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """The prediction refuses exactly where the run refuses before any stage, with the same
    error, and gives the stages the run's outcomes and run keys, with the same `Skipping:`
    lines."""
    events = helpers.jsonl_events(ran.stdout)
    decided = {
        event["stage"]: (event["outcome"], event["run_key"])
        for event in events
        if event["type"] == "stage_complete"
    }
    shown = f"{name}\n{predicted.stdout}{predicted.stderr}\n--- the run\n{ran.stdout}{ran.stderr}"
    predicted_error = keep_going_agreement._error(predicted.stderr, roots)
    assert predicted_error == keep_going_agreement._error(ran.stderr, roots), shown
    skipping = [
        keep_going_agreement._normal("\n".join(helpers.skipping_lines(proc.stderr)), roots)
        for proc in (predicted, ran)
    ]
    assert skipping[0] == skipping[1], shown
    if predicted.returncode != 0:
        assert (predicted.returncode, ran.returncode, decided) == (1, 1, {}), shown
        return
    assert ran.returncode == 0, shown
    assert _decisions(surface, predicted) == decided, shown


@pytest.mark.parametrize(("name", "chosen"), _tree_params())
def test_checkout_missing_predictions_agree_with_the_run(
    tmp_path: pathlib.Path, initialized: pathlib.Path, name: str, chosen: tuple[str, ...]
) -> None:
    """On each tree, each prediction with --checkout-missing that the case runs on it
    (``chosen``, by its name in ``_surfaces``), on one copy of the tree, agrees with the run it
    predicts on another (``_assert_agree``), and the leave-out run gives the stage of interest
    the tree's outcome. Each prediction restores nothing: it leaves each entry of the workspace
    as it was (``_entries``), though the restoring run (``_RESTORING_RUN``) brings back each of
    the tree's restored paths."""
    tree = _TREES[name]
    stage = "test/" + tree.call.partition("(")[0]
    every = _surfaces(stage)
    surfaces = {surface_name: every[surface_name] for surface_name in chosen}
    runs = list(
        dict.fromkeys(
            [_LEAVE_OUT_RUN, _RESTORING_RUN, *(surface.run for surface in surfaces.values())]
        )
    )
    (predicting, home), *copies = _projects(initialized, tmp_path, tree, len(runs))
    before = _entries(predicting)
    predicted = dict[str, subprocess.CompletedProcess[str]]()
    for surface_name, surface in surfaces.items():
        proc = helpers.run_pivot(predicting, home, *surface.prediction, "--checkout-missing")
        shown = f"{name}: {surface_name}\n{proc.stdout}{proc.stderr}"
        assert _entries(predicting) == before, shown
        predicted[surface_name] = proc
    ran = {
        run: (root, helpers.run_pivot(root, run_home, *run, "--checkout-missing"))
        for run, (root, run_home) in zip(runs, copies, strict=True)
    }
    for surface_name, surface in surfaces.items():
        root, run = ran[surface.run]
        _assert_agree(
            f"{name}: {surface_name}", predicted[surface_name], surface, run, (predicting, root)
        )

    restoring_root, _ = ran[_RESTORING_RUN]
    after_restore = _entries(restoring_root)
    for relpath in tree.restored:
        assert after_restore.get(relpath) not in (None, before.get(relpath)), f"{name}: {relpath}"

    leave_out_root, leave_out_run = ran[_LEAVE_OUT_RUN]
    completed = helpers.completed_stages(leave_out_run.stdout)
    outcome = completed[stage]["outcome"] if stage in completed else None
    assert outcome == tree.outcome, leave_out_run.stdout + leave_out_run.stderr
    if name == "a-directory-holding-a-tree-the-restore-links":
        inner = leave_out_root / "data/raw/outer/inner"
        assert inner.is_symlink(), "the restore links the cache's whole tree"


@pytest.mark.parametrize("name", list(_GRID_TREES))
def test_checkout_missing_leave_out_explain_agrees_with_the_run(
    tmp_path: pathlib.Path, initialized: pathlib.Path, name: str
) -> None:
    """On each tree of ``_GRID_TREES``, `pivot repro --all --keep-going --explain
    --checkout-missing`, on one copy of the tree, leaves each entry of the workspace as it was
    (``_entries``) and agrees with the run it predicts on another (``_assert_agree``), and the
    run gives the stage of interest the tree's outcome."""
    tree = _GRID_TREES[name]
    stage = "test/" + tree.call.partition("(")[0]
    surface = _surfaces(stage)["leave_out_explain"]
    (predicting, home), (root, run_home) = _projects(initialized, tmp_path, tree, 1)
    before = _entries(predicting)

    predicted = helpers.run_pivot(predicting, home, *surface.prediction, "--checkout-missing")
    ran = helpers.run_pivot(root, run_home, *surface.run, "--checkout-missing")

    assert _entries(predicting) == before, f"{name}\n{predicted.stdout}{predicted.stderr}"
    _assert_agree(name, predicted, surface, ran, (predicting, root))
    completed = helpers.completed_stages(ran.stdout)
    outcome = completed[stage]["outcome"] if stage in completed else None
    assert outcome == tree.outcome, ran.stdout + ran.stderr


# =============================================================================
# A directory a stage reads, holding a restored path that a removal of the run deletes
# =============================================================================

# A .pvt naming meta.txt, a file that holds "m\n"
_META_PVT = f"path: meta.txt\nhash: {xxhash.xxh64(b'm\n').hexdigest()}\nsize: 2\n"

# demo/n/sub mapped over demo/n/plan's files: demo/n/sub@x writes the directory
# data/demo/n/sub@x, holding meta.txt and its own member meta.txt.pvt, which names meta.txt
_SUB_MAPPED_CODE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def sub(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"meta.txt": "m\\n", "meta.txt.pvt": META_PVT}


with Pipeline("demo/n") as pipeline:
    sub(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
""".replace("META_PVT", json.dumps(_META_PVT))

# demo/n/sub registered again under the same name with no ``pipeline.map``, writing a plot, and
# demo/listed reading the directory data/demo/n by path
_SUB_PLAIN_CODE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, loaders, plot, stage


@stage
def sub(
    entries: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"sub": len(entries)}


@stage
def listed(folder: pathlib.Path) -> str:
    return ",".join(sorted(entry.name for entry in folder.iterdir()))


with Pipeline("demo/n") as inner:
    sub(inner.input("plan.yaml", t=dict[str, int]))

with Pipeline("demo") as pipeline:
    listed(pipeline.input("n", path="data/demo/n", t=pathlib.Path))

pipeline.include(inner)
"""


def test_checkout_missing_predictions_leave_out_a_restored_file_a_removal_of_the_run_deletes(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """demo/n/sub was mapped over key x, and demo/n/sub@x wrote data/demo/n/sub@x holding
    meta.txt and its own member meta.txt.pvt; demo/n/sub is now plain. Only the `nocommit:`
    record of a `--no-commit` run of demo/n/sub@x, in .pivot, names it, and ``core.state_dir`` is
    .state, whose database holds none: discovery of the tracked files reads the records of
    .state alone, so meta.txt.pvt tracks meta.txt, which is missing. demo/listed reads
    data/demo/n by path, and its lock records it holding notes.txt alone. With
    --checkout-missing the run's start restores meta.txt, then removes demo/n/sub@x, which takes
    meta.txt with it, so demo/listed skips. Each prediction hashes data/demo/n leaving out each
    entry that removal deletes, the restored meta.txt among them, and agrees with the run it
    predicts (``_assert_agree``)."""
    root, home = _project(initialized, tmp_path / "predicting")
    _write(root, "data/raw/plan.yaml", "x: 1\n")
    (root / "pipeline.py").write_text(_SUB_MAPPED_CODE)
    _seed(root, home)
    helpers.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "--force", "demo/n/sub@x"))
    (root / ".pivot" / "stages" / "demo" / "n" / "sub@x.lock").unlink()
    instance = root / "data" / "demo" / "n" / "sub@x"
    map_removal_project.move_state_dir(root, home)
    shutil.rmtree(root / "data" / "demo" / "n" / "plan")
    _write(root, "data/demo/n/notes.txt", "notes")
    (root / "pipeline.py").write_text(_SUB_PLAIN_CODE)
    instance.rename(tmp_path / "aside")
    helpers.ok(helpers.run_pivot(root, home, "repro", "demo/listed"))
    (tmp_path / "aside").rename(instance)
    (instance / "meta.txt").unlink()
    every = _surfaces("demo/listed")
    surfaces = {name: every[name] for name in ("dry_run", "leave_out_explain")}
    copies = {
        run: _project(root.parent, tmp_path / f"run-{index}")
        for index, run in enumerate(dict.fromkeys(surface.run for surface in surfaces.values()))
    }

    predicted = {
        name: helpers.run_pivot(root, home, *surface.prediction, "--checkout-missing")
        for name, surface in surfaces.items()
    }
    ran = {
        run: helpers.run_pivot(run_root, run_home, *run, "--checkout-missing")
        for run, (run_root, run_home) in copies.items()
    }

    for name, surface in surfaces.items():
        run_root, _ = copies[surface.run]
        _assert_agree(name, predicted[name], surface, ran[surface.run], (root, run_root))
    restoring_root, _ = copies[_RESTORING_RUN]
    completed = helpers.completed_stages(ran[_RESTORING_RUN].stdout)
    assert completed["demo/listed"]["outcome"] == "skip", ran[_RESTORING_RUN].stdout
    assert not (restoring_root / "data" / "demo" / "n" / "sub@x").exists()


# =============================================================================
# A dependency whose symlink reaches the leftover a restore clears first
# =============================================================================


def _input_read_through_via(root: pathlib.Path, home: pathlib.Path) -> None:
    """data/raw/input.txt tracked and missing, its object in the cache; test/read read
    data/raw/via.txt."""
    tracked = _write(root, "data/raw/input.txt", "a")
    _track(root, home, "data/raw/input.txt")
    _write(root, "data/raw/via.txt", "partial")
    _seed(root, home)
    tracked.unlink()


def _staging_entry_beside_input(root: pathlib.Path) -> pathlib.Path:
    """The staging entry a killed restore of data/raw/input.txt left beside it, and
    data/raw/via.txt made a symlink to it; the entry, whose name holds a token of the project's
    path (``cache.restore_staging_path``), so each copy of the project makes its own."""
    leftover = cache.restore_staging_path(root / "data/raw/input.txt")
    leftover.write_text("partial")
    via = root / "data/raw/via.txt"
    via.unlink()
    via.symlink_to(leftover.name)
    return leftover


def _staging_entry_beside_unreadable_input(root: pathlib.Path) -> pathlib.Path:
    """``_staging_entry_beside_input``, with input.txt's cache object one this user cannot read,
    which a copy opens."""
    record = track.read_pvt_file(track.get_pvt_path(root / "data/raw/input.txt"))
    assert record is not None
    cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"]).chmod(0)
    return _staging_entry_beside_input(root)


def _directory_read_through_in(root: pathlib.Path, home: pathlib.Path) -> None:
    """trk/ tracked and missing, its objects in the cache; test/read read data/in.txt."""
    _write(root, "trk/a.txt", "a")
    _track(root, home, "trk")
    _write(root, "data/in.txt", "partial")
    _seed(root, home)
    shutil.rmtree(root / "trk")


def _stale_temporary_in_the_root(root: pathlib.Path) -> pathlib.Path:
    """A restore temporary .pivot_restore_x.dir/ in the project root, holding in.txt, its mtime
    two hours old, so a directory restore there clears it as stale
    (``cache._cleanup_stale_restore_temps``), and data/in.txt made a symlink to its in.txt."""
    leftover = root / ".pivot_restore_x.dir"
    _write(root, ".pivot_restore_x.dir/in.txt", "partial")
    old = time.time() - 2 * 60 * 60
    os.utime(leftover, (old, old))
    read = root / "data/in.txt"
    read.unlink()
    read.symlink_to("../.pivot_restore_x.dir/in.txt")
    return leftover


# ``_CODE`` with test/grow, an incremental stage whose output is data/test/grow.txt
_GROW_CODE = _CODE.replace(
    "from pivot.compose import Pipeline, stage\n",
    "from typing import Annotated\n\nfrom pivot.compose import Pipeline, incremental, stage\n",
).replace(
    "with Pipeline(",
    "@stage\ndef grow(raw: str, previous: str) -> Annotated[str, incremental]:\n"
    + "    return previous + raw\n\n\nwith Pipeline(",
)


def _directory_beside_a_grow_that_never_ran(root: pathlib.Path, home: pathlib.Path) -> None:
    """trk/ tracked and missing, its objects in the cache; test/keep ran, test/grow never did."""
    _write(root, "trk/a.txt", "a")
    _track(root, home, "trk")
    _write(root, "data/raw/grow.txt", "g")
    helpers.ok(helpers.run_pivot(root, home, "repro", "test/keep"))
    shutil.rmtree(root / "trk")


def _stale_temporary_holding_the_output(root: pathlib.Path) -> pathlib.Path:
    """``_stale_temporary_in_the_root``'s temporary, holding grow.txt, and test/grow's output
    data/test/grow.txt a symlink to it."""
    leftover = root / ".pivot_restore_x.dir"
    _write(root, ".pivot_restore_x.dir/grow.txt", "grown")
    old = time.time() - 2 * 60 * 60
    os.utime(leftover, (old, old))
    output = root / "data/test/grow.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.symlink_to("../../.pivot_restore_x.dir/grow.txt")
    return leftover


class _Leftover(NamedTuple):
    """A project whose stage of interest reads, or writes its output, through a symlink to a
    restore temporary that a run's --checkout-missing restore may clear first."""

    call: str
    """The stage of interest's call in ``code``'s pipeline."""
    build: Callable[[pathlib.Path, pathlib.Path], None]
    """Its first run, then its changes."""
    leave: Callable[[pathlib.Path], pathlib.Path]
    """The temporary, made in each copy of the project, and the symlink to it; the temporary."""
    config: str | None = None
    """The project's configuration, where given."""
    code: str = _CODE
    """The pipeline the call joins."""


class _LeftoverCase(NamedTuple):
    """Each run of ``_through_the_leftover``, by its arguments, with the project it ran in, and
    the temporary of each project: the predicting one's, the restoring run's, the leave-out
    run's."""

    ran: dict[tuple[str, ...], tuple[pathlib.Path, subprocess.CompletedProcess[str]]]
    leftovers: list[pathlib.Path]


def _through_the_leftover(
    initialized: pathlib.Path, tmp_path: pathlib.Path, leftover: _Leftover
) -> _LeftoverCase:
    """The project ``leftover`` makes. Each prediction of a run with --checkout-missing, of the
    restoring run and of the leave-out run, agrees with the run it predicts (``_assert_agree``),
    on a copy of its own."""
    root, home = _project(initialized, tmp_path / "predicting")
    if leftover.config is not None:
        (root / ".pivot" / "config.yaml").write_text(leftover.config)
    (root / "pipeline.py").write_text(f"{leftover.code}    {leftover.call}\n")
    leftover.build(root, home)
    every = _surfaces("test/read")
    surfaces = {
        name: every[name]
        for name in ("dry_run", "explain", "leave_out_dry_run", "leave_out_explain")
    }
    copies = {
        run: _project(root.parent, tmp_path / f"run-{index}")
        for index, run in enumerate(dict.fromkeys(surface.run for surface in surfaces.values()))
    }
    leftovers = [leftover.leave(made) for made in (root, *(copy for copy, _ in copies.values()))]

    predicted = {
        name: helpers.run_pivot(root, home, *surface.prediction, "--checkout-missing")
        for name, surface in surfaces.items()
    }
    ran = {
        run: (run_root, helpers.run_pivot(run_root, run_home, *run, "--checkout-missing"))
        for run, (run_root, run_home) in copies.items()
    }

    for name, surface in surfaces.items():
        run_root, run = ran[surface.run]
        _assert_agree(name, predicted[name], surface, run, (root, run_root))
    return _LeftoverCase(ran, leftovers)


_READ_VIA = 'read(pipeline.input("via.txt", t=str))'


def test_checkout_missing_predictions_find_missing_a_dependency_through_a_leftover_cleared_first(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """data/raw/input.txt is tracked and missing, and a killed restore of it left its staging
    entry beside it, which test/read reads through the symlink data/raw/via.txt. With
    --checkout-missing the run's start clears the entry before it restores input.txt, so the
    check of the missing inputs after the restore finds via.txt missing: the run refuses before
    any stage, and the leave-out run leaves test/read out. Each prediction makes that check on
    the workspace as the restore leaves it, writing nothing."""
    case = _through_the_leftover(
        initialized,
        tmp_path,
        _Leftover(_READ_VIA, _input_read_through_via, _staging_entry_beside_input),
    )

    restoring_root, restoring = case.ran[_RESTORING_RUN]
    leave_out_root, leave_out = case.ran[_LEAVE_OUT_RUN]
    assert restoring.returncode == 1, restoring.stdout
    assert keep_going_agreement._error(restoring.stderr, (restoring_root,)) == (
        "Error: Stage 'test/read' depends on input 'via.txt' (path data/raw/via.txt), which does "
        + "not exist\n\nTip: Ensure the file exists or is produced by another stage"
    ), restoring.stderr
    assert sorted(helpers.completed_stages(leave_out.stdout)) == ["test/keep"]
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, False, False]
    assert (restoring_root / "data/raw/input.txt").read_text() == "a"
    assert (leave_out_root / "data/raw/input.txt").read_text() == "a"


def test_checkout_missing_predictions_find_missing_a_dependency_through_a_stale_temporary(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """trk/ is tracked and missing, and a restore temporary .pivot_restore_x.dir/ more than an
    hour old stands in the project root; test/read reads data/in.txt, a symlink to
    ../.pivot_restore_x.dir/in.txt. With --checkout-missing the run's restore of trk clears the
    stale temporary beside it, so the check of the missing inputs after the restore finds
    data/in.txt missing: the run refuses before any stage, and the leave-out run leaves
    test/read out. Each prediction makes that check on the workspace as the restore leaves it,
    writing nothing."""
    case = _through_the_leftover(
        initialized,
        tmp_path,
        _Leftover(
            'read(pipeline.input("in.txt", path="data/in.txt", t=str))',
            _directory_read_through_in,
            _stale_temporary_in_the_root,
        ),
    )

    restoring_root, restoring = case.ran[_RESTORING_RUN]
    leave_out_root, leave_out = case.ran[_LEAVE_OUT_RUN]
    assert (restoring.returncode, helpers.completed_stages(restoring.stdout)) == (1, {})
    assert sorted(helpers.completed_stages(leave_out.stdout)) == ["test/keep"]
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, False, False]
    assert (restoring_root / "trk/a.txt").read_text() == "a"
    assert (leave_out_root / "trk/a.txt").read_text() == "a"


def test_checkout_missing_predictions_check_no_incremental_output_through_a_stale_temporary(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """trk/ is tracked and missing, and the stale temporary .pivot_restore_x.dir/ stands in the
    project root (``_stale_temporary_in_the_root``); the incremental test/grow, which never ran,
    has its output data/test/grow.txt a symlink into it. With --checkout-missing the run's
    restore of trk clears the temporary, so its check of the incremental outputs before any
    stage (start step 9) finds no output there and test/grow runs. Each prediction makes that
    check through the start's one foresight, which holds the restore's removals, and runs it
    too, instead of refusing an output the cache lacks."""
    case = _through_the_leftover(
        initialized,
        tmp_path,
        _Leftover(
            'grow(raw=pipeline.input("grow.txt"), previous=pipeline.previous())',
            _directory_beside_a_grow_that_never_ran,
            _stale_temporary_holding_the_output,
            code=_GROW_CODE,
        ),
    )

    restoring_root, restoring = case.ran[_RESTORING_RUN]
    _, leave_out = case.ran[_LEAVE_OUT_RUN]
    outcomes = [
        {stage: event["outcome"] for stage, event in helpers.completed_stages(run.stdout).items()}
        for run in (restoring, leave_out)
    ]
    assert outcomes == [{"test/keep": "skip", "test/grow": "run"}] * 2, restoring.stdout
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, False, False]
    assert (restoring_root / "trk/a.txt").read_text() == "a"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 object")
def test_checkout_missing_predictions_keep_the_leftover_of_a_restore_that_fails(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """The staging entry's project (``_input_read_through_via``, ``_staging_entry_beside_input``)
    with copy the only checkout mode and input.txt's cache object one this user cannot read. The
    plan's restore of input.txt would clear the staging entry, then fail to read the object: the
    restoring run refuses before it restores anything, and the leave-out run restores only the
    paths the plan brings back, so it never clears the entry and test/read reads via.txt through
    it, unchanged. Each prediction keeps the entry as the run keeps it."""
    case = _through_the_leftover(
        initialized,
        tmp_path,
        _Leftover(
            _READ_VIA,
            _input_read_through_via,
            _staging_entry_beside_unreadable_input,
            "cache:\n  checkout_mode: [copy]\n",
        ),
    )

    restoring_root, restoring = case.ran[_RESTORING_RUN]
    leave_out_root, leave_out = case.ran[_LEAVE_OUT_RUN]
    assert (restoring.returncode, helpers.completed_stages(restoring.stdout)) == (1, {})
    assert {
        stage: event["outcome"]
        for stage, event in helpers.completed_stages(leave_out.stdout).items()
    } == {"test/keep": "skip", "test/read": "skip"}, leave_out.stdout + leave_out.stderr
    assert [os.path.lexists(leftover) for leftover in case.leftovers] == [True, True, True]
    assert not os.path.lexists(restoring_root / "data/raw/input.txt")
    assert not os.path.lexists(leave_out_root / "data/raw/input.txt")


# =============================================================================
# A mapped stage whose producer, or a stage upstream of it, reads a restored path
# =============================================================================

# p/cut is mapped over p/plan's files, and p/plan reads the directory data/raw/dir/, writing one
# file for each .txt file it holds
_MAPPED_OVER_A_READ_DIRECTORY_CODE = """\
import pathlib
from typing import Annotated

from pivot.compose import Pipeline, directory, stage


@stage
def plan(folder: pathlib.Path) -> Annotated[dict[str, str], directory]:
    return {entry.name: entry.read_text() for entry in sorted(folder.glob("*.txt"))}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("dir", t=pathlib.Path))))
"""

# The same, with p/prep reading data/raw/dir/ upstream of p/plan
_MAPPED_BELOW_A_READ_DIRECTORY_CODE = """\
import pathlib
from typing import Annotated

from pivot.compose import Pipeline, directory, stage


@stage
def prep(folder: pathlib.Path) -> str:
    return ",".join(sorted(entry.name for entry in folder.glob("*.txt")))


@stage
def plan(names: str) -> Annotated[dict[str, str], directory]:
    return {name: name for name in names.split(",")}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(prep(pipeline.input("dir", t=pathlib.Path)))))
"""

# The same, with p/plan reading data/raw/dir/ too, beside p/prep's output
_MAPPED_OVER_AND_BELOW_A_READ_DIRECTORY_CODE = """\
import pathlib
from typing import Annotated

from pivot.compose import Pipeline, directory, stage


@stage
def prep(folder: pathlib.Path) -> str:
    return ",".join(sorted(entry.name for entry in folder.glob("*.txt")))


@stage
def plan(folder: pathlib.Path, names: str) -> Annotated[dict[str, str], directory]:
    return {name: (folder / name).read_text() for name in names.split(",")}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    folder = pipeline.input("dir", t=pathlib.Path)
    cut(pipeline.map(plan(folder, prep(folder))))
"""

# _MAPPED_OVER_A_READ_DIRECTORY_CODE with params for p/plan, which params.yaml can set
_MAPPED_OVER_A_READ_DIRECTORY_WITH_PARAMS_CODE = """\
import pathlib
from typing import Annotated

from pivot import StageParams
from pivot.compose import Pipeline, directory, stage


class PlanParams(StageParams):
    tag: str = "one"


@stage
def plan(folder: pathlib.Path, params: PlanParams) -> Annotated[dict[str, str], directory]:
    return {entry.name: entry.read_text() + params.tag for entry in sorted(folder.glob("*.txt"))}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("dir", t=pathlib.Path), params=PlanParams())))
"""

# p/cut is mapped over p/plan's files, and p/plan reads the file data/raw/plan.txt, writing one
# file for each name it holds
_MAPPED_OVER_A_READ_FILE_CODE = """\
from typing import Annotated

from pivot.compose import Pipeline, directory, stage


@stage
def plan(names: str) -> Annotated[dict[str, str], directory]:
    return {f"{name}.txt": name for name in names.split()}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("plan.txt", t=str))))
"""

# p/cut is mapped over p/plan's files, and p/plan reads data/raw/corpus/a.txt, a file of the
# tracked directory data/raw/corpus/, and data/raw/other.txt
_MAPPED_OVER_A_MEMBER_CODE = """\
from typing import Annotated

from pivot.compose import Pipeline, directory, stage


@stage
def plan(member: str, other: str) -> Annotated[dict[str, str], directory]:
    return {"member.txt": member, "other.txt": other}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    member = pipeline.input("corpus/a.txt", t=str)
    cut(pipeline.map(plan(member, pipeline.input("other.txt", t=str))))
"""

# _MAPPED_OVER_A_READ_DIRECTORY_CODE with p/plan reading data/raw/extra.txt too
_MAPPED_OVER_A_READ_DIRECTORY_AND_A_FILE_CODE = _MAPPED_OVER_A_READ_DIRECTORY_CODE.replace(
    "def plan(folder: pathlib.Path)", "def plan(folder: pathlib.Path, extra: str)"
).replace(
    'plan(pipeline.input("dir", t=pathlib.Path))',
    'plan(pipeline.input("dir", t=pathlib.Path), pipeline.input("extra.txt", t=str))',
)

# _MAPPED_BELOW_A_READ_DIRECTORY_CODE with p/plan reading data/raw/extra.txt too
_MAPPED_BELOW_A_READ_DIRECTORY_AND_A_FILE_CODE = _MAPPED_BELOW_A_READ_DIRECTORY_CODE.replace(
    "def plan(names: str)", "def plan(names: str, extra: str)"
).replace(
    'plan(prep(pipeline.input("dir", t=pathlib.Path)))',
    'plan(prep(pipeline.input("dir", t=pathlib.Path)), pipeline.input("extra.txt", t=str))',
)

# _MAPPED_OVER_A_READ_DIRECTORY_CODE with p/cut reading data/raw/missing.txt too
_MAPPED_OVER_A_READ_DIRECTORY_CUT_READING_A_FILE_CODE = _MAPPED_OVER_A_READ_DIRECTORY_CODE.replace(
    "def cut(entry: str) -> str:", "def cut(entry: str, shared: str) -> str:"
).replace(
    'pipeline.input("dir", t=pathlib.Path))))',
    'pipeline.input("dir", t=pathlib.Path))), pipeline.input("missing.txt", t=str))',
)

# _MAPPED_OVER_A_READ_DIRECTORY_CODE with p/plan reading data/raw/images/sub/, which the tests
# make a subdirectory of the tracked directory data/raw/images/
_MAPPED_OVER_A_SUBDIRECTORY_CODE = _MAPPED_OVER_A_READ_DIRECTORY_CODE.replace(
    'pipeline.input("dir", t=pathlib.Path)', 'pipeline.input("images/sub", t=pathlib.Path)'
)

# p/prep reads the directory data/raw/a/; p/plan reads p/prep's output and the directory
# data/raw/b/, writing one file for each name p/prep gives and each .txt file of b
_MAPPED_BELOW_TWO_READ_DIRECTORIES_CODE = """\
import pathlib
from typing import Annotated

from pivot.compose import Pipeline, directory, stage


@stage
def prep(folder: pathlib.Path) -> str:
    return ",".join(sorted(entry.name for entry in folder.glob("*.txt")))


@stage
def plan(names: str, folder: pathlib.Path) -> Annotated[dict[str, str], directory]:
    found = sorted(entry.name for entry in folder.glob("*.txt"))
    return {name: name for name in [*names.split(","), *found]}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    folder = pipeline.input("b", t=pathlib.Path)
    cut(pipeline.map(plan(prep(pipeline.input("a", t=pathlib.Path)), folder)))
"""


class _Project(NamedTuple):
    root: pathlib.Path
    home: pathlib.Path

    def track(self, relpath: str, text: str | None = None) -> pathlib.Path:
        """Track ``relpath``, writing ``text`` to it first when given; return its path."""
        if text is not None:
            _write(self.root, relpath, text)
        _track(self.root, self.home, relpath)
        return self.root / relpath

    def first_run(self) -> None:
        helpers.ok(helpers.run_pivot(self.root, self.home, *_LEAVE_OUT))

    def pipelines(self, code: str) -> None:
        """Pipeline p of ``code`` and the healthy alpha/stage_a."""
        helpers.write_pipeline(self.root, "p", code)
        helpers.write_pipeline(
            self.root, "alpha", helpers.one_stage_pipeline_code("alpha", "stage_a")
        )


def _read_directory_project(project: _Project, code: str, *, ran: bool = True) -> pathlib.Path:
    """Pipelines of ``code`` (``_Project.pipelines``). data/raw/dir/ holds present.txt and the
    tracked file f.txt. With ``ran``, a first run expands p/cut over both files. Then f.txt is
    removed from the workspace; the cache keeps its object. Returns the path of f.txt."""
    project.pipelines(code)
    tracked = project.track("data/raw/dir/f.txt", "f")
    _write(project.root, "data/raw/dir/present.txt", "present")
    if ran:
        project.first_run()
    tracked.unlink()
    return tracked


def _only_the_restored_input(project: _Project) -> None:
    _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_CODE)


def _upstream_stage_reads_the_restored_input(project: _Project) -> None:
    _read_directory_project(project, _MAPPED_BELOW_A_READ_DIRECTORY_CODE)


def _producer_and_upstream_stage_read_it(project: _Project) -> None:
    _read_directory_project(project, _MAPPED_OVER_AND_BELOW_A_READ_DIRECTORY_CODE)


def _extra_changed(project: _Project, code: str) -> None:
    """p/plan reads data/raw/extra.txt too, which changes after the first run."""
    extra = _write(project.root, "data/raw/extra.txt", "one")
    _read_directory_project(project, code)
    extra.write_text("two")


def _a_second_changed_input(project: _Project) -> None:
    _extra_changed(project, _MAPPED_OVER_A_READ_DIRECTORY_AND_A_FILE_CODE)


def _upstream_reads_it_producer_has_a_changed_input(project: _Project) -> None:
    _extra_changed(project, _MAPPED_BELOW_A_READ_DIRECTORY_AND_A_FILE_CODE)


def _params_changed(project: _Project) -> None:
    _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_WITH_PARAMS_CODE)
    (project.root / "params.yaml").write_text("p/plan:\n  tag: two\n")


def _code_changed(project: _Project) -> None:
    code = _MAPPED_OVER_A_READ_DIRECTORY_CODE
    _read_directory_project(project, code)
    (project.root / "p" / "pipeline.py").write_text(
        code.replace('sorted(folder.glob("*.txt"))', 'sorted(folder.glob("*.txt"), key=str)')
    )


def _never_run(project: _Project) -> None:
    _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_CODE, ran=False)


def _tracked_file_read_itself_code_changed(project: _Project) -> None:
    """p/plan reads the tracked file data/raw/plan.txt itself. After the first run its code
    changes and plan.txt is removed; the cache keeps it."""
    project.pipelines(_MAPPED_OVER_A_READ_FILE_CODE)
    tracked = project.track("data/raw/plan.txt", "a b")
    project.first_run()
    (project.root / "p" / "pipeline.py").write_text(
        _MAPPED_OVER_A_READ_FILE_CODE.replace("names.split()", "names.split(' ')")
    )
    tracked.unlink()


def _directory_beside(project: _Project) -> None:
    """p/plan reads data/raw/dir/, which holds no tracked file: the tracked file
    data/raw/dir-backup/f.txt is beside it. After the first run a file is added to dir and f.txt
    is removed; the cache keeps it."""
    project.pipelines(_MAPPED_OVER_A_READ_DIRECTORY_CODE)
    held = _write(project.root, "data/raw/dir/present.txt", "present").parent
    tracked = project.track("data/raw/dir-backup/f.txt", "f")
    project.first_run()
    (held / "new.txt").write_text("new")
    tracked.unlink()


def _cut_left_out(project: _Project) -> None:
    """p/cut also reads data/raw/missing.txt, a missing tracked file that no cache holds, so
    the run leaves p/cut out."""
    helpers.track_without_data(project.root / "data" / "raw" / "missing.txt")
    _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_CUT_READING_A_FILE_CODE)


def _member_project(project: _Project) -> pathlib.Path:
    """p/plan reads corpus/a.txt and other.txt; the tracked directory data/raw/corpus/ holds
    a.txt. Returns the path of corpus."""
    project.pipelines(_MAPPED_OVER_A_MEMBER_CODE)
    _write(project.root, "data/raw/corpus/a.txt", "a")
    _write(project.root, "data/raw/other.txt", "other")
    return project.track("data/raw/corpus")


def _retrack_corpus(project: _Project, corpus: pathlib.Path) -> None:
    (corpus / "a.txt").unlink()
    (corpus / "a.txt").write_text("second")
    helpers.ok(helpers.run_pivot(project.root, project.home, "track", "--force", "data/raw/corpus"))


def _member_retracked(project: _Project) -> None:
    """After the first run a.txt gets new contents and corpus is tracked again, then corpus and
    its committed listing are removed: a.txt's hash comes from the cache's listing."""
    corpus = _member_project(project)
    project.first_run()
    _retrack_corpus(project, corpus)
    (corpus.parent / "corpus.pvt.listing").unlink()
    shutil.rmtree(corpus)


def _stale_committed_listing(project: _Project) -> None:
    """p/plan has not run. corpus is tracked again with new contents of a.txt, its committed
    listing is put back to the earlier one, whose bytes no longer hash to the .pvt's record,
    and corpus is removed. The cache holds the right listing and every object."""
    corpus = _member_project(project)
    committed = corpus.parent / "corpus.pvt.listing"
    stale = committed.read_bytes()
    _retrack_corpus(project, corpus)
    assert committed.read_bytes() != stale
    committed.write_bytes(stale)
    shutil.rmtree(corpus)


def _subdirectory_removed(project: _Project) -> None:
    """p/plan reads data/raw/images/sub/, a subdirectory of the tracked directory
    data/raw/images/, which is removed after the first run."""
    project.pipelines(_MAPPED_OVER_A_SUBDIRECTORY_CODE)
    _write(project.root, "data/raw/images/sub/a.txt", "a")
    _write(project.root, "data/raw/images/other.txt", "other")
    project.track("data/raw/images")
    project.first_run()
    shutil.rmtree(project.root / "data/raw/images")


def _current_upstream_reads_a_restored_path(project: _Project) -> None:
    """p/prep reads data/raw/a/, and p/plan reads p/prep's output and data/raw/b/; .pivotignore
    leaves each .pvt out of a directory's hash. The first run reads a/present.txt, and
    b/keep.txt and the tracked b/g.txt. Then a/f.txt is tracked, and a/f.txt and b/g.txt are
    removed; the cache keeps both."""
    (project.root / ".pivotignore").write_text("*.pvt\n")
    project.pipelines(_MAPPED_BELOW_TWO_READ_DIRECTORIES_CODE)
    _write(project.root, "data/raw/a/present.txt", "present")
    held = project.track("data/raw/b/g.txt", "g")
    _write(project.root, "data/raw/b/keep.txt", "keep")
    project.first_run()
    project.track("data/raw/a/f.txt", "f").unlink()
    held.unlink()


def _other_file_changed(project: _Project) -> None:
    tracked = _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_CODE)
    (tracked.parent / "present.txt").write_text("changed")


def _file_added(project: _Project) -> None:
    tracked = _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_CODE)
    (tracked.parent / "new.txt").write_text("new")


def _file_tracked_again(project: _Project) -> None:
    """f.txt gets new contents after the first run and is tracked again, then removed: its .pvt
    and the cache hold the new contents, not the ones p/plan read."""
    tracked = _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_CODE)
    tracked.write_text("g")
    helpers.ok(
        helpers.run_pivot(project.root, project.home, "track", "--force", "data/raw/dir/f.txt")
    )
    tracked.unlink()


def _executable_file_read(project: _Project) -> None:
    """The first run reads f.txt executable; its .pvt records it not executable, so the
    restore gives it back without the bit, which a directory's hash holds."""
    tracked = _read_directory_project(project, _MAPPED_OVER_A_READ_DIRECTORY_CODE, ran=False)
    tracked.write_text("f")
    tracked.chmod(0o755)
    project.first_run()
    tracked.unlink()


def _file_tracked_after_the_run(project: _Project) -> None:
    """p/plan's first run reads present.txt alone; f.txt is created in dir and tracked after
    it, then removed."""
    project.pipelines(_MAPPED_OVER_A_READ_DIRECTORY_CODE)
    _write(project.root, "data/raw/dir/present.txt", "present")
    project.first_run()
    project.track("data/raw/dir/f.txt", "f").unlink()


def _refused_mapped_stage(project: _Project) -> None:
    """p/plan stays current; data/p/cut@present.txt, the output p/cut@present would write, is a
    missing tracked file that no cache holds, so the run fails p/cut."""
    project.pipelines(_MAPPED_OVER_A_READ_DIRECTORY_CODE)
    _write(project.root, "data/raw/dir/present.txt", "present")
    project.first_run()
    output = project.root / "data" / "p" / "cut@present.txt"
    output.unlink()
    helpers.track_without_data(output)


def _refused_after_the_restore(project: _Project) -> None:
    """``_refused_mapped_stage``, with f.txt tracked in dir after the first run and removed, and
    .pivotignore leaving its .pvt out of dir's hash: p/plan is current for the disk, and the
    restore of f.txt changes what it reads, so the run runs it, then fails p/cut."""
    (project.root / ".pivotignore").write_text("*.pvt\n")
    _refused_mapped_stage(project)
    project.track("data/raw/dir/f.txt", "f").unlink()


class _MappedTree(NamedTuple):
    setup: Callable[[_Project], None]
    plan: str
    """The status the run gives p/plan."""
    expanded: bool
    """Whether the run expands p/cut."""
    args: tuple[str, ...] = ()
    """Given to the dry run and to the run."""
    restored: tuple[str, ...] = ("data/raw/dir/f.txt",)
    """Each tracked path that the run's restore brings back: by default the f.txt of
    ``_read_directory_project``."""


_MAPPED_TREES = {
    "only-the-restored-input-changed": _MappedTree(_only_the_restored_input, "cached", True),
    "upstream-stage-reads-the-restored-input": _MappedTree(
        _upstream_stage_reads_the_restored_input, "cached", True
    ),
    "producer-and-upstream-stage-read-the-restored-input": _MappedTree(
        _producer_and_upstream_stage_read_it, "cached", True
    ),
    "a-second-changed-input": _MappedTree(_a_second_changed_input, "ran", True),
    "upstream-stage-reads-the-restored-input-producer-has-a-changed-input": _MappedTree(
        _upstream_reads_it_producer_has_a_changed_input, "ran", True
    ),
    "a-changed-param": _MappedTree(_params_changed, "ran", True),
    "a-code-change": _MappedTree(_code_changed, "ran", True),
    "never-run": _MappedTree(_never_run, "ran", True),
    "forced": _MappedTree(_only_the_restored_input, "ran", True, ("--force",)),
    "reads-the-tracked-file-itself": _MappedTree(
        _tracked_file_read_itself_code_changed, "ran", True, restored=("data/raw/plan.txt",)
    ),
    "reads-a-directory-beside-it": _MappedTree(
        _directory_beside, "ran", True, restored=("data/raw/dir-backup/f.txt",)
    ),
    "mapped-stage-left-out-for-an-unrestorable-input": _MappedTree(_cut_left_out, "cached", False),
    "member-read-from-the-cached-listing-changed": _MappedTree(
        _member_retracked, "ran", True, restored=("data/raw/corpus",)
    ),
    "stale-committed-listing": _MappedTree(
        _stale_committed_listing, "ran", True, restored=("data/raw/corpus",)
    ),
    "restored-subdirectory-missing-from-the-disk": _MappedTree(
        _subdirectory_removed, "cached", True, restored=("data/raw/images",)
    ),
    "current-upstream-stage-reads-a-restored-path": _MappedTree(
        _current_upstream_reads_a_restored_path,
        "ran",
        True,
        restored=("data/raw/a/f.txt", "data/raw/b/g.txt"),
    ),
    "another-file-of-the-read-directory-changed": _MappedTree(_other_file_changed, "ran", True),
    "a-file-was-added-to-the-read-directory": _MappedTree(_file_added, "ran", True),
    "the-file-was-tracked-again-with-new-contents": _MappedTree(_file_tracked_again, "ran", True),
    "the-restored-file-is-not-executable": _MappedTree(_executable_file_read, "ran", True),
    "the-producer-never-read-the-file": _MappedTree(_file_tracked_after_the_run, "ran", True),
    "a-refused-mapped-stage": _MappedTree(_refused_mapped_stage, "cached", False, restored=()),
    "a-mapped-stage-refused-after-the-restore-changes-its-producer": _MappedTree(
        _refused_after_the_restore, "ran", False
    ),
}


@pytest.mark.parametrize("name", list(_MAPPED_TREES))
def test_checkout_missing_leave_out_dry_run_agrees_with_the_run_on_a_mapped_stage(
    tmp_path: pathlib.Path, initialized: pathlib.Path, name: str
) -> None:
    """On each tree --checkout-missing restores a missing tracked file whose object the cache
    holds, which p/plan, the producer of mapped stage p/cut, or a stage upstream of it reads, or
    a path beside it. `pivot repro --all --keep-going --dry-run --jsonl --checkout-missing`
    agrees with the run on the same tree after it (``keep_going_agreement.disagreements``: each
    stage's outcome and run key, each instance of p/cut the run adds, the exit codes), and the
    run gives p/plan the tree's status and expands p/cut where the tree says. The dry run
    restores nothing: it leaves each entry of the workspace as it was (``_entries``), though
    the run brings back each of the tree's restored paths."""
    tree = _MAPPED_TREES[name]
    root, home = _project(initialized, tmp_path / "project")
    tree.setup(_Project(root, home))
    before = _entries(root)

    dry = helpers.run_pivot(
        root, home, *helpers.DRY_RUN_KEEP_GOING, "--checkout-missing", *tree.args
    )
    assert _entries(root) == before, dry.stdout + dry.stderr
    ran, events = helpers.run_keep_going(root, home, "--checkout-missing", *tree.args)

    found = keep_going_agreement.disagreements(
        dry,
        ran,
        roots=(root,),
        mapped=("p/cut",),
        producers=keep_going_agreement.discovered_producers(root),
    )
    shown = f"{dry.stdout}{dry.stderr}\n--- the run\n{ran.stdout}{ran.stderr}"
    assert found == [], f"{found}\n{shown}"
    expanded = any(
        event["type"] == "stages_expanded" and event["template"] == "p/cut" for event in events
    )
    plan = helpers.completed_stages(ran.stdout)["p/plan"]["status"]
    assert (plan, expanded) == (tree.plan, tree.expanded), shown
    after_restore = _entries(root)
    for relpath in tree.restored:
        assert after_restore.get(relpath) not in (None, before.get(relpath)), relpath


def test_checkout_missing_predictions_of_an_instance_its_restored_expansion_lacks(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """Before the restore p/plan's input lacks f.txt, so no expansion of p/cut is known yet and
    p/cut@zzz is no unknown stage. `pivot repro --all --checkout-missing p/cut@zzz` restores
    f.txt, finds p/plan current, expands p/cut, whose files have no key zzz, and fails p/cut,
    exit 1. Its dry run agrees with it row by row (``keep_going_agreement.disagreements``):
    p/cut is a mapped stage the run would fail, with the run's reason, which `--explain` shows
    too, exit 0."""
    root, home = _project(initialized, tmp_path / "project")
    _only_the_restored_input(_Project(root, home))
    command = ("repro", "--all", "--checkout-missing")

    dry = helpers.run_pivot(root, home, *command, "--dry-run", "--jsonl", "p/cut@zzz")
    explain = helpers.run_pivot(root, home, *command, "--explain", "p/cut@zzz")
    ran = helpers.run_pivot(root, home, *command, "--jsonl", "p/cut@zzz")

    shown = (
        f"{dry.stdout}{dry.stderr}\n--- --explain\n{explain.stdout}{explain.stderr}"
        + f"\n--- the run\n{ran.stdout}{ran.stderr}"
    )
    found = keep_going_agreement.disagreements(
        dry,
        ran,
        roots=(root,),
        mapped=("p/cut",),
        producers=keep_going_agreement.discovered_producers(root),
    )
    assert found == [], f"{found}\n{shown}"
    cut = helpers.completed_stages(ran.stdout)["p/cut"]
    assert (ran.returncode, cut["status"]) == (1, "failed"), shown
    assert explain.returncode == 0, shown
    assert str(cut["reason"]) in explain.stdout + explain.stderr, shown


def test_checkout_missing_checkout_expands_a_mapped_stage_whose_producer_reads_a_restored_path(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """`pivot checkout --all` with no target restores the tracked files the workspace lacks
    before any stage reads them, so its expansion explains p/plan, which reads data/raw/dir/, as
    if dir held the tracked f.txt that it restores (``cli_helpers.restorable_tracked_files``):
    p/plan is current, p/cut expands, and checkout restores the output of each instance. The dry
    run after it finds each stage and instance current, with the key the run after it reports."""
    root, home = _project(initialized, tmp_path / "project")
    tracked = _read_directory_project(_Project(root, home), _MAPPED_OVER_A_READ_DIRECTORY_CODE)
    outputs = [root / "data" / "p" / f"cut@{key}.txt" for key in ("f", "present")]
    for output in outputs:
        output.unlink()

    checked_out = helpers.run_pivot(root, home, "checkout", "--all")

    helpers.ok(checked_out)
    assert tracked.is_file(), checked_out.stderr
    assert [output.is_file() for output in outputs] == [True, True], checked_out.stderr
    document, _ = helpers.dry_run_keep_going(root, home)
    ran, _ = helpers.run_keep_going(root, home)
    helpers.ok(ran)
    run_keys = helpers.run_keys(ran.stdout)
    assert document["stages"] == {
        name: helpers.unchanged_row(run_keys[name])
        for name in ("alpha/stage_a", "p/plan", "p/cut@f", "p/cut@present")
    }


def test_checkout_missing_checkout_leaves_out_a_directory_it_links_as_the_whole_tree(
    tmp_path: pathlib.Path, initialized: pathlib.Path
) -> None:
    """With symlink first among the checkout modes and the cache holding the whole tree of the
    tracked directory data/raw/dir/sub (``helpers.cache_whole_tree``), `pivot checkout --all`
    restores sub as a symlink to that tree, which the hash of data/raw/dir, which p/plan reads,
    leaves out (``cache.walk_artifact_members``). Its expansion counts sub as that symlink
    (``cli_helpers.restorable_tracked_files``' ``linked``), so it finds p/plan not current,
    leaves p/cut not expanded and restores no instance output. The dry run after it agrees:
    p/plan would run, and p/cut waits for it."""
    root, home = _project(initialized, tmp_path / "project")
    (root / ".pivot" / "config.yaml").write_text(
        "cache:\n  checkout_mode: [symlink, hardlink, copy]\n"
    )
    project = _Project(root, home)
    project.pipelines(_MAPPED_OVER_A_READ_DIRECTORY_CODE)
    _write(root, "data/raw/dir/present.txt", "present")
    _write(root, "data/raw/dir/sub/a.txt", "a")
    sub = project.track("data/raw/dir/sub")
    project.first_run()
    shutil.rmtree(sub)
    helpers.cache_whole_tree(root, sub)
    output = root / "data" / "p" / "cut@present.txt"
    output.unlink()

    checked_out = helpers.run_pivot(root, home, "checkout", "--all")

    helpers.ok(checked_out)
    assert sub.is_symlink(), "the restore links the cache's whole tree"
    assert not output.exists(), checked_out.stdout + checked_out.stderr
    document, _ = helpers.dry_run_keep_going(root, home)
    stages = document["stages"]
    assert (stages["p/plan"]["outcome"], stages["p/cut"]["outcome"]) == ("run", "waits"), stages


def test_checkout_missing_fixed_cases_cover_every_tree_and_prediction() -> None:
    """The fixed cases (``_fixed``) are cases of the full grid and hold between them each tree of
    ``_TREES`` and each prediction of ``_surfaces``, which the full grid pairs with each tree;
    the cases this run takes (``_tree_params``) hold each of them; and a set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid, at least one."""
    fixed = _fixed()
    taken = {
        (param.values[0], surface)
        for param in _tree_params()
        for surface in cast("tuple[str, ...]", param.values[1])
    }
    outside = helpers.seeded_range_outside(_FULL)

    assert [str(pair) for pair in fixed if pair not in _FULL] == []
    assert {pair.surface for pair in _FULL} == set(_surfaces("test/read"))
    assert sorted(_covered(_FULL) - _covered(fixed)) == []
    assert [str(pair) for pair in fixed if (pair.tree, pair.surface) not in taken] == []
    assert outside is None, outside
