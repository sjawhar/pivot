"""Each prediction of a run that restores a directory by linking the cache's whole tree of it,
which no marker vouches for, leaves every entry of the cache as it was, its mode and mtime
included, and gives each stage the outcome and run key that its run gives it. The run checks the
tree, opens the lock beside it and marks it, and the marker's staging first sweeps the tree's
prefix directory: it removes a killed pivot's temporary there, making the directory writable,
and touches the prefix lock. The mark then removes an older pivot's marker.

A stage output's restore is predicted by `pivot status` and `status --explain`, `pivot repro
--explain` and `--dry-run`, `pivot run <stage> --dry-run`, the leave-out dry run and its
`--explain`, ``api.stage_decisions`` and the RPC ``explain``; a missing tracked directory's, by
each prediction with `--checkout-missing` (``test_checkout_missing_predictions._surfaces``)."""

from __future__ import annotations

import functools
import json
import os
import subprocess
from typing import TYPE_CHECKING, NamedTuple

import anyio
import pytest

from pivot.storage import cache, track
from tests import helpers
from tests.cli import test_checkout_missing_predictions as missing
from tests.cli import test_skip_decision_agreement as agreement
from tests.storage import test_cache_tree_links as tree_links

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

# p/plan writes a directory
_PLAN_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


with Pipeline("p") as pipeline:
    plan(pipeline.input("plan.yaml", t=dict[str, int]))
"""

type _Decisions = dict[str, tuple[str, str | None]]
"""Each stage's outcome and run key, by stage."""

_REPRO = ("repro", "--json")
_RUN = ("run", "p/plan", "--json")
_LEAVE_OUT = ("repro", "--all", "--keep-going", "--json")


def _helper_status(options: tuple[str, ...], root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    proc = helpers.run_pivot(root, home, "status", *options, "--json")
    helpers.ok(proc)
    return {
        row["name"]: (row["outcome"], row["run_key"]) for row in json.loads(proc.stdout)["stages"]
    }


def _helper_dry_run(args: tuple[str, ...], root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    proc = helpers.run_pivot(root, home, *args)
    helpers.ok(proc)
    stages = json.loads(proc.stdout)["stages"]
    return {name: (row["outcome"], row["run_key"]) for name, row in stages.items()}


def _helper_explain(args: tuple[str, ...], root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    proc = helpers.run_pivot(root, home, *args)
    helpers.ok(proc)
    rows = agreement._text_rows(proc.stderr)
    return {name: (seen.outcome, seen.run_key) for name, seen in rows.items()}


def _helper_api(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    del home
    return {row["stage"]: (row["outcome"], row["run_key"]) for row in agreement._api_rows(root)}


def _helper_rpc(root: pathlib.Path, home: pathlib.Path) -> _Decisions:
    del home
    with agreement._loaded(root) as pipeline:
        rows = anyio.run(agreement._rpc_rows, pipeline, ["p/plan"])
    return {name: (row["outcome"], row["run_key"]) for name, row in rows.items()}


class _Surface(NamedTuple):
    """A prediction of a stage output's restore, and the run it predicts."""

    predict: Callable[[pathlib.Path, pathlib.Path], _Decisions]
    run: tuple[str, ...]


_OUTPUT_SURFACES = {
    "status": _Surface(functools.partial(_helper_status, ()), _REPRO),
    "status --explain": _Surface(functools.partial(_helper_status, ("--explain",)), _REPRO),
    "repro --explain": _Surface(functools.partial(_helper_explain, ("repro", "--explain")), _REPRO),
    "repro --dry-run": _Surface(
        functools.partial(_helper_dry_run, ("repro", "--dry-run", "--json")), _REPRO
    ),
    "run --dry-run": _Surface(
        functools.partial(_helper_dry_run, ("run", "p/plan", "--dry-run", "--json")), _RUN
    ),
    "leave-out dry run": _Surface(
        functools.partial(
            _helper_dry_run, ("repro", "--all", "--keep-going", "--dry-run", "--json")
        ),
        _LEAVE_OUT,
    ),
    "leave-out --explain": _Surface(
        functools.partial(_helper_explain, ("repro", "--all", "--keep-going", "--explain")),
        _LEAVE_OUT,
    ),
    "stage_decisions": _Surface(_helper_api, _REPRO),
    "rpc explain": _Surface(_helper_rpc, _REPRO),
}


def _helper_ran(root: pathlib.Path, home: pathlib.Path, args: tuple[str, ...]) -> _Decisions:
    """`pivot <args>` in project ``root``, which must exit 0: each stage it completes, by the
    outcome and run key its completion carries."""
    proc = helpers.run_pivot(root, home, *args)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return {
        event["stage"]: (event["outcome"], event["run_key"])
        for event in helpers.jsonl_events(proc.stdout)
        if event["type"] == "stage_complete"
    }


def _helper_marked_by_the_run(tree: pathlib.Path) -> tuple[bool, int, bool, bool]:
    """What a run's check and mark of ``tree`` leave, as ``tree_links._helper_unmark`` left it:
    whether the killed pivot's temporary stands, the prefix directory's mode, whether the marker
    stands and whether the older pivot's marker stands."""
    return (
        os.path.lexists(tree.parent / tree_links._KILLED_TEMPORARY),
        tree_links._helper_mode(tree.parent),
        cache._tree_layout_marker(tree).exists(),
        os.path.lexists(tree.with_name(tree.name + tree_links._OLD_MARKER)),
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_every_prediction_of_an_output_restore_through_an_unmarked_tree_writes_no_cache_entry(
    tmp_path: pathlib.Path,
) -> None:
    """p/plan's directory output, committed under a symlink checkout, is missing under its lock;
    its tree is left as ``tree_links._helper_unmark`` leaves one, in a prefix directory of mode
    0o555. After each prediction (``_OUTPUT_SURFACES``) every entry of the cache is as it was,
    and each gives p/plan the outcome, restore, and the run key of its run, made on a copy of the
    project: that run links the tree, removes the temporary, makes the prefix directory
    writable, marks the tree and removes the older marker."""
    (tmp_path / "predicting").mkdir()
    root, home = helpers.git_project(tmp_path / "predicting")
    (root / "pipeline.py").write_text(_PLAN_PIPELINE)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  checkout_mode: [symlink]\n")
    for relative, text in (
        ("data/raw/plan.yaml", "a: 1\nb: 2\n"),
        ("data/p/plan/a.yaml", "value: 1\n"),
        ("data/p/plan/b.yaml", "value: 2\n"),
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    helpers.ok(helpers.run_pivot(root, home, "commit"))
    output = root / "data" / "p" / "plan"
    tree = output.resolve()
    assert tree.parent.parent == (root / ".pivot" / "cache" / "trees").resolve()
    output.unlink()
    tree_links._helper_unmark(tree, 0o555, functools.partial(helpers.occupy, kind="nothing"))
    runs = list(dict.fromkeys(surface.run for surface in _OUTPUT_SURFACES.values()))
    copies = {
        run: missing._project(tmp_path / "predicting", tmp_path / f"run-{index}")
        for index, run in enumerate(runs)
    }
    cache_root = root / ".pivot" / "cache"
    before = tree_links._helper_cache_entries(cache_root)

    predicted = dict[str, _Decisions]()
    for name, surface in _OUTPUT_SURFACES.items():
        predicted[name] = surface.predict(root, home)
        assert tree_links._helper_cache_entries(cache_root) == before, f"{name} wrote the cache"
    ran = {
        run: _helper_ran(copy_root, copy_home, run)
        for run, (copy_root, copy_home) in copies.items()
    }

    assert predicted == {name: ran[surface.run] for name, surface in _OUTPUT_SURFACES.items()}
    assert {decided["p/plan"][0] for decided in predicted.values()} == {"restore"}
    restored_root, _ = copies[_REPRO]
    restored_tree = restored_root / tree.relative_to(root.resolve())
    assert (restored_root / "data" / "p" / "plan").resolve() == restored_tree
    assert _helper_marked_by_the_run(restored_tree) == (False, 0o755, True, False)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a directory whatever its mode")
def test_every_prediction_of_a_tracked_restore_through_an_unmarked_tree_writes_no_cache_entry(
    tmp_path: pathlib.Path,
) -> None:
    """The missing tracked directory data/raw/outer/inner, which test/listed reads through
    data/raw/outer (``missing._directory_holding_a_linked_tree``), has its whole tree in the
    cache, left as ``tree_links._helper_unmark`` leaves one, in a prefix directory of mode
    0o555. After each prediction with `--checkout-missing` every entry of the cache is as it
    was, and each agrees with its run, made with `--checkout-missing` on a copy of the project
    (``missing._assert_agree``): the restoring run links inner to the tree and leaves it marked
    as a stage output's restore does."""
    (tmp_path / "predicting").mkdir()
    root, home = helpers.git_project(tmp_path / "predicting")
    (root / "pipeline.py").write_text(
        f'{missing._CODE}    listed(pipeline.input("outer", t=pathlib.Path))\n'
    )
    missing._directory_holding_a_linked_tree(root, home)
    record = track.read_pvt_file(track.get_pvt_path(root / "data/raw/outer/inner"))
    assert record is not None
    tree = cache.tree_path(root / ".pivot" / "cache" / "files", record["hash"])
    tree_links._helper_unmark(tree, 0o555, functools.partial(helpers.occupy, kind="nothing"))
    surfaces = missing._surfaces("test/listed")
    runs = list(dict.fromkeys(surface.run for surface in surfaces.values()))
    copies = [
        missing._project(tmp_path / "predicting", tmp_path / f"run-{index}")
        for index in range(len(runs))
    ]
    cache_root = root / ".pivot" / "cache"
    before = tree_links._helper_cache_entries(cache_root)

    predicted = dict[str, subprocess.CompletedProcess[str]]()
    for name, surface in surfaces.items():
        proc = helpers.run_pivot(root, home, *surface.prediction, "--checkout-missing")
        assert tree_links._helper_cache_entries(cache_root) == before, (
            f"{name} wrote the cache\n{proc.stdout}{proc.stderr}"
        )
        predicted[name] = proc
    ran = {
        run: (copy_root, helpers.run_pivot(copy_root, copy_home, *run, "--checkout-missing"))
        for run, (copy_root, copy_home) in zip(runs, copies, strict=True)
    }

    for name, surface in surfaces.items():
        run_root, run = ran[surface.run]
        missing._assert_agree(name, predicted[name], surface, run, (root, run_root))
    restored_root, _ = ran[missing._RESTORING_RUN]
    restored_tree = restored_root / tree.relative_to(root)
    assert (restored_root / "data/raw/outer/inner").resolve() == restored_tree.resolve()
    assert _helper_marked_by_the_run(restored_tree) == (False, 0o755, True, False)
