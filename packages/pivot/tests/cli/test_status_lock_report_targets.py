"""`pivot status <targets>`'s lock-file report against what the run of the same targets leaves.

The report counts the lock and listing files of no registered stage. For a mapped stage the
targets' walk reaches, the run of the targets expands it as that walk does, so the instances that
walk expands are live and an instance it leaves out that the run keeps stays, whatever a walk of
every stage, under the whole plan's removals and restores, decides of the same mapped stage.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest

from conftest import isolated_pivot_dir
from pivot import cli
from pivot.storage import lock
from tests import helpers
from tests import test_orphan_removal as orphan_removal
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib

    import click.testing
    from click.testing import Result

_PLAN = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}
"""

# p/count mapped over p/plan's files, each instance writing the plot plots/p/count@<key>.yaml
_COUNT_MAPPED = (
    _PLAN
    + """

@stage
def count(entry: dict[str, int]) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"count": 1}


with Pipeline("p") as pipeline:
    count(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""
)

# p/count registered again with no map, reading p/plan's whole directory; p/split reads the
# directory plots/p, which holds what p/count@a wrote, and writes a directory, over which p/part is
# mapped
_SPLIT_OVER_PLOTS = (
    _PLAN
    + """

@stage
def count(files: dict[str, dict[str, int]]) -> dict[str, int]:
    return {"count": len(files)}


@stage
def split(
    held: pathlib.Path,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{path.stem}.yaml": {"value": 1} for path in held.iterdir()}


@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


with Pipeline("p") as pipeline:
    count(plan(pipeline.input("plan.yaml", t=dict[str, int])))
    part(pipeline.map(split(pipeline.input("held", path="plots/p", t=pathlib.Path))))
"""
)


def _helper_commit(runner: click.testing.CliRunner, *targets: str) -> list[Result]:
    return [runner.invoke(cli.cli, ["commit", target]) for target in targets]


def _helper_split_keys(root: pathlib.Path, keys: tuple[str, ...]) -> None:
    """p/split's output on disk holding a file for each of ``keys``."""
    split = root / "data" / "p" / "split"
    orphan_removal._gone(split)
    split.mkdir(parents=True)
    for key in keys:
        (split / f"{key}.yaml").write_text("value: 1\n")


def _helper_project(
    runner: click.testing.CliRunner,
    root: pathlib.Path,
    *,
    row: tuple[str, ...],
    locked: tuple[str, ...],
    refused: bool,
) -> None:
    """``_SPLIT_OVER_PLOTS`` with p/split committed over ``row`` while plots/p held keep.yaml
    alone, which leaves the local run-cache row of those inputs; then ``_COUNT_MAPPED`` with p/plan
    and p/count committed over key a, so p/count@a keeps its lock and plots/p/count@a.yaml; then
    ``_SPLIT_OVER_PLOTS`` again with p/split and p/part committed over ``locked``. With
    ``refused``, p/part@z holds a copy of p/part@y's lock, which names p/part@y's output, so a run
    refuses to remove it. A run of every stage removes p/count@a before any stage, which leaves
    plots/p as the row read it, so it restores p/split from that row; a run of p/part reaches
    neither p/count nor that row."""
    plots = root / "plots" / "p"
    plots.mkdir(parents=True)
    (plots / "keep.yaml").write_text("keep: 1\n")
    (root / "pipeline.py").write_text(_SPLIT_OVER_PLOTS)
    _helper_split_keys(root, row)
    committed = _helper_commit(runner, "p/split")
    (root / "pipeline.py").write_text(_COUNT_MAPPED)
    orphan_removal._plan_files(root, ("a",))
    (plots / "count@a.yaml").write_text("count: 1\n")
    committed.extend(_helper_commit(runner, "p/plan", "p/count"))
    (root / "pipeline.py").write_text(_SPLIT_OVER_PLOTS)
    _helper_split_keys(root, locked)
    for key in locked:
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    committed.extend(_helper_commit(runner, "p/split", "p/part"))
    assert [result.exit_code for result in committed] == [0] * 5, [r.output for r in committed]
    if refused:
        stages = lock.get_stages_dir(root / ".pivot")
        shutil.copyfile(
            lock.StageLock("p/part@y", stages).path, lock.StageLock("p/part@z", stages).path
        )


@pytest.mark.parametrize(
    ("row", "locked", "refused"),
    [
        pytest.param(("y",), ("y", "z"), False, id="an-instance-the-targets-walk-shows"),
        pytest.param(("y", "z"), ("y", "z"), False, id="the-row-lists-it-too"),
        pytest.param(("y", "z"), ("y",), True, id="a-refused-instance-the-whole-plan-lists"),
        pytest.param(("y",), ("y",), True, id="the-row-leaves-it-out-too"),
    ],
)
def test_status_of_targets_counts_the_lock_files_their_run_leaves(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    row: tuple[str, ...],
    locked: tuple[str, ...],
    refused: bool,
) -> None:
    """`pivot status p/part` against `pivot repro p/part` (``_helper_project``). The run skips
    p/split by its lock, expands p/part over ``locked`` and keeps p/count@a. Where ``locked``
    holds z, p/part@z is a live instance the status shows; else its removal is refused and the
    run leaves its lock. The walk of every stage restores p/split from the row of ``row``
    instead, which can list z where the run does not, or leave z out where the run expands it.
    The status names no orphan and counts as lock files of removed stages exactly those the run
    leaves of no stage it keeps: p/count@a's, and p/part@z's where the run does not expand it."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_project(runner, root, row=row, locked=locked, refused=refused)
        shown = runner.invoke(cli.cli, ["status", "p/part", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "p/part", "--jsonl"])
        completed = helpers.completed_stages(ran.stdout)
        left = map_removal_project.instance_files(root, "p/count@a")
        if "p/part@z" not in completed:
            left += map_removal_project.instance_files(root, "p/part@z")

    assert [(result.exit_code, repr(result.exception)) for result in (shown, ran)] == [
        (0, "None")
    ] * 2, [result.output for result in (shown, ran)]
    assert ("p/part@z" in completed) == ("z" in locked), ran.stdout
    assert left
    document = json.loads(shown.stdout)
    assert ("p/part@z" in {row["name"] for row in document["stages"]}) == ("z" in locked)
    assert [row["name"] for row in document["stages"] if row["status"] == "orphaned"] == []
    assert [line for line in document.get("suggestions", []) if "lock" in line] == [
        map_removal_project.removed_stage_report(len(left))
    ], left
