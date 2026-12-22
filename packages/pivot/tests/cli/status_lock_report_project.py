"""The projects that the two tests of `pivot status`'s lock-file report share: the run of the
targets (``test_status_lock_report_targets``) and a run that leaves a producer's lock as it stands
(``test_status_lock_report_unrun_producers``). Both build their projects once a session into one
shared directory (``PROJECTS``), so a project both name is built once."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from pivot.storage import lock
from tests import helpers
from tests import test_orphan_removal as orphan_removal

if TYPE_CHECKING:
    import pathlib


PROJECTS = "status-lock-report-projects"
"""The name of the shared directory both tests build their projects into
(``helpers.SharedProjects``)."""

PLAN = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}
"""

# p/part mapped over p/plan's files, each instance writing data/p/part@<key>.yaml; p/other reads
# other.txt alone
PART_BESIDE_OTHER = (
    PLAN
    + """

@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


@stage
def other(text: str) -> str:
    return text


with Pipeline("p") as pipeline:
    part(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    other(pipeline.input("other.txt", t=str))
"""
)


def commit(root: pathlib.Path, home: pathlib.Path, *targets: str) -> None:
    for target in targets:
        helpers.ok(helpers.run_pivot(root, home, "commit", target))


def part_project(
    root: pathlib.Path, home: pathlib.Path, row: tuple[str, ...], pipeline: str
) -> None:
    """``pipeline``, ``PART_BESIDE_OTHER`` or one of its stages in another order, with p/plan
    committed over ``row``, which leaves the local run-cache row of that input, then p/plan,
    p/part and p/other committed over y and z; p/part@z's lock is then a copy of p/part@y's,
    which names p/part@y's output, so a run refuses to remove it."""
    (root / "pipeline.py").write_text(pipeline)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "other.txt").write_text("other\n")
    (root / "data" / "p").mkdir(parents=True)
    (root / "data" / "p" / "other.txt").write_text("other\n")
    orphan_removal._plan_files(root, row)
    commit(root, home, "p/plan")
    orphan_removal._plan_files(root, ("y", "z"))
    for key in ("y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    commit(root, home, "p/plan", "p/part", "p/other")
    stages = lock.get_stages_dir(root / ".pivot")
    shutil.copyfile(
        lock.StageLock("p/part@y", stages).path, lock.StageLock("p/part@z", stages).path
    )


def input_of_the_row(root: pathlib.Path) -> None:
    """p/plan's input back to y alone, the input of its run-cache row: p/plan's lock no longer
    matches, and a run restores p/plan from that row."""
    (root / "data" / "raw" / "plan.yaml").write_text("y: 1\n")


def row_y(root: pathlib.Path, home: pathlib.Path) -> None:
    """``part_project`` over the run-cache row of p/plan's input y alone."""
    part_project(root, home, ("y",), PART_BESIDE_OTHER)


def row_yz(root: pathlib.Path, home: pathlib.Path) -> None:
    """``part_project`` over the run-cache row of p/plan's input y and z."""
    part_project(root, home, ("y", "z"), PART_BESIDE_OTHER)
