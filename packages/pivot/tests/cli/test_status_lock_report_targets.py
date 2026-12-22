"""`pivot status <targets>`'s lock-file report against what the run of the same targets leaves.

The report counts the lock and listing files of no registered stage. For a mapped stage the
targets' walk reaches, the run of the targets expands it as that walk does, so the instances that
walk expands are live and an instance it leaves out that the run keeps stays, whatever a walk of
every stage, under the whole plan's removals and restores, decides of the same mapped stage. A
mapped stage that walk does not reach, or that a run refused at its start or where its pool would
start never expands, is one the run does not expand: an instance whose lock names it is judged by
its key in the producer's listing as that run leaves it, counted where the key left it, and kept
where the listing holds it or nothing proves which keys it holds. The run leaves the lock of a
producer it neither runs nor restores as it stands: a run refused at its start restores nothing,
and one whose pool refuses to start keeps what it settled before that point.
"""

from __future__ import annotations

import errno
import functools
import json
import shutil
from typing import TYPE_CHECKING

import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import cli, discovery, orphans, types
from pivot.engine import worker_pool
from pivot.storage import listing, lock
from tests import helpers
from tests import test_orphan_removal as orphan_removal
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing
    from pytest_mock import MockerFixture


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


def _helper_commit(root: pathlib.Path, home: pathlib.Path, *targets: str) -> None:
    for target in targets:
        helpers.ok(helpers.run_pivot(root, home, "commit", target))


def _helper_lock_lines(result: click.testing.Result) -> list[str]:
    """The lock-file report of `pivot status --json`'s ``result``."""
    return [line for line in json.loads(result.stdout).get("suggestions", []) if "lock" in line]


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "status-lock-report-targets-projects")


def _helper_split_keys(root: pathlib.Path, keys: tuple[str, ...]) -> None:
    """p/split's output on disk holding a file for each of ``keys``."""
    split = root / "data" / "p" / "split"
    orphan_removal._gone(split)
    split.mkdir(parents=True)
    for key in keys:
        (split / f"{key}.yaml").write_text("value: 1\n")


def _helper_project(
    root: pathlib.Path,
    home: pathlib.Path,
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
    _helper_commit(root, home, "p/split")
    (root / "pipeline.py").write_text(_COUNT_MAPPED)
    orphan_removal._plan_files(root, ("a",))
    (plots / "count@a.yaml").write_text("count: 1\n")
    _helper_commit(root, home, "p/plan", "p/count")
    (root / "pipeline.py").write_text(_SPLIT_OVER_PLOTS)
    _helper_split_keys(root, locked)
    for key in locked:
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    _helper_commit(root, home, "p/split", "p/part")
    if refused:
        stages = lock.get_stages_dir(root / ".pivot")
        shutil.copyfile(
            lock.StageLock("p/part@y", stages).path, lock.StageLock("p/part@z", stages).path
        )


@pytest.mark.parametrize(
    ("target", "reaches_part"),
    [
        pytest.param("p/part", True, id="target-p-part"),
        pytest.param("p/plan", False, id="target-p-plan"),
    ],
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
def test_status_of_targets_counts_the_lock_files_their_run_leaves(  # noqa: PLR0913 - the target beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    target: str,
    reaches_part: bool,
    row: tuple[str, ...],
    locked: tuple[str, ...],
    refused: bool,
) -> None:
    """`pivot status <target>` against `pivot repro <target>` (``_helper_project``). The run of
    p/part skips p/split by its lock, expands p/part over ``locked`` and keeps p/count@a; the run
    of p/plan reaches neither p/split nor p/part, and keeps p/count@a too. Either run leaves
    p/split's lock listing ``locked``. Where it holds z, p/part@z is a live instance, which the
    status of p/part shows; else z left p/split's listing: a run that expands p/part refuses to
    remove p/part@z and leaves its lock, and the run of p/plan leaves it too. The walk of every
    stage restores p/split from the row of ``row`` instead, which can list z where the run does
    not, or leave z out where the run expands it. The status names no orphan and counts as lock
    files of removed stages exactly those the run leaves of no stage it keeps: p/count@a's, and
    p/part@z's where p/split's listing, as the run leaves it, lacks z."""
    key = f"split-{'-'.join(row)}-locked-{'-'.join(locked)}-refused-{refused}"
    build = functools.partial(_helper_project, row=row, locked=locked, refused=refused)
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project(key, build, root)
        shown = runner.invoke(cli.cli, ["status", target, "--json"])
        ran = runner.invoke(cli.cli, ["repro", target, "--jsonl"])
        completed = helpers.completed_stages(ran.stdout)
        expanded = any(name.startswith("p/part@") for name in completed)
        listed = {path.stem for path in (root / "data" / "p" / "split").iterdir()}
        left = map_removal_project.instance_files(root, "p/count@a")
        if "z" not in listed:
            left += map_removal_project.instance_files(root, "p/part@z")

    assert [(result.exit_code, repr(result.exception)) for result in (shown, ran)] == [
        (0, "None")
    ] * 2, [result.output for result in (shown, ran)]
    assert expanded == reaches_part, ran.stdout
    assert ("p/part@z" in completed) == ("z" in locked and reaches_part), ran.stdout
    assert left
    document = json.loads(shown.stdout)
    assert ("p/part@z" in {row["name"] for row in document["stages"]}) == (
        "z" in locked and reaches_part
    )
    assert [row["name"] for row in document["stages"] if row["status"] == "orphaned"] == []
    assert [line for line in document.get("suggestions", []) if "lock" in line] == [
        map_removal_project.removed_stage_report(len(left))
    ], left


# p/part mapped over p/plan's files, each instance writing data/p/part@<key>.yaml; p/other reads
# other.txt alone
_PART_BESIDE_OTHER = (
    _PLAN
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


# ``_PART_BESIDE_OTHER`` with p/other registered between p/plan and p/part, so the run settles
# p/other after p/plan and before it reaches p/part
_OTHER_BEFORE_PART = (
    _PLAN
    + """

@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


@stage
def other(text: str) -> str:
    return text


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    other(pipeline.input("other.txt", t=str))
    part(pipeline.map(planned))
"""
)


def _helper_part_project(
    root: pathlib.Path, home: pathlib.Path, row: tuple[str, ...], pipeline: str
) -> None:
    """``pipeline``, ``_PART_BESIDE_OTHER`` or ``_OTHER_BEFORE_PART``, with p/plan committed over
    ``row``, which leaves the local run-cache row of that input, then p/plan, p/part and p/other
    committed over y and z; p/part@z's lock is then a copy of p/part@y's, which names p/part@y's
    output, so a run refuses to remove it."""
    (root / "pipeline.py").write_text(pipeline)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "other.txt").write_text("other\n")
    (root / "data" / "p").mkdir(parents=True)
    (root / "data" / "p" / "other.txt").write_text("other\n")
    orphan_removal._plan_files(root, row)
    _helper_commit(root, home, "p/plan")
    orphan_removal._plan_files(root, ("y", "z"))
    for key in ("y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    _helper_commit(root, home, "p/plan", "p/part", "p/other")
    stages = lock.get_stages_dir(root / ".pivot")
    shutil.copyfile(
        lock.StageLock("p/part@y", stages).path, lock.StageLock("p/part@z", stages).path
    )


def _helper_input_of_the_row(root: pathlib.Path) -> None:
    """p/plan's input back to y alone, the input of its run-cache row: p/plan's lock no longer
    matches, and a run restores p/plan from that row."""
    (root / "data" / "raw" / "plan.yaml").write_text("y: 1\n")


def _helper_unchanged(root: pathlib.Path) -> None:
    """Nothing changes: p/plan's lock matches its input and lists y and z."""
    del root


def _helper_no_producer_lock(root: pathlib.Path) -> None:
    """p/plan's lock and listing are gone."""
    stages = lock.get_stages_dir(root / ".pivot")
    for name in map_removal_project.instance_files(root, "p/plan"):
        (stages / name).unlink()


def _helper_row_y(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_helper_part_project`` over the run-cache row of p/plan's input y alone."""
    _helper_part_project(root, home, ("y",), _PART_BESIDE_OTHER)


def _helper_row_yz(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_helper_part_project`` over the run-cache row of p/plan's input y and z."""
    _helper_part_project(root, home, ("y", "z"), _PART_BESIDE_OTHER)


def _helper_other_first_row_y(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_helper_part_project`` of ``_OTHER_BEFORE_PART`` over the run-cache row of p/plan's
    input y alone."""
    _helper_part_project(root, home, ("y",), _OTHER_BEFORE_PART)


def _helper_y_alone(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_helper_row_yz``'s project, then p/plan committed over y alone: its lock lists y, and
    p/part@z keeps its lock, which names p/part."""
    _helper_row_yz(root, home)
    orphan_removal._plan_files(root, ("y",))
    _helper_commit(root, home, "p/plan")


# ``_PART_BESIDE_OTHER`` with p/b, which reads data/raw/absent.txt, which no file is: the run
# refuses before any stage
_PART_BESIDE_OTHER_REFUSED = _PART_BESIDE_OTHER.replace(
    "\n\nwith Pipeline",
    "\n\n@stage\ndef b(absent: str) -> str:\n    return absent\n\n\nwith Pipeline",
).replace(
    "    other(pipeline.input",
    '    b(pipeline.input("absent.txt", t=str))\n    other(pipeline.input',
)


def _helper_refused(root: pathlib.Path) -> None:
    """p/b joins the pipeline (``_PART_BESIDE_OTHER_REFUSED``): the run refuses before any stage,
    so it writes and removes nothing."""
    (root / "pipeline.py").write_text(_PART_BESIDE_OTHER_REFUSED)


def _helper_refused_plan_runs(root: pathlib.Path) -> None:
    """p/plan's input `y: 2`, of no run-cache row, so p/plan runs, in a run that refuses
    (``_helper_refused``); the walk of that run restores and removes nothing."""
    (root / "data" / "raw" / "plan.yaml").write_text("y: 2\n")
    _helper_refused(root)


def _helper_refused_other_missing(root: pathlib.Path) -> None:
    """``_helper_refused_plan_runs`` with p/other's output missing, which the walk restores from
    the cache."""
    _helper_refused_plan_runs(root)
    (root / "data" / "p" / "other.txt").unlink()


def _helper_refused_input_of_the_row(root: pathlib.Path) -> None:
    """``_helper_input_of_the_row`` in a run that refuses (``_helper_refused``): its walk restores
    p/plan from the row, which lists y alone, and expands p/part over y."""
    _helper_input_of_the_row(root)
    _helper_refused(root)


# ``_PART_BESIDE_OTHER`` with p/part's code edited, so an instance whose lock matches runs again
_PART_EDITED = _PART_BESIDE_OTHER.replace(
    'return {"part": entry["value"]}', 'return {"part": entry["value"] + 1}'
)


def _helper_part_runs(root: pathlib.Path) -> None:
    """``_helper_input_of_the_row`` with p/part's code edited (``_PART_EDITED``): the run
    restores p/plan from the row, expands p/part over y, refuses to remove p/part@z and sends
    p/part@y to a worker."""
    _helper_input_of_the_row(root)
    (root / "pipeline.py").write_text(_PART_EDITED)


def _helper_part_runs_json_hidden(root: pathlib.Path) -> None:
    """``_helper_part_runs`` with `json.py` in the project root, which hides a module the run's
    workers import: the run's pool refuses to start when p/part@y goes to a worker, after the run
    restored p/plan and expanded p/part."""
    _helper_part_runs(root)
    (root / "json.py").write_text("")


def _helper_part_runs_json_hidden_unnamed(root: pathlib.Path) -> None:
    """``_helper_part_runs_json_hidden`` with p/part@z's lock naming no mapped stage, as a lock
    written before locks recorded ``instance_of``: no instance (``orphans``), so the run's
    expansion of p/part before its pool start keeps it."""
    _helper_part_runs_json_hidden(root)
    path = lock.StageLock("p/part@z", lock.get_stages_dir(root / ".pivot")).path
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(line for line in lines if not line.startswith("instance_of:")))


def _helper_other_runs_json_hidden(root: pathlib.Path) -> None:
    """``_helper_input_of_the_row`` with p/other's input edited and `json.py` in the project
    root: the run restores p/plan from the row, which lists y alone, then its pool refuses to
    start when p/other goes to a worker, before the run reaches p/part."""
    _helper_input_of_the_row(root)
    (root / "data" / "raw" / "other.txt").write_text("other edited\n")
    (root / "json.py").write_text("")


def _helper_plan_runs_json_hidden(root: pathlib.Path) -> None:
    """p/plan's input `y: 2`, of no run-cache row, with `json.py` in the project root: p/plan is
    the first stage the run sends to a worker, where its pool refuses to start."""
    (root / "data" / "raw" / "plan.yaml").write_text("y: 2\n")
    (root / "json.py").write_text("")


def _helper_row_wy(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_PART_BESIDE_OTHER`` with p/plan and p/part committed over w and y, which leaves the
    local run-cache row of that input and p/part@w's lock, then p/plan, p/part and p/other
    committed over y and z: p/plan's lock lists y and z, and p/part@w keeps its lock, which
    names p/part."""
    (root / "pipeline.py").write_text(_PART_BESIDE_OTHER)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "other.txt").write_text("other\n")
    (root / "data" / "p").mkdir(parents=True)
    (root / "data" / "p" / "other.txt").write_text("other\n")
    orphan_removal._plan_files(root, ("w", "y"))
    for key in ("w", "y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    _helper_commit(root, home, "p/plan", "p/part")
    orphan_removal._plan_files(root, ("y", "z"))
    _helper_commit(root, home, "p/plan", "p/part", "p/other")
    assert map_removal_project.instance_files(root, "p/part@w") == ["p/part@w.lock"]


def _helper_refused_input_wy(root: pathlib.Path) -> None:
    """p/plan's input back to w and y, the input of its run-cache row, in a run that refuses
    (``_helper_refused``): its walk restores p/plan from the row and registers p/part@w and
    p/part@y, while p/plan's lock, which the refused run leaves, lists y and z."""
    (root / "data" / "raw" / "plan.yaml").write_text("w: 1\ny: 1\n")
    _helper_refused(root)


# p/plan reads what p/make writes and writes a directory, over which p/part is mapped
_PART_OVER_MADE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def make(text: str) -> str:
    return text


@stage
def plan(
    made: str,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": 1} for name in made.split()}


@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


with Pipeline("p") as pipeline:
    part(pipeline.map(plan(make(pipeline.input("text.txt", t=str)))))
"""


def _helper_made(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_PART_OVER_MADE`` with p/make, p/plan and p/part committed over y and z, then p/plan
    committed over y alone: p/plan's lock lists y, and p/part@z keeps its lock, which names
    p/part."""
    (root / "pipeline.py").write_text(_PART_OVER_MADE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "text.txt").write_text("y z")
    output = root / "data" / "p"
    (output / "plan").mkdir(parents=True)
    (output / "make.txt").write_text("y z")
    for key in ("y", "z"):
        (output / "plan" / f"{key}.yaml").write_text("value: 1\n")
        (output / f"part@{key}.yaml").write_text("part: 1\n")
    _helper_commit(root, home, "p/make", "p/plan", "p/part")
    (output / "plan" / "z.yaml").unlink()
    _helper_commit(root, home, "p/plan")
    assert map_removal_project.instance_files(root, "p/part@z") == ["p/part@z.lock"]


def _helper_lock_made_a_directory(root: pathlib.Path, stage: str) -> None:
    """``stage``'s lock replaced by a directory, so its step fails reading it."""
    path = lock.StageLock(stage, lock.get_stages_dir(root / ".pivot")).path
    path.unlink()
    path.mkdir()


def _helper_make_fails(root: pathlib.Path) -> None:
    """p/make's lock is a directory: the run fails p/make and blocks p/plan behind it."""
    _helper_lock_made_a_directory(root, "p/make")


def _helper_make_runs(root: pathlib.Path) -> None:
    """p/make's input edited: the run runs p/make, then p/plan."""
    (root / "data" / "raw" / "text.txt").write_text("y z edited")


def _helper_json_hidden(root: pathlib.Path) -> None:
    """``_helper_make_runs`` with `json.py` in the project root, which hides a module the run's
    workers import: the run's pool refuses to start when the run sends p/make to a worker, and
    nothing runs or expands."""
    _helper_make_runs(root)
    (root / "json.py").write_text("")


def _helper_plan_lock_unreadable(root: pathlib.Path) -> None:
    """p/plan's lock is a directory: the run fails p/plan, and no read gives its keys."""
    _helper_lock_made_a_directory(root, "p/plan")


def _helper_plan_listing_lost(root: pathlib.Path) -> None:
    """``_helper_make_fails`` with p/plan's listing gone from beside its lock and from the cache:
    its lock gives no keys."""
    _helper_make_fails(root)
    map_removal_project.drop_cached_listing(root)
    (lock.get_stages_dir(root / ".pivot") / "p" / "plan=.listing").unlink()


# p/part mapped over p/plan's files, and p/mirror, after p/part in the run's order, writing a
# directory like p/plan's from an input of its own
_PART_BESIDE_MIRROR = (
    _PLAN
    + """

@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


@stage
def mirror(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


with Pipeline("p") as pipeline:
    part(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    mirror(pipeline.input("mirror.yaml", t=dict[str, int]))
"""
)


def _helper_mirror_project(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_PART_BESIDE_MIRROR`` with p/plan and p/part committed over y and z, then p/plan and
    p/mirror over y alone: their locks record one listing, of y, and p/part@z keeps its lock,
    which names p/part."""
    (root / "pipeline.py").write_text(_PART_BESIDE_MIRROR)
    orphan_removal._plan_files(root, ("y", "z"))
    for key in ("y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    _helper_commit(root, home, "p/plan", "p/part")
    orphan_removal._plan_files(root, ("y",))
    (root / "data" / "raw" / "mirror.yaml").write_text("y: 1\n")
    (root / "data" / "p" / "mirror").mkdir()
    (root / "data" / "p" / "mirror" / "y.yaml").write_text("value: 1\n")
    _helper_commit(root, home, "p/plan", "p/mirror")
    stages = lock.get_stages_dir(root / ".pivot")
    assert map_removal_project.recorded_listing(
        stages / "p" / "mirror.lock"
    ) == map_removal_project.recorded_listing(stages / "p" / "plan.lock")


def _helper_older_lock(root: pathlib.Path, stage: str) -> None:
    """``stage``'s lock as an older pivot wrote it: each directory output's listing inline, and
    no listing committed beside it, so only a read of that lock puts the listing in the cache."""
    stages = lock.get_stages_dir(root / ".pivot")
    path = lock.StageLock(stage, stages).path
    document = yaml.safe_load(path.read_text())
    document.update(document.pop("records"))
    document["schema_version"] = 2
    for entry in document["outs"]:
        if "listing" not in entry:
            continue
        beside = listing.output_listing_path(
            stages, types.ArtifactIdentity(stage, entry.get("key"))
        )
        members = listing.decode(beside.read_bytes())
        for key in ("listing", "nfiles", "size"):
            del entry[key]
        entry["hash"] = "0123456789abcdef"
        entry["manifest"] = [dict(member) for member in members["files"]]
        entry["empty_dirs"] = list(members["empty_dirs"])
        beside.unlink()
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _helper_plan_runs_listing_held_later(root: pathlib.Path) -> None:
    """``_helper_plan_runs_json_hidden`` with p/plan's listing gone from beside its lock and from
    the cache, and p/mirror's lock as an older pivot wrote it (``_helper_older_lock``), holding
    that listing inline: the run reads that lock only after its pool start, where it refuses at
    p/plan."""
    _helper_plan_runs_json_hidden(root)
    map_removal_project.drop_cached_listing(root)
    (lock.get_stages_dir(root / ".pivot") / "p" / "plan=.listing").unlink()
    _helper_older_lock(root, "p/mirror")


_FIXED_BEFORE_THE_RUN = [
    pytest.param(
        _helper_made,
        _helper_make_fails,
        [map_removal_project.removed_stage_report(1)],
        id="a-producer-blocked-behind-a-failure",
    ),
    pytest.param(
        _helper_made,
        _helper_json_hidden,
        [map_removal_project.removed_stage_report(1)],
        id="a-run-whose-pool-start-refuses",
    ),
    pytest.param(
        _helper_y_alone,
        _helper_refused_plan_runs,
        [map_removal_project.removed_stage_report(1)],
        id="a-refused-run-whose-walk-changes-nothing",
    ),
    pytest.param(
        _helper_y_alone,
        _helper_refused_other_missing,
        [map_removal_project.removed_stage_report(1)],
        id="a-refused-run-whose-walk-restores-control",
    ),
    pytest.param(
        _helper_row_y, _helper_refused_input_of_the_row, [], id="a-refused-run-whose-walk-expands"
    ),
    pytest.param(
        _helper_row_y,
        _helper_input_of_the_row,
        [map_removal_project.removed_stage_report(1)],
        id="a-run-that-expands-control",
    ),
    pytest.param(
        _helper_row_y,
        _helper_part_runs_json_hidden,
        [map_removal_project.removed_stage_report(1)],
        id="a-pool-start-refused-after-the-producers-restore",
    ),
    pytest.param(
        _helper_y_alone,
        _helper_plan_runs_json_hidden,
        [map_removal_project.removed_stage_report(1)],
        id="a-pool-start-refused-at-the-producer",
    ),
    pytest.param(
        _helper_other_first_row_y,
        _helper_other_runs_json_hidden,
        [map_removal_project.removed_stage_report(1)],
        id="a-pool-start-refused-after-the-producers-restore-before-its-mapped-stage",
    ),
    pytest.param(
        _helper_row_y,
        _helper_part_runs_json_hidden_unnamed,
        [map_removal_project.removed_stage_report(1)],
        id="a-pool-start-refused-after-an-expansion-keeping-a-lock-of-no-instance",
    ),
]
"""Each project, change and lock-file report of a run that leaves p/plan's lock as it stands
before the run, or as its restore from a row writes it, so the report before the run gives what
the run leaves: ``test_status_judges_an_instance_by_the_producers_lock_a_run_leaves`` reads it
before the run, ``test_a_run_leaves_the_lock_files_status_counts_before_it`` after it."""


@pytest.mark.parametrize(
    ("build", "arrange", "reported"),
    [
        *_FIXED_BEFORE_THE_RUN,
        pytest.param(
            _helper_made, _helper_make_runs, [], id="a-producer-behind-one-the-run-runs-control"
        ),
        pytest.param(
            _helper_made, _helper_plan_lock_unreadable, [], id="the-producers-lock-cannot-be-read"
        ),
        pytest.param(
            _helper_made, _helper_plan_listing_lost, [], id="the-producers-listing-is-lost"
        ),
        pytest.param(
            _helper_row_y,
            _helper_part_runs,
            [map_removal_project.removed_stage_report(1)],
            id="a-run-past-its-pool-start-control",
        ),
        pytest.param(
            _helper_row_wy,
            _helper_refused_input_wy,
            [map_removal_project.removed_stage_report(1)],
            id="a-refused-run-whose-walk-registers-an-instance-the-lock-lacks",
        ),
        pytest.param(
            _helper_mirror_project,
            _helper_plan_runs_listing_held_later,
            [],
            id="a-pool-start-refused-before-a-later-lock-holds-the-producers-listing",
        ),
        pytest.param(
            _helper_mirror_project,
            _helper_plan_runs_json_hidden,
            [map_removal_project.removed_stage_report(1)],
            id="a-pool-start-refused-at-the-producer-of-the-mirror-project-control",
        ),
    ],
)
def test_status_judges_an_instance_by_the_producers_lock_a_run_leaves(  # noqa: PLR0913 - the case beside the fixtures
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    build: Callable[[pathlib.Path, pathlib.Path], None],
    arrange: Callable[[pathlib.Path], None],
    reported: list[str],
) -> None:
    """`pivot status` counts an instance's lock, of p/part where the run does not expand it,
    where its key left p/plan's listing as the run leaves it. The run leaves p/plan's lock as it
    stands where it does not run p/plan: a producer blocked behind a stage the run fails, every
    producer of a run that refuses before any stage, and, of a run whose pool refuses to start,
    each producer that has not settled as current by then, the pool-start stage itself among
    them. So p/plan's lock, listing y alone, counts p/part@z in those: where the start refuses,
    whether or not its walk restores a stage (p/other), and where the pool refuses to start at
    a stage before p/plan, or at p/plan. Where the pool refuses to start after the run restored
    p/plan from a row listing y alone and expanded p/part over y, the run leaves the restored
    lock and p/part@z's lock, whose removal it refuses, so it counts p/part@z, as the same run
    does past its pool start. A refused run whose walk restores p/plan from a row leaves p/plan's
    lock as it stands, listing y and z: it keeps p/part@z, where the same run unrefused expands
    p/part over y and keeps p/part@z's lock, whose removal it refuses; and it counts p/part@w,
    whose key that lock lacks, though the walk registered p/part@w from the row. Where the run
    runs p/plan, its new listing is not known before the run, so p/part@z is kept; so it is
    where p/plan's lock or its listing cannot be read, beside the blocked producer whose lock
    lists y, the control of both.

    The state at the pool start holds what the run settled by then: where the pool refuses at
    p/other, after the run restored p/plan from a row listing y alone but before it reaches
    p/part, p/part@z is counted by the restored lock (``WalkResult.restored_locks``); where the
    run expanded p/part before its pool start, a lock of p/part@z that names no mapped stage is
    no instance, which the expansion keeps and the report counts (``WalkResult.mapped``); and
    where p/plan's listing is lost and only p/mirror's older lock, which the run reads after its
    pool start, holds it inline, nothing proves p/plan's keys there, so p/part@z is kept, while
    with that listing in the cache, the control, it is counted (the copy of the model of the
    cache, ``cache.Published.copy``)."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project(build.__name__, build, root)
        arrange(root)
        shown = runner.invoke(cli.cli, ["status", "--json"])

    assert shown.exit_code == 0, shown.output
    assert _helper_lock_lines(shown) == reported


def _helper_left_unheld(root: pathlib.Path) -> list[str]:
    """The lock-file report of p/part@z's files as they stand, counted where z is not among the
    keys p/plan's lock as it stands lists (``orphans.current_keys``)."""
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None, "the project defines a pipeline"
    state_dir = root / ".pivot"
    keys = orphans.current_keys(
        pipeline.get_template("p/part")["source"],
        pipeline.get_stage("p/plan"),
        default_state_dir=state_dir,
        cache_dir=state_dir / "cache" / "files",
    )
    left = map_removal_project.instance_files(root, "p/part@z")
    if "z" in {key for key, _ in keys} or not left:
        return []
    return [map_removal_project.removed_stage_report(len(left))]


@pytest.mark.parametrize(("build", "arrange", "reported"), _FIXED_BEFORE_THE_RUN)
def test_a_run_leaves_the_lock_files_status_counts_before_it(  # noqa: PLR0913 - the case beside the fixtures
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    build: Callable[[pathlib.Path, pathlib.Path], None],
    arrange: Callable[[pathlib.Path], None],
    reported: list[str],
) -> None:
    """`pivot repro` of each case of ``_FIXED_BEFORE_THE_RUN`` leaves p/part@z's lock, and
    p/plan's lock listing y, where status before it counts that lock; and p/plan's lock listing
    z, or no lock of p/part@z, where status counts none. No stage runs: each run refuses,
    fails or blocks p/plan, or restores it from its row."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project(build.__name__, build, root)
        arrange(root)
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])
        left = _helper_left_unheld(root)

    assert "ran" not in helpers.stage_statuses(ran.stdout).values(), ran.output
    assert left == reported


def test_status_fails_where_the_pool_start_check_fails_as_the_run_does(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    mocker: MockerFixture,
) -> None:
    """The check of what the run's workers import (``worker_pool.refuse_hidden_dependencies``)
    fails with an error that is no refusal. The run takes only the check's refusal
    (``exceptions.HiddenDependencyError``) as its pool refusing to start, and raises any other
    error; `pivot status`, which asks that check where p/make goes to a worker, fails with it
    too, as the command fails on any error, and counts nothing as left at the pool start."""
    error = OSError(errno.EIO, "the check could not read the project")
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project(_helper_made.__name__, _helper_made, root)
        _helper_make_runs(root)
        mocker.patch.object(
            worker_pool, "refuse_hidden_dependencies", autospec=True, side_effect=error
        )
        shown = runner.invoke(cli.cli, ["status", "--json"])

    assert shown.exit_code == 1, shown.output
    assert "the check could not read the project" in shown.output, shown.output


@pytest.mark.parametrize(
    ("target", "build", "arrange", "reported"),
    [
        pytest.param(
            "p/plan",
            _helper_row_y,
            _helper_input_of_the_row,
            [map_removal_project.removed_stage_report(1)],
            id="the-run-restores-the-producer-without-z",
        ),
        pytest.param(
            "p/plan",
            _helper_row_yz,
            _helper_unchanged,
            [],
            id="the-producers-lock-still-lists-z-control",
        ),
        pytest.param(
            "p/other", _helper_row_yz, _helper_no_producer_lock, [], id="the-producer-has-no-lock"
        ),
    ],
)
def test_status_of_targets_judges_an_unreached_instance_by_its_producers_lock_after_the_run(  # noqa: PLR0913 - the case beside the fixtures
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    target: str,
    build: Callable[[pathlib.Path, pathlib.Path], None],
    arrange: Callable[[pathlib.Path], None],
    reported: list[str],
) -> None:
    """`pivot status <target>`, against `pivot repro <target>` and the plain `pivot status`
    after it (``_helper_part_project``). The run of the target reaches no p/part, so it keeps
    p/part@z's lock, which names p/part; the report judges it by p/plan's lock as that run leaves
    it. Where the run restores p/plan from a row that lists y alone, z left p/plan's listing and
    p/part@z's lock is counted; where p/plan's lock still lists z, it is not; where p/plan has no
    lock, nothing proves z left, so it is not counted either. The plain status after the run
    counts as many lock files: it expands p/part over p/plan's listing, refused the removal of
    p/part@z where z left it, or leaves p/part unexpanded where p/plan runs. The first case
    guards the judging of a producer the walk takes as current by the lock its row's restore
    writes (``status.WalkResult.decided_lock``): judged by its lock on disk, which lists z, the
    report counts no file. The last guards a producer whose lock cannot prove the key left: a
    report that counts its instance there counts one file."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project(build.__name__, build, root)
        arrange(root)
        before = runner.invoke(cli.cli, ["status", target, "--json"])
        ran = runner.invoke(cli.cli, ["repro", target, "--jsonl"])
        kept = map_removal_project.instance_files(root, "p/part@z")
        after = runner.invoke(cli.cli, ["status", "--json"])

    assert [(result.exit_code, repr(result.exception)) for result in (before, ran, after)] == [
        (0, "None")
    ] * 3, [result.output for result in (before, ran, after)]
    assert [name for name in helpers.completed_stages(ran.stdout) if "@" in name] == [], ran.stdout
    assert kept != [], "the run of the target keeps p/part@z's files"
    reports = [
        [line for line in json.loads(result.stdout).get("suggestions", []) if "lock" in line]
        for result in (before, after)
    ]
    assert reports == [reported, reported], reports


# p/part mapped over p/plan's files, and p/wrap mapped over p/part's instances, each reading its
# key's p/part output: p/wrap's source is p/plan's directory too, so its instances are p/plan's keys
_WRAP_OVER_PART = (
    _PLAN
    + """

@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


@stage
def wrap(part: dict[str, int]) -> dict[str, int]:
    return {"wrap": part["part"]}


with Pipeline("p") as pipeline:
    wrap(part(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int])))))
"""
)


def _helper_wrap_project(root: pathlib.Path, home: pathlib.Path, row: tuple[str, ...]) -> None:
    """``_WRAP_OVER_PART`` with p/plan committed over ``row``, which leaves the local run-cache
    row of that input, then p/plan, p/part and p/wrap committed over y and z; p/part@z's and
    p/wrap@z's locks are then copies of their @y's, which name the @y outputs, so a run refuses
    to remove either."""
    (root / "pipeline.py").write_text(_WRAP_OVER_PART)
    orphan_removal._plan_files(root, row)
    _helper_commit(root, home, "p/plan")
    orphan_removal._plan_files(root, ("y", "z"))
    for key in ("y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
        (root / "data" / "p" / f"wrap@{key}.yaml").write_text("wrap: 1\n")
    _helper_commit(root, home, "p/plan", "p/part", "p/wrap")
    stages = lock.get_stages_dir(root / ".pivot")
    for stage in ("p/part", "p/wrap"):
        shutil.copyfile(
            lock.StageLock(f"{stage}@y", stages).path, lock.StageLock(f"{stage}@z", stages).path
        )


def _helper_wrap_row_y(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_helper_wrap_project`` over the run-cache row of p/plan's input y alone."""
    _helper_wrap_project(root, home, ("y",))


def _helper_wrap_row_yz(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_helper_wrap_project`` over the run-cache row of p/plan's input y and z."""
    _helper_wrap_project(root, home, ("y", "z"))


def _helper_input_y_alone(root: pathlib.Path) -> None:
    """p/plan's input y alone: where p/plan's row is of that input a run restores p/plan from it,
    else it runs p/plan, which writes y alone."""
    (root / "data" / "raw" / "plan.yaml").write_text("y: 1\n")


@pytest.mark.parametrize(
    ("build", "arrange", "before", "after"),
    [
        pytest.param(
            _helper_wrap_row_y,
            _helper_input_y_alone,
            [map_removal_project.removed_stage_report(2)],
            [map_removal_project.removed_stage_report(2)],
            id="the-run-restores-the-root-producer-without-z",
        ),
        pytest.param(
            _helper_wrap_row_yz,
            _helper_unchanged,
            [],
            [],
            id="the-root-producers-lock-still-lists-z-control",
        ),
        pytest.param(
            _helper_wrap_row_yz,
            _helper_input_y_alone,
            [],
            [map_removal_project.removed_stage_report(2)],
            id="the-run-runs-the-root-producer",
        ),
    ],
)
def test_status_of_targets_judges_a_chained_mapped_stages_instance_by_its_root_producer(  # noqa: PLR0913 - the case beside the fixtures
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    build: Callable[[pathlib.Path, pathlib.Path], None],
    arrange: Callable[[pathlib.Path], None],
    before: list[str],
    after: list[str],
) -> None:
    """`pivot status p/plan`, against `pivot repro p/plan` and the plain `pivot status` after it
    (``_helper_wrap_project``). The run of p/plan reaches neither p/part nor p/wrap, mapped over
    p/part's instances, so it keeps p/part@z's and p/wrap@z's locks; the report judges each by
    p/plan's lock as that run leaves it, the source of both. Where the run restores p/plan from a
    row that lists y alone, both are counted, and the plain status after the run counts both too:
    it expands p/part and p/wrap over y and refuses to remove either. Where p/plan's lock still
    lists z, neither is counted, before or after. Where the run runs p/plan, its listing is not
    known before the run, so neither is counted before it; once it wrote y alone, the plain
    status after it counts both. The first case guards that p/wrap takes p/plan's directory as
    its source (``compose``'s ``map_source``): a report that finds no keys for it keeps p/wrap@z
    and counts one file."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project(build.__name__, build, root)
        arrange(root)
        shown = runner.invoke(cli.cli, ["status", "p/plan", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "p/plan", "--jsonl"])
        kept = [
            path
            for instance in ("p/part@z", "p/wrap@z")
            for path in map_removal_project.instance_files(root, instance)
        ]
        later = runner.invoke(cli.cli, ["status", "--json"])

    assert [(result.exit_code, repr(result.exception)) for result in (shown, ran, later)] == [
        (0, "None")
    ] * 3, [result.output for result in (shown, ran, later)]
    assert [name for name in helpers.completed_stages(ran.stdout) if "@" in name] == [], ran.stdout
    assert len(kept) == 2, "the run of p/plan keeps p/part@z's and p/wrap@z's locks"
    reports = [
        [line for line in json.loads(result.stdout).get("suggestions", []) if "lock" in line]
        for result in (shown, later)
    ]
    assert reports == [before, after], reports
