"""`pivot status <targets>`'s lock-file report against what the run of the same targets leaves.

The report counts the lock and listing files of no registered stage. For a mapped stage the
targets' walk reaches, the run of the targets expands it as that walk does, so the instances that
walk expands are live and an instance it leaves out that the run keeps stays, whatever a walk of
every stage, under the whole plan's removals and restores, decides of the same mapped stage. A
mapped stage that walk does not reach is one the run does not expand: an instance whose lock names
it is judged by its key in the producer's listing as that run leaves it, counted where the key
left it, and kept where the listing holds it or nothing proves which keys it holds.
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
    from collections.abc import Callable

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
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_project(runner, root, row=row, locked=locked, refused=refused)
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


def _helper_part_project(
    runner: click.testing.CliRunner, root: pathlib.Path, row: tuple[str, ...]
) -> None:
    """``_PART_BESIDE_OTHER`` with p/plan committed over ``row``, which leaves the local run-cache
    row of that input, then p/plan, p/part and p/other committed over y and z; p/part@z's lock
    is then a copy of p/part@y's, which names p/part@y's output, so a run refuses to remove it."""
    (root / "pipeline.py").write_text(_PART_BESIDE_OTHER)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "other.txt").write_text("other\n")
    (root / "data" / "p").mkdir(parents=True)
    (root / "data" / "p" / "other.txt").write_text("other\n")
    orphan_removal._plan_files(root, row)
    committed = _helper_commit(runner, "p/plan")
    orphan_removal._plan_files(root, ("y", "z"))
    for key in ("y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    committed.extend(_helper_commit(runner, "p/plan", "p/part", "p/other"))
    assert [result.exit_code for result in committed] == [0] * 4, [r.output for r in committed]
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


@pytest.mark.parametrize(
    ("target", "row", "arrange", "reported"),
    [
        pytest.param(
            "p/plan",
            ("y",),
            _helper_input_of_the_row,
            [map_removal_project.removed_stage_report(1)],
            id="the-run-restores-the-producer-without-z",
        ),
        pytest.param(
            "p/plan",
            ("y", "z"),
            _helper_unchanged,
            [],
            id="the-producers-lock-still-lists-z-control",
        ),
        pytest.param(
            "p/other", ("y", "z"), _helper_no_producer_lock, [], id="the-producer-has-no-lock"
        ),
    ],
)
def test_status_of_targets_judges_an_unreached_instance_by_its_producers_lock_after_the_run(  # noqa: PLR0913 - the case beside the fixtures
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    target: str,
    row: tuple[str, ...],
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
    p/part@z where z left it, or leaves p/part unexpanded where p/plan runs."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_part_project(runner, root, row)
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


def _helper_wrap_project(
    runner: click.testing.CliRunner, root: pathlib.Path, row: tuple[str, ...]
) -> None:
    """``_WRAP_OVER_PART`` with p/plan committed over ``row``, which leaves the local run-cache
    row of that input, then p/plan, p/part and p/wrap committed over y and z; p/part@z's and
    p/wrap@z's locks are then copies of their @y's, which name the @y outputs, so a run refuses
    to remove either."""
    (root / "pipeline.py").write_text(_WRAP_OVER_PART)
    orphan_removal._plan_files(root, row)
    committed = _helper_commit(runner, "p/plan")
    orphan_removal._plan_files(root, ("y", "z"))
    for key in ("y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
        (root / "data" / "p" / f"wrap@{key}.yaml").write_text("wrap: 1\n")
    committed.extend(_helper_commit(runner, "p/plan", "p/part", "p/wrap"))
    assert [result.exit_code for result in committed] == [0] * 4, [r.output for r in committed]
    stages = lock.get_stages_dir(root / ".pivot")
    for stage in ("p/part", "p/wrap"):
        shutil.copyfile(
            lock.StageLock(f"{stage}@y", stages).path, lock.StageLock(f"{stage}@z", stages).path
        )


def _helper_input_y_alone(root: pathlib.Path) -> None:
    """p/plan's input y alone: where p/plan's row is of that input a run restores p/plan from it,
    else it runs p/plan, which writes y alone."""
    (root / "data" / "raw" / "plan.yaml").write_text("y: 1\n")


@pytest.mark.parametrize(
    ("row", "arrange", "before", "after"),
    [
        pytest.param(
            ("y",),
            _helper_input_y_alone,
            [map_removal_project.removed_stage_report(2)],
            [map_removal_project.removed_stage_report(2)],
            id="the-run-restores-the-root-producer-without-z",
        ),
        pytest.param(
            ("y", "z"),
            _helper_unchanged,
            [],
            [],
            id="the-root-producers-lock-still-lists-z-control",
        ),
        pytest.param(
            ("y", "z"),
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
    row: tuple[str, ...],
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
    status after it counts both."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_wrap_project(runner, root, row)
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
