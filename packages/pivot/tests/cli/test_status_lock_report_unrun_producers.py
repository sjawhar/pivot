"""`pivot status`'s lock-file report where the run leaves a producer's lock as it stands.

A mapped stage behind a producer the run fails or blocks never expands, nor one of a run refused
at its start or where its pool would start: an instance whose lock names it is judged by its key
in the producer's listing as that run leaves it (``status.find_orphaned_lock_files``), counted
where the key left it, and kept where the listing holds it or nothing proves which keys it holds.
The run leaves the lock of a producer it neither runs nor restores as it stands: a run refused at
its start restores nothing, and one whose pool refuses to start keeps what it settled before that
point (``status.WalkResult.pool_start_state``), where the pool's start check reads as the run's
pool does (``cli.helpers.refuse_as_the_pool_start``).
"""

from __future__ import annotations

import errno
import json
from typing import TYPE_CHECKING

import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import cli, discovery, orphans, status, types
from pivot.cli import helpers as cli_helpers
from pivot.engine import worker_pool
from pivot.storage import listing, lock
from tests import helpers
from tests import test_orphan_removal as orphan_removal
from tests.cli import map_removal_project, status_lock_report_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing
    from pytest_mock import MockerFixture


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, status_lock_report_project.PROJECTS)


def _helper_lock_lines(result: click.testing.Result) -> list[str]:
    """The lock-file report of `pivot status --json`'s ``result``."""
    return [line for line in json.loads(result.stdout).get("suggestions", []) if "lock" in line]


# ``status_lock_report_project.PART_BESIDE_OTHER`` with p/other registered between p/plan and
# p/part, so the run settles p/other after p/plan and before it reaches p/part
_OTHER_BEFORE_PART = (
    status_lock_report_project.PLAN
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


def _helper_other_first_row_y(root: pathlib.Path, home: pathlib.Path) -> None:
    """``status_lock_report_project.part_project`` of ``_OTHER_BEFORE_PART`` over the run-cache
    row of p/plan's input y alone."""
    status_lock_report_project.part_project(root, home, ("y",), _OTHER_BEFORE_PART)


def _helper_y_alone(root: pathlib.Path, home: pathlib.Path) -> None:
    """``status_lock_report_project.row_yz``'s project, then p/plan committed over y alone: its
    lock lists y, and p/part@z keeps its lock, which names p/part."""
    status_lock_report_project.row_yz(root, home)
    orphan_removal._plan_files(root, ("y",))
    status_lock_report_project.commit(root, home, "p/plan")


# ``status_lock_report_project.PART_BESIDE_OTHER`` with p/b, which reads data/raw/absent.txt,
# which no file is: the run refuses before any stage
_PART_BESIDE_OTHER_REFUSED = status_lock_report_project.PART_BESIDE_OTHER.replace(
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
    """``status_lock_report_project.input_of_the_row`` in a run that refuses (``_helper_refused``):
    its walk restores p/plan from the row, which lists y alone, and expands p/part over y."""
    status_lock_report_project.input_of_the_row(root)
    _helper_refused(root)


# ``status_lock_report_project.PART_BESIDE_OTHER`` with p/part's code edited, so an instance whose
# lock matches runs again
_PART_EDITED = status_lock_report_project.PART_BESIDE_OTHER.replace(
    'return {"part": entry["value"]}', 'return {"part": entry["value"] + 1}'
)


def _helper_part_runs(root: pathlib.Path) -> None:
    """``status_lock_report_project.input_of_the_row`` with p/part's code edited
    (``_PART_EDITED``): the run restores p/plan from the row, expands p/part over y, refuses to
    remove p/part@z and sends p/part@y to a worker."""
    status_lock_report_project.input_of_the_row(root)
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
    """``status_lock_report_project.input_of_the_row`` with p/other's input edited and `json.py`
    in the project root: the run restores p/plan from the row, which lists y alone, then its pool
    refuses to start when p/other goes to a worker, before the run reaches p/part."""
    status_lock_report_project.input_of_the_row(root)
    (root / "data" / "raw" / "other.txt").write_text("other edited\n")
    (root / "json.py").write_text("")


def _helper_plan_runs_json_hidden(root: pathlib.Path) -> None:
    """p/plan's input `y: 2`, of no run-cache row, with `json.py` in the project root: p/plan is
    the first stage the run sends to a worker, where its pool refuses to start."""
    (root / "data" / "raw" / "plan.yaml").write_text("y: 2\n")
    (root / "json.py").write_text("")


def _helper_row_wy(root: pathlib.Path, home: pathlib.Path) -> None:
    """``status_lock_report_project.PART_BESIDE_OTHER`` with p/plan and p/part committed over w
    and y, which leaves the local run-cache row of that input and p/part@w's lock, then p/plan,
    p/part and p/other committed over y and z: p/plan's lock lists y and z, and p/part@w keeps
    its lock, which names p/part."""
    (root / "pipeline.py").write_text(status_lock_report_project.PART_BESIDE_OTHER)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "other.txt").write_text("other\n")
    (root / "data" / "p").mkdir(parents=True)
    (root / "data" / "p" / "other.txt").write_text("other\n")
    orphan_removal._plan_files(root, ("w", "y"))
    for key in ("w", "y", "z"):
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    status_lock_report_project.commit(root, home, "p/plan", "p/part")
    orphan_removal._plan_files(root, ("y", "z"))
    status_lock_report_project.commit(root, home, "p/plan", "p/part", "p/other")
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
    status_lock_report_project.commit(root, home, "p/make", "p/plan", "p/part")
    (output / "plan" / "z.yaml").unlink()
    status_lock_report_project.commit(root, home, "p/plan")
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
    status_lock_report_project.PLAN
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
    status_lock_report_project.commit(root, home, "p/plan", "p/part")
    orphan_removal._plan_files(root, ("y",))
    (root / "data" / "raw" / "mirror.yaml").write_text("y: 1\n")
    (root / "data" / "p" / "mirror").mkdir()
    (root / "data" / "p" / "mirror" / "y.yaml").write_text("value: 1\n")
    status_lock_report_project.commit(root, home, "p/plan", "p/mirror")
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
        status_lock_report_project.row_y,
        _helper_refused_input_of_the_row,
        [],
        id="a-refused-run-whose-walk-expands",
    ),
    pytest.param(
        status_lock_report_project.row_y,
        status_lock_report_project.input_of_the_row,
        [map_removal_project.removed_stage_report(1)],
        id="a-run-that-expands-control",
    ),
    pytest.param(
        status_lock_report_project.row_y,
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
        status_lock_report_project.row_y,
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
            status_lock_report_project.row_y,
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


# p/make writes what it reads
_MAKE_ALONE = """\
from pivot import Pipeline, stage


@stage
def make(text: str) -> str:
    return text


with Pipeline("p") as pipeline:
    make(pipeline.input("text.txt", t=str))
"""


def _helper_make_alone(root: pathlib.Path) -> None:
    """``_MAKE_ALONE`` at ``root`` with p/make's input and output on disk and no lock: a run
    sends p/make to a worker."""
    (root / "pipeline.py").write_text(_MAKE_ALONE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "text.txt").write_text("text\n")
    (root / "data" / "p").mkdir(parents=True)
    (root / "data" / "p" / "make.txt").write_text("text\n")


def test_the_pool_start_check_refuses_a_walk_that_kept_no_state_there(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A walk whose caller did not ask for its state at the pool start (``status.walk_plan``'s
    ``pool_start``), as the decision walk does not by default, knows nothing of that start,
    though a run sends p/make, which has no lock, to a worker. The pool's start check given that
    walk raises, where it would pass it by as a walk that sends no stage to a worker."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_make_alone(root)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        _, walked = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False
        )

        with pytest.raises(ValueError, match="kept no state at the pool start"):
            cli_helpers.refuse_as_the_pool_start(pipeline, walked)

    assert walked.explanations["p/make"].get("outcome") == "run"


def test_the_pool_start_check_reads_a_kept_state_and_none_where_no_stage_goes_to_a_worker(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The walk asked for its state at the pool start keeps it where a run sends p/make, which
    has no lock, to a worker, and the pool's start check reads it, finding nothing hidden. Once
    p/make is committed (`pivot commit`, which runs nothing), no stage goes to a worker: the walk
    keeps None there, and the check checks nothing."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_make_alone(root)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        _, sent = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False, pool_start=True
        )
        cli_helpers.refuse_as_the_pool_start(pipeline, sent)
        committed = runner.invoke(cli.cli, ["commit"])
        _, cached = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False, pool_start=True
        )
        cli_helpers.refuse_as_the_pool_start(pipeline, cached)

    assert committed.exit_code == 0, committed.output
    assert isinstance(sent.pool_start_state, status.WalkResult)
    assert cached.pool_start_state is None
