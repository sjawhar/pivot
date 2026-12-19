"""A key that leaves a mapped stage's plan (``Pipeline.map``): its instances lose their files.

Each test drives the installed ``pivot`` binary in a real git project. The producer ``p/plan``
writes one file per key of ``data/raw/plan.yaml`` and fails on a negative entry; ``p/cut`` is
mapped over those files and writes one file per key, and ``p/pack`` is mapped over ``p/cut``'s
instances and writes a directory per key, so its instances commit a listing beside their lock.

A run that finds ``p/plan`` current removes each instance whose key its listing no longer holds:
its lock, its listing and its outputs in the workspace. The cache keeps every object. Before the
run, ``pivot status`` lists such an instance as orphaned and ``pivot repro --dry-run`` names it.

A stage that is no longer mapped, under the same name, loses the instances it keeps from when it
was mapped in the same way, in a run of that stage.

Every lock and ``--no-commit`` record of an instance names its mapped stage (``instance_of``),
and only a leftover whose lock and records all name a mapped stage is that stage's instance:
one without the field, or whose lock and records disagree (a deleted variant or second call of
the same name, a lock written before the field), is a removed stage's, kept and reported (the
last sections).
"""

from __future__ import annotations

import json
import os
import shutil
from typing import TYPE_CHECKING

import pytest

from pivot import api, discovery
from pivot.storage import cache, state
from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


type _Build = Callable[[pathlib.Path], tuple[pathlib.Path, pathlib.Path]]
"""A project's build: a git project with its home in the directory it is given, as
``map_removal_project.project`` makes one; its root and home."""


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "map-removal-projects")


def _copy(
    projects: helpers.SharedProjects, build: _Build, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy in ``tmp_path`` of the project ``build`` makes, built once a session: its root and
    home."""
    return projects.git_project(build.__name__, build, tmp_path)


def _no_commit_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """``map_removal_project.project`` run with ``--no-commit``."""
    return map_removal_project.project(tmp_path, no_commit=True)


_REASON = "its key left the listing of 'p/plan'"


def test_a_key_that_left_the_listing_loses_its_lock_and_outputs(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    root, home = _copy(projects, map_removal_project.project, tmp_path)
    objects = set[str]().union(
        *(
            map_removal_project.output_objects(root, instance)
            for instance in map_removal_project.DROPPED
        )
    )
    assert map_removal_project.instance_files(root, "p/pack@b") == [
        "p/pack@b.lock",
        "p/pack@b=.listing",
    ]
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    repro = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "p/cut: expanded into 2 stages; removed p/cut@b, whose key left the plan" in repro
    assert "p/pack: expanded into 2 stages; removed p/pack@b, whose key left the plan" in repro
    for instance in map_removal_project.DROPPED:
        assert map_removal_project.instance_files(root, instance) == [], instance
        assert not map_removal_project.outputs(root, instance).exists(), instance
    for instance in map_removal_project.KEPT:
        map_removal_project.assert_kept_whole(root, instance)
    files = root / ".pivot" / "cache" / "files"
    assert objects, "the dropped instances recorded outputs"
    assert sorted(o for o in objects if not cache.get_cache_path(files, o).is_file()) == []
    assert map_removal_project.status_rows(root, home) == dict.fromkeys(
        ["p/plan", *map_removal_project.KEPT], "cached"
    )


def test_status_lists_an_orphaned_instance_before_the_run(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)

    rows = map_removal_project.status_rows(root, home)
    text = map_removal_project.ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    explained = json.loads(
        map_removal_project.stdout(
            helpers.run_pivot(root, home, "status", "--explain", "--stages-only", "--json")
        )
    )
    targeted = helpers.run_pivot(root, home, "status", "--stages-only", "--json", "p/cut")
    downstream = helpers.run_pivot(root, home, "status", "--stages-only", "--json", "pack")
    quiet = helpers.run_pivot(root, home, "--quiet", "status", "--stages-only")

    assert rows == {
        **dict.fromkeys(["p/plan", *map_removal_project.KEPT], "cached"),
        **dict.fromkeys(map_removal_project.DROPPED, "orphaned"),
    }, rows
    assert "2 orphaned instances of mapped stages" in text, text
    assert "p/cut@b" in text and f"Orphaned: {_REASON}" in text, text
    assert "the next run that expands 'p/cut' removes its lock and outputs" in text, text
    assert {stage["name"]: stage["status"] for stage in explained["stages"]}["p/pack@b"] == (
        "orphaned"
    ), explained
    assert {
        row["name"]: row["status"]
        for row in json.loads(map_removal_project.stdout(targeted))["stages"]
    } == {
        "p/plan": "cached",
        "p/cut@a": "cached",
        "p/cut@c": "cached",
        "p/cut@b": "orphaned",
    }
    # `pivot repro p/pack` expands p/cut too, so its status lists p/cut's orphan as well
    assert {
        row["name"]: row["status"]
        for row in json.loads(map_removal_project.stdout(downstream))["stages"]
        if row["status"] == "orphaned"
    } == dict.fromkeys(map_removal_project.DROPPED, "orphaned")
    assert quiet.returncode == 1, "an orphaned instance is work the next run does"
    for instance in map_removal_project.DROPPED:
        map_removal_project.assert_kept_whole(root, instance)


def test_dry_run_prints_the_removal_and_removes_nothing(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    before = map_removal_project.snapshot(root)

    dry_run = map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--dry-run"))
    as_json = json.loads(
        map_removal_project.stdout(helpers.run_pivot(root, home, "repro", "--dry-run", "--json"))
    )
    producer_only = map_removal_project.ok(
        helpers.run_pivot(root, home, "repro", "--dry-run", "p/plan")
    )
    after = map_removal_project.snapshot(root)

    assert "Would remove:" in dry_run, dry_run
    for instance in map_removal_project.DROPPED:
        assert f"  {instance}: {_REASON}" in dry_run, dry_run
    assert as_json["would_remove"] == dict.fromkeys(map_removal_project.DROPPED, _REASON), as_json
    assert "Would remove" not in producer_only, "a run of the producer alone expands nothing"
    assert after == before, "a dry run changed a file"
    for instance in map_removal_project.DROPPED:
        map_removal_project.assert_kept_whole(root, instance)

    map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    for instance in map_removal_project.DROPPED:
        assert map_removal_project.instance_files(root, instance) == [], instance
        assert not map_removal_project.outputs(root, instance).exists(), instance


def test_a_producer_that_is_not_current_removes_nothing(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """Key b already left `p/plan`'s listing, but `p/plan` is stale and fails when it runs: no
    command reads its plan, so b's instances keep every file."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    map_removal_project.write_plan(root, {"a": 1, "c": -3})

    rows = map_removal_project.status_rows(root, home)
    dry_run = map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--dry-run"))
    failed = helpers.run_pivot(root, home, "repro")

    assert rows == {"p/plan": "stale", "p/cut": "not_expanded", "p/pack": "not_expanded"}, rows
    assert "Would remove" not in dry_run, dry_run
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "removed" not in failed.stdout + failed.stderr
    for instance in (*map_removal_project.DROPPED, *map_removal_project.KEPT):
        map_removal_project.assert_kept_whole(root, instance)


def test_a_no_commit_run_removes_nothing(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A `--no-commit` run commits no lock, so it removes none either; the next committed run
    does."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)

    dry_run = map_removal_project.ok(
        helpers.run_pivot(root, home, "repro", "--dry-run", "--no-commit")
    )
    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit"))

    assert "Would remove" not in dry_run, dry_run
    assert "removed" not in ran, ran
    for instance in map_removal_project.DROPPED:
        map_removal_project.assert_kept_whole(root, instance)
    assert map_removal_project.status_rows(root, home)["p/cut@b"] == "orphaned"


def test_an_instance_whose_output_holds_a_tracked_file_is_kept_whole(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A file tracked inside a dropped instance's output is the user's: the run keeps that
    instance whole, says why, and removes the other dropped instances; status does not promise
    the kept one's removal, which the next run refuses again."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    notes = root / "data" / "p" / "pack@b" / "notes.txt"
    notes.write_text("mine\n")
    map_removal_project.ok(helpers.run_pivot(root, home, "track", "data/p/pack@b/notes.txt"))

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/pack@b', whose key left the plan" in ran, ran
    assert "notes.txt" in ran, ran
    map_removal_project.assert_kept_whole(root, "p/pack@b")
    assert notes.read_text() == "mine\n"
    assert map_removal_project.instance_files(root, "p/cut@b") == []
    assert not map_removal_project.outputs(root, "p/cut@b").exists()
    assert "p/pack@b" not in map_removal_project.status_rows(root, home)


def test_naming_an_orphaned_instance_is_refused_and_removes_nothing(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """`p/plan` has no file for key b, so `p/cut@b` names no stage: `status`, `repro --dry-run`
    and `repro` refuse it alike, as any key the producer has no file for."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)

    refused = [
        helpers.run_pivot(root, home, *command, "p/cut@b")
        for command in (("status", "--stages-only"), ("repro", "--dry-run"), ("repro",))
    ]

    for ran in refused:
        out = " ".join((ran.stdout + ran.stderr).split())
        assert ran.returncode != 0, out
        assert "Unknown stage(s): p/cut@b" in out, out
    for instance in map_removal_project.DROPPED:
        map_removal_project.assert_kept_whole(root, instance)


_SPLIT_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, loaders, stage


class Split(TypedDict):
    left: Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]
    right: Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def split(entry: dict[str, int]) -> Split:
    return Split(left={"l.yaml": entry}, right={"r.yaml": entry})


with Pipeline("p") as pipeline:
    split(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""


def test_a_tracked_file_in_one_output_keeps_every_output_of_the_instance(
    tmp_path: pathlib.Path,
) -> None:
    """`p/split@b` writes two directories; a file tracked in the second refuses the removal
    before the first is touched, so the instance stays whole."""
    root, home = map_removal_project.project(tmp_path, _SPLIT_PIPELINE)
    map_removal_project.write_plan(root, {"a": 1, "c": 3})
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    instance = root / "data" / "p" / "split@b"
    before = {
        str(path.relative_to(root)): path.read_bytes()
        for path in instance.rglob("*")
        if path.is_file()
    }
    notes = instance / "right" / "notes.txt"
    notes.write_text("mine\n")
    map_removal_project.ok(helpers.run_pivot(root, home, "track", "data/p/split@b/right/notes.txt"))
    files = map_removal_project.instance_files(root, "p/split@b")

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/split@b', whose key left the plan" in ran, ran
    assert {name: data for name, data in before.items() if (root / name).is_file()} == before, (
        "the run removed an output of the kept instance"
    )
    assert notes.read_text() == "mine\n"
    assert files == ["p/split@b.lock", "p/split@b=left.listing", "p/split@b=right.listing"]
    assert map_removal_project.instance_files(root, "p/split@b") == files


def test_the_paths_the_lock_records_go_after_the_output_moved(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """`p/cut` now writes JSON, so its instances' outputs move from `cut@<key>.yaml` to
    `cut@<key>.json`. The dropped `p/cut@b` wrote `cut@b.yaml`, which its lock records: that is
    the file the run removes."""
    root, home = _copy(projects, map_removal_project.project, tmp_path)
    (root / "pipeline.py").write_text(
        map_removal_project.PIPELINE.replace(
            "def cut(entry: dict[str, int]) -> dict[str, int]:",
            "def cut(\n    entry: dict[str, int],\n"
            + ") -> Annotated[dict[str, int], loaders.JSON[dict[str, int]]()]:",
        )
    )
    map_removal_project.write_plan(root, {"a": 1, "c": 3})
    assert (root / "data" / "p" / "cut@b.yaml").is_file()

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/cut@b, whose key left the plan" in ran, ran
    assert not (root / "data" / "p" / "cut@b.yaml").exists()
    assert map_removal_project.instance_files(root, "p/cut@b") == []
    assert (root / "data" / "p" / "cut@a.json").is_file()


def test_a_committed_run_removes_what_a_no_commit_run_wrote_for_a_dropped_key(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A `--no-commit` run wrote every instance's outputs and no lock. Once b left the plan,
    the next committed run removes b's outputs and its `nocommit:` records, so the run after it
    has nothing left to remove."""
    root, home = _copy(projects, _no_commit_project, tmp_path)
    assert (
        map_removal_project.outputs(root, "p/cut@b").is_file()
        and map_removal_project.instance_files(root, "p/cut@b") == []
    )
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    again = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    for instance in map_removal_project.DROPPED:
        assert f"removed {instance}, whose key left the plan" in ran, ran
        assert not map_removal_project.outputs(root, instance).exists(), instance
    assert "removed" not in again, again
    assert map_removal_project.status_rows(root, home) == dict.fromkeys(
        ["p/plan", *map_removal_project.KEPT], "cached"
    )


def test_a_no_commit_record_with_path_traversal_keeps_the_instance_and_other_files(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A corrupted record must not redirect orphan cleanup outside the instance's outputs."""
    root, home = _copy(projects, map_removal_project.project, tmp_path)
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "--force"))
    sentinel = root / "src" / "keep.txt"
    sentinel.parent.mkdir()
    sentinel.write_text("not an output\n")
    map_removal_project.rewrite_no_commit_record(
        root / ".pivot",
        "p/pack@b",
        {"output_paths": {"p/pack@b": "data/p/pack@b/../../../src"}},
    )
    with state.StateDB(root / ".pivot") as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    assert record is not None
    files = map_removal_project.instance_files(root, "p/pack@b")
    assert files == ["p/pack@b.lock", "p/pack@b=.listing"]
    output = map_removal_project.outputs(root, "p/pack@b")
    contents = {path.name: path.read_bytes() for path in output.iterdir()}
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert sentinel.read_text() == "not an output\n"
    assert "Cannot remove 'p/pack@b', whose key left the plan" in ran, ran
    assert map_removal_project.instance_files(root, "p/pack@b") == files
    assert {path.name: path.read_bytes() for path in output.iterdir()} == contents
    with state.StateDB(root / ".pivot") as state_db:
        assert state_db.get_no_commit_record("p/pack@b") == record
    assert "p/pack@b" not in map_removal_project.status_rows(root, home)


def test_a_changed_template_with_a_no_commit_record_removes_only_the_recorded_path(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """The no-commit record proves `cut@b.yaml`; changing `p/cut` to JSON must not make removal
    delete an unproved `cut@b.json`."""
    root, home = _copy(projects, _no_commit_project, tmp_path)
    user_json = root / "data" / "p" / "cut@b.json"
    user_json.write_text('{"user": true}\n')
    (root / "pipeline.py").write_text(
        map_removal_project.PIPELINE.replace(
            "def cut(entry: dict[str, int]) -> dict[str, int]:",
            "def cut(\n    entry: dict[str, int],\n"
            + ") -> Annotated[dict[str, int], loaders.JSON[dict[str, int]]()]:",
        )
    )
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert not (root / "data" / "p" / "cut@b.yaml").exists()
    assert user_json.read_text() == '{"user": true}\n'


def test_a_dropped_key_loses_both_committed_and_no_commit_output_paths(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """The lock records YAML and a later no-commit run records JSON for the same output.
    Removing the key must remove both recorded files, not just the latest path."""
    root, home = _copy(projects, map_removal_project.project, tmp_path)
    (root / "pipeline.py").write_text(
        map_removal_project.PIPELINE.replace(
            "def cut(entry: dict[str, int]) -> dict[str, int]:",
            "def cut(\n    entry: dict[str, int],\n"
            + ") -> Annotated[dict[str, int], loaders.JSON[dict[str, int]]()]:",
        )
    )
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    old_path = root / "data" / "p" / "cut@b.yaml"
    new_path = root / "data" / "p" / "cut@b.json"
    assert old_path.is_file() and new_path.is_file()
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/cut@b, whose key left the plan" in ran, ran
    assert not old_path.exists(), "the committed output survived removal of its instance"
    assert not new_path.exists(), "the no-commit output survived removal of its instance"
    assert map_removal_project.instance_files(root, "p/cut@b") == []


def test_a_legacy_no_commit_record_without_paths_is_reported_and_kept(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A record from an older run has no paths, so the run cannot prove which current path it
    owns. It warns and keeps the record and output, and status does not promise the removal."""
    root, home = _copy(projects, _no_commit_project, tmp_path)
    map_removal_project.rewrite_no_commit_record(root / ".pivot", "p/cut@b", {"output_paths": None})
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/cut@b', whose key left the plan" in ran, ran
    assert "without paths" in ran, ran
    assert map_removal_project.outputs(root, "p/cut@b").is_file()
    assert "p/cut@b" not in map_removal_project.status_rows(root, home)


def test_a_refused_incremental_run_promises_no_removal(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A run that refuses an incremental stage before expansion never removes an orphan: status
    lists none, and the dry run refuses as the run does, so it promises none."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    (root / "pipeline.py").write_text(
        map_removal_project.PIPELINE.replace(
            "from pivot import Pipeline, directory, loaders, stage",
            "from pivot import Pipeline, directory, incremental, loaders, stage",
        ).replace(
            'with Pipeline("p") as pipeline:',
            (
                "@stage\n"
                + "def grow(previous: str) -> Annotated[str, incremental]:\n"
                + '    return previous + "x"\n\n\n'
                + 'with Pipeline("p") as pipeline:\n'
                + "    grow(pipeline.previous())"
            ),
        )
    )
    (root / "data" / "p" / "grow.txt").write_text("uncached\n")

    rows = map_removal_project.status_rows(root, home)
    dry_run = helpers.run_pivot(root, home, "repro", "--dry-run")

    assert "orphaned" not in rows.values(), rows
    assert dry_run.returncode == 1, dry_run.stdout + dry_run.stderr
    assert "--allow-uncached-incremental" in dry_run.stderr, dry_run.stderr
    assert "Would remove" not in dry_run.stdout + dry_run.stderr, dry_run.stdout


# map_removal_project.PIPELINE with p/cut's output incremental: p/cut@<key> keeps
# data/p/cut@<key>.yaml from its last run
_INCREMENTAL_CUT_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, incremental, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    if any(value < 0 for value in entries.values()):
        raise ValueError("a negative entry")
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(
    entry: dict[str, int], previous: dict[str, int]
) -> Annotated[dict[str, int], incremental]:
    return {"cut": entry["value"] * 2}


@stage
def pack(
    cut: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"cut.yaml": cut, "doubled.yaml": {"value": cut["cut"] * 2}}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    pack(cut(pipeline.map(planned), pipeline.previous()))
"""


def _incremental_cut_dropped(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """`_INCREMENTAL_CUT_PIPELINE` run over keys a, b and c, then key b dropped by a run of
    `p/plan` alone, which expands nothing."""
    root, home = map_removal_project.project(tmp_path, _INCREMENTAL_CUT_PIPELINE)
    map_removal_project.write_plan(root, {"a": 1, "c": 3})
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    return root, home


def test_a_mapped_stage_refused_at_expansion_promises_no_removal(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """Key b left `p/plan`'s listing while `p/cut@a`'s incremental output is on disk with no lock
    recording it, so the run fails `p/cut` before it adds an instance and blocks `p/pack`: it
    expands neither, and removes no instance of either. The dry run shows `p/cut` would fail and
    exits 0, and promises no removal; status lists no orphan."""
    root, home = _copy(projects, _incremental_cut_dropped, tmp_path)
    (root / ".pivot" / "stages" / "p" / "cut@a.lock").unlink()

    rows = map_removal_project.status_rows(root, home)
    dry_run = map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--dry-run"))
    as_json = json.loads(
        map_removal_project.stdout(helpers.run_pivot(root, home, "repro", "--dry-run", "--json"))
    )
    ran = helpers.run_pivot(root, home, "repro")

    assert "orphaned" not in rows.values(), rows
    assert "  p/cut: would fail (" in dry_run, dry_run
    assert "Would remove" not in dry_run, dry_run
    refused = as_json["stages"]["p/cut"]
    assert refused["outcome"] == "cannot_run", as_json
    assert "incremental output files exist but are not in cache" in refused["reason"], as_json
    assert "would_remove" not in as_json, as_json
    assert ran.returncode == 1, ran.stdout + ran.stderr
    assert map_removal_project.removals(ran.stdout + ran.stderr) == [], ran.stdout
    for instance in map_removal_project.DROPPED:
        map_removal_project.assert_kept_whole(root, instance)


def test_a_mapped_stage_refused_over_a_missing_tracked_file_promises_no_removal(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """Key b left `p/plan`'s listing, and `p/cut@a`'s output is a missing tracked file that no
    cache holds. A run of `p/cut` keeps going past the missing file, as a run given targets
    does, then fails `p/cut` when it expands it (an instance's output over a missing tracked
    file), so it removes no instance. `pivot status p/cut`, in text and in JSON, promises no
    removal either."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    output = map_removal_project.outputs(root, "p/cut@a")
    output.unlink()
    helpers.track_without_data(output)

    text = map_removal_project.ok(helpers.run_pivot(root, home, "status", "--stages-only", "p/cut"))
    document = map_removal_project.status_document(root, home, "p/cut")
    ran = helpers.run_pivot(root, home, "repro", "p/cut")

    out = ran.stdout + ran.stderr
    assert ran.returncode == 1, out
    assert map_removal_project.removals(out) == [], out
    for instance in map_removal_project.DROPPED:
        map_removal_project.assert_kept_whole(root, instance)
    assert "orphaned" not in {row["status"] for row in document["stages"]}, document
    assert _REASON not in text, text


_ORPHAN_BESIDE_INCREMENTAL_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, directory, incremental, stage


class ValueParams(StageParams):
    value: str = "a"


@stage
def plan(params: ValueParams) -> Annotated[dict[str, str], directory]:
    return {f"{name}.txt": name for name in params.value.split()}


@stage
def read(raw: str) -> str:
    return raw.upper()


@stage
def grow(raw: str, previous: str) -> Annotated[str, incremental]:
    return previous + raw


with Pipeline("test") as pipeline:
    read(raw=pipeline.map(plan(params=ValueParams())))
    grow(raw=pipeline.input("input.txt"), previous=pipeline.previous())
"""


def _orphan_beside_an_incremental_stage(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """`_ORPHAN_BESIDE_INCREMENTAL_PIPELINE` run over keys a and b, then `pivot run test/plan`
    over key a alone, which expands nothing: test/read@b is orphaned."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        map_removal_project.ok(helpers.run_cli(root, home, *args))
    map_removal_project.ok(helpers.run_pivot(root, home, "init"))
    (root / "pipeline.py").write_text(_ORPHAN_BESIDE_INCREMENTAL_PIPELINE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("x\n")
    (root / "params.yaml").write_text("test/plan:\n  value: a b\n")
    map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    (root / "params.yaml").write_text("test/plan:\n  value: a\n")
    map_removal_project.ok(helpers.run_pivot(root, home, "run", "test/plan"))
    return root, home


def _replaced_by_a_directory(lock_file: pathlib.Path) -> None:
    lock_file.unlink()
    lock_file.mkdir()


def _every_lock_readable(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """`_orphan_beside_an_incremental_stage`'s project."""
    return _copy(projects, _orphan_beside_an_incremental_stage, tmp_path)


def _incremental_lock_unreadable(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """`_orphan_beside_an_incremental_stage` with test/grow's lock a directory: the run start's
    check of test/grow's incremental output reads it, and so does test/grow's decision."""
    root, home = _copy(projects, _orphan_beside_an_incremental_stage, tmp_path)
    _replaced_by_a_directory(root / ".pivot" / "stages" / "test" / "grow.lock")
    return root, home


def _instance_lock_unreadable(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Key b left `p/plan`'s listing, and the lock of `p/cut@a`, whose output is incremental, is
    a directory: the expansion of `p/cut` reads it, and so does `p/cut@a`'s decision."""
    root, home = _copy(projects, _incremental_cut_dropped, tmp_path)
    _replaced_by_a_directory(root / ".pivot" / "stages" / "p" / "cut@a.lock")
    return root, home


def _users_file_in_an_orphan(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Key b left `p/plan`'s listing, and a file tracked inside `p/pack@b`'s output is the
    user's: the run removes `p/cut@b` and refuses to remove `p/pack@b`."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    (map_removal_project.outputs(root, "p/pack@b") / "notes.txt").write_text("mine\n")
    map_removal_project.ok(helpers.run_pivot(root, home, "track", "data/p/pack@b/notes.txt"))
    return root, home


def _orphans_restore_lock_blocked(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Key b left `p/plan`'s listing, and a directory stands where the restore lock of
    `p/pack@b`'s output belongs: the run's removal of that output fails taking its lock, before
    it deletes anything, so the run keeps `p/pack@b` and removes `p/cut@b`."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    output = map_removal_project.outputs(root, "p/pack@b")
    token = cache._restore_target_token(output)
    blocked = root / ".pivot" / "locks" / f".pivot_restore_lock_{token}"
    blocked.unlink(missing_ok=True)
    blocked.mkdir(parents=True, exist_ok=True)
    return root, home


def _orphans_lock_directory_unwritable(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Key b left `p/plan`'s listing, and `.pivot/stages/p`, which holds the locks and listings
    of `p`'s stages, is this user's without its owner write bit: the run's removal of each orphan
    deletes its outputs, then fails unlinking its listing or lock, which no removal makes
    writable, so the run keeps both orphans."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    (root / ".pivot" / "stages" / "p").chmod(0o555)
    return root, home


def _lock_file_report(root: pathlib.Path, kept: list[str]) -> list[str]:
    """What `pivot status` suggests of the lock and listing files of ``kept``, orphans the run
    keeps, the only files of removed stages in these projects: their count, or nothing for
    none."""
    files = sum(len(map_removal_project.instance_files(root, orphan)) for orphan in kept)
    return [map_removal_project.removed_stage_report(files)] if files else []


def _decided(root: pathlib.Path) -> dict[str, str]:
    """Each stage's outcome as `pivot.api.stage_decisions` names it, of the pipeline at
    ``root`` loaded in this process as a command loads it."""
    with pytest.MonkeyPatch.context() as patch, api.project_scope(root):
        patch.chdir(root)
        patch.syspath_prepend(str(root))
        pipeline = discovery.discover_pipeline(project_root=root)
        assert pipeline is not None, "the project defines a pipeline"
        return {row["stage"]: row["outcome"] for row in api.stage_decisions(pipeline)}


@pytest.mark.parametrize(
    ("setup", "run_options", "orphans", "removed", "stage", "outcome"),
    [
        pytest.param(
            _every_lock_readable,
            (),
            ("test/read@b",),
            ["test/read@b"],
            "test/grow",
            "skip",
            id="every-lock-readable",
        ),
        pytest.param(
            _incremental_lock_unreadable,
            ("--keep-going",),
            ("test/read@b",),
            ["test/read@b"],
            "test/grow",
            "cannot_run",
            id="incremental-lock-unreadable",
        ),
        pytest.param(
            _instance_lock_unreadable,
            (),
            map_removal_project.DROPPED,
            sorted(map_removal_project.DROPPED),
            "p/cut@a",
            "cannot_run",
            id="instance-lock-unreadable",
        ),
        pytest.param(
            _users_file_in_an_orphan,
            (),
            map_removal_project.DROPPED,
            ["p/cut@b"],
            "p/pack@a",
            "skip",
            id="removal-refused",
        ),
        pytest.param(
            _orphans_restore_lock_blocked,
            (),
            map_removal_project.DROPPED,
            ["p/cut@b"],
            "p/pack@a",
            "skip",
            id="removal-fails",
        ),
        pytest.param(
            _orphans_lock_directory_unwritable,
            (),
            map_removal_project.DROPPED,
            [],
            "p/pack@a",
            "skip",
            id="lock-unlink-fails",
            marks=pytest.mark.skipif(os.geteuid() == 0, reason="root unlinks whatever the mode"),
        ),
    ],
)
def test_status_promises_an_orphans_removal_exactly_when_the_run_removes_it(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    setup: Callable[[helpers.SharedProjects, pathlib.Path], tuple[pathlib.Path, pathlib.Path]],
    run_options: tuple[str, ...],
    orphans: tuple[str, ...],
    removed: list[str],
    stage: str,
    outcome: str,
) -> None:
    """`pivot status --json` lists an orphaned instance, and `pivot repro --dry-run --json` names
    it in `would_remove`, exactly when `pivot repro` of the same state removes it, and status
    names every stage's outcome as `pivot.api.stage_decisions` does. A lock the run cannot read
    fails that stage alone, test/grow or `p/cut@a`, and the run still removes the orphans of each
    mapped stage it expands. An orphan whose removal the run refuses, for a user's file, or whose
    removal fails, at its output's restore lock, or at the unlink of its listing or lock once its
    outputs are gone, stays, and neither prediction names it: status counts its lock and listing
    files among those of removed stages instead.

    Status lists the removals of a run that nothing stops early. Under fail-fast, test/grow's
    failure can end the run before test/read expands, as its settle and test/plan's run at once,
    so that removal is then timing's: that state runs with `--keep-going`. `p/cut` and `p/pack`
    both expand before `p/cut@a` settles, so that state runs as `pivot repro` alone."""
    root, home = setup(projects, tmp_path)
    assert all(map_removal_project.instance_files(root, orphan) for orphan in orphans), orphans

    shown = json.loads(
        map_removal_project.stdout(helpers.run_pivot(root, home, "status", "--json"))
    )
    reported = _lock_file_report(root, [orphan for orphan in orphans if orphan not in removed])
    dry_run = json.loads(
        map_removal_project.stdout(
            helpers.run_pivot(root, home, "repro", "--dry-run", "--json", *run_options)
        )
    )
    decided = _decided(root)
    ran = helpers.run_pivot(root, home, "repro", *run_options)

    promised = sorted(row["name"] for row in shown["stages"] if row["status"] == "orphaned")
    gone = sorted(
        orphan for orphan in orphans if not map_removal_project.instance_files(root, orphan)
    )
    assert promised == gone, ran.stdout + ran.stderr
    assert sorted(dry_run.get("would_remove", {})) == gone, dry_run
    assert gone == removed, ran.stdout + ran.stderr
    named = {row["name"]: row["outcome"] for row in shown["stages"] if row["status"] != "orphaned"}
    assert named == decided, shown
    assert named[stage] == outcome, shown
    locks = [line for line in shown.get("suggestions", []) if "lock" in line]
    assert locks == reported, shown


@pytest.mark.skipif(os.geteuid() == 0, reason="root unlinks whatever the mode")
def test_status_reports_the_lock_files_a_removal_that_fails_partway_leaves(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """Key b left `p/plan`'s listing, and `core.state_dir` moved to `.state` with every lock and
    listing, while a copy of `p/pack@b`'s lock stays in the old `.pivot/stages/p`, which this
    user cannot write. The run removes `p/cut@b`; its removal of `p/pack@b` unlinks the listing
    and the lock in `.state/stages`, then fails at the copy and keeps the instance. `pivot status`
    before the run promises `p/cut@b` alone, and its report of the lock and listing files of
    removed stages counts those the run leaves in `.state/stages`: none, as the two it unlinked
    before the failure are gone."""
    root, home = _copy(projects, map_removal_project.dropped_by_the_producer_alone, tmp_path)
    map_removal_project.move_state_dir(root, home)
    old = root / ".pivot" / "stages"
    new = root / ".state" / "stages"
    new.parent.mkdir(exist_ok=True)
    shutil.move(old, new)
    (old / "p").mkdir(parents=True)
    shutil.copy2(new / "p" / "pack@b.lock", old / "p" / "pack@b.lock")
    (old / "p").chmod(0o555)

    shown = json.loads(
        map_removal_project.stdout(helpers.run_pivot(root, home, "status", "--json"))
    )
    ran = helpers.run_pivot(root, home, "repro")

    promised = sorted(row["name"] for row in shown["stages"] if row["status"] == "orphaned")
    reported = [line for line in shown.get("suggestions", []) if "orphaned lock or listing" in line]
    left = sorted(str(path.relative_to(new)) for path in new.glob("p/*@b[.=]*"))
    assert (promised, reported, left) == (["p/cut@b"], [], []), ran.stdout + ran.stderr
    assert (old / "p" / "pack@b.lock").is_file(), ran.stdout + ran.stderr


def test_a_no_commit_record_in_the_old_state_directory_is_removed_from_it(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """After `core.state_dir` moves, the no-commit record stays readable in `.pivot`. The run
    finds it and clears it from that database."""
    root, home = _copy(projects, _no_commit_project, tmp_path)
    map_removal_project.ok(
        helpers.run_pivot(root, home, "config", "set", "core.state_dir", "state")
    )
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/cut@b, whose key left the plan" in ran, ran
    with state.StateDB(root / ".pivot") as state_db:
        assert state_db.get_no_commit_record("p/cut@b") is None
