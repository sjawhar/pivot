"""Removal after a stage stops mapping over its input directory."""

from __future__ import annotations

import functools
import json
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot.storage import cache, state
from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib

_UNMAPPED_REASON = "'p/count' is no longer mapped"


def _lock_writes(root: pathlib.Path, instances: tuple[str, ...]) -> dict[str, int]:
    """When each instance's lock was last written: a removed instance that the run cache then
    restores has every file back, but a new lock."""
    stages = root / ".pivot" / "stages"
    return {name: (stages / f"{name}.lock").stat().st_mtime_ns for name in instances}


def _locks(root: pathlib.Path) -> set[str]:
    """Each stage, instance or not, that keeps a lock in `.pivot/stages`, by name."""
    stages = root / ".pivot" / "stages"
    return {str(path.relative_to(stages)).removesuffix(".lock") for path in stages.rglob("*.lock")}


def _explained_names(text: str) -> set[str]:
    """Each name a `Stage:` line of `--explain` shows."""
    return {
        line.removeprefix("Stage: ") for line in text.splitlines() if line.startswith("Stage: ")
    }


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "map-removal-unmapped-projects")


def _mapped(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy in ``tmp_path`` of the project with `p/count` mapped (``map_removal_project.project``
    of ``map_removal_project.MAPPED``), built once a session; its root and the HOME its commands
    run with."""
    build = functools.partial(map_removal_project.project, pipeline=map_removal_project.MAPPED)
    return projects.git_project("mapped", build, tmp_path)


def _unmapped_after_b_left_the_plan(directory: pathlib.Path) -> None:
    """The project with `p/count` mapped (``map_removal_project.project``); then `p/count` no
    longer mapped, and `p/plan` run alone after key b left the plan, which `p/pack` is still
    mapped over: the old instances of `p/count` and `p/pack@b` are orphaned."""
    root, home = map_removal_project.project(directory, map_removal_project.MAPPED)
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())
    map_removal_project.write_plan(root, {"a": 1, "c": 3})
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    rows = map_removal_project.status_rows(root, home)
    assert {name for name, status in rows.items() if status == "orphaned"} == {
        *map_removal_project.OLD_COUNTS,
        "p/pack@b",
    }, rows


def test_a_stage_no_longer_mapped_loses_its_old_instances_in_the_next_run(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """`p/count` was mapped over `p/plan`'s three files and now, under the same name, reads the
    whole directory. The next run removes the three instances' locks and outputs, says so, and
    writes the one count; `p/pack`, still mapped over the same keys, keeps its instances."""
    root, home = _mapped(projects, tmp_path)
    objects = set[str]().union(
        *(
            map_removal_project.output_objects(root, instance)
            for instance in map_removal_project.OLD_COUNTS
        )
    )
    packs = _lock_writes(root, map_removal_project.PACKS)
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert map_removal_project.removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], ran
    for instance in map_removal_project.OLD_COUNTS:
        assert map_removal_project.instance_files(root, instance) == [], instance
        assert not map_removal_project.count_output(root, instance).exists(), instance
    assert yaml.safe_load((root / "data" / "p" / "count.yaml").read_text()) == {"count": 3}
    for instance in map_removal_project.PACKS:
        map_removal_project.assert_kept_whole(root, instance)
    assert _lock_writes(root, map_removal_project.PACKS) == packs, (
        "the run removed p/pack's instances"
    )
    files = root / ".pivot" / "cache" / "files"
    assert objects, "the old instances recorded outputs"
    assert sorted(o for o in objects if not cache.get_cache_path(files, o).is_file()) == []
    assert map_removal_project.status_rows(root, home) == dict.fromkeys(
        ["p/plan", "p/count", *map_removal_project.PACKS], "cached"
    )
    status = map_removal_project.ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    assert "orphaned" not in status, status


def test_status_and_dry_run_name_the_old_instances_and_remove_nothing(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _mapped(projects, tmp_path)
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())
    before = map_removal_project.snapshot(root)

    rows = map_removal_project.status_rows(root, home)
    text = map_removal_project.ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    dry_run = map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--dry-run"))
    as_json = json.loads(
        map_removal_project.stdout(helpers.run_pivot(root, home, "repro", "--dry-run", "--json"))
    )
    producer_only = map_removal_project.ok(
        helpers.run_pivot(root, home, "repro", "--dry-run", "p/plan")
    )
    targeted = helpers.run_pivot(root, home, "status", "--stages-only", "--json", "p/plan")

    assert rows == {
        "p/plan": "cached",
        "p/count": "stale",
        **dict.fromkeys(map_removal_project.PACKS, "cached"),
        **dict.fromkeys(map_removal_project.OLD_COUNTS, "orphaned"),
    }, rows
    assert "3 orphaned instances" in text, text
    assert f"Orphaned: {_UNMAPPED_REASON}; the next run of 'p/count' removes its lock" in text
    assert "orphaned lock or listing" not in text, "an old instance is no removed stage's"
    assert "Would remove:" in dry_run, dry_run
    for instance in map_removal_project.OLD_COUNTS:
        assert f"  {instance}: {_UNMAPPED_REASON}" in dry_run, dry_run
    assert as_json["would_remove"] == dict.fromkeys(
        map_removal_project.OLD_COUNTS, _UNMAPPED_REASON
    ), as_json
    assert "Would remove" not in producer_only, "a run of the producer alone runs no p/count"
    assert "orphaned" not in {
        row["status"] for row in json.loads(map_removal_project.stdout(targeted))["stages"]
    }
    assert map_removal_project.snapshot(root) == before, "status or a dry run changed a file"


@pytest.mark.parametrize(
    ("args", "removed"),
    [
        pytest.param(("p/count",), map_removal_project.OLD_COUNTS, id="the_unmapped_stage"),
        pytest.param(("p/plan",), (), id="the_producer_alone"),
        pytest.param(("--no-commit", "p/count"), (), id="no_commit"),
    ],
)
def test_run_dry_run_names_the_instances_the_run_then_removes(
    projects: helpers.SharedProjects,
    tmp_path: pathlib.Path,
    args: tuple[str, ...],
    removed: tuple[str, ...],
) -> None:
    """`p/count` is no longer mapped, and key b left the listing of `p/plan`, which `p/pack` is
    still mapped over. `pivot run` expands no mapped stage, so it never removes `p/pack@b`; it
    removes the old instances of a `p/count` it runs, unless it commits nothing. Its dry run
    (`would_remove` in `--json`, `Would remove:` in text) and `--explain` with the same
    arguments name exactly the instances whose locks the run then removes."""
    root, home = projects.git_project(
        "unmapped-after-b-left-the-plan", _unmapped_after_b_left_the_plan, tmp_path
    )
    targets = {arg for arg in args if not arg.startswith("--")}
    before = _locks(root)

    as_json = json.loads(
        map_removal_project.stdout(
            helpers.run_pivot(root, home, "run", "--dry-run", "--json", *args)
        )
    )
    text = map_removal_project.stdout(helpers.run_pivot(root, home, "run", "--dry-run", *args))
    explained = map_removal_project.ok(helpers.run_pivot(root, home, "run", "--explain", *args))
    map_removal_project.ok(helpers.run_pivot(root, home, "run", *args))
    lost = before - _locks(root)

    assert lost == set(removed), lost
    assert set(as_json["would_remove"] if "would_remove" in as_json else {}) == lost, as_json
    assert {name for name in before - targets if f"  {name}: " in text} == lost, text
    assert _explained_names(explained) - targets == lost, explained


def test_a_no_commit_run_keeps_the_old_instances_and_the_next_run_names_them(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _mapped(projects, tmp_path)
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())

    dry_run = map_removal_project.ok(
        helpers.run_pivot(root, home, "repro", "--dry-run", "--no-commit")
    )
    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    for instance in map_removal_project.OLD_COUNTS:
        map_removal_project.assert_old_count_kept(root, instance)
    rows = map_removal_project.status_rows(root, home)
    events = map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))

    assert "Would remove" not in dry_run, dry_run
    assert "removed" not in ran, ran
    assert {name: rows[name] for name in map_removal_project.OLD_COUNTS} == dict.fromkeys(
        map_removal_project.OLD_COUNTS, "orphaned"
    )
    assert events[0] == {"type": "schema_version", "version": 4}, events
    assert [event for event in events if event["type"] == "instances_removed"] == [
        {
            "type": "instances_removed",
            "stage": "p/count",
            "removed": list(map_removal_project.OLD_COUNTS),
        }
    ], events
    for instance in map_removal_project.OLD_COUNTS:
        assert not map_removal_project.count_output(root, instance).exists(), instance


def test_old_instances_a_no_commit_run_wrote_go_with_their_records(
    tmp_path: pathlib.Path,
) -> None:
    """A `--no-commit` run of the mapped `p/count` wrote outputs and `nocommit:` records, no
    lock. The first committed run after it became unmapped removes both."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED, no_commit=True)
    assert (
        map_removal_project.instance_files(root, "p/count@b") == []
        and map_removal_project.count_output(root, "p/count@b").is_file()
    )
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert map_removal_project.removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], ran
    with state.StateDB(root / ".pivot") as state_db:
        for instance in map_removal_project.OLD_COUNTS:
            assert not map_removal_project.count_output(root, instance).exists(), instance
            assert state_db.get_no_commit_record(instance) is None, instance


def test_a_registered_variant_beside_the_unmapped_stage_is_kept(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """`p/count@x`, a variant of the unmapped `p/count`, has the name an instance would have, but
    the pipeline registers it: the run that removes the old instances keeps its lock and
    output."""
    root, home = _mapped(projects, tmp_path)
    (root / "pipeline.py").write_text(
        map_removal_project.unmap_count().replace(
            "    count(planned)\n",
            '    count(planned)\n    with pipeline.variant("x"):\n        count(planned)\n',
        )
    )
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/count@x"))
    variant = yaml.safe_load(map_removal_project.count_output(root, "p/count@x").read_text())
    assert variant == {"count": 3}, variant
    written = _lock_writes(root, ("p/count@x",))

    rows = map_removal_project.status_rows(root, home)
    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert rows["p/count@x"] == "cached", rows
    assert {name for name, status in rows.items() if status == "orphaned"} == set(
        map_removal_project.OLD_COUNTS
    )
    assert map_removal_project.removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], ran
    assert _lock_writes(root, ("p/count@x",)) == written, "the run removed p/count@x"
    assert (
        yaml.safe_load(map_removal_project.count_output(root, "p/count@x").read_text()) == variant
    )


def test_a_registered_variant_with_an_old_instances_name_is_not_removed(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """The pipeline registers variant `p/count@b` beside the unmapped `p/count`, before it ever
    ran: the lock of that name is still the old instance's, and names `p/count`. The stage is
    registered, so the run removes the other old instances, not it, and the variant runs."""
    root, home = _mapped(projects, tmp_path)
    (root / "pipeline.py").write_text(
        map_removal_project.unmap_count().replace(
            "    count(planned)\n",
            '    count(planned)\n    with pipeline.variant("b"):\n        count(planned)\n',
        )
    )
    assert "instance_of: p/count\n" in (root / ".pivot/stages/p/count@b.lock").read_text()

    rows = map_removal_project.status_rows(root, home)
    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert {name for name, status in rows.items() if status == "orphaned"} == {
        "p/count@a",
        "p/count@c",
    }, rows
    assert map_removal_project.removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@c"
    ], ran
    assert yaml.safe_load(map_removal_project.count_output(root, "p/count@b").read_text()) == {
        "count": 3
    }
    assert "instance_of" not in (root / ".pivot/stages/p/count@b.lock").read_text()


def test_a_tracked_file_in_an_old_instance_keeps_that_instance_whole(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    root, home = _mapped(projects, tmp_path)
    (root / "pipeline.py").write_text(map_removal_project.unmap_pack())
    notes = map_removal_project.outputs(root, "p/pack@b") / "notes.txt"
    notes.write_text("mine\n")
    map_removal_project.ok(helpers.run_pivot(root, home, "track", "data/p/pack@b/notes.txt"))
    files = map_removal_project.instance_files(root, "p/pack@b")

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/pack@b', an instance of 'p/pack', which is no longer mapped" in ran
    assert "notes.txt" in ran, ran
    assert map_removal_project.removals(ran) == [
        "p/pack: no longer mapped; removed p/pack@a, p/pack@c"
    ], ran
    map_removal_project.assert_kept_whole(root, "p/pack@b")
    assert notes.read_text() == "mine\n"
    assert map_removal_project.instance_files(root, "p/pack@b") == files
    for instance in ("p/pack@a", "p/pack@c"):
        assert map_removal_project.instance_files(root, instance) == [], instance
        assert not map_removal_project.outputs(root, instance).exists(), instance
    assert "p/pack@b" not in map_removal_project.status_rows(root, home)


def test_an_instance_lock_recording_another_path_is_kept_with_a_warning_and_not_listed(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """`p/count@b`'s lock names `p/count` in `instance_of`, so it is an old instance of it, but
    it records an output path no instance of `p/count` writes: the run that removes the others
    refuses it, saying why, and keeps its files, so `pivot status` lists the others alone and
    counts its lock among the files of removed stages."""
    root, home = _mapped(projects, tmp_path)
    lock_path = root / ".pivot" / "stages" / "p" / "count@b.lock"
    assert "instance_of: p/count\n" in lock_path.read_text()
    lock_path.write_text(
        lock_path.read_text().replace("path: data/p/count@b.yaml", "path: data/p/other.yaml")
    )
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())

    rows = map_removal_project.status_rows(root, home)
    text = map_removal_project.ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert {name for name, status in rows.items() if status == "orphaned"} == {
        "p/count@a",
        "p/count@c",
    }
    assert "2 orphaned instances" in text, text
    assert map_removal_project.removed_stage_report(1) in text, text
    assert (
        "Cannot remove 'p/count@b', an instance of 'p/count', which is no longer mapped: its "
        + "record has the output path 'data/p/other.yaml', which no output of it can have"
    ) in ran, ran
    assert map_removal_project.removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@c"
    ], ran
    map_removal_project.assert_old_count_kept(root, "p/count@b")


@pytest.mark.parametrize(
    "pipeline",
    [
        pytest.param(
            map_removal_project.MAPPED.replace("    count(pipeline.map(planned))\n", ""),
            id="deleted",
        ),
        pytest.param(
            map_removal_project.unmap_count()
            .replace("def count(files", "def count_files(files")
            .replace("    count(planned)\n", "    count_files(planned)\n"),
            id="renamed",
        ),
    ],
)
def test_a_deleted_or_renamed_mapped_stage_keeps_its_files(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, pipeline: str
) -> None:
    """No stage of the pipeline has the name `p/count`, so its instances' files are a removed
    stage's: they stay, and `pivot status` reports them as it reports any removed stage's."""
    root, home = _mapped(projects, tmp_path)
    (root / "pipeline.py").write_text(pipeline)

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    text = map_removal_project.ok(helpers.run_pivot(root, home, "status", "--stages-only"))

    assert map_removal_project.removals(ran) == [], ran
    for instance in map_removal_project.OLD_COUNTS:
        map_removal_project.assert_old_count_kept(root, instance)
    assert "3 orphaned lock or listing files from renamed/removed stages" in text, text
    assert "orphaned instance" not in text, text


def test_status_of_the_producer_alone_reports_the_old_instances_as_removed_stage_files(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path
) -> None:
    """`pivot repro p/plan` runs no `p/count`, so it removes none of its old instances, and
    `pivot status p/plan` lists none as orphaned: it reports their locks as removed stages'
    files instead, so neither report hides them."""
    root, home = _mapped(projects, tmp_path)
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())

    targeted = map_removal_project.status_document(root, home, "p/plan")

    assert "orphaned" not in {row["status"] for row in targeted["stages"]}, targeted
    assert map_removal_project.removed_stage_report(3) in targeted.get("suggestions", []), targeted


def test_status_of_the_producer_alone_reports_dropped_keys_as_removed_stage_files(
    tmp_path: pathlib.Path,
) -> None:
    """A target that expands no mapped stage must not hide a dropped key from both reports."""
    root, home = map_removal_project.dropped_by_the_producer_alone(tmp_path)

    targeted = map_removal_project.status_document(root, home, "p/plan")

    assert "orphaned" not in {row["status"] for row in targeted["stages"]}, targeted
    assert map_removal_project.removed_stage_report(3) in targeted.get("suggestions", []), targeted
