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

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from pivot.storage import artifact_lock, cache, state
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Mapping

_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    if any(value < 0 for value in entries.values()):
        raise ValueError("a negative entry")
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def pack(
    cut: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"cut.yaml": cut, "doubled.yaml": {"value": cut["cut"] * 2}}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    pack(cut(pipeline.map(planned)))
"""

_DROPPED = ("p/cut@b", "p/pack@b")
_KEPT = ("p/cut@a", "p/cut@c", "p/pack@a", "p/pack@c")
_REASON = "its key left the listing of 'p/plan'"


def _ok(proc: subprocess.CompletedProcess[str]) -> str:
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    return out


def _stdout(proc: subprocess.CompletedProcess[str]) -> str:
    _ok(proc)
    return proc.stdout


def _write_plan(root: pathlib.Path, plan: Mapping[str, int]) -> None:
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (root / "data" / "raw" / "plan.yaml").write_text(yaml.safe_dump(dict(plan)))


def _project(
    tmp_path: pathlib.Path,
    pipeline: str = _PIPELINE,
    *,
    no_commit: bool = False,
    plan: Mapping[str, int] | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """A git project holding ``pipeline``, by default a mapped one, run once over keys a, b and c
    (``plan``: over its keys; ``no_commit``: with ``--no-commit``)."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        _ok(helpers.run_cli(root, home, *args))
    _ok(helpers.run_pivot(root, home, "init"))
    (root / "pipeline.py").write_text(pipeline)
    _write_plan(root, {"a": 1, "b": 2, "c": 3} if plan is None else plan)
    _ok(helpers.run_pivot(root, home, "repro", *(["--no-commit"] if no_commit else [])))
    return root, home


def _snapshot(root: pathlib.Path) -> dict[str, bytes]:
    """Every file of the outputs, the locks and listings, and the cache, with its bytes."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for top in ("data", ".pivot/stages", ".pivot/cache/files")
        for path in (root / top).rglob("*")
        if path.is_file()
    }


def _dropped_by_the_producer_alone(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The project after key b left the plan in a run of the producer alone: `pivot repro p/plan`
    expands nothing, so it removes nothing, and `p/plan` is current with a listing without b."""
    root, home = _project(tmp_path)
    _write_plan(root, {"a": 1, "c": 3})
    _ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    return root, home


def _instance_files(root: pathlib.Path, instance: str) -> list[str]:
    """The instance's files beside its lock, relative to the stages directory."""
    stages = root / ".pivot" / "stages"
    return sorted(str(path.relative_to(stages)) for path in stages.glob(f"{instance}[.=]*"))


def _outputs(root: pathlib.Path, instance: str) -> pathlib.Path:
    """The instance's output in the workspace: `p/cut`'s a file, `p/pack`'s a directory."""
    name = instance.removeprefix("p/")
    return root / "data" / "p" / (f"{name}.yaml" if name.startswith("cut@") else name)


def _output_objects(root: pathlib.Path, instance: str) -> set[str]:
    """Every cache object the instance's outputs need: each hash its lock records for them (a
    file's, a directory's listing) and each file its outputs hold now."""
    document = yaml.safe_load((root / ".pivot" / "stages" / f"{instance}.lock").read_text())
    records = document["records"] if "records" in document else document
    objects = set[str]()
    for entry in records["outs"]:
        objects.update(entry[key] for key in ("hash", "listing") if key in entry)
    output = _outputs(root, instance)
    files = [output] if output.is_file() else [path for path in output.rglob("*") if path.is_file()]
    objects.update(cache.hash_file(path, None)[0] for path in files)
    return objects


def _status_document(root: pathlib.Path, home: pathlib.Path, *targets: str) -> dict[str, Any]:
    ran = helpers.run_pivot(root, home, "status", "--stages-only", "--json", *targets)
    return json.loads(_stdout(ran))


def _status_rows(root: pathlib.Path, home: pathlib.Path) -> dict[str, str]:
    return {row["name"]: row["status"] for row in _status_document(root, home)["stages"]}


def _assert_kept_whole(root: pathlib.Path, instance: str) -> None:
    assert (root / ".pivot" / "stages" / f"{instance}.lock").is_file(), instance
    assert _outputs(root, instance).exists(), instance
    if instance.startswith("p/pack@"):
        assert f"{instance}=.listing" in _instance_files(root, instance), instance


def test_a_key_that_left_the_listing_loses_its_lock_and_outputs(tmp_path: pathlib.Path) -> None:
    root, home = _project(tmp_path)
    objects = set[str]().union(*(_output_objects(root, instance) for instance in _DROPPED))
    assert _instance_files(root, "p/pack@b") == ["p/pack@b.lock", "p/pack@b=.listing"]
    _write_plan(root, {"a": 1, "c": 3})

    repro = _ok(helpers.run_pivot(root, home, "repro"))

    assert "p/cut: expanded into 2 stages; removed p/cut@b, whose key left the plan" in repro
    assert "p/pack: expanded into 2 stages; removed p/pack@b, whose key left the plan" in repro
    for instance in _DROPPED:
        assert _instance_files(root, instance) == [], instance
        assert not _outputs(root, instance).exists(), instance
    for instance in _KEPT:
        _assert_kept_whole(root, instance)
    files = root / ".pivot" / "cache" / "files"
    assert objects, "the dropped instances recorded outputs"
    assert sorted(o for o in objects if not cache.get_cache_path(files, o).is_file()) == []
    assert _status_rows(root, home) == dict.fromkeys(["p/plan", *_KEPT], "cached")


def test_status_lists_an_orphaned_instance_before_the_run(tmp_path: pathlib.Path) -> None:
    root, home = _dropped_by_the_producer_alone(tmp_path)

    rows = _status_rows(root, home)
    text = _ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    explained = json.loads(
        _stdout(helpers.run_pivot(root, home, "status", "--explain", "--stages-only", "--json"))
    )
    targeted = helpers.run_pivot(root, home, "status", "--stages-only", "--json", "p/cut")
    downstream = helpers.run_pivot(root, home, "status", "--stages-only", "--json", "pack")
    quiet = helpers.run_pivot(root, home, "--quiet", "status", "--stages-only")

    assert rows == {
        **dict.fromkeys(["p/plan", *_KEPT], "cached"),
        **dict.fromkeys(_DROPPED, "orphaned"),
    }, rows
    assert "2 orphaned instances of mapped stages" in text, text
    assert "p/cut@b" in text and f"Orphaned: {_REASON}" in text, text
    assert "the next run that expands 'p/cut' removes its lock and outputs" in text, text
    assert {stage["name"]: stage["status"] for stage in explained["stages"]}["p/pack@b"] == (
        "orphaned"
    ), explained
    assert {row["name"]: row["status"] for row in json.loads(_stdout(targeted))["stages"]} == {
        "p/plan": "cached",
        "p/cut@a": "cached",
        "p/cut@c": "cached",
        "p/cut@b": "orphaned",
    }
    # `pivot repro p/pack` expands p/cut too, so its status lists p/cut's orphan as well
    assert {
        row["name"]: row["status"]
        for row in json.loads(_stdout(downstream))["stages"]
        if row["status"] == "orphaned"
    } == dict.fromkeys(_DROPPED, "orphaned")
    assert quiet.returncode == 1, "an orphaned instance is work the next run does"
    for instance in _DROPPED:
        _assert_kept_whole(root, instance)


def test_dry_run_prints_the_removal_and_removes_nothing(tmp_path: pathlib.Path) -> None:
    root, home = _dropped_by_the_producer_alone(tmp_path)
    before = _snapshot(root)

    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run"))
    as_json = json.loads(_stdout(helpers.run_pivot(root, home, "repro", "--dry-run", "--json")))
    producer_only = _ok(helpers.run_pivot(root, home, "repro", "--dry-run", "p/plan"))
    after = _snapshot(root)

    assert "Would remove:" in dry_run, dry_run
    for instance in _DROPPED:
        assert f"  {instance}: {_REASON}" in dry_run, dry_run
    assert as_json["would_remove"] == dict.fromkeys(_DROPPED, _REASON), as_json
    assert "Would remove" not in producer_only, "a run of the producer alone expands nothing"
    assert after == before, "a dry run changed a file"
    for instance in _DROPPED:
        _assert_kept_whole(root, instance)

    _ok(helpers.run_pivot(root, home, "repro"))
    for instance in _DROPPED:
        assert _instance_files(root, instance) == [], instance
        assert not _outputs(root, instance).exists(), instance


def test_a_producer_that_is_not_current_removes_nothing(tmp_path: pathlib.Path) -> None:
    """Key b already left `p/plan`'s listing, but `p/plan` is stale and fails when it runs: no
    command reads its plan, so b's instances keep every file."""
    root, home = _dropped_by_the_producer_alone(tmp_path)
    _write_plan(root, {"a": 1, "c": -3})

    rows = _status_rows(root, home)
    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run"))
    failed = helpers.run_pivot(root, home, "repro")

    assert rows == {"p/plan": "stale", "p/cut": "not_expanded", "p/pack": "not_expanded"}, rows
    assert "Would remove" not in dry_run, dry_run
    assert failed.returncode == 1, failed.stdout + failed.stderr
    assert "removed" not in failed.stdout + failed.stderr
    for instance in (*_DROPPED, *_KEPT):
        _assert_kept_whole(root, instance)


def test_a_no_commit_run_removes_nothing(tmp_path: pathlib.Path) -> None:
    """A `--no-commit` run commits no lock, so it removes none either; the next committed run
    does."""
    root, home = _dropped_by_the_producer_alone(tmp_path)

    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run", "--no-commit"))
    ran = _ok(helpers.run_pivot(root, home, "repro", "--no-commit"))

    assert "Would remove" not in dry_run, dry_run
    assert "removed" not in ran, ran
    for instance in _DROPPED:
        _assert_kept_whole(root, instance)
    assert _status_rows(root, home)["p/cut@b"] == "orphaned"


def test_an_instance_whose_output_holds_a_tracked_file_is_kept_whole(
    tmp_path: pathlib.Path,
) -> None:
    """A file tracked inside a dropped instance's output is the user's: the run keeps that
    instance whole, says why, and removes the other dropped instances."""
    root, home = _dropped_by_the_producer_alone(tmp_path)
    notes = root / "data" / "p" / "pack@b" / "notes.txt"
    notes.write_text("mine\n")
    _ok(helpers.run_pivot(root, home, "track", "data/p/pack@b/notes.txt"))

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/pack@b', whose key left the plan" in ran, ran
    assert "notes.txt" in ran, ran
    _assert_kept_whole(root, "p/pack@b")
    assert notes.read_text() == "mine\n"
    assert _instance_files(root, "p/cut@b") == []
    assert not _outputs(root, "p/cut@b").exists()
    assert _status_rows(root, home)["p/pack@b"] == "orphaned"


def test_naming_an_orphaned_instance_is_refused_and_removes_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """`p/plan` has no file for key b, so `p/cut@b` names no stage: `status`, `repro --dry-run`
    and `repro` refuse it alike, as any key the producer has no file for."""
    root, home = _dropped_by_the_producer_alone(tmp_path)

    refused = [
        helpers.run_pivot(root, home, *command, "p/cut@b")
        for command in (("status", "--stages-only"), ("repro", "--dry-run"), ("repro",))
    ]

    for ran in refused:
        out = " ".join((ran.stdout + ran.stderr).split())
        assert ran.returncode != 0, out
        assert "Unknown stage(s): p/cut@b" in out, out
    for instance in _DROPPED:
        _assert_kept_whole(root, instance)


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
    root, home = _project(tmp_path, _SPLIT_PIPELINE)
    _write_plan(root, {"a": 1, "c": 3})
    _ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    instance = root / "data" / "p" / "split@b"
    before = {
        str(path.relative_to(root)): path.read_bytes()
        for path in instance.rglob("*")
        if path.is_file()
    }
    notes = instance / "right" / "notes.txt"
    notes.write_text("mine\n")
    _ok(helpers.run_pivot(root, home, "track", "data/p/split@b/right/notes.txt"))
    files = _instance_files(root, "p/split@b")

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/split@b', whose key left the plan" in ran, ran
    assert {name: data for name, data in before.items() if (root / name).is_file()} == before, (
        "the run removed an output of the kept instance"
    )
    assert notes.read_text() == "mine\n"
    assert files == ["p/split@b.lock", "p/split@b=left.listing", "p/split@b=right.listing"]
    assert _instance_files(root, "p/split@b") == files


def test_the_paths_the_lock_records_go_after_the_output_moved(tmp_path: pathlib.Path) -> None:
    """`p/cut` now writes JSON, so its instances' outputs move from `cut@<key>.yaml` to
    `cut@<key>.json`. The dropped `p/cut@b` wrote `cut@b.yaml`, which its lock records: that is
    the file the run removes."""
    root, home = _project(tmp_path)
    (root / "pipeline.py").write_text(
        _PIPELINE.replace(
            "def cut(entry: dict[str, int]) -> dict[str, int]:",
            "def cut(\n    entry: dict[str, int],\n"
            + ") -> Annotated[dict[str, int], loaders.JSON[dict[str, int]]()]:",
        )
    )
    _write_plan(root, {"a": 1, "c": 3})
    assert (root / "data" / "p" / "cut@b.yaml").is_file()

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/cut@b, whose key left the plan" in ran, ran
    assert not (root / "data" / "p" / "cut@b.yaml").exists()
    assert _instance_files(root, "p/cut@b") == []
    assert (root / "data" / "p" / "cut@a.json").is_file()


def test_a_committed_run_removes_what_a_no_commit_run_wrote_for_a_dropped_key(
    tmp_path: pathlib.Path,
) -> None:
    """A `--no-commit` run wrote every instance's outputs and no lock. Once b left the plan,
    the next committed run removes b's outputs and its `nocommit:` records, so the run after it
    has nothing left to remove."""
    root, home = _project(tmp_path, no_commit=True)
    assert _outputs(root, "p/cut@b").is_file() and _instance_files(root, "p/cut@b") == []
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    again = _ok(helpers.run_pivot(root, home, "repro"))

    for instance in _DROPPED:
        assert f"removed {instance}, whose key left the plan" in ran, ran
        assert not _outputs(root, instance).exists(), instance
    assert "removed" not in again, again
    assert _status_rows(root, home) == dict.fromkeys(["p/plan", *_KEPT], "cached")


def _rewrite_no_commit_record(
    state_dir: pathlib.Path, instance: str, update: Mapping[str, object]
) -> None:
    with state.StateDB(state_dir) as state_db:
        record = dict(state_db.get_no_commit_record(instance) or {})
        record.update(update)
        state_db.apply_deferred_writes(
            instance,
            [],
            {"no_commit_record": record},  # pyright: ignore[reportArgumentType] - test fixture
        )


def test_a_no_commit_record_with_path_traversal_keeps_the_instance_and_other_files(
    tmp_path: pathlib.Path,
) -> None:
    """A corrupted record must not redirect orphan cleanup outside the instance's outputs."""
    root, home = _project(tmp_path)
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "--force"))
    sentinel = root / "src" / "keep.txt"
    sentinel.parent.mkdir()
    sentinel.write_text("not an output\n")
    _rewrite_no_commit_record(
        root / ".pivot",
        "p/pack@b",
        {"output_paths": {"p/pack@b": "data/p/pack@b/../../../src"}},
    )
    with state.StateDB(root / ".pivot") as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    assert record is not None
    files = _instance_files(root, "p/pack@b")
    assert files == ["p/pack@b.lock", "p/pack@b=.listing"]
    output = _outputs(root, "p/pack@b")
    contents = {path.name: path.read_bytes() for path in output.iterdir()}
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert sentinel.read_text() == "not an output\n"
    assert "Cannot remove 'p/pack@b', whose key left the plan" in ran, ran
    assert _instance_files(root, "p/pack@b") == files
    assert {path.name: path.read_bytes() for path in output.iterdir()} == contents
    with state.StateDB(root / ".pivot") as state_db:
        assert state_db.get_no_commit_record("p/pack@b") == record
    assert _status_rows(root, home)["p/pack@b"] == "orphaned"


def test_a_changed_template_with_a_no_commit_record_removes_only_the_recorded_path(
    tmp_path: pathlib.Path,
) -> None:
    """The no-commit record proves `cut@b.yaml`; changing `p/cut` to JSON must not make removal
    delete an unproved `cut@b.json`."""
    root, home = _project(tmp_path, no_commit=True)
    user_json = root / "data" / "p" / "cut@b.json"
    user_json.write_text('{"user": true}\n')
    (root / "pipeline.py").write_text(
        _PIPELINE.replace(
            "def cut(entry: dict[str, int]) -> dict[str, int]:",
            "def cut(\n    entry: dict[str, int],\n"
            + ") -> Annotated[dict[str, int], loaders.JSON[dict[str, int]]()]:",
        )
    )
    _write_plan(root, {"a": 1, "c": 3})

    _ok(helpers.run_pivot(root, home, "repro"))

    assert not (root / "data" / "p" / "cut@b.yaml").exists()
    assert user_json.read_text() == '{"user": true}\n'


def test_a_dropped_key_loses_both_committed_and_no_commit_output_paths(
    tmp_path: pathlib.Path,
) -> None:
    """The lock records YAML and a later no-commit run records JSON for the same output.
    Removing the key must remove both recorded files, not just the latest path."""
    root, home = _project(tmp_path)
    (root / "pipeline.py").write_text(
        _PIPELINE.replace(
            "def cut(entry: dict[str, int]) -> dict[str, int]:",
            "def cut(\n    entry: dict[str, int],\n"
            + ") -> Annotated[dict[str, int], loaders.JSON[dict[str, int]]()]:",
        )
    )
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    old_path = root / "data" / "p" / "cut@b.yaml"
    new_path = root / "data" / "p" / "cut@b.json"
    assert old_path.is_file() and new_path.is_file()
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/cut@b, whose key left the plan" in ran, ran
    assert not old_path.exists(), "the committed output survived removal of its instance"
    assert not new_path.exists(), "the no-commit output survived removal of its instance"
    assert _instance_files(root, "p/cut@b") == []


def test_a_legacy_no_commit_record_without_paths_is_reported_and_kept(
    tmp_path: pathlib.Path,
) -> None:
    """A record from an older run has no paths, so the run cannot prove which current path it
    owns. It warns, keeps the record and output, and status keeps reporting the orphan."""
    root, home = _project(tmp_path, no_commit=True)
    _rewrite_no_commit_record(root / ".pivot", "p/cut@b", {"output_paths": None})
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/cut@b', whose key left the plan" in ran, ran
    assert "without paths" in ran, ran
    assert _outputs(root, "p/cut@b").is_file()
    assert _status_rows(root, home)["p/cut@b"] == "orphaned"


def test_a_refused_incremental_run_promises_no_removal(tmp_path: pathlib.Path) -> None:
    """A run that refuses an incremental stage before expansion never removes an orphan, so
    status and dry-run list none."""
    root, home = _dropped_by_the_producer_alone(tmp_path)
    (root / "pipeline.py").write_text(
        _PIPELINE.replace(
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

    rows = _status_rows(root, home)
    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run"))

    assert "orphaned" not in rows.values(), rows
    assert "Would remove" not in dry_run, dry_run


def test_a_no_commit_record_in_the_old_state_directory_is_removed_from_it(
    tmp_path: pathlib.Path,
) -> None:
    """After `core.state_dir` moves, the no-commit record stays readable in `.pivot`. The run
    finds it and clears it from that database."""
    root, home = _project(tmp_path, no_commit=True)
    _ok(helpers.run_pivot(root, home, "config", "set", "core.state_dir", "state"))
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/cut@b, whose key left the plan" in ran, ran
    with state.StateDB(root / ".pivot") as state_db:
        assert state_db.get_no_commit_record("p/cut@b") is None


# =============================================================================
# A stage that is no longer mapped
# =============================================================================

_MAPPED = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": 1}


@stage
def pack(
    entry: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"entry.yaml": entry}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    count(pipeline.map(planned))
    pack(pipeline.map(planned))
"""

_OLD_COUNTS = ("p/count@a", "p/count@b", "p/count@c")
_PACKS = ("p/pack@a", "p/pack@b", "p/pack@c")
_UNMAPPED_REASON = "'p/count' is no longer mapped"


def _unmap_count() -> str:
    """`_MAPPED` with `p/count` reading the whole directory under the same name."""
    return _MAPPED.replace(
        'def count(entry: dict[str, int]) -> dict[str, int]:\n    return {"count": 1}',
        "def count(files: dict[str, dict[str, int]]) -> dict[str, int]:\n"
        + '    return {"count": len(files)}',
    ).replace("    count(pipeline.map(planned))\n", "    count(planned)\n")


def _unmap_pack() -> str:
    """`_MAPPED` with `p/pack` copying the whole directory under the same name."""
    return (
        _MAPPED.replace(
            "def pack(\n    entry: dict[str, int],\n",
            "def pack(\n    files: dict[str, dict[str, int]],\n",
        )
        .replace(
            '    return {"entry.yaml": entry}',
            "    return files",
        )
        .replace("    pack(pipeline.map(planned))\n", "    pack(planned)\n")
    )


def _count_output(root: pathlib.Path, instance: str) -> pathlib.Path:
    return root / "data" / f"{instance}.yaml"


def _assert_old_count_kept(root: pathlib.Path, instance: str) -> None:
    assert (root / ".pivot" / "stages" / f"{instance}.lock").is_file(), instance
    assert yaml.safe_load(_count_output(root, instance).read_text()) == {"count": 1}, instance


def _events(proc: subprocess.CompletedProcess[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in _stdout(proc).splitlines() if line.startswith("{")]


def _removals(out: str) -> list[str]:
    """Each line of a run's output that names instances the run removed."""
    return [line for line in out.splitlines() if "; removed " in line]


def _lock_writes(root: pathlib.Path, instances: tuple[str, ...]) -> dict[str, int]:
    """When each instance's lock was last written: a removed instance that the run cache then
    restores has every file back, but a new lock."""
    stages = root / ".pivot" / "stages"
    return {name: (stages / f"{name}.lock").stat().st_mtime_ns for name in instances}


def test_a_stage_no_longer_mapped_loses_its_old_instances_in_the_next_run(
    tmp_path: pathlib.Path,
) -> None:
    """`p/count` was mapped over `p/plan`'s three files and now, under the same name, reads the
    whole directory. The next run removes the three instances' locks and outputs, says so, and
    writes the one count; `p/pack`, still mapped over the same keys, keeps its instances."""
    root, home = _project(tmp_path, _MAPPED)
    objects = set[str]().union(*(_output_objects(root, instance) for instance in _OLD_COUNTS))
    packs = _lock_writes(root, _PACKS)
    (root / "pipeline.py").write_text(_unmap_count())

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert _removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], ran
    for instance in _OLD_COUNTS:
        assert _instance_files(root, instance) == [], instance
        assert not _count_output(root, instance).exists(), instance
    assert yaml.safe_load((root / "data" / "p" / "count.yaml").read_text()) == {"count": 3}
    for instance in _PACKS:
        _assert_kept_whole(root, instance)
    assert _lock_writes(root, _PACKS) == packs, "the run removed p/pack's instances"
    files = root / ".pivot" / "cache" / "files"
    assert objects, "the old instances recorded outputs"
    assert sorted(o for o in objects if not cache.get_cache_path(files, o).is_file()) == []
    assert _status_rows(root, home) == dict.fromkeys(["p/plan", "p/count", *_PACKS], "cached")
    status = _ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    assert "orphaned" not in status, status


def test_status_and_dry_run_name_the_old_instances_and_remove_nothing(
    tmp_path: pathlib.Path,
) -> None:
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(_unmap_count())
    before = _snapshot(root)

    rows = _status_rows(root, home)
    text = _ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run"))
    as_json = json.loads(_stdout(helpers.run_pivot(root, home, "repro", "--dry-run", "--json")))
    producer_only = _ok(helpers.run_pivot(root, home, "repro", "--dry-run", "p/plan"))
    targeted = helpers.run_pivot(root, home, "status", "--stages-only", "--json", "p/plan")

    assert rows == {
        "p/plan": "cached",
        "p/count": "stale",
        **dict.fromkeys(_PACKS, "cached"),
        **dict.fromkeys(_OLD_COUNTS, "orphaned"),
    }, rows
    assert "3 orphaned instances" in text, text
    assert f"Orphaned: {_UNMAPPED_REASON}; the next run of 'p/count' removes its lock" in text
    assert "orphaned lock or listing" not in text, "an old instance is no removed stage's"
    assert "Would remove:" in dry_run, dry_run
    for instance in _OLD_COUNTS:
        assert f"  {instance}: {_UNMAPPED_REASON}" in dry_run, dry_run
    assert as_json["would_remove"] == dict.fromkeys(_OLD_COUNTS, _UNMAPPED_REASON), as_json
    assert "Would remove" not in producer_only, "a run of the producer alone runs no p/count"
    assert "orphaned" not in {row["status"] for row in json.loads(_stdout(targeted))["stages"]}
    assert _snapshot(root) == before, "status or a dry run changed a file"


def test_a_no_commit_run_keeps_the_old_instances_and_the_next_run_names_them(
    tmp_path: pathlib.Path,
) -> None:
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(_unmap_count())

    dry_run = _ok(helpers.run_pivot(root, home, "repro", "--dry-run", "--no-commit"))
    ran = _ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    for instance in _OLD_COUNTS:
        _assert_old_count_kept(root, instance)
    rows = _status_rows(root, home)
    events = _events(helpers.run_pivot(root, home, "repro", "--json"))

    assert "Would remove" not in dry_run, dry_run
    assert "removed" not in ran, ran
    assert {name: rows[name] for name in _OLD_COUNTS} == dict.fromkeys(_OLD_COUNTS, "orphaned")
    assert events[0] == {"type": "schema_version", "version": 4}, events
    assert [event for event in events if event["type"] == "instances_removed"] == [
        {"type": "instances_removed", "stage": "p/count", "removed": list(_OLD_COUNTS)}
    ], events
    for instance in _OLD_COUNTS:
        assert not _count_output(root, instance).exists(), instance


def test_old_instances_a_no_commit_run_wrote_go_with_their_records(
    tmp_path: pathlib.Path,
) -> None:
    """A `--no-commit` run of the mapped `p/count` wrote outputs and `nocommit:` records, no
    lock. The first committed run after it became unmapped removes both."""
    root, home = _project(tmp_path, _MAPPED, no_commit=True)
    assert _instance_files(root, "p/count@b") == [] and _count_output(root, "p/count@b").is_file()
    (root / "pipeline.py").write_text(_unmap_count())

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert _removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], ran
    with state.StateDB(root / ".pivot") as state_db:
        for instance in _OLD_COUNTS:
            assert not _count_output(root, instance).exists(), instance
            assert state_db.get_no_commit_record(instance) is None, instance


def test_a_registered_variant_beside_the_unmapped_stage_is_kept(tmp_path: pathlib.Path) -> None:
    """`p/count@x`, a variant of the unmapped `p/count`, has the name an instance would have, but
    the pipeline registers it: the run that removes the old instances keeps its lock and
    output."""
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(
        _unmap_count().replace(
            "    count(planned)\n",
            '    count(planned)\n    with pipeline.variant("x"):\n        count(planned)\n',
        )
    )
    _ok(helpers.run_pivot(root, home, "repro", "p/count@x"))
    variant = yaml.safe_load(_count_output(root, "p/count@x").read_text())
    assert variant == {"count": 3}, variant
    written = _lock_writes(root, ("p/count@x",))

    rows = _status_rows(root, home)
    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert rows["p/count@x"] == "cached", rows
    assert {name for name, status in rows.items() if status == "orphaned"} == set(_OLD_COUNTS)
    assert _removals(ran) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], ran
    assert _lock_writes(root, ("p/count@x",)) == written, "the run removed p/count@x"
    assert yaml.safe_load(_count_output(root, "p/count@x").read_text()) == variant


def test_a_registered_variant_with_an_old_instances_name_is_not_removed(
    tmp_path: pathlib.Path,
) -> None:
    """The pipeline registers variant `p/count@b` beside the unmapped `p/count`, before it ever
    ran: the lock of that name is still the old instance's, and names `p/count`. The stage is
    registered, so the run removes the other old instances, not it, and the variant runs."""
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(
        _unmap_count().replace(
            "    count(planned)\n",
            '    count(planned)\n    with pipeline.variant("b"):\n        count(planned)\n',
        )
    )
    assert "instance_of: p/count\n" in (root / ".pivot/stages/p/count@b.lock").read_text()

    rows = _status_rows(root, home)
    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert {name for name, status in rows.items() if status == "orphaned"} == {
        "p/count@a",
        "p/count@c",
    }, rows
    assert _removals(ran) == ["p/count: no longer mapped; removed p/count@a, p/count@c"], ran
    assert yaml.safe_load(_count_output(root, "p/count@b").read_text()) == {"count": 3}
    assert "instance_of" not in (root / ".pivot/stages/p/count@b.lock").read_text()


def test_a_tracked_file_in_an_old_instance_keeps_that_instance_whole(
    tmp_path: pathlib.Path,
) -> None:
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(_unmap_pack())
    notes = _outputs(root, "p/pack@b") / "notes.txt"
    notes.write_text("mine\n")
    _ok(helpers.run_pivot(root, home, "track", "data/p/pack@b/notes.txt"))
    files = _instance_files(root, "p/pack@b")

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "Cannot remove 'p/pack@b', an instance of 'p/pack', which is no longer mapped" in ran
    assert "notes.txt" in ran, ran
    assert _removals(ran) == ["p/pack: no longer mapped; removed p/pack@a, p/pack@c"], ran
    _assert_kept_whole(root, "p/pack@b")
    assert notes.read_text() == "mine\n"
    assert _instance_files(root, "p/pack@b") == files
    for instance in ("p/pack@a", "p/pack@c"):
        assert _instance_files(root, instance) == [], instance
        assert not _outputs(root, instance).exists(), instance
    assert _status_rows(root, home)["p/pack@b"] == "orphaned"


def test_an_instance_lock_recording_another_path_is_listed_and_kept_with_a_warning(
    tmp_path: pathlib.Path,
) -> None:
    """`p/count@b`'s lock names `p/count` in `instance_of`, so it is an old instance of it, but
    it records an output path no instance of `p/count` writes: `pivot status` lists it with the
    others, and the run that removes them refuses it, saying why, and keeps its files."""
    root, home = _project(tmp_path, _MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "count@b.lock"
    assert "instance_of: p/count\n" in lock_path.read_text()
    lock_path.write_text(
        lock_path.read_text().replace("path: data/p/count@b.yaml", "path: data/p/other.yaml")
    )
    (root / "pipeline.py").write_text(_unmap_count())

    rows = _status_rows(root, home)
    text = _ok(helpers.run_pivot(root, home, "status", "--stages-only"))
    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert {name for name, status in rows.items() if status == "orphaned"} == set(_OLD_COUNTS)
    assert "3 orphaned instances" in text, text
    assert "orphaned lock or listing" not in text, text
    assert (
        "Cannot remove 'p/count@b', an instance of 'p/count', which is no longer mapped: its "
        + "record has the output path 'data/p/other.yaml', which no output of it can have"
    ) in ran, ran
    assert _removals(ran) == ["p/count: no longer mapped; removed p/count@a, p/count@c"], ran
    _assert_old_count_kept(root, "p/count@b")


@pytest.mark.parametrize(
    "pipeline",
    [
        pytest.param(_MAPPED.replace("    count(pipeline.map(planned))\n", ""), id="deleted"),
        pytest.param(
            _unmap_count()
            .replace("def count(files", "def count_files(files")
            .replace("    count(planned)\n", "    count_files(planned)\n"),
            id="renamed",
        ),
    ],
)
def test_a_deleted_or_renamed_mapped_stage_keeps_its_files(
    tmp_path: pathlib.Path, pipeline: str
) -> None:
    """No stage of the pipeline has the name `p/count`, so its instances' files are a removed
    stage's: they stay, and `pivot status` reports them as it reports any removed stage's."""
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(pipeline)

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    text = _ok(helpers.run_pivot(root, home, "status", "--stages-only"))

    assert _removals(ran) == [], ran
    for instance in _OLD_COUNTS:
        _assert_old_count_kept(root, instance)
    assert "3 orphaned lock or listing files from renamed/removed stages" in text, text
    assert "orphaned instance" not in text, text


def test_status_of_the_producer_alone_reports_the_old_instances_as_removed_stage_files(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot repro p/plan` runs no `p/count`, so it removes none of its old instances, and
    `pivot status p/plan` lists none as orphaned: it reports their locks as removed stages'
    files instead, so neither report hides them."""
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(_unmap_count())

    targeted = _status_document(root, home, "p/plan")

    assert "orphaned" not in {row["status"] for row in targeted["stages"]}, targeted
    assert _removed_stage_report(3) in targeted.get("suggestions", []), targeted


def test_status_of_the_producer_alone_reports_dropped_keys_as_removed_stage_files(
    tmp_path: pathlib.Path,
) -> None:
    """A target that expands no mapped stage must not hide a dropped key from both reports."""
    root, home = _dropped_by_the_producer_alone(tmp_path)

    targeted = _status_document(root, home, "p/plan")

    assert "orphaned" not in {row["status"] for row in targeted["stages"]}, targeted
    assert _removed_stage_report(3) in targeted.get("suggestions", []), targeted


# =============================================================================
# Recorded membership: only a lock or record naming a mapped stage is its instance
# =============================================================================


def _removed_stage_report(count: int) -> str:
    """`pivot status`'s suggestion for ``count`` lock and listing files of removed stages."""
    files = "file" if count == 1 else "files"
    return (
        f"{count} orphaned lock or listing {files} from renamed/removed stages. "
        + "Old outputs may still exist on disk."
    )


def _kept_bytes(root: pathlib.Path, instances: tuple[str, ...]) -> dict[str, bytes]:
    """Every file ``instances`` keep, beside their locks and in their outputs, with its bytes."""
    found = dict[str, bytes]()
    for instance in instances:
        for top in (root / ".pivot" / "stages", root / "data"):
            for match in top.glob(f"{instance}*"):
                files = [match] if match.is_file() else list(match.rglob("*"))
                found.update(
                    (str(path.relative_to(root)), path.read_bytes())
                    for path in files
                    if path.is_file()
                )
    assert found, instances
    return found


def _strip_instance_of(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Remove `instance_of` from every lock, leaving the lock a pivot that does not record it
    writes (`main` before this field); return each lock's bytes after."""
    stripped = dict[pathlib.Path, bytes]()
    for path in sorted((root / ".pivot" / "stages").rglob("*.lock")):
        written = path.read_text()
        lines = written.splitlines(keepends=True)
        path.write_text("".join(line for line in lines if not line.startswith("instance_of:")))
        stripped[path] = path.read_bytes()
        assert b"instance_of" not in stripped[path], path
        assert yaml.safe_load(stripped[path]) == {
            key: value for key, value in yaml.safe_load(written).items() if key != "instance_of"
        }, path
    assert stripped, "the project wrote locks"
    return stripped


def _completed(events: list[dict[str, object]]) -> dict[object, tuple[object, object]]:
    """Each stage a `--json` run completed, with its status and reason."""
    return {
        event["stage"]: (event["status"], event["reason"])
        for event in events
        if event["type"] == "stage_complete"
    }


def _run_cache_rows(root: pathlib.Path) -> list[tuple[str, bytes]]:
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        return state_db.list_run_cache_rows()


_LEFTOVER_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pack(entry: dict[str, int]) -> dict[str, int]:
    return {"packed": sum(entry.values())}


with Pipeline("p") as pipeline:
    entries = pipeline.input("plan.yaml", t=dict[str, int])
    planned = plan(entries)
    CALLS
"""


@pytest.mark.parametrize(
    ("calls", "leftover", "report"),
    [
        pytest.param(
            'with pipeline.variant("b"):\n        pack(entries)',
            "p/pack@b",
            "1 orphaned lock or listing file from renamed/removed stages. "
            + "Old outputs may still exist on disk.",
            id="variant",
        ),
        pytest.param(
            "pack(entries)\n    pack(entries)",
            "p/pack@1",
            "2 orphaned lock or listing files from renamed/removed stages. "
            + "Old outputs may still exist on disk.",
            id="second-call",
        ),
    ],
)
def test_a_removed_stage_named_like_an_instance_keeps_its_lock_and_outputs(
    tmp_path: pathlib.Path, calls: str, leftover: str, report: str
) -> None:
    """One edit removes stage ``leftover`` (variant `p/pack@b`, or `p/pack@1`, pack's second
    call) and maps `p/pack` over a plan that never held its key. ``leftover`` was never an
    instance of `p/pack`: as any removed stage, it keeps its lock and outputs and `pivot status`
    reports its lock as a removed stage's. An instance whose key leaves the plan later goes."""
    root, home = _project(
        tmp_path, _LEFTOVER_PIPELINE.replace("CALLS", calls), plan={"a": 1, "c": 3}
    )
    kept = [root / ".pivot" / "stages" / f"{leftover}.lock", root / "data" / f"{leftover}.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(
        _LEFTOVER_PIPELINE.replace("CALLS", "pack(pipeline.map(planned))")
    )

    edited = _status_document(root, home)
    ran = _ok(helpers.run_pivot(root, home, "repro"))
    after = _status_document(root, home)

    assert f"removed {leftover}" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    for document in (edited, after):
        assert leftover not in {row["name"] for row in document["stages"]}, document
        assert report in document["suggestions"], document

    _write_plan(root, {"a": 1})
    dropped = _ok(helpers.run_pivot(root, home, "repro"))

    assert "p/pack: expanded into 1 stage; removed p/pack@c, whose key left the plan" in dropped
    assert not (root / ".pivot" / "stages" / "p" / "pack@c.lock").exists()
    assert not (root / "data" / "p" / "pack@c.yaml").exists()
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before


def test_a_lock_without_instance_of_whose_key_left_is_kept_and_reported(
    tmp_path: pathlib.Path,
) -> None:
    """A lock written before locks recorded `instance_of` names no mapped stage. Once its key
    has left the plan, nothing proves it an instance: it stays, with its outputs, and `pivot
    status` reports it as a removed stage's file (p/cut@b's lock, p/pack@b's lock and
    listing)."""
    root, home = _project(tmp_path)
    _strip_instance_of(root)
    before = _kept_bytes(root, _DROPPED)
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    document = _status_document(root, home)

    assert "removed" not in ran, ran
    assert _kept_bytes(root, _DROPPED) == before
    assert {row["name"]: row["status"] for row in document["stages"]} == dict.fromkeys(
        ["p/plan", *_KEPT], "cached"
    ), document
    assert _removed_stage_report(3) in document.get("suggestions", []), document


def test_count_locks_without_instance_of_stay_beside_the_unmapped_count(
    tmp_path: pathlib.Path,
) -> None:
    """The 0.11.3 silent-map shape: `p/count@a`, `@b` and `@c` hold `count: 1` and locks that
    name no mapped stage. Once `p/count` reads the whole directory, the run writes `count: 3`
    beside them and removes none, and `pivot status` reports their locks as removed stages'."""
    root, home = _project(tmp_path, _MAPPED)
    _strip_instance_of(root)
    (root / "pipeline.py").write_text(_unmap_count())

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    text = _ok(helpers.run_pivot(root, home, "status", "--stages-only"))

    assert _removals(ran) == [], ran
    for instance in _OLD_COUNTS:
        _assert_old_count_kept(root, instance)
    assert yaml.safe_load((root / "data" / "p" / "count.yaml").read_text()) == {"count": 3}
    assert "3 orphaned lock or listing files from renamed/removed stages" in text, text
    assert "orphaned instance" not in text, text


_VARIANTS = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": len(entry)}


with Pipeline("p") as pipeline:
    entries = pipeline.input("plan.yaml", t=dict[str, int])
    planned = plan(entries)
    CALLS
"""


@pytest.mark.parametrize(
    ("calls", "kept"),
    [
        pytest.param("count(pipeline.map(planned))", ("p/count@b",), id="mapped"),
        pytest.param("count(entries)", _OLD_COUNTS, id="unmapped"),
    ],
)
def test_variants_named_after_a_directorys_files_keep_their_outputs(
    tmp_path: pathlib.Path, calls: str, kept: tuple[str, ...]
) -> None:
    """A loop of variants named after the plan's files (`p/count@a`, `@b`, `@c`) is replaced by
    a stage of that name, mapped over a plan without `b`, or unmapped. No variant's lock names a
    mapped stage, so each variant no instance takes the place of keeps its lock and output, and
    `pivot status` reports its lock as a removed stage's."""
    loop = 'for key in ("a", "b", "c"):\n        with pipeline.variant(key):\n            '
    root, home = _project(tmp_path, _VARIANTS.replace("CALLS", f"{loop}count(entries)"))
    before = _kept_bytes(root, kept)
    (root / "pipeline.py").write_text(_VARIANTS.replace("CALLS", calls))
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    document = _status_document(root, home)

    assert "removed p/count@" not in ran, ran
    assert _kept_bytes(root, kept) == before
    assert set(kept).isdisjoint(row["name"] for row in document["stages"]), document
    assert _removed_stage_report(len(kept)) in document.get("suggestions", []), document


_CHAIN = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pack(entry: dict[str, int]) -> dict[str, int]:
    return {"packed": entry["value"]}


@stage
def tally(packed: dict[str, int]) -> dict[str, int]:
    return {"tally": packed["packed"] + 1}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    tally(pack(pipeline.map(planned)))
"""


def _upgraded(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, dict[pathlib.Path, bytes]]:
    """A project `main` built: `p/pack` mapped over keys a and c, `p/tally` over its instances,
    every lock without `instance_of` (``_strip_instance_of``, whose bytes it returns)."""
    root, home = _project(tmp_path, _CHAIN, plan={"a": 1, "c": 3})
    return root, home, _strip_instance_of(root)


def test_a_planned_instance_whose_lock_lacks_instance_of_gets_it_and_still_skips(
    tmp_path: pathlib.Path,
) -> None:
    """The first run after the upgrade, with no edit, skips every stage and adds
    `instance_of: <mapped stage>` to each instance's lock, and nothing else: no other byte of a
    lock, no generation (`p/tally@a` still skips on it) and no run-cache row. A key that leaves
    the plan afterwards goes, as for any lock with the field."""
    root, home, stripped = _upgraded(tmp_path)
    rows = _run_cache_rows(root)

    completed = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))

    assert {stage: status for stage, (status, _) in completed.items()} == dict.fromkeys(
        ["p/plan", "p/pack@a", "p/pack@c", "p/tally@a", "p/tally@c"], "cached"
    ), completed
    assert completed["p/tally@a"] == ("cached", "unchanged (generation)"), completed
    for path, before in stripped.items():
        name = path.relative_to(root / ".pivot" / "stages").as_posix().removesuffix(".lock")
        template, at, _ = name.rpartition("@")
        field = f"instance_of: {template}\n" if at else ""
        assert field in path.read_text(), path
        assert path.read_text().replace(field, "", 1).encode() == before, path
    assert _run_cache_rows(root) == rows

    _write_plan(root, {"a": 1})
    dropped = _ok(helpers.run_pivot(root, home, "repro"))

    assert "p/pack: expanded into 1 stage; removed p/pack@c, whose key left the plan" in dropped
    assert _instance_files(root, "p/pack@c") == []


def test_a_no_commit_run_of_an_upgraded_project_changes_no_lock(tmp_path: pathlib.Path) -> None:
    """A `--no-commit` run writes no lock, so it adds no `instance_of` to one either."""
    root, home, stripped = _upgraded(tmp_path)
    digests = {path: hashlib.sha256(data).hexdigest() for path, data in stripped.items()}

    completed = _completed(_events(helpers.run_pivot(root, home, "repro", "--no-commit", "--json")))

    assert completed["p/pack@a"][0] == "cached", completed
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in stripped} == digests


def test_commit_and_a_run_cache_restore_write_instance_of(tmp_path: pathlib.Path) -> None:
    """`pivot commit` of what a `--no-commit` run wrote, and a run-cache restore, each write an
    instance's lock, which names its mapped stage, so the run after `p/pack` is no longer mapped
    removes those instances too."""
    root, home = _project(tmp_path, _MAPPED)
    locks = {name: root / ".pivot" / "stages" / f"{name}.lock" for name in _PACKS}
    for instance in ("p/pack@a", "p/pack@c"):
        locks[instance].unlink()
        shutil.rmtree(_outputs(root, instance))

    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@a"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@a")
    _ok(helpers.run_pivot(root, home, "commit", "p/pack@a"))
    restored = _completed(_events(helpers.run_pivot(root, home, "repro", "--json", "p/pack@c")))

    assert record is not None and "instance_of" in record, record
    assert record["instance_of"] == "p/pack", record
    assert restored["p/pack@c"] == ("cached", "unchanged (run cache)"), restored
    for instance in ("p/pack@a", "p/pack@c"):
        assert "instance_of: p/pack\n" in locks[instance].read_text(), instance

    (root / "pipeline.py").write_text(_unmap_pack())
    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert _removals(ran) == ["p/pack: no longer mapped; removed p/pack@a, p/pack@b, p/pack@c"], ran


def test_gc_reads_a_lock_that_records_instance_of(tmp_path: pathlib.Path) -> None:
    root, home = _project(tmp_path, _MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "count@a.lock"
    assert "instance_of: p/count\n" in lock_path.read_text()

    collected = helpers.run_pivot(root, home, "gc", "--dry-run")

    assert collected.returncode == 0, collected.stdout + collected.stderr


@pytest.mark.skipif(not os.environ.get("CI"), reason="installs pivot 0.11.4 from PyPI; runs in CI")
def test_pivot_0_11_4_gc_refuses_a_lock_that_records_instance_of(tmp_path: pathlib.Path) -> None:
    """The stated cost of the field: a pivot that does not know `instance_of` refuses such a
    lock in `pivot gc`, so every machine of a project upgrades together."""
    released = helpers.venv_pivot(tmp_path / "venv", "pivot==0.11.4")
    root, home = _project(tmp_path, _MAPPED)

    refused = helpers.run_cli(root, home, released, "gc", "--dry-run")

    out = refused.stdout + refused.stderr
    assert refused.returncode != 0, out
    assert "instance_of" in out, out


def test_a_variant_whose_no_commit_record_replaced_an_instances_keeps_its_outputs(
    tmp_path: pathlib.Path,
) -> None:
    """`p/pack@b` ran under `--no-commit` as an instance of the mapped `p/pack`, so its
    `nocommit:` record names `p/pack`. Then `p/pack` is unmapped and a variant `p/pack@b` runs
    under `--no-commit`: its record replaces the run's keys, `instance_of` among them. Once the
    variant is deleted, its outputs are a removed stage's: the next run keeps them, and removes
    the old instances `p/pack@a` and `@c`, whose records still name `p/pack`."""
    root, home = _project(tmp_path, _MAPPED, no_commit=True)
    (root / "pipeline.py").write_text(
        _unmap_pack().replace(
            "    pack(planned)\n",
            '    pack(planned)\n    with pipeline.variant("b"):\n        pack(planned)\n',
        )
    )
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    before = _kept_bytes(root, ("p/pack@b",))
    (root / "pipeline.py").write_text(_unmap_pack())

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert record is not None and "instance_of" not in record, record
    assert sorted(before) == [f"data/p/pack@b/{key}.yaml" for key in "abc"], before
    assert _removals(ran) == ["p/pack: no longer mapped; removed p/pack@a, p/pack@c"], ran
    assert _kept_bytes(root, ("p/pack@b",)) == before


def test_a_variant_record_that_disagrees_with_an_instances_lock_keeps_its_files(
    tmp_path: pathlib.Path,
) -> None:
    """A variant's uncommitted run names no mapped stage, its predecessor's lock names `p/pack`:
    they disagree, so nothing proves these files an instance's."""
    root, home = _project(tmp_path, _MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    old_lock = lock_path.read_bytes()
    (root / "pipeline.py").write_text(
        _unmap_pack().replace(
            "    pack(planned)\n",
            '    pack(planned)\n    with pipeline.variant("b"):\n        pack(planned)\n',
        )
    )
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    assert record is not None and "instance_of" not in record, record
    assert lock_path.read_bytes() == old_lock
    before = _kept_bytes(root, ("p/pack@b",))
    (root / "pipeline.py").write_text(_unmap_pack())

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert _removals(ran) == ["p/pack: no longer mapped; removed p/pack@a, p/pack@c"], ran
    assert _kept_bytes(root, ("p/pack@b",)) == before
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        assert state_db.get_no_commit_record("p/pack@b") == record
    assert any(
        "renamed/removed stages" in item for item in _status_document(root, home)["suggestions"]
    )


@pytest.mark.parametrize("command", ["repro", "commit"])
def test_committing_a_replacement_variant_clears_its_predecessors_membership(
    tmp_path: pathlib.Path, command: str
) -> None:
    """Both commit paths replace the instance's lock and clear the newer run's record."""
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(
        _unmap_pack().replace(
            "    pack(planned)\n",
            '    pack(planned)\n    with pipeline.variant("b"):\n        pack(planned)\n',
        )
    )
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    _ok(helpers.run_pivot(root, home, command, "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        assert state_db.get_no_commit_record("p/pack@b") is None
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    assert "instance_of" not in lock_path.read_text()
    before = _kept_bytes(root, ("p/pack@b",))
    (root / "pipeline.py").write_text(_unmap_pack())

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert _removals(ran) == ["p/pack: no longer mapped; removed p/pack@a, p/pack@c"], ran
    assert _kept_bytes(root, ("p/pack@b",)) == before


_ONE_FILE_OR_ALL = _LEFTOVER_PIPELINE.replace(
    'return {"packed": sum(entry.values())}', 'return {"n": len(entry)}'
)
"""`pack` takes one key's file (an instance, or a variant reading that file) or the whole
directory (unmapped), and writes how many entries it got."""

_VARIANT_LOOP = (
    'for key in ("a", "b", "c"):\n'
    + "        with pipeline.variant(key):\n"
    + '            pack(planned[f"{key}.yaml"])'
)


@pytest.mark.parametrize(
    ("plan", "skip"),
    [
        pytest.param({"a": 1, "b": 2, "c": 3}, "unchanged (generation)", id="generation"),
        pytest.param({"a": 5, "b": 2, "c": 3}, "unchanged", id="lock-comparison"),
    ],
)
def test_a_deleted_variant_that_skipped_on_an_instances_lock_keeps_its_files(
    tmp_path: pathlib.Path, plan: Mapping[str, int], skip: str
) -> None:
    """`pack` was mapped over keys a, b and c. A loop of variants reading the same files then
    replaced the map (the shape the docs teach before `pipeline.map`), and each variant skipped
    on the lock its instance left. Once variant `p/pack@b` is deleted and `pack` is mapped again
    over a plan without b, `p/pack@b` is a deleted variant: its lock and output stay and `pivot
    status` reports them. The lock it skipped on must not keep naming `p/pack`."""
    mapped = _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = _project(tmp_path, mapped)
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", _VARIANT_LOOP))
    _write_plan(root, plan)
    variants = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))
    assert variants["p/pack@b"] == ("cached", skip), variants
    kept = [root / ".pivot" / "stages" / "p" / "pack@b.lock", root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(mapped)
    _write_plan(root, {key: value for key, value in plan.items() if key != "b"})

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    after = _status_document(root, home)

    assert "removed p/pack@b" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert _removed_stage_report(1) in after.get("suggestions", []), after


def test_a_deleted_variant_beside_the_unmapped_stage_that_skipped_on_an_instances_lock(
    tmp_path: pathlib.Path,
) -> None:
    """`pack` was mapped over keys a, b and c; then `pack` reads the whole directory under the
    same name, beside a variant `p/pack@b` reading key b's file, which skips on the lock instance
    `p/pack@b` left. Once the variant is deleted, its files are a deleted variant's: the next run
    keeps them and `pivot status` reports them."""
    root, home = _project(
        tmp_path, _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    )
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(planned["b.yaml"])'
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", beside))
    variant = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))
    assert variant["p/pack@b"] == ("cached", "unchanged (generation)"), variant
    kept = [root / ".pivot" / "stages" / "p" / "pack@b.lock", root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", "pack(planned)"))

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    after = _status_document(root, home)

    assert _removals(ran) == [], ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert _removed_stage_report(1) in after.get("suggestions", []), after


def test_status_of_an_upgraded_project_with_a_stale_producer_reports_no_removed_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A project a pivot before `instance_of` built (``_strip_instance_of``), whose producer is
    stale after an input edit: the mapped stages do not expand in `pivot status`, so no plan is
    known for their instances, exactly as for locks that name the mapped stage. Status must not
    report the live instances' locks and listings as files of renamed or removed stages (main
    reports none); the run that expands the mapped stage decides which stay."""
    root, home = _project(tmp_path, _MAPPED)
    _strip_instance_of(root)
    _write_plan(root, {"a": 5, "b": 2, "c": 3})

    document = _status_document(root, home)

    assert {row["name"]: row["status"] for row in document["stages"]}["p/plan"] == "stale"
    assert not any("renamed/removed" in line for line in document.get("suggestions", [])), document


_OFFSET_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, directory, loaders, stage


class PackParams(StageParams):
    offset: int = 0


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pack(entry: dict[str, int], params: PackParams) -> dict[str, int]:
    return {"packed": 10 * len(entry) + params.offset}


with Pipeline("p") as pipeline:
    entries = pipeline.input("plan.yaml", t=dict[str, int])
    planned = plan(entries)
    CALLS
"""
"""`pack` over one key's file or over the whole directory, with an ``offset`` only the variant
below gives it, so that variant's output is in no cache object."""

_MAPPED_PACK = "pack(pipeline.map(planned), params=PackParams())"
_UNMAPPED_PACK = "pack(planned, params=PackParams())"
_VARIANT_BESIDE = (
    _UNMAPPED_PACK
    + '\n    with pipeline.variant("b"):\n'
    + '        pack(planned["b.yaml"], params=PackParams(offset=100))'
)
"""`p/pack` reading the whole directory, beside a variant `p/pack@b` reading key b's file: the
name an instance of the mapped `p/pack` left behind, which only an unmapped `p/pack` allows."""


def _cached_bytes(root: pathlib.Path) -> set[bytes]:
    """The content of every object in the project's cache: what a removal could be undone
    from."""
    return {
        path.read_bytes()
        for path in (root / ".pivot" / "cache" / "files").rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("after", "plan", "removals"),
    [
        pytest.param(
            _UNMAPPED_PACK,
            None,
            ["p/pack: no longer mapped; removed p/pack@a, p/pack@c"],
            id="unmapped",
        ),
        pytest.param(_MAPPED_PACK, {"a": 1, "c": 3}, [], id="dropped-key"),
    ],
)
def test_a_deleted_variants_no_commit_outputs_are_kept_beside_an_instances_lock(
    tmp_path: pathlib.Path, after: str, plan: Mapping[str, int] | None, removals: list[str]
) -> None:
    """A variant `p/pack@b` ran under `--no-commit` where an instance of the mapped `p/pack`
    had run and committed a lock. The lock still names `p/pack`, the variant's record names no
    mapped stage, and a `--no-commit` run caches nothing, so its outputs are the only copy.
    Once the variant is deleted, neither the stage that is no longer mapped nor the mapped
    stage whose plan has lost key b may take them for an instance's."""
    root, home = _project(tmp_path, _OFFSET_PIPELINE.replace("CALLS", _MAPPED_PACK))
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    (root / "pipeline.py").write_text(_OFFSET_PIPELINE.replace("CALLS", _VARIANT_BESIDE))
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record("p/pack@b")
    assert record is not None and "instance_of" not in record, record
    assert "instance_of: p/pack\n" in lock_path.read_text()
    before = _kept_bytes(root, ("p/pack@b",))
    outputs = {path: data for path, data in before.items() if path.startswith("data/")}
    assert yaml.safe_load(outputs["data/p/pack@b.yaml"]) == {"packed": 110}, outputs
    assert set(outputs.values()).isdisjoint(_cached_bytes(root)), "the cache could restore them"
    (root / "pipeline.py").write_text(_OFFSET_PIPELINE.replace("CALLS", after))
    if plan is not None:
        _write_plan(root, plan)

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert _removals(ran) == removals, ran
    assert _kept_bytes(root, ("p/pack@b",)) == before


def _wait_until_removed(path: pathlib.Path, run: subprocess.Popen[str]) -> None:
    """Wait for the run to remove ``path``, which it does after it has read which instances it
    removes: what it reads again under each instance's lock is what decides from here."""
    deadline = time.monotonic() + 120
    while path.exists():
        assert run.poll() is None, f"pivot exited before it removed {path}: {run.communicate()[0]}"
        assert time.monotonic() < deadline, f"pivot did not remove {path}"
        time.sleep(0.05)


def test_a_record_written_between_the_scan_and_the_lock_keeps_the_instance(
    tmp_path: pathlib.Path,
) -> None:
    """Between reading which instances `p/count` keeps from when it was mapped and taking the
    lock on `p/count@b`'s output, a `--no-commit` run of another stage of that name records
    that these files are not an instance's. The removal reads the lock and the records again
    under the lock it holds, so it keeps them; `p/count@a` and `p/count@c` still go."""
    root, home = _project(tmp_path, _MAPPED)
    (root / "pipeline.py").write_text(_unmap_count())
    held = artifact_lock.LocalFlockLockService(root / ".pivot" / "locks").acquire_many(
        [artifact_lock.LockRequest(key="p/count@b", mode=artifact_lock.LockMode.WRITE)]
    )
    try:
        run = subprocess.Popen(  # noqa: S603 - the installed pivot, as every test here runs it
            [helpers.PIVOT, "repro"],
            cwd=root,
            env=helpers.cli_env(home),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_until_removed(_count_output(root, "p/count@a"), run)
        _rewrite_no_commit_record(
            root / ".pivot", "p/count@b", {"code_manifest": {}, "dep_hashes": {}, "params": {}}
        )
    finally:
        held.release()
    out = run.communicate(timeout=300)[0]

    assert run.returncode == 0, out
    assert _removals(out) == ["p/count: no longer mapped; removed p/count@a, p/count@c"], out
    _assert_old_count_kept(root, "p/count@b")


def _record_instance_of(root: pathlib.Path, stage: str) -> object:
    """What the stage's `nocommit:` record names in `instance_of`: None without the field,
    ``"no record"`` without a record."""
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        record = state_db.get_no_commit_record(stage)
    if record is None:
        return "no record"
    return record["instance_of"] if "instance_of" in record else None


@pytest.mark.parametrize(
    ("calls", "plan", "report"),
    [
        pytest.param("pack(pipeline.map(planned))", {"a": 1, "c": 3}, 1, id="dropped-key"),
        pytest.param("pack(planned)", {"a": 1, "b": 2, "c": 3}, 3, id="unmapped"),
    ],
)
def test_a_deleted_variant_that_skipped_beside_an_instances_record_keeps_its_files(
    tmp_path: pathlib.Path, calls: str, plan: Mapping[str, int], report: int
) -> None:
    """Instance `p/pack@b` ran once under `--no-commit` after its lock was committed, so its
    `nocommit:` record names `p/pack`. A loop of variants reading the same files then replaced
    the map, and variant `p/pack@b` skipped on the instance's lock in a committed run: that
    skip clears `instance_of` from the record as well as from the lock, so lock and record agree
    again. Once the variant is deleted, its files stay, whether `p/pack` is mapped again over a
    plan without b or reads the whole directory."""
    mapped = _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = _project(tmp_path, mapped)
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    _write_plan(root, {"a": 1, "b": 7, "c": 3})
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    assert _record_instance_of(root, "p/pack@b") == "p/pack"
    _write_plan(root, {"a": 1, "b": 2, "c": 3})
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", _VARIANT_LOOP))
    variants = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))
    assert variants["p/pack@b"] == ("cached", "unchanged (generation)"), variants
    assert "instance_of" not in lock_path.read_text()
    assert _record_instance_of(root, "p/pack@b") is None
    kept = [lock_path, root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", calls))
    _write_plan(root, plan)

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    after = _status_document(root, home)

    assert "removed p/pack@b" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert _removed_stage_report(report) in after.get("suggestions", []), after


def test_an_instance_that_skipped_beside_a_variants_record_goes_once_its_key_leaves(
    tmp_path: pathlib.Path,
) -> None:
    """A variant `p/pack@b` beside the unmapped `p/pack` ran under `--no-commit` where instance
    `p/pack@b`'s committed lock was left, so its record names no mapped stage. Once `p/pack` is
    mapped again, instance `p/pack@b` skips on its lock in a committed run, restoring its output:
    that skip must make the record name `p/pack`, or the record keeps the instance from ever
    going. When key b leaves the plan, the next run removes it, and `pivot status` reports no
    file of a removed stage."""
    mapped = _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = _project(tmp_path, mapped)
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(entries)'
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", beside))
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    assert _record_instance_of(root, "p/pack@b") is None
    (root / "pipeline.py").write_text(mapped)
    instances = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))
    assert instances["p/pack@b"][0] == "cached", instances
    assert _record_instance_of(root, "p/pack@b") == "p/pack"
    _write_plan(root, {"a": 1, "c": 3})

    ran = _ok(helpers.run_pivot(root, home, "repro"))
    after = _status_document(root, home)

    assert "p/pack: expanded into 2 stages; removed p/pack@b, whose key left the plan" in ran, ran
    assert not (root / ".pivot" / "stages" / "p" / "pack@b.lock").exists()
    assert not (root / "data" / "p" / "pack@b.yaml").exists()
    assert _record_instance_of(root, "p/pack@b") == "no record"
    assert not any("renamed/removed" in line for line in after.get("suggestions", [])), after


@pytest.mark.parametrize(
    ("replacement", "after", "plan"),
    [
        pytest.param(
            'pack(planned)\n    with pipeline.variant("b"):\n        pack(planned["b.yaml"])',
            "pack(planned)",
            None,
            id="unmapped",
        ),
        pytest.param(
            _VARIANT_LOOP, "pack(pipeline.map(planned))", {"a": 1, "c": 3}, id="dropped-key"
        ),
    ],
)
def test_a_deleted_variant_that_skipped_after_an_instances_no_commit_run_keeps_its_files(
    tmp_path: pathlib.Path, replacement: str, after: str, plan: Mapping[str, int] | None
) -> None:
    """Instance `p/pack@b` ran under `--no-commit`, so it has a record. A variant `p/pack@b`
    then skipped in a committed run on the instance's lock, which cleared the lock's field. Once
    the variant is deleted, its files stay and `pivot status` reports them, whatever the skip
    left in the record: the lock names no mapped stage, so lock and record cannot all agree."""
    root, home = _project(
        tmp_path, _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    )
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "--force", "p/pack@b"))
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", replacement))
    variants = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))
    assert variants["p/pack@b"][0] == "cached", variants
    assert _record_instance_of(root, "p/pack@b") != "no record"
    kept = [root / ".pivot" / "stages" / "p" / "pack@b.lock", root / "data" / "p" / "pack@b.yaml"]
    assert "instance_of" not in kept[0].read_text()
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", after))
    if plan is not None:
        _write_plan(root, plan)

    ran = _ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/pack@b" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before
    assert _removed_stage_report(1) in _status_document(root, home).get("suggestions", [])


def test_a_lock_written_between_the_scan_and_the_lock_goes_with_the_instance(
    tmp_path: pathlib.Path,
) -> None:
    """At scan time `p/count@b` had only a `nocommit:` record, no lock. While the run that
    removes the old instances of the unmapped `p/count` waits for the lock on its output, a lock
    naming `p/count` is written for it. The removal lists the instance's files under the lock it
    holds, so that lock goes with the outputs and the record; listed before, it would stay
    behind, naming outputs that are gone."""
    root, home = _project(tmp_path, _MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "count@b.lock"
    committed = lock_path.read_bytes()
    lock_path.unlink()
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/count@b"))
    assert not lock_path.exists()
    assert _record_instance_of(root, "p/count@b") == "p/count"
    (root / "pipeline.py").write_text(_unmap_count())
    held = artifact_lock.LocalFlockLockService(root / ".pivot" / "locks").acquire_many(
        [artifact_lock.LockRequest(key="p/count@b", mode=artifact_lock.LockMode.WRITE)]
    )
    try:
        run = subprocess.Popen(  # noqa: S603 - the installed pivot, as every test here runs it
            [helpers.PIVOT, "repro"],
            cwd=root,
            env=helpers.cli_env(home),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_until_removed(_count_output(root, "p/count@a"), run)
        lock_path.write_bytes(committed)
    finally:
        held.release()
    out = run.communicate(timeout=300)[0]

    assert run.returncode == 0, out
    assert _removals(out) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], out
    assert not lock_path.exists(), "the lock written while the removal waited stayed behind"
    assert not _count_output(root, "p/count@b").exists()
    assert _record_instance_of(root, "p/count@b") == "no record"


def _settled(root: pathlib.Path, home: pathlib.Path, attempts: int = 4) -> str:
    """`pivot repro` until it succeeds, with the output of every attempt. The first run after a
    `core.state_dir` move expands a mapped stage from the listing in the old state directory,
    so a key that left the plan is still planned and fails on its missing dependency; a run
    that expands from the new listing decides the removal."""
    output = ""
    for _ in range(attempts):
        run = helpers.run_pivot(root, home, "repro")
        output += run.stdout + run.stderr
        if run.returncode == 0:
            return output
    raise AssertionError(output)


@pytest.mark.parametrize("moved", [True, False], ids=["moved", "not-moved"])
@pytest.mark.parametrize(
    ("replacement", "after", "plan"),
    [
        pytest.param(
            'pack(planned)\n    with pipeline.variant("b"):\n        pack(planned["b.yaml"])',
            "pack(planned)",
            None,
            id="unmapped",
        ),
        pytest.param(
            _VARIANT_LOOP, "pack(pipeline.map(planned))", {"a": 1, "c": 3}, id="dropped-key"
        ),
    ],
)
def test_a_deleted_variant_keeps_its_files_while_the_state_directory_moves(
    tmp_path: pathlib.Path,
    replacement: str,
    after: str,
    plan: Mapping[str, int] | None,
    moved: bool,  # noqa: FBT001 - a parameter of the case
) -> None:
    """`core.state_dir` moves after the mapped run, so the instances' locks stay in `.pivot`,
    where no run writes one. A variant `p/pack@b` that skips on such a lock cannot clear its
    `instance_of`, so that lock proves nothing: once the variant is deleted its files stay,
    exactly as they do when nothing moved and the skip cleared the lock."""
    mapped = _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = _project(tmp_path, mapped)
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    assert "instance_of: p/pack\n" in lock_path.read_text()
    if moved:
        _ok(helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state"))
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", replacement))
    variants = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))
    assert variants["p/pack@b"][0] == "cached", variants
    assert ("instance_of: p/pack\n" in lock_path.read_text()) is moved, lock_path.read_text()
    kept = [lock_path, root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", after))
    if plan is not None:
        _write_plan(root, plan)
    if moved:
        # The scan that `pivot status` and the dry run share applies the same rule as the run:
        # a lock in the old stages directory proves no membership, so neither promises a
        # removal that the run will not make
        rows = _status_rows(root, home)
        dry_run = helpers.run_pivot(root, home, "repro", "--dry-run")
        assert "orphaned" not in rows.values(), rows
        assert "Would remove" not in dry_run.stdout + dry_run.stderr, dry_run.stdout

    ran = _settled(root, home)

    assert "removed p/pack@b" not in ran, ran
    assert {path: path.read_bytes() for path in kept if path.is_file()} == before


def test_an_instance_goes_once_the_record_in_the_other_state_directory_agrees(
    tmp_path: pathlib.Path,
) -> None:
    """A variant `p/pack@b` ran under `--no-commit` before `core.state_dir` moved, so its
    record stays in `.pivot` while the project's state is in `.state` and its locks are moved
    there. The instance's committed skip must give that record the membership it gives the
    lock, in the directory the record is in: without it the record keeps naming no mapped
    stage, the two never agree, and no run ever removes the instance whose key left."""
    mapped = _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = _project(tmp_path, mapped)
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(entries)'
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", beside))
    _ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    assert _record_instance_of(root, "p/pack@b") is None
    _ok(helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state"))
    (root / ".state").mkdir(exist_ok=True)
    shutil.move(root / ".pivot" / "stages", root / ".state" / "stages")
    (root / "pipeline.py").write_text(mapped)
    instances = _completed(_events(helpers.run_pivot(root, home, "repro", "--json")))
    assert instances["p/pack@b"][0] == "cached", instances
    assert _record_instance_of(root, "p/pack@b") == "p/pack"
    _write_plan(root, {"a": 1, "c": 3})

    ran = _settled(root, home)

    assert "removed p/pack@b, whose key left the plan" in ran, ran
    assert not (root / "data" / "p" / "pack@b.yaml").exists()
    assert _record_instance_of(root, "p/pack@b") == "no record"


def test_commands_that_commit_nothing_leave_a_disagreeing_membership_alone(
    tmp_path: pathlib.Path,
) -> None:
    """Variant `p/pack@b` is registered beside the unmapped `p/pack`, so it is no instance, but
    its lock and its `nocommit:` record still name `p/pack`. `pivot status`, `pivot verify`,
    `pivot repro --explain`, `pivot repro --dry-run` and `pivot repro --no-commit` commit
    nothing, so each leaves the lock's bytes and the record's as they were. The control: the
    committed run that follows skips the variant and clears `instance_of` from both."""
    mapped = _ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = _project(tmp_path, mapped)
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(planned["b.yaml"])'
    (root / "pipeline.py").write_text(_ONE_FILE_OR_ALL.replace("CALLS", beside))
    _rewrite_no_commit_record(root / ".pivot", "p/pack@b", {"instance_of": "p/pack"})
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    assert "instance_of: p/pack\n" in lock_path.read_text()

    def recorded() -> tuple[bytes, bytes | None]:
        with state.StateDB(root / ".pivot", readonly=True) as state_db:
            return lock_path.read_bytes(), state_db.get_raw(b"nocommit:p/pack@b")

    before = recorded()
    for command in (
        ("status",),
        ("verify",),
        ("repro", "--explain"),
        ("repro", "--dry-run"),
        ("repro", "--no-commit", "p/pack@b"),
    ):
        helpers.run_pivot(root, home, *command)
        assert recorded() == before, command

    _ok(helpers.run_pivot(root, home, "repro", "p/pack@b"))

    assert "instance_of" not in lock_path.read_text()
    assert _record_instance_of(root, "p/pack@b") in (None, "no record")
