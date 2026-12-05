"""Map instance removal while records or the state directory change."""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, NamedTuple

import pytest
import yaml

from pivot.storage import artifact_lock
from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping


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
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())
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
        _wait_until_removed(map_removal_project.count_output(root, "p/count@a"), run)
        map_removal_project.rewrite_no_commit_record(
            root / ".pivot", "p/count@b", {"code_manifest": {}, "dep_hashes": {}, "params": {}}
        )
    finally:
        held.release()
    out = run.communicate(timeout=300)[0]

    assert run.returncode == 0, out
    assert map_removal_project.removals(out) == [
        "p/count: no longer mapped; removed p/count@a, p/count@c"
    ], out
    map_removal_project.assert_old_count_kept(root, "p/count@b")


def test_a_lock_written_between_the_scan_and_the_lock_goes_with_the_instance(
    tmp_path: pathlib.Path,
) -> None:
    """At scan time `p/count@b` had only a `nocommit:` record, no lock. While the run that
    removes the old instances of the unmapped `p/count` waits for the lock on its output, a lock
    naming `p/count` is written for it. The removal lists the instance's files under the lock it
    holds, so that lock goes with the outputs and the record; listed before, it would stay
    behind, naming outputs that are gone."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "count@b.lock"
    committed = lock_path.read_bytes()
    lock_path.unlink()
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/count@b"))
    assert not lock_path.exists()
    assert map_removal_project.record_instance_of(root, "p/count@b") == "p/count"
    (root / "pipeline.py").write_text(map_removal_project.unmap_count())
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
        _wait_until_removed(map_removal_project.count_output(root, "p/count@a"), run)
        lock_path.write_bytes(committed)
    finally:
        held.release()
    out = run.communicate(timeout=300)[0]

    assert run.returncode == 0, out
    assert map_removal_project.removals(out) == [
        "p/count: no longer mapped; removed p/count@a, p/count@b, p/count@c"
    ], out
    assert not lock_path.exists(), "the lock written while the removal waited stayed behind"
    assert not map_removal_project.count_output(root, "p/count@b").exists()
    assert map_removal_project.record_instance_of(root, "p/count@b") == "no record"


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
            map_removal_project.VARIANT_LOOP,
            "pack(pipeline.map(planned))",
            {"a": 1, "c": 3},
            id="dropped-key",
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
    """A deleted replacement variant keeps its files, even if its lock is still
    in the previous stages directory when the variant skips."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.ONE_FILE_MAPPED)
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    assert "instance_of: p/pack\n" in lock_path.read_text()
    if moved:
        map_removal_project.move_state_dir(root, home)
    (root / "pipeline.py").write_text(
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", replacement)
    )
    variants = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert variants["p/pack@b"][0] == "cached", variants
    kept = [lock_path, root / "data" / "p" / "pack@b.yaml"]
    before = {path: path.read_bytes() for path in kept}
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", after))
    if plan is not None:
        map_removal_project.write_plan(root, plan)
    if moved:
        # The scan that `pivot status` and the dry run share applies the same rule as the run:
        # a lock in the old stages directory proves no membership, so neither promises a
        # removal that the run will not make
        rows = map_removal_project.status_rows(root, home)
        dry_run = helpers.run_pivot(root, home, "repro", "--dry-run")
        assert "orphaned" not in rows.values(), rows
        assert "Would remove" not in dry_run.stdout + dry_run.stderr, dry_run.stdout

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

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
    root, home = map_removal_project.project(tmp_path, map_removal_project.ONE_FILE_MAPPED)
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(entries)'
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", beside))
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    assert map_removal_project.record_instance_of(root, "p/pack@b") is None
    map_removal_project.move_state_dir(root, home)
    (root / ".state").mkdir(exist_ok=True)
    shutil.move(root / ".pivot" / "stages", root / ".state" / "stages")
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_MAPPED)
    instances = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert instances["p/pack@b"][0] == "cached", instances
    assert map_removal_project.record_instance_of(root, "p/pack@b") == "p/pack"
    map_removal_project.write_plan(root, {"a": 1, "c": 3})

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/pack@b, whose key left the plan" in ran, ran
    assert not (root / "data" / "p" / "pack@b.yaml").exists()
    assert map_removal_project.record_instance_of(root, "p/pack@b") == "no record"


@pytest.mark.parametrize("variant_status", ["cached", "ran"])
@pytest.mark.parametrize("ending", ["finish", "revert"])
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
            map_removal_project.VARIANT_LOOP,
            "pack(pipeline.map(planned))",
            {"a": 1, "c": 3},
            id="dropped-key",
        ),
    ],
)
def test_a_deleted_variant_keeps_its_files_once_the_state_directory_move_ends(
    tmp_path: pathlib.Path,
    replacement: str,
    after: str,
    plan: Mapping[str, int] | None,
    ending: str,
    variant_status: str,
) -> None:
    """An instance's old lock must not turn a deleted variant into an instance
    again when the user finishes or reverses the state directory move."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.ONE_FILE_MAPPED)
    old_stages = root / ".pivot" / "stages"
    new_stages = root / ".state" / "stages"
    map_removal_project.move_state_dir(root, home)
    if variant_status == "ran":
        replacement = replacement.replace('planned["b.yaml"]', "entries").replace(
            'planned[f"{key}.yaml"]', "entries"
        )
    (root / "pipeline.py").write_text(
        map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", replacement)
    )
    variants = map_removal_project.completed(
        map_removal_project.events(helpers.run_pivot(root, home, "repro", "--json"))
    )
    assert variants["p/pack@b"][0] == variant_status, variants
    old_lock = old_stages / "p" / "pack@b.lock"
    new_lock = new_stages / "p" / "pack@b.lock"
    lock_bytes = (new_lock if ending == "finish" and new_lock.exists() else old_lock).read_bytes()
    output_bytes = (root / "data" / "p" / "pack@b.yaml").read_bytes()
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", after))
    if plan is not None:
        map_removal_project.write_plan(root, plan)
    deleted = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    assert "removed p/pack@b" not in deleted, deleted
    if ending == "finish":
        for source in sorted(path for path in old_stages.rglob("*") if path.is_file()):
            target = new_stages / source.relative_to(old_stages)
            if target.exists():
                source.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(source, target)
        lock_path = new_stages / "p" / "pack@b.lock"
    else:
        map_removal_project.ok(helpers.run_pivot(root, home, "config", "unset", "core.state_dir"))
        lock_path = old_stages / "p" / "pack@b.lock"

    ran = map_removal_project.ok(helpers.run_pivot(root, home, "repro"))

    assert "removed p/pack@b" not in ran, ran
    assert lock_path.is_file() and lock_path.read_bytes() == lock_bytes, ran
    output = root / "data" / "p" / "pack@b.yaml"
    assert output.is_file() and output.read_bytes() == output_bytes, ran


_METRIC = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, loaders, metric, stage


class Planned(TypedDict):
    files: Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]
    summary: Annotated[dict[str, int], metric]


@stage
def plan(entries: dict[str, int]) -> Planned:
    return Planned(
        files={f"{name}.yaml": {"value": value} for name, value in entries.items()},
        summary={"keys": len(entries)},
    )


@stage
def pack(entry: dict[str, int]) -> dict[str, int]:
    return {"n": len(entry)}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    pack(pipeline.map(planned.files))
"""
"""`p/plan` writes a metric beside the directory `p/pack` is mapped over."""


_FAILING = map_removal_project.ONE_FILE_MAPPED.replace(
    '    return {f"{name}.yaml"',
    "    if any(value < 0 for value in entries.values()):\n"
    + '        raise ValueError("a negative entry")\n'
    + '    return {f"{name}.yaml"',
    1,
)
"""`map_removal_project.ONE_FILE_MAPPED` with `p/plan` failing on a negative entry."""


def _move_then_plan(root: pathlib.Path, home: pathlib.Path, plan: Mapping[str, int]) -> None:
    map_removal_project.move_state_dir(root, home)
    map_removal_project.write_plan(root, plan)


def _plan_without_a_move(root: pathlib.Path, home: pathlib.Path, plan: Mapping[str, int]) -> None:
    map_removal_project.write_plan(root, plan)


def _move_with_the_stages_then_plan(
    root: pathlib.Path, home: pathlib.Path, plan: Mapping[str, int]
) -> None:
    """The move, with the stages directory moved by hand into the new state directory."""
    map_removal_project.move_state_dir(root, home)
    (root / ".state").mkdir(exist_ok=True)
    shutil.move(root / ".pivot" / "stages", root / ".state" / "stages")
    map_removal_project.write_plan(root, plan)


def _move_then_restore_the_producer_from_the_run_cache(
    root: pathlib.Path, home: pathlib.Path
) -> None:
    """After the move `p/plan` alone runs over keys a and c, then over a, b and c; the plan then
    holds a and c again, so the next run restores `p/plan`'s output over a and c from the run
    cache."""
    _move_then_plan(root, home, {"a": 1, "c": 3})
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    map_removal_project.write_plan(root, {"a": 1, "b": 2, "c": 3})
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "p/plan"))
    map_removal_project.write_plan(root, {"a": 1, "c": 3})


def _move_then_change_the_plan_twice(root: pathlib.Path, home: pathlib.Path) -> None:
    """After the move a run drops key b (whatever its outcome: the row measures the next run);
    the plan then adds key d."""
    _move_then_plan(root, home, {"a": 1, "c": 3})
    helpers.run_pivot(root, home, "repro")
    map_removal_project.write_plan(root, {"a": 1, "c": 3, "d": 4})


def _move_then_run_over_a_changed_key(root: pathlib.Path, home: pathlib.Path) -> None:
    """After the move a run over a changed key a writes `p/plan`'s and `p/pack@a`'s next locks
    in `.state/stages`."""
    _move_then_plan(root, home, {"a": 10, "b": 2, "c": 3})
    map_removal_project.ok(helpers.run_pivot(root, home, "repro"))


def _fall_back_to_pivot_then_drop_a_key(root: pathlib.Path, home: pathlib.Path) -> None:
    """After a run in `.state`, `.state` itself can no longer be written (its `state.lmdb` and
    `locks` still can), so the next run falls back to `.pivot`; the plan drops key b."""
    _move_then_run_over_a_changed_key(root, home)
    (root / ".state" / "locks").mkdir(exist_ok=True)
    (root / ".state").chmod(0o555)
    map_removal_project.write_plan(root, {"a": 10, "c": 3})


def _move_then_break_the_producers_old_lock(
    root: pathlib.Path, home: pathlib.Path, plan: Mapping[str, int]
) -> None:
    """The move, with `p/plan`'s lock in `.pivot/stages` overwritten by text that is no lock."""
    map_removal_project.move_state_dir(root, home)
    (root / ".pivot" / "stages" / "p" / "plan.lock").write_text("not a lock\n")
    map_removal_project.write_plan(root, plan)


def _reverse_the_move_then_drop_a_key(root: pathlib.Path, home: pathlib.Path) -> None:
    """After a run in `.state`, `core.state_dir` is unset, so the state is in `.pivot` again
    while that run's locks stay in `.state/stages`; the plan drops key b."""
    _move_then_run_over_a_changed_key(root, home)
    map_removal_project.ok(helpers.run_pivot(root, home, "config", "unset", "core.state_dir"))
    map_removal_project.write_plan(root, {"a": 10, "c": 3})


class _Row(NamedTuple):
    """One case of the run after a state directory move: what changes after the project's first
    run, the measured run's extra arguments, per template it expands the instances it expands
    and removes, the status of each stage it completes, `pivot status`'s rows after it, its exit
    code, the project's pipeline, and the instances of a dropped key it keeps."""

    setup: Callable[[pathlib.Path, pathlib.Path], None]
    args: tuple[str, ...]
    expansions: dict[str, tuple[list[str], list[str]]]
    completed: dict[str, str]
    status: dict[str, str]
    exit_code: int = 0
    pipeline: str = map_removal_project.ONE_FILE_MAPPED
    kept: Mapping[str, str] = {}
    """Each instance of a key that left the plan, with its output's path in the project: the run
    keeps the instance's lock in `.pivot/stages` and that output. A run that commits nothing
    removes nothing, and a lock read from the project's other stages directory during a
    `core.state_dir` move is no evidence of membership (`expansion.recorded_instance_of`,
    `lock_elsewhere`), so the run plans no instance of the dropped key and removes nothing."""


def _run_outcome(ran: subprocess.CompletedProcess[str]) -> dict[str, object]:
    """What a `pivot repro --json` run did: its exit code, the template of each expansion event
    (a template expanded twice is named twice), each template's expanded instances (sorted) and
    removed ones, and the status of each stage it completed."""
    events = map_removal_project.json_events(ran.stdout)
    expansions = [event for event in events if event["type"] == "stages_expanded"]
    return {
        "exit": ran.returncode,
        "templates": sorted(event["template"] for event in expansions),
        "expansions": {
            event["template"]: (
                sorted(event["stages"]),
                event["removed"] if "removed" in event else [],
            )
            for event in expansions
        },
        "completed": {
            event["stage"]: event["status"] for event in events if event["type"] == "stage_complete"
        },
    }


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "c": 3}),
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], [])},
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                kept={"p/pack@b": "data/p/pack@b.yaml"},
            ),
            id="drops-a-key",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "b": 2, "c": 3, "d": 4}),
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@b", "p/pack@c", "p/pack@d"], [])},
                completed={
                    "p/plan": "ran",
                    "p/pack@a": "cached",
                    "p/pack@b": "cached",
                    "p/pack@c": "cached",
                    "p/pack@d": "ran",
                },
                status=dict.fromkeys(
                    ["p/plan", "p/pack@a", "p/pack@b", "p/pack@c", "p/pack@d"], "cached"
                ),
            ),
            id="adds-a-key",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 10, "b": 2, "c": 3}),
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@b", "p/pack@c"], [])},
                completed={
                    "p/plan": "ran",
                    "p/pack@a": "ran",
                    "p/pack@b": "cached",
                    "p/pack@c": "cached",
                },
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"], "cached"),
            ),
            id="changes-a-file",
        ),
        pytest.param(
            _Row(
                map_removal_project.move_state_dir,
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@b", "p/pack@c"], [])},
                completed=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"], "cached"),
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"], "cached"),
            ),
            id="nothing-changes",
        ),
        pytest.param(
            _Row(
                _move_then_restore_the_producer_from_the_run_cache,
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], [])},
                completed=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                kept={"p/pack@b": "data/p/pack@b.yaml"},
            ),
            id="restored-from-the-run-cache",
        ),
        pytest.param(
            _Row(
                functools.partial(_plan_without_a_move, plan={"a": 1, "c": 3}),
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], ["p/pack@b"])},
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="no-move",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "c": 3}),
                args=("--no-commit",),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], [])},
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                # A --no-commit run commits no lock: `pivot status` reads the committed state,
                # where `p/plan`'s input changed and `p/pack` is not expanded
                status={"p/plan": "stale", "p/pack": "not_expanded"},
                kept={"p/pack@b": "data/p/pack@b.yaml"},
            ),
            id="no-commit",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_with_the_stages_then_plan, plan={"a": 1, "c": 3}),
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], ["p/pack@b"])},
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="stages-moved-by-hand",
        ),
        pytest.param(
            _Row(
                _move_then_change_the_plan_twice,
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c", "p/pack@d"], [])},
                completed={
                    "p/plan": "ran",
                    "p/pack@a": "cached",
                    "p/pack@c": "cached",
                    "p/pack@d": "ran",
                },
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c", "p/pack@d"], "cached"),
                kept={"p/pack@b": "data/p/pack@b.yaml"},
            ),
            id="the-producer-changes-again",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "c": 3}),
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], [])},
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                pipeline=_METRIC,
                kept={"p/pack@b": "data/p/pack@b.yaml"},
            ),
            id="a-producer-with-a-metric-output",
        ),
        pytest.param(
            _Row(
                _fall_back_to_pivot_then_drop_a_key,
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], ["p/pack@b"])},
                # `p/pack@a`'s locks in `.pivot` (a=1) and `.state` (a=10) record the same
                # output, so the run records name the `.pivot` lock the fallback reads first,
                # whose input differs: it runs again
                completed={"p/plan": "ran", "p/pack@a": "ran", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="the-run-falls-back-to-pivot",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root ignores directory permission bits"
            ),
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "b": -2, "c": 3}),
                args=(),
                expansions={},
                completed={"p/plan": "failed", "p/pack": "blocked"},
                status={"p/plan": "stale", "p/pack": "not_expanded"},
                exit_code=1,
                pipeline=_FAILING,
            ),
            id="the-producer-fails",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "c": 3}),
                args=("--force",),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], [])},
                completed=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "ran"),
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                kept={"p/pack@b": "data/p/pack@b.yaml"},
            ),
            id="force",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_break_the_producers_old_lock, plan={"a": 1, "c": 3}),
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], [])},
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                kept={"p/pack@b": "data/p/pack@b.yaml"},
            ),
            id="an-invalid-pivot-lock",
        ),
        pytest.param(
            _Row(
                _reverse_the_move_then_drop_a_key,
                args=(),
                expansions={"p/pack": (["p/pack@a", "p/pack@c"], ["p/pack@b"])},
                completed={"p/plan": "ran", "p/pack@a": "ran", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="the-move-reversed",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "c": 3}),
                args=(),
                expansions={
                    "p/cut": (["p/cut@a", "p/cut@c"], []),
                    "p/pack": (["p/pack@a", "p/pack@c"], []),
                },
                completed={
                    "p/plan": "ran",
                    "p/cut@a": "cached",
                    "p/cut@c": "cached",
                    "p/pack@a": "cached",
                    "p/pack@c": "cached",
                },
                status=dict.fromkeys(
                    ["p/plan", "p/cut@a", "p/cut@c", "p/pack@a", "p/pack@c"], "cached"
                ),
                pipeline=map_removal_project.PIPELINE,
                kept={"p/cut@b": "data/p/cut@b.yaml", "p/pack@b": "data/p/pack@b"},
            ),
            id="two-mapped-levels",
        ),
    ],
)
def test_a_run_after_a_state_directory_move_expands_from_the_listing_its_producer_left(
    tmp_path: pathlib.Path, row: _Row
) -> None:
    """After `core.state_dir` moves the state from `.pivot` to `.state`, `p/plan`'s lock from
    the first run stays in `.pivot/stages`. A run in which `p/plan` runs again, or is restored
    from the run cache, writes its lock in `.state/stages`, and must expand `p/pack` from the
    listing it left in that run, not from the old lock's: a key that left the plan never runs,
    a new key runs, and `pivot status` then finds every stage current. The instance of a key
    that left is removed when its lock is in the stages directory the run uses, and keeps its
    lock and output when that lock is in the other one (`_Row.kept`). The same holds without a
    move, with the stages directory moved by hand, when the producer changes in a second run
    after the move, when it writes a metric beside the mapped directory, when the run falls
    back to `.pivot`, under `--force`, when the old lock is no lock, once the move is reversed,
    and for a template mapped over another template's instances. Under `--no-commit` the run
    expands from the workspace and removes nothing, and `pivot status` still reads the
    committed state; a producer that fails expands nothing."""
    root, home = map_removal_project.project(tmp_path, row.pipeline)
    row.setup(root, home)

    ran = helpers.run_pivot(root, home, "repro", "--json", *row.args)

    assert {
        **_run_outcome(ran),
        "kept": {
            instance: (
                (root / ".pivot" / "stages" / f"{instance}.lock").is_file(),
                (root / output).exists(),
            )
            for instance, output in row.kept.items()
        },
    } == {
        "exit": row.exit_code,
        "templates": sorted(row.expansions),
        "expansions": row.expansions,
        "completed": row.completed,
        "kept": dict.fromkeys(row.kept, (True, True)),
    }, ran.stdout + ran.stderr
    assert map_removal_project.status_rows(root, home) == row.status


def _status_rows(root: pathlib.Path, status: subprocess.CompletedProcess[str]) -> object:
    """The rows of a `pivot status --stages-only --json`: each stage's status when it exits 0,
    else the last line of its error output, the project's path replaced."""
    if status.returncode != 0:
        return status.stderr.rstrip("\n").rpartition("\n")[2].replace(str(root), "<project>")
    return {row["name"]: row["status"] for row in json.loads(status.stdout)["stages"]}


class _RunThenStatus(NamedTuple):
    """A `pivot repro --json` run's outcome (`_run_outcome`) with the exit code of the
    `pivot status --stages-only --json` after it and its rows (`_status_rows`), then each
    command's output."""

    outcome: dict[str, object]
    repro_output: str
    status_output: str


def _run_then_status_apart(root: pathlib.Path, home: pathlib.Path) -> _RunThenStatus:
    """A `pivot repro --json` run, then a `pivot status --stages-only --json`, with each
    command's output apart."""
    ran = helpers.run_pivot(root, home, "repro", "--json")
    status = helpers.run_pivot(root, home, "status", "--stages-only", "--json")
    return _RunThenStatus(
        outcome={
            **_run_outcome(ran),
            "status_exit": status.returncode,
            "status": _status_rows(root, status),
        },
        repro_output=ran.stdout + ran.stderr,
        status_output=status.stdout + status.stderr,
    )


def _run_then_status(root: pathlib.Path, home: pathlib.Path) -> tuple[dict[str, object], str]:
    """`_run_then_status_apart`'s outcome, and both commands' output together."""
    outcome, repro_output, status_output = _run_then_status_apart(root, home)
    return outcome, repro_output + status_output


def test_a_producer_that_writes_no_file_after_a_move_runs_as_without_the_move(
    tmp_path: pathlib.Path,
) -> None:
    """After `core.state_dir` moves the state from `.pivot` to `.state`, a run in which
    `p/plan`'s plan is empty, and the `pivot status` after it, give what they give in the same
    project without the move. A directory output with no file is refused before any listing is
    read (`p/plan` fails, `p/pack` is blocked), so no lock order is involved: the case is a
    control, with or without this run's order of the locks it wrote."""
    (tmp_path / "moved").mkdir()
    (tmp_path / "not-moved").mkdir()
    moved = map_removal_project.project(tmp_path / "moved", map_removal_project.ONE_FILE_MAPPED)
    not_moved = map_removal_project.project(
        tmp_path / "not-moved", map_removal_project.ONE_FILE_MAPPED
    )
    map_removal_project.move_state_dir(*moved)
    for root, _home in (moved, not_moved):
        map_removal_project.write_plan(root, {})

    moved_outcome, moved_output = _run_then_status(*moved)
    not_moved_outcome, not_moved_output = _run_then_status(*not_moved)

    assert moved_outcome == not_moved_outcome, (
        f"moved:\n{moved_output}\nnot moved:\n{not_moved_output}"
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
@pytest.mark.parametrize("cached", [True, False], ids=["listing-in-the-cache", "no-cache-copy"])
def test_a_kept_producer_expands_from_the_listing_beside_its_current_lock(
    tmp_path: pathlib.Path, cached: bool
) -> None:
    """After a run that fell back to `.pivot` while `.state` could not be written, `p/plan`'s
    current lock is its `.pivot` one, and `.state/stages` keeps the older lock and listing of the
    run before. Once `.state` can be written again, a run that keeps `p/plan`, and the
    `pivot status` after it, read `p/plan`'s listing beside that current lock, the one committed
    in `.pivot/stages`, never the older lock's listing in `.state/stages`: neither warns that a
    committed listing does not hash to its lock's record, and `p/pack` expands into `a` and `c`
    whether or not the cache holds a copy of that listing."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.ONE_FILE_MAPPED)
    _fall_back_to_pivot_then_drop_a_key(root, home)
    map_removal_project.ok(helpers.run_pivot(root, home, "repro"))
    (root / ".state").chmod(0o755)
    current = yaml.safe_load((root / ".pivot" / "stages" / "p" / "plan.lock").read_text())
    listing_hash = current["records"]["outs"][0]["listing"]
    assert (root / ".pivot" / "stages" / "p" / "plan=.listing").is_file()
    if not cached:
        for state_dir in (".pivot", ".state"):
            cache_files = root / state_dir / "cache" / "files"
            (cache_files / listing_hash[:2] / listing_hash[2:]).unlink(missing_ok=True)

    outcome, output = _run_then_status(root, home)

    assert {**outcome, "stale_listing": "its bytes hash to" in output} == {
        "exit": 0,
        "templates": ["p/pack"],
        "expansions": {"p/pack": (["p/pack@a", "p/pack@c"], [])},
        "completed": dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
        "status_exit": 0,
        "status": dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
        "stale_listing": False,
    }, output


def _a_lock_no_run_record_names(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """The mapped project (`map_removal_project.ONE_FILE_MAPPED`) run once over keys a, b and c,
    then `core.state_dir` set to `.state`, with `.state/stages` holding a lock and listing of
    `p/plan` over keys a and c that no run of this project wrote: a twin project built the same
    way wrote them in a run of `p/plan` alone after its own move, and they are copied here. The
    plan is still a, b and c, and `p/plan`'s lock in `.pivot/stages`, the one the run records
    name, is current. A lock records project-relative paths and a code fingerprint without
    absolute source paths, so the twin's lock reads here as a lock of this project."""
    (tmp_path / "twin").mkdir()
    (tmp_path / "main").mkdir()
    twin, twin_home = map_removal_project.project(
        tmp_path / "twin", map_removal_project.ONE_FILE_MAPPED
    )
    map_removal_project.move_state_dir(twin, twin_home)
    map_removal_project.write_plan(twin, {"a": 1, "c": 3})
    map_removal_project.ok(helpers.run_pivot(twin, twin_home, "repro", "p/plan"))
    root, home = map_removal_project.project(tmp_path / "main", map_removal_project.ONE_FILE_MAPPED)
    map_removal_project.move_state_dir(root, home)
    stages = root / ".state" / "stages" / "p"
    stages.mkdir(parents=True, exist_ok=True)
    for name in ("plan.lock", "plan=.listing"):
        shutil.copyfile(twin / ".state" / "stages" / "p" / name, stages / name)
    return root, home


@pytest.mark.skipif(
    os.geteuid() == 0, reason="skipped as root, as the fallback cases beside it are"
)
@pytest.mark.parametrize("cached", [True, False], ids=["listing-in-the-cache", "no-cache-copy"])
def test_a_producer_reads_its_listing_beside_the_lock_the_run_records_name(
    tmp_path: pathlib.Path, cached: bool
) -> None:
    """After `core.state_dir` moves the state from `.pivot` to `.state`, `.state/stages` can hold
    a lock of `p/plan`, with its listing over keys a and c, that no run record names, while
    `p/plan`'s lock in `.pivot/stages`, over a, b and c, is the one the run records name: that
    lock is current. A run, and the `pivot status` after it, read `p/plan`'s listing beside that
    current lock, never the one beside the other lock: `p/plan` and every instance stay cached,
    `p/pack` expands into a, b and c and removes nothing, and neither command warns that a
    committed listing does not hash to its lock's record, whether or not the cache holds a copy
    of that listing."""
    root, home = _a_lock_no_run_record_names(tmp_path)
    if not cached:
        map_removal_project.drop_cached_listing(root)

    outcome, output = _run_then_status(root, home)

    stages = ["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"]
    assert {**outcome, "stale_listing": map_removal_project.STALE_LISTING in output} == {
        "exit": 0,
        "templates": ["p/pack"],
        "expansions": {"p/pack": (["p/pack@a", "p/pack@b", "p/pack@c"], [])},
        "completed": dict.fromkeys(stages, "cached"),
        "status_exit": 0,
        "status": dict.fromkeys(stages, "cached"),
        "stale_listing": False,
    }, output


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
@pytest.mark.parametrize("cached", [True, False], ids=["listing-in-the-cache", "no-cache-copy"])
def test_a_changed_output_file_is_restored_from_the_listing_beside_the_current_lock(
    tmp_path: pathlib.Path, cached: bool
) -> None:
    """After a run that fell back to `.pivot` while `.state` could not be written
    (`map_removal_project.fallen_back_project`), `p/plan`'s current lock is its `.pivot` one,
    over keys a and c, and `.state/stages` keeps the older lock and listing over a, b and c. When
    a file of `p/plan`'s output then differs from what that current lock records, the run
    restores the output from the cache by the listing beside that lock: `p/plan` is cached,
    `data/p/plan/a.yaml` holds again the bytes that listing names, `p/pack` expands into a and c
    and removes nothing, its instances and `p/plan` are cached in the `pivot status` after it, and
    neither command warns that a committed listing does not hash to its lock's record, whether or
    not the cache holds a copy of that listing (the objects of its files stay in the cache)."""
    root, home = map_removal_project.fallen_back_project(tmp_path)
    if not cached:
        map_removal_project.drop_cached_listing(root)
    changed = root / "data" / "p" / "plan" / "a.yaml"
    committed = changed.read_bytes()
    # Remove first: the workspace file may be a link into the cache
    changed.unlink()
    changed.write_text(yaml.safe_dump({"value": 99}))

    outcome, output = _run_then_status(root, home)

    assert {
        **outcome,
        "a.yaml": changed.read_bytes(),
        "stale_listing": map_removal_project.STALE_LISTING in output,
    } == {
        "exit": 0,
        "templates": ["p/pack"],
        "expansions": {"p/pack": (["p/pack@a", "p/pack@c"], [])},
        "completed": dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
        "status_exit": 0,
        "status": dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
        "a.yaml": committed,
        "stale_listing": False,
    }, output


def test_right_after_a_move_every_reader_takes_the_listing_beside_the_only_lock(
    tmp_path: pathlib.Path,
) -> None:
    """Right after `core.state_dir` moves the state from `.pivot` to `.state`, before any run,
    `p/plan`'s only lock is in `.pivot/stages`, with its listing committed beside it. With no
    copy of that listing in the cache, `pivot status`, a run and the `pivot status` after it
    read the listing beside that lock: every stage is cached, the run expands `p/pack` into a, b
    and c and removes nothing, and no command warns that a committed listing does not hash to
    its lock's record."""
    root, home = map_removal_project.project(tmp_path, map_removal_project.ONE_FILE_MAPPED)
    map_removal_project.move_state_dir(root, home)
    map_removal_project.drop_cached_listing(root)

    before = helpers.run_pivot(root, home, "status", "--stages-only", "--json")
    outcome, output = _run_then_status(root, home)

    outputs = before.stdout + before.stderr + output
    stages = ["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"]
    assert {
        "status_before": _status_rows(root, before),
        **outcome,
        "stale_listing": map_removal_project.STALE_LISTING in outputs,
    } == {
        "status_before": dict.fromkeys(stages, "cached"),
        "exit": 0,
        "templates": ["p/pack"],
        "expansions": {"p/pack": (["p/pack@a", "p/pack@b", "p/pack@c"], [])},
        "completed": dict.fromkeys(stages, "cached"),
        "status_exit": 0,
        "status": dict.fromkeys(stages, "cached"),
        "stale_listing": False,
    }, outputs


def _keep_the_cache(root: pathlib.Path) -> None:
    """Leave the cache's copy of `p/plan`'s current listing where it is."""


def _empty(root: pathlib.Path) -> bytes:
    """An empty file."""
    return b""


def _not_a_listing(root: pathlib.Path) -> bytes:
    """Bytes that are no listing."""
    return b"not a listing\n"


def _the_older_listing(root: pathlib.Path) -> bytes:
    """The bytes of `p/plan`'s older listing, over keys a, b and c, that `.state/stages` keeps
    beside the older lock: a valid listing of another directory."""
    return (root / ".state" / "stages" / "p" / "plan=.listing").read_bytes()


_NAMED_STALE = re.compile(rf"([^\s\"']+): {re.escape(map_removal_project.STALE_LISTING)}")
"""A committed listing a command names as one whose bytes do not hash to its lock's record."""


def _named_stale(root: pathlib.Path, output: str) -> list[str]:
    """Each listing ``output`` names as one whose bytes do not hash to its lock's record
    (`map_removal_project.STALE_LISTING`), relative to the project, once each, sorted."""
    return sorted(set(_NAMED_STALE.findall(output.replace(f"{root.resolve()}/", ""))))


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(_empty, id="empty"),
        pytest.param(_not_a_listing, id="not-a-listing"),
        pytest.param(_the_older_listing, id="another-listing"),
    ],
)
@pytest.mark.parametrize(
    ("prepare", "expected"),
    [
        pytest.param(
            _keep_the_cache,
            {
                "exit": 0,
                "templates": ["p/pack"],
                "expansions": {"p/pack": (["p/pack@a", "p/pack@c"], list[str]())},
                "completed": dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                "status_exit": 0,
                "status": dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            },
            id="listing-in-the-cache",
        ),
        pytest.param(
            map_removal_project.drop_cached_listing,
            {
                "exit": 1,
                "templates": list[str](),
                "expansions": dict[str, object](),
                "completed": {"p/plan": "cached", "p/pack": "failed"},
                "status_exit": 0,
                "status": {"p/plan": "cached", "p/pack": "not_expanded"},
            },
            id="no-cache-copy",
        ),
    ],
)
def test_every_reader_names_the_damaged_listing_beside_the_current_lock_never_the_other(
    tmp_path: pathlib.Path,
    damage: Callable[[pathlib.Path], bytes],
    prepare: Callable[[pathlib.Path], object],
    expected: dict[str, object],
) -> None:
    """After a run that fell back to `.pivot` while `.state` could not be written
    (`map_removal_project.fallen_back_project`), `p/plan`'s current lock is its `.pivot` one,
    over keys a and c, and `.state/stages` keeps the older lock and listing over a, b and c.
    When the listing committed beside that current lock is damaged (an empty file, bytes that
    are no listing, or another directory's valid listing), a run and the `pivot status` after
    it each take that file, refuse it, and name it, never the listing beside the other lock.
    With the cache's copy of the listing each uses that copy and warns, naming the file:
    `p/pack` expands into a and c and every stage is cached. Without it the run fails `p/pack`,
    which it does not expand, for a reason that names the file, and `pivot status` shows
    `p/pack` not expanded for that reason."""
    root, home = map_removal_project.fallen_back_project(tmp_path)
    prepare(root)
    (root / ".pivot" / "stages" / "p" / "plan=.listing").write_bytes(damage(root))

    outcome, repro_output, status_output = _run_then_status_apart(root, home)

    damaged = [".pivot/stages/p/plan=.listing"]
    assert {
        **outcome,
        "repro_named": _named_stale(root, repro_output),
        "status_named": _named_stale(root, status_output),
    } == {**expected, "repro_named": damaged, "status_named": damaged}, repro_output + status_output
