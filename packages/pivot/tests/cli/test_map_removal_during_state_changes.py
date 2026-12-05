"""Map instance removal while records or the state directory change."""

from __future__ import annotations

import functools
import json
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, NamedTuple

import pytest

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
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    lock_path = root / ".pivot" / "stages" / "p" / "pack@b.lock"
    assert "instance_of: p/pack\n" in lock_path.read_text()
    if moved:
        map_removal_project.ok(
            helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state")
        )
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
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    beside = 'pack(planned)\n    with pipeline.variant("b"):\n        pack(entries)'
    (root / "pipeline.py").write_text(map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", beside))
    map_removal_project.ok(helpers.run_pivot(root, home, "repro", "--no-commit", "p/pack@b"))
    assert map_removal_project.record_instance_of(root, "p/pack@b") is None
    map_removal_project.ok(
        helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state")
    )
    (root / ".state").mkdir(exist_ok=True)
    shutil.move(root / ".pivot" / "stages", root / ".state" / "stages")
    (root / "pipeline.py").write_text(mapped)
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
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    old_stages = root / ".pivot" / "stages"
    new_stages = root / ".state" / "stages"
    map_removal_project.ok(
        helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state")
    )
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


def _move_state_dir(root: pathlib.Path, home: pathlib.Path) -> None:
    """Set `core.state_dir` to `.state`: the state moves there, while every lock stays in
    `.pivot/stages` until a run writes the stage's next lock in `.state/stages`."""
    map_removal_project.ok(
        helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state")
    )


def _move_then_plan(root: pathlib.Path, home: pathlib.Path, plan: Mapping[str, int]) -> None:
    _move_state_dir(root, home)
    map_removal_project.write_plan(root, plan)


def _plan_without_a_move(root: pathlib.Path, home: pathlib.Path, plan: Mapping[str, int]) -> None:
    map_removal_project.write_plan(root, plan)


def _move_with_the_stages_then_plan(
    root: pathlib.Path, home: pathlib.Path, plan: Mapping[str, int]
) -> None:
    """The move, with the stages directory moved by hand into the new state directory."""
    _move_state_dir(root, home)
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


class _Row(NamedTuple):
    """One case of the run after a state directory move: what changes after the project's first
    run, the measured run's extra arguments, the `p/pack` instances that run expands and
    removes, the status of each stage it completes, and `pivot status`'s rows after it."""

    setup: Callable[[pathlib.Path, pathlib.Path], None]
    args: tuple[str, ...]
    expanded: list[str]
    removed: list[str]
    completed: dict[str, str]
    status: dict[str, str]


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "c": 3}),
                args=(),
                expanded=["p/pack@a", "p/pack@c"],
                removed=["p/pack@b"],
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="row-1-drops-a-key",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "b": 2, "c": 3, "d": 4}),
                args=(),
                expanded=["p/pack@a", "p/pack@b", "p/pack@c", "p/pack@d"],
                removed=[],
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
            id="row-2-adds-a-key",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 10, "b": 2, "c": 3}),
                args=(),
                expanded=["p/pack@a", "p/pack@b", "p/pack@c"],
                removed=[],
                completed={
                    "p/plan": "ran",
                    "p/pack@a": "ran",
                    "p/pack@b": "cached",
                    "p/pack@c": "cached",
                },
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"], "cached"),
            ),
            id="row-3-changes-a-file",
        ),
        pytest.param(
            _Row(
                _move_state_dir,
                args=(),
                expanded=["p/pack@a", "p/pack@b", "p/pack@c"],
                removed=[],
                completed=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"], "cached"),
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@b", "p/pack@c"], "cached"),
            ),
            id="row-4-nothing-changes",
        ),
        pytest.param(
            _Row(
                _move_then_restore_the_producer_from_the_run_cache,
                args=(),
                expanded=["p/pack@a", "p/pack@c"],
                removed=["p/pack@b"],
                completed=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="row-5-restored-from-the-run-cache",
        ),
        pytest.param(
            _Row(
                functools.partial(_plan_without_a_move, plan={"a": 1, "c": 3}),
                args=(),
                expanded=["p/pack@a", "p/pack@c"],
                removed=["p/pack@b"],
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="row-6-no-move",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_then_plan, plan={"a": 1, "c": 3}),
                args=("--no-commit",),
                expanded=["p/pack@a", "p/pack@c"],
                removed=[],
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                # A --no-commit run commits no lock: `pivot status` reads the committed state,
                # where `p/plan`'s input changed and `p/pack` is not expanded
                status={"p/plan": "stale", "p/pack": "not_expanded"},
            ),
            id="row-7-no-commit",
        ),
        pytest.param(
            _Row(
                functools.partial(_move_with_the_stages_then_plan, plan={"a": 1, "c": 3}),
                args=(),
                expanded=["p/pack@a", "p/pack@c"],
                removed=["p/pack@b"],
                completed={"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                status=dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
            ),
            id="row-8-stages-moved-by-hand",
        ),
    ],
)
def test_a_run_after_a_state_directory_move_expands_from_the_listing_its_producer_left(
    tmp_path: pathlib.Path, row: _Row
) -> None:
    """After `core.state_dir` moves the state from `.pivot` to `.state`, `p/plan`'s lock from
    the first run stays in `.pivot/stages`. A run in which `p/plan` runs again, or is restored
    from the run cache, writes its lock in `.state/stages`, and must expand `p/pack` from the
    listing it left in that run, not from the old lock's: a key that left the plan is removed
    and never runs, a new key runs, and `pivot status` then finds every stage current. The same
    holds without a move and with the stages directory moved by hand. Under `--no-commit` the
    run expands from the workspace and removes nothing, and `pivot status` still reads the
    committed state."""
    mapped = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")
    root, home = map_removal_project.project(tmp_path, mapped)
    row.setup(root, home)

    ran = helpers.run_pivot(root, home, "repro", "--json", *row.args)

    events = [json.loads(line) for line in ran.stdout.splitlines() if line.startswith("{")]
    expansions = [
        event
        for event in events
        if event["type"] == "stages_expanded" and event["template"] == "p/pack"
    ]
    assert {
        "exit": ran.returncode,
        "expanded": [sorted(event["stages"]) for event in expansions],
        "removed": [event["removed"] if "removed" in event else [] for event in expansions],
        "completed": {
            event["stage"]: event["status"] for event in events if event["type"] == "stage_complete"
        },
    } == {
        "exit": 0,
        "expanded": [row.expanded],
        "removed": [row.removed],
        "completed": row.completed,
    }, ran.stdout + ran.stderr
    assert map_removal_project.status_rows(root, home) == row.status
