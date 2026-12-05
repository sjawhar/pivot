"""Two engine runs in one state-directory record, as a `--watch` or `--serve` session has."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib

_MAPPED = map_removal_project.ONE_FILE_OR_ALL.replace("CALLS", "pack(pipeline.map(planned))")

_CALLER = """\
import json
import pathlib

from pivot import executor, state_dir
from pivot.storage import lock


def statuses(results):
    return {name: str(summary["status"]) for name, summary in results.items()}


def written():
    return dict(state_dir.lock_ordering()["written"])


def main() -> None:
    with state_dir.entry_invocation():
        first = executor.run(max_workers=1)
        print(json.dumps({"first": statuses(first), "after_first": written()}), flush=True)
        # An entry left over, naming the old directory: the next run's start must clear it
        lock.record_lock_written("p/plan", pathlib.Path(".pivot").resolve())
        second = executor.run(max_workers=1)
        # The reason tells a skip on the `.state` lock from a restore out of the run cache, which
        # a skip check reading the old `.pivot` lock would lead to
        print(
            json.dumps(
                {
                    "second": statuses(second),
                    "plan_reason": second["p/plan"]["reason"],
                    "after_second": written(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
"""


def test_a_run_orders_a_kept_stage_by_its_run_records_whatever_entry_was_left_before_it(
    tmp_path: pathlib.Path,
) -> None:
    """When a run ends, the record holds no entry, and the next run's order of a kept stage
    comes from the run records, whatever entry was left before it started.

    After `core.state_dir` moves the state to `.state`, the first run of the two drops key b, so
    `p/plan` runs and writes its lock in `.state/stages`, while its older lock stays in
    `.pivot/stages`. The second run finds `p/plan` current: the run record the first run left
    names the `.state` lock, and an entry naming `.pivot` left before the second run started
    does not count."""
    root, home = map_removal_project.project(tmp_path, _MAPPED)
    map_removal_project.ok(
        helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state")
    )
    map_removal_project.write_plan(root, {"a": 1, "c": 3})
    script = tmp_path / "caller.py"
    script.write_text(_CALLER)

    ran = helpers.run_cli(root, home, sys.executable, str(script))

    assert {
        "exit": ran.returncode,
        "printed": [json.loads(line) for line in ran.stdout.splitlines() if line.startswith("{")],
    } == {
        "exit": 0,
        "printed": [
            {
                "first": {"p/plan": "ran", "p/pack@a": "cached", "p/pack@c": "cached"},
                "after_first": {},
            },
            {
                "second": dict.fromkeys(["p/plan", "p/pack@a", "p/pack@c"], "cached"),
                "plan_reason": "unchanged (generation)",
                "after_second": {},
            },
        ],
    }, ran.stdout + ran.stderr
