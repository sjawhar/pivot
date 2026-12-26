"""The restart proof of an incremental stage while `core.state_dir` moves the state.

A stage that keeps an incremental output commits a restart proof beside its lock
(`lock.restart_proof_path`), so that a lock an older pivot wrote in that lock's place is caught
(`lock.restart_proofs`). After `core.state_dir` moves the state from `.pivot` to `.state`, the
stage can have a lock in each stages directory; the restart proof that counts is the one beside
the lock that is current.
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot.storage import lock
from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import subprocess

_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, incremental, stage


@stage
def grow(raw: str, previous: str) -> Annotated[str, incremental]:
    return previous + raw


with Pipeline("p") as pipeline:
    grow(pipeline.input("in.txt"), pipeline.previous())
"""
"""`p/grow` appends its input to the output it wrote last: an incremental file output."""

_REFUSED = "  - p/grow: "
"""How `pivot repro` starts the line of its refusal that gives `p/grow`'s reason."""


def _run_over(root: pathlib.Path, home: pathlib.Path, text: str) -> None:
    (root / "data" / "raw" / "in.txt").write_text(text)
    helpers.ok(helpers.run_pivot(root, home, "repro"))


def _fallen_back_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """`_PIPELINE` run under `.pivot`; then `core.state_dir` set to `.state` and a run over a new
    input, which writes `p/grow`'s lock and restart proof in `.state/stages`; then a run over
    another input while `.state` itself cannot be written (its `locks` directory made first, the
    mode of `.state` alone set to 0o555), so the run falls back to `.pivot` and writes the
    stage's lock and restart proof in `.pivot/stages`; then `.state` writable again (0o755).

    The run records then name `p/grow`'s `.pivot` lock as written last, so it is current, and
    `.state/stages` keeps the older lock. Root ignores directory permission bits, so a test
    that builds this skips as root."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "data" / "raw").mkdir(parents=True)
    _run_over(root, home, "a")
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.state_dir", ".state"))
    _run_over(root, home, "b")
    with map_removal_project.state_dir_unwritable(root):
        _run_over(root, home, "c")
    return root, home


def _as_an_older_pivot_wrote_it(lock_path: pathlib.Path) -> None:
    """Rewrite a lock that records only files as an older pivot wrote it: the same entries, at
    the top level where every released pivot reads them, under schema 2. This pivot reads it
    as such a lock (`older_format`)."""
    document = yaml.safe_load(lock_path.read_text())
    document.update(document.pop("records", {}))
    document["schema_version"] = 2
    lock_path.write_text(yaml.safe_dump(document, sort_keys=False))


def _helper_refusal_reasons(proc: subprocess.CompletedProcess[str]) -> list[str]:
    """Each reason the command's refusal gives for `p/grow`, once."""
    return sorted(
        {
            line.removeprefix(_REFUSED)
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith(_REFUSED)
        }
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
def test_status_lists_and_repro_refuses_by_the_restart_proof_beside_the_current_lock(
    tmp_path: pathlib.Path,
) -> None:
    """After a run that fell back to `.pivot` while `.state` could not be written, `p/grow`'s
    current lock is its `.pivot` one, and `.state/stages` keeps the older lock of the run
    before. When an older pivot rewrote that current lock over this pivot's, with this pivot's
    restart proof still beside it in `.pivot/stages`, and `.state/stages` holds no restart proof
    of the stage, the proof that counts is the one beside the lock each command reads.
    `pivot status` lists `p/grow` refused with that reason. `pivot repro --dry-run` and
    `pivot repro` refuse it before any stage with one reason, which names that `.pivot` lock
    and the proof beside it, and both exit 1."""
    root, home = _fallen_back_project(tmp_path)
    _as_an_older_pivot_wrote_it(root / ".pivot" / "stages" / "p" / "grow.lock")
    (root / ".state" / "stages" / "p" / "grow.incremental").unlink()

    status = helpers.run_pivot(root, home, "status", "--stages-only", "--json")
    dry_run = helpers.run_pivot(root, home, "repro", "--dry-run", "--json")
    ran = helpers.run_pivot(root, home, "repro")

    output = "\n".join(proc.stdout + proc.stderr for proc in (status, dry_run, ran))
    helpers.ok(status)
    reason = lock.restarted_reason(
        lock.StageLock("p/grow", pathlib.Path(".pivot", "stages")),
        [pathlib.Path(".pivot", "stages", "p", "grow.incremental")],
    )
    assert {
        "status": {row["name"]: row["reason"] for row in json.loads(status.stdout)["stages"]},
        "dry run": _helper_refusal_reasons(dry_run),
        "dry run exit": dry_run.returncode,
        "run": _helper_refusal_reasons(ran),
        "run exit": ran.returncode,
    } == {
        "status": {"p/grow": f"Refused: {reason}"},
        "dry run": [reason],
        "dry run exit": 1,
        "run": [reason],
        "run exit": 1,
    }, output
