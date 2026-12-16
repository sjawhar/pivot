"""A stage whose fingerprint cannot be computed, a fault in how that stage is written, is that
stage's own fault: the run fails it alone, and every surface that predicts or decides the run
names it cannot_run with the fingerprint's error."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

# p/broken reads globals(), which fingerprinting refuses; p/first, above it, is fine
_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def first() -> str:
    return "first"


@stage
def broken(first: str) -> str:
    return first + str(len(globals()))


with Pipeline("p") as pipeline:
    broken(first=first())
"""


def test_a_stage_definition_error_fails_that_stage_alone_on_every_surface(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot repro` runs p/first and fails p/broken alone with the fingerprint's error, and exits
    1. Each prediction, `pivot status`, `stage_decisions` and the RPC name every stage as the run
    does, p/broken cannot_run with no run key, and the dry run gives the run's reason."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)

    predicted = agreement._prediction(root)
    ran = agreement._run(root)

    agreement.assert_agree(predicted, ran)
    assert isinstance(predicted, agreement._Predicted)
    assert isinstance(ran, agreement._Ran)
    assert ran.returncode == 1, ran.stderr
    assert ran["p/first"].outcome == "run", ran
    assert (ran["p/broken"].outcome, ran["p/broken"].run_key) == ("cannot_run", None), ran
    (failed,) = [
        event
        for event in ran.events
        if event["type"] == "stage_complete" and event["stage"] == "p/broken"
    ]
    reason = failed["reason"]
    assert isinstance(reason, str), failed
    assert "Stage 'p/broken': fingerprinting failed" in reason, reason
    assert "globals()" in reason, reason
    assert predicted.rows["dry_run"]["p/broken"]["reason"] == reason, predicted.rows["dry_run"]


def test_commit_fails_a_stage_whose_fingerprint_fails_naming_it_once(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot commit` with no stage named fails p/broken with the fingerprint's error, on one
    line that names the stage once, and exits 1."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)

    committed = helpers.run_pivot(root, home, "commit")

    out = committed.stdout + committed.stderr
    assert committed.returncode == 1, out
    (line,) = [line for line in out.splitlines() if "fingerprinting failed" in line]
    assert line.count("p/broken") == 1, out
    assert "Stage 'p/broken': fingerprinting failed" in line, out
    assert "globals()" in line, out
