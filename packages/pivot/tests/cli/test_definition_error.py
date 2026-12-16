"""A stage whose fingerprint cannot be computed, a fault in how that stage is written, is that
stage's own fault: the run fails it alone, once the producers it waits on are current, and every
surface that predicts or decides the run names it as the run meets it. A watch session waits on
it with its pipeline invalid, and the predictions of that session refuse with its error."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anyio

from pivot.engine import engine as engine_mod
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

    from pivot.registry import PipelineLike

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


def _error_line(output: str) -> str:
    """The one line of ``output`` that gives the command's error."""
    (line,) = [line for line in output.splitlines() if line.startswith("Error: ")]
    return line


def test_a_stage_definition_error_waits_on_a_stage_that_runs_then_fails_alone(
    tmp_path: pathlib.Path,
) -> None:
    """Every prediction, `pivot status`, `stage_decisions` and the RPC decide p/broken waits on
    p/first, which runs: the run fingerprints p/broken only when it settles it. `pivot repro` runs
    p/first, fails p/broken alone, cannot_run with no run key and the fingerprint's error as its
    reason, and exits 1; once p/first is current, `stage_decisions` names p/broken as the run
    does (``agreement.assert_agree``), with the run's reason."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)

    predicted = agreement._prediction(root)
    ran = agreement._run(root)

    agreement.assert_agree(predicted, ran)
    assert isinstance(ran, agreement._Ran)
    for surface, rows in predicted.items():
        assert rows["p/broken"] == agreement.Seen("waits", None, ["p/first"]), surface
    assert ran.returncode == 1, ran.stderr
    assert ran["p/first"].outcome == "run", ran
    assert ran["p/broken"] == agreement.Seen("cannot_run", None, []), ran
    (failed,) = [
        event
        for event in ran.events
        if event["type"] == "stage_complete" and event["stage"] == "p/broken"
    ]
    reason = failed["reason"]
    assert isinstance(reason, str), failed
    assert "Stage 'p/broken': fingerprinting failed" in reason, reason
    assert "globals()" in reason, reason
    decided = {row["stage"]: row for row in agreement._api_rows(root)}["p/broken"]
    assert (decided["outcome"], decided["reason"]) == ("cannot_run", reason), decided


async def _session_error(pipeline: PipelineLike) -> str | None:
    """The error a watch session on ``pipeline`` shows after its startup snapshot, None where it
    finds the pipeline valid and starts its first run."""
    async with engine_mod.Engine(pipeline=pipeline) as eng:
        await eng._fingerprint_watched_stages()
        return eng._pipeline_error


def test_a_watch_session_waits_on_a_definition_error_and_its_predictions_refuse_with_it(
    tmp_path: pathlib.Path,
) -> None:
    """A watch session's startup snapshot meets p/broken's fingerprint error and waits with its
    pipeline invalid; `repro --watch --dry-run` and `repro --watch --explain`, the predictions of
    that session's first run, exit 1 with the error the session shows."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)

    with agreement._loaded(root) as pipeline:
        shown = anyio.run(_session_error, pipeline)
    predictions = {
        args: helpers.run_pivot(root, home, *args)
        for args in (("repro", "--watch", "--dry-run"), ("repro", "--watch", "--explain"))
    }

    assert shown is not None, "the session found its pipeline valid"
    assert "Stage 'p/broken': fingerprinting failed" in shown, shown
    for args, proc in predictions.items():
        assert proc.returncode == 1, (args, proc.stdout + proc.stderr)
        assert _error_line(proc.stderr) == f"Error: {shown}", (args, proc.stderr)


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
