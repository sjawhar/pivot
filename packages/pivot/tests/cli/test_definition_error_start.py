"""A stage whose fingerprint cannot be computed, a fault in how the pipeline is written, refuses
the run at its start, before any stage, and each prediction of that run refuses with the same
error."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests import helpers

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


def _error_line(output: str) -> str:
    """The one line of ``output`` that gives the command's error."""
    (line,) = [line for line in output.splitlines() if line.startswith("Error: ")]
    return line


def test_a_stage_definition_error_refuses_the_run_and_its_predictions_before_any_stage(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot repro` refuses at its start with the fingerprint's error, and runs no stage, not
    even p/first, which comes before p/broken; `repro --dry-run`, `repro --explain` and
    `run p/broken --dry-run` refuse with that same error."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)

    predictions = {
        args: helpers.run_pivot(root, home, *args)
        for args in (
            ("repro", "--dry-run"),
            ("repro", "--explain"),
            ("run", "p/broken", "--dry-run"),
        )
    }
    ran = helpers.run_pivot(root, home, "repro")

    out = ran.stdout + ran.stderr
    assert ran.returncode == 1, out
    refusal = _error_line(ran.stderr)
    assert "Stage 'p/broken': fingerprinting failed" in refusal, out
    assert "globals()" in refusal, out
    assert not (root / "data" / "p" / "first.txt").exists(), f"p/first ran:\n{out}"
    assert not (root / ".pivot" / "stages" / "p" / "first.lock").exists(), f"p/first ran:\n{out}"
    for args, proc in predictions.items():
        assert proc.returncode == 1, (args, proc.stdout + proc.stderr)
        assert _error_line(proc.stderr) == refusal, (args, proc.stderr)
