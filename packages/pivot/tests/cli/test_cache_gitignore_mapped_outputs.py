"""A mapped stage's instance outputs inside a cache in the project stay visible to git.

Pivot refuses a pipeline whose stage outputs lie inside a cache directory that gets its own `*`
ignore file (`discovery.refuse_cache_overlaps`). A mapped stage lists no instance when the
pipeline is composed: its instances (`p/score@a`, `p/score@b`) and their outputs exist only once
a run expands it. So the check places each instance output with its key left open
(`metrics/p/score@<key>.yaml`) and refuses `cache.dir: metrics`, which holds them all, before the
run's first commit (`p/plan`'s) creates the cache root with its `*` file and the instance outputs
land under it, hidden.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

_PIPELINE_HEAD = """\
from typing import Annotated

from pivot import Pipeline, directory, metric, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def score(text: str) -> Annotated[dict[str, float], metric]:
    return {"length": float(len(text))}


"""

_MAPPED = (
    _PIPELINE_HEAD
    + """\
with Pipeline("p") as pipeline:
    score(pipeline.map(plan()))
"""
)

_PLAIN = (
    _PIPELINE_HEAD
    + """\
with Pipeline("p") as pipeline:
    plan()
    score(pipeline.input("input.txt", t=str))
"""
)


def _helper_listed(root: pathlib.Path, home: pathlib.Path, path: str) -> list[str]:
    status = helpers.run_cli(
        root, home, "git", "status", "--porcelain", "--untracked-files=all", "--", path
    )
    assert status.returncode == 0, status.stderr
    return status.stdout.splitlines()


@pytest.mark.parametrize(
    ("pipeline", "outputs"),
    [
        pytest.param(_PLAIN, ["metrics/p/score.yaml"], id="a-stage-the-pipeline-lists"),
        pytest.param(
            _MAPPED,
            ["metrics/p/score@a.yaml", "metrics/p/score@b.yaml"],
            id="instances-of-a-mapped-stage",
        ),
    ],
)
def test_no_stage_output_inside_a_cache_in_the_project_is_hidden_from_git(
    tmp_path: pathlib.Path, pipeline: str, outputs: list[str]
) -> None:
    """Either the run is refused before it writes anything, or every stage output it wrote is
    still listed by git."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: metrics\n")
    (root / "pipeline.py").write_text(pipeline)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("input\n")

    result = helpers.run_pivot(root, home, "repro")

    output = result.stdout + result.stderr
    if result.returncode != 0:
        assert "metrics" in output and "p/score" in output, output
        assert not os.path.lexists(root / "metrics"), "a refused run creates no cache"
        return
    for relpath in outputs:
        assert (root / relpath).is_file(), f"precondition: the run wrote {relpath}\n{output}"
        assert _helper_listed(root, home, relpath) == [f"?? {relpath}"], (
            f"git does not list the stage output {relpath}; "
            + f"metrics/.gitignore holds {(root / 'metrics' / '.gitignore').read_bytes()!r}"
        )
