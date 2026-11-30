"""`pivot repro <dir>/pipeline.py` and the mapped stages of the file it names.

A plain `pivot repro` in <dir> expands a mapped stage (`pipeline.map`) and runs each instance,
so a path target naming that file runs them too; before this, the target left them out and
exited 0, and the outputs and locks differed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from conftest import isolated_pivot_dir
from pivot import cli

if TYPE_CHECKING:
    import pathlib

    import click.testing

_SUB_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def part() -> dict:
    return {"part": 1}


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str) -> str:
    return entry * 2


with Pipeline("sub") as pipeline:
    part()
    cut(pipeline.map(plan()))
"""

_ROOT_PIPELINE = """\
from pivot import Pipeline, stage
from sub.pipeline import pipeline as sub


@stage
def total() -> dict:
    return {"total": 2}


with Pipeline("root") as pipeline:
    total()
    pipeline.include(sub)
"""


def _write_project(root: pathlib.Path) -> None:
    (root / "sub").mkdir()
    (root / "sub" / "pipeline.py").write_text(_SUB_PIPELINE)
    (root / "pipeline.py").write_text(_ROOT_PIPELINE)


def _outputs_and_locks(root: pathlib.Path) -> dict[str, bytes]:
    """Every file a run wrote under data/ and .pivot/stages/, by its path from root."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for top in ("data", ".pivot/stages")
        for path in sorted((root / top).rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("target", "plain_from"),
    [
        pytest.param("pipeline.py", ".", id="root"),
        pytest.param("sub/pipeline.py", "sub", id="subdir"),
    ],
)
def test_repro_pipeline_file_target_runs_its_mapped_stages(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    plain_from: str,
) -> None:
    """`pivot repro <dir>/pipeline.py` expands and runs the mapped stage `pivot repro` in <dir>
    runs, and writes the same outputs and locks."""
    with isolated_pivot_dir(runner, tmp_path) as plain:
        _write_project(plain)
        monkeypatch.chdir(plain / plain_from)
        expected = runner.invoke(cli.cli, ["repro"])
    with isolated_pivot_dir(runner, tmp_path) as targeted:
        _write_project(targeted)
        result = runner.invoke(cli.cli, ["repro", target])

    assert expected.exit_code == 0, expected.output
    assert result.exit_code == 0, result.output
    written = _outputs_and_locks(targeted)
    assert "data/sub/cut@a.txt" in written, result.output
    assert "data/sub/cut@b.txt" in written, result.output
    assert written == _outputs_and_locks(plain)


def test_repro_dry_run_of_a_pipeline_file_target_lists_its_mapped_stages(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot repro --dry-run pipeline.py` names the discovered file: it reports what
    `pivot repro --dry-run` reports, the mapped stage's pending expansion included."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_project(cwd)
        plain = runner.invoke(cli.cli, ["repro", "--dry-run"])
        targeted = runner.invoke(cli.cli, ["repro", "--dry-run", "pipeline.py"])

    assert plain.exit_code == 0, plain.output
    assert "sub/cut" in plain.output, plain.output
    assert targeted.exit_code == 0, targeted.output
    assert targeted.output == plain.output
