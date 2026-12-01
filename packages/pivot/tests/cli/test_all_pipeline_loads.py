"""CLI behavior when only some discovered pipelines load."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from conftest import isolated_pivot_dir
from pivot import cli

if TYPE_CHECKING:
    import pathlib

    import click.testing


_GOOD_PIPELINE = """\
from pivot import Pipeline, stage

@stage
def generate() -> str:
    return "kept output"

with Pipeline("good") as pipeline:
    generate()
"""


@pytest.mark.parametrize(
    ("args", "outputs"),
    [
        pytest.param(["list", "--all"], [], id="list"),
        pytest.param(["status", "--all", "--stages-only"], [], id="status"),
        pytest.param(["repro", "--all"], ["kept output"], id="repro"),
        pytest.param(["run", "--all", "good/generate"], ["kept output"], id="run"),
    ],
)
def test_all_processes_the_valid_pipeline_but_fails_when_others_cannot_load(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str], outputs: list[str]
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_GOOD_PIPELINE)
        (cwd / "broken").mkdir()
        (cwd / "broken" / "pipeline.py").write_text('raise ValueError("invalid stage settings")\n')
        (cwd / "exited").mkdir()
        (cwd / "exited" / "pipeline.py").write_text("raise SystemExit(9)\n")

        result = runner.invoke(cli.cli, args)
        written = [p.read_text() for p in (cwd / "data" / "good").glob("generate.txt")]

    assert "good/generate" in result.stdout, result.output
    assert written == outputs, result.output
    assert "broken/pipeline.py" in result.stderr, result.stderr
    assert "invalid stage settings" in result.stderr, result.stderr
    assert "exited/pipeline.py" in result.stderr, result.stderr
    assert "sys.exit(9)" in result.stderr, result.stderr
    assert result.exit_code == 1, result.output


@pytest.mark.parametrize(
    "non_pivot_code",
    [
        pytest.param("another_tools_config = 3\n", id="no-pipeline"),
        pytest.param("pipeline = 3\n", id="not-a-pivot-pipeline"),
    ],
)
def test_all_keeps_success_with_a_file_that_declares_no_pivot_pipeline(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, non_pivot_code: str
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_GOOD_PIPELINE)
        (cwd / "other").mkdir()
        (cwd / "other" / "pipeline.py").write_text(non_pivot_code)
        result = runner.invoke(cli.cli, ["list", "--all", "--json"])

    assert result.exit_code == 0, result.output
    assert [stage["name"] for stage in json.loads(result.stdout)["stages"]] == ["good/generate"]
