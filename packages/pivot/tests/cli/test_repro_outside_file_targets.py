"""`pivot repro` given two pipeline.py files from outside the project.

A pipeline.py outside the project loads in an import session of its own, so it runs only when
named alone. Two such files from different directories would each need their own session, and
the second load would end the first one's: the first file's stage, which calls an
`lru_cache` function, would then fail with a PicklingError.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from conftest import isolated_pivot_dir
from pivot import cli

if TYPE_CHECKING:
    import pathlib

    import click.testing


def _write_outside(directory: pathlib.Path, name: str) -> None:
    """A pipeline.py whose one stage calls an lru_cache function from a module beside it."""
    directory.mkdir()
    (directory / f"{name}_memo.py").write_text(
        "import functools\n\n\n@functools.lru_cache\ndef triple(n: int) -> int:\n"
        + "    return n * 3\n"
    )
    (directory / "pipeline.py").write_text(
        f"import {name}_memo\nfrom pivot import Pipeline, stage\n\n\n"
        + f'@stage\ndef far() -> dict:\n    return {{"far": {name}_memo.triple(1)}}\n\n\n'
        + f'with Pipeline("{name}") as pipeline:\n    far()\n'
    )


def test_two_pipeline_files_outside_the_project_are_refused(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Two outside pipeline.py targets each need an import session of their own, so the
    command refuses them before the run and writes nothing. No stage fails with a
    PicklingError."""
    _write_outside(tmp_path / "outside_a", "alpha")
    _write_outside(tmp_path / "outside_b", "beta")
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline, stage\n\n\n"
            + '@stage\ndef total() -> dict:\n    return {"total": 2}\n\n\n'
            + 'with Pipeline("root") as pipeline:\n    total()\n'
        )

        result = runner.invoke(
            cli.cli, ["repro", "../outside_a/pipeline.py", "../outside_b/pipeline.py"]
        )

        assert result.exit_code != 0, result.output
        assert "PicklingError" not in result.output, result.output
        assert "is outside the project" in result.output, result.output
        assert not list(cwd.rglob("*.lock")), "a refused command runs no stage"
        assert not (cwd / "data").exists(), "a refused command writes no output"
