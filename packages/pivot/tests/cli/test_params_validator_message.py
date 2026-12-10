"""A `params.yaml` value a validator of a stage's own params model refuses is refused at load in
that validator's words, without pydantic's `Value error, ` prefix."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from conftest import isolated_pivot_dir
from pivot import cli

if TYPE_CHECKING:
    import pathlib

    import click.testing

# A pipeline whose params model has a field validator of its own, which refuses 0
_POSITIVE_SCALE_PIPELINE = """\
import pandas as pd
import pydantic

from pivot import Pipeline, StageParams, stage


class ScaleParams(StageParams):
    factor: int = 10

    @pydantic.field_validator("factor")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be positive")
        return value


@stage
def scale(numbers: pd.DataFrame, params: ScaleParams) -> pd.DataFrame:
    return numbers * params.factor


with Pipeline("smoke") as pipeline:
    scale(pipeline.input("numbers.csv"), params=ScaleParams())
"""


@pytest.mark.parametrize("args", [["repro"], ["status"]], ids=["repro", "status"])
def test_params_value_its_own_validator_refuses_is_named_without_pydantic_s_prefix(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str]
) -> None:
    """The refusal names the key, the field, the value and the validator's message, exits 1 and
    runs no stage."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
        (cwd / "params.yaml").write_text("smoke/scale:\n  factor: 0\n")
        (cwd / "pipeline.py").write_text(_POSITIVE_SCALE_PIPELINE)

        result = runner.invoke(cli.cli, args)

    assert result.exit_code == 1, result.output
    assert (
        "params.yaml key 'smoke/scale': field 'factor' value 0 is invalid for "
        + "ScaleParams: must be positive"
    ) in result.output, result.output
    assert "Value error" not in result.output, result.output
    assert not (cwd / "data" / "smoke").exists(), "No stage may run with a refused params.yaml"
