"""A `params.yaml` value a validator of a stage's own params model refuses is named in that
validator's words, without pydantic's `Value error, ` prefix: in the refusal at load of a command
that loads params, and in the reason of the stage that cannot run in one that decides stages."""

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


_MESSAGE = "field 'factor' value 0 is invalid for ScaleParams: must be positive"


@pytest.mark.parametrize(
    ("args", "exit_code", "named"),
    [
        pytest.param(["repro"], 1, _MESSAGE, id="repro"),
        pytest.param(["status"], 0, _MESSAGE, id="status"),
        pytest.param(
            ["params", "show"], 1, f"params.yaml key 'smoke/scale': {_MESSAGE}", id="params-show"
        ),
    ],
)
def test_params_value_its_own_validator_refuses_is_named_without_pydantic_s_prefix(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    args: list[str],
    exit_code: int,
    named: str,
) -> None:
    """The message names the field, the value and the validator's message, and no stage runs:
    `pivot params show` refuses at load, naming the key; `pivot repro` fails the stage and
    `pivot status` lists it stale, each with the message as the stage's reason."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
        (cwd / "params.yaml").write_text("smoke/scale:\n  factor: 0\n")
        (cwd / "pipeline.py").write_text(_POSITIVE_SCALE_PIPELINE)

        result = runner.invoke(cli.cli, args)

    assert result.exit_code == exit_code, result.output
    assert named in result.output, result.output
    assert "Value error" not in result.output, result.output
    assert not (cwd / "data" / "smoke").exists(), "No stage may run with an invalid params value"
