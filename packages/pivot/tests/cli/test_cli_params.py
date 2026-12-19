from __future__ import annotations

import hashlib
import hmac
import json
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import cli, compose, discovery, exceptions, git, project, stage_def, yaml_config
from pivot.show import params as params_mod
from pivot.types import ChangeType, OutputFormat
from tests import deep_input_support, helpers
from tests import recursion_gc_support as recursion_support

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing
    from pytest_mock import MockerFixture


# =============================================================================
# Module-level StageParams classes for annotation-based registration
# =============================================================================


class _TrainParams(stage_def.StageParams):
    lr: float = 0.01
    epochs: int = 10


class _SimpleParams(stage_def.StageParams):
    x: int = 1


class _PrecisionParams(stage_def.StageParams):
    lr: float = 0.123456789


class _ChangedParams(stage_def.StageParams):
    x: int = 2


# =============================================================================
# Module-level stage functions
# =============================================================================


@compose.stage
def train(params: _TrainParams) -> None:
    pass


@compose.stage
def stage_simple(params: _SimpleParams) -> None:
    pass


@compose.stage
def stage_a(params: _SimpleParams) -> None:
    pass


@compose.stage
def stage_b(params: _SimpleParams) -> None:
    pass


@compose.stage
def stage_c(params: _SimpleParams) -> None:
    pass


@compose.stage
def stage_precision(params: _PrecisionParams) -> None:
    pass


@compose.stage
def stage_changed(params: _ChangedParams) -> None:
    pass


def _head_lock(stage_name: str, params: dict[str, object]) -> tuple[dict[str, bytes], str]:
    """HEAD lock-file content and HEAD's commit for ``git.read_files_at_commit`` (path keyed by
    qualified name)."""
    content = yaml.dump(
        {"schema_version": 3, "code_manifest": {}, "params": params, "deps": [], "outs": []}
    )
    return {f".pivot/stages/{stage_name}.lock": content.encode()}, (
        "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
    )


# =============================================================================
# Params Show Tests
# =============================================================================


def test_params_show_help(runner: click.testing.CliRunner) -> None:
    """params show command shows help."""
    result = runner.invoke(cli.cli, ["params", "show", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.output
    assert "--md" in result.output
    assert "--precision" in result.output


def test_params_show_no_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shows no params message when no stages registered."""
    monkeypatch.chdir(mock_discovery.root)

    result = runner.invoke(cli.cli, ["params", "show"])

    assert result.exit_code == 0
    assert "No parameters found" in result.output


def test_params_show_with_params(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shows params from registered stage."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        train(params=_TrainParams())

    result = runner.invoke(cli.cli, ["params", "show"])

    assert result.exit_code == 0
    assert "train" in result.output
    assert "lr" in result.output
    assert "0.01" in result.output


def test_params_show_json_format(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """params show --json outputs valid JSON."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_simple(params=_SimpleParams())

    result = runner.invoke(cli.cli, ["params", "show", "--json"])

    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert parsed["test/stage_simple"]["x"] == 1


def test_params_show_md_format(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """params show --md outputs markdown table."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_simple(params=_SimpleParams())

    result = runner.invoke(cli.cli, ["params", "show", "--md"])

    assert result.exit_code == 0
    assert "|" in result.output
    assert "---" in result.output


def test_params_show_specific_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """params show filters to specific stages."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_a(params=_SimpleParams())
        stage_b(params=_SimpleParams())
        stage_c(params=_SimpleParams())

    result = runner.invoke(cli.cli, ["params", "show", "test/stage_a", "test/stage_c"])

    assert result.exit_code == 0, result.output
    assert "test/stage_a" in result.output
    assert "test/stage_c" in result.output
    assert "test/stage_b" not in result.output


def test_params_show_bare_stage_name_resolves(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """params show accepts a bare stage name in a single-pipeline project (names.py design)."""
    with mock_discovery:
        stage_a(params=_SimpleParams())
        stage_b(params=_SimpleParams())

    result = runner.invoke(cli.cli, ["params", "show", "stage_a"])

    assert result.exit_code == 0, result.output
    assert "test/stage_a" in result.output
    assert "test/stage_b" not in result.output


def test_params_show_precision(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """params show respects --precision flag."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_precision(params=_PrecisionParams())

    result = runner.invoke(cli.cli, ["params", "show", "--precision", "2"])

    assert result.exit_code == 0
    assert "0.12" in result.output
    assert "0.123456789" not in result.output


# =============================================================================
# Params Diff Tests
# =============================================================================


def test_params_diff_help(runner: click.testing.CliRunner) -> None:
    """params diff command shows help."""
    result = runner.invoke(cli.cli, ["params", "diff", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.output
    assert "--md" in result.output
    assert "--precision" in result.output


@pytest.mark.parametrize(
    "options",
    [pytest.param((), id="plain"), pytest.param(("--md",), id="md")],
)
def test_params_diff_no_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    options: tuple[str, ...],
) -> None:
    """With no stage registered, the text forms say no parameters were found. The --json form
    prints the empty list of changes instead
    (``test_params_diff_json_with_no_parameters_writes_an_empty_list``)."""
    monkeypatch.chdir(mock_discovery.root)

    result = runner.invoke(cli.cli, ["params", "diff", *options])

    assert result.exit_code == 0, result.output
    assert result.stdout == "No parameters found in registered stages.\n", result.stdout


def test_params_diff_no_changes(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Shows no changes when params match HEAD."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_simple(params=_SimpleParams())

    mocker.patch.object(
        git, "read_files_at_commit", return_value=_head_lock("test/stage_simple", {"x": 1})
    )

    result = runner.invoke(cli.cli, ["params", "diff"])

    assert result.exit_code == 0
    assert "No parameter changes" in result.output


def test_params_diff_with_changes(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Shows diff when params changed from HEAD."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_changed(params=_ChangedParams())

    mocker.patch.object(
        git, "read_files_at_commit", return_value=_head_lock("test/stage_changed", {"x": 1})
    )

    result = runner.invoke(cli.cli, ["params", "diff"])

    assert result.exit_code == 0
    assert "modified" in result.output
    assert "stage" in result.output


def test_params_diff_json_format(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """params diff --json outputs valid JSON."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_changed(params=_ChangedParams())

    mocker.patch.object(
        git, "read_files_at_commit", return_value=_head_lock("test/stage_changed", {"x": 1})
    )

    result = runner.invoke(cli.cli, ["params", "diff", "--json"])

    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert len(parsed) == 1
    assert parsed[0]["change_type"] == "modified"


# A pipeline.py that registers no stage
_EMPTY_PIPELINE = """\
from pivot import Pipeline

with Pipeline("p") as pipeline:
    pass
"""

_NO_GIT_WARNING = "Warning: Not in a git repository or no commits yet.\n"


@pytest.mark.parametrize(
    ("pipeline_code", "stderr"),
    [
        pytest.param(_EMPTY_PIPELINE, "", id="no-stage"),
        pytest.param(
            helpers.one_stage_pipeline_code("p", "plan"),
            _NO_GIT_WARNING,
            id="stage-without-params",
        ),
    ],
)
def test_params_diff_json_with_no_parameters_writes_an_empty_list(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, pipeline_code: str, stderr: str
) -> None:
    """With no parameters to compare, `params diff --json` writes the empty list of changes it
    writes when none changed, so stdout holds one JSON document. Stderr holds the discovery log,
    and the warning that .git holds no commit once a stage's HEAD lock is looked up."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(pipeline_code)

        result = runner.invoke(cli.cli, ["params", "diff", "--json"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert result.stdout == "[]\n", result.stdout
    discovered = f"Discovered {cwd / 'pipeline.py'}\nLoaded pipeline: p\n"
    assert result.stderr == discovered + stderr, result.stderr


def test_params_diff_md_format(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """params diff --md outputs markdown table."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_changed(params=_ChangedParams())

    mocker.patch.object(
        git, "read_files_at_commit", return_value=_head_lock("test/stage_changed", {"x": 1})
    )

    result = runner.invoke(cli.cli, ["params", "diff", "--md"])

    assert result.exit_code == 0
    assert "|" in result.output
    assert "---" in result.output


# =============================================================================
# Command Group Tests
# =============================================================================


def test_params_group_help(runner: click.testing.CliRunner) -> None:
    """Params group shows subcommands."""
    result = runner.invoke(cli.cli, ["params", "--help"])
    assert result.exit_code == 0
    assert "show" in result.output
    assert "diff" in result.output


def test_params_in_main_help(runner: click.testing.CliRunner) -> None:
    """Params command appears in main help."""
    result = runner.invoke(cli.cli, ["--help"])
    assert result.exit_code == 0
    assert "params" in result.output


# =============================================================================
# Error Handling Tests
# =============================================================================


def test_params_show_unknown_stage_error(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """params show errors on unknown stage names."""
    monkeypatch.chdir(mock_discovery.root)

    result = runner.invoke(cli.cli, ["params", "show", "nonexistent_stage"])

    assert result.exit_code != 0
    assert "Unknown stage(s): nonexistent_stage" in result.output


def test_params_diff_unknown_stage_error(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """params diff errors on unknown stage names."""
    monkeypatch.chdir(mock_discovery.root)

    result = runner.invoke(cli.cli, ["params", "diff", "nonexistent_stage"])

    assert result.exit_code != 0
    assert "Unknown stage(s): nonexistent_stage" in result.output


def test_params_diff_no_git_warning(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """params diff warns when not in git repo."""
    monkeypatch.chdir(mock_discovery.root)

    with mock_discovery:
        stage_simple(params=_SimpleParams())

    mocker.patch.object(git, "read_files_at_commit", return_value=({}, None))
    mocker.patch.object(git, "is_git_repo_with_head", return_value=False)

    result = runner.invoke(cli.cli, ["params", "diff"])

    assert result.exit_code == 0
    assert "Warning: Not in a git repository" in result.output


# =============================================================================
# Pipeline Discovery Tests
# =============================================================================


def test_params_show_without_prior_run_discovers_pipeline(
    runner: click.testing.CliRunner,
    test_pipeline: compose.Pipeline,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pivot params show discovers pipeline without needing prior command."""
    monkeypatch.chdir(test_pipeline.root)
    (test_pipeline.root / ".pivot").mkdir(exist_ok=True)

    # Mock discover_pipeline to return the test pipeline
    mocker.patch.object(discovery, "discover_pipeline", return_value=test_pipeline)
    mocker.patch.object(project, "_project_root_cache", test_pipeline.root)
    # IMPORTANT: Do NOT mock get_pipeline_from_context - we want to test that
    # ensure_stages_registered() is called and populates the context

    result = runner.invoke(cli.cli, ["params", "show"])

    # Should not raise NoPipelineError - discovery should have been called
    assert "No pipeline found" not in result.output, f"Output: {result.output}"
    assert result.exit_code == 0, f"Output: {result.output}"


def test_params_diff_without_prior_run_discovers_pipeline(
    runner: click.testing.CliRunner,
    test_pipeline: compose.Pipeline,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pivot params diff discovers pipeline without needing prior command."""
    monkeypatch.chdir(test_pipeline.root)
    (test_pipeline.root / ".pivot").mkdir(exist_ok=True)

    # Mock discover_pipeline to return the test pipeline
    mocker.patch.object(discovery, "discover_pipeline", return_value=test_pipeline)
    mocker.patch.object(project, "_project_root_cache", test_pipeline.root)
    # IMPORTANT: Do NOT mock get_pipeline_from_context - we want to test that
    # ensure_stages_registered() is called and populates the context

    result = runner.invoke(cli.cli, ["params", "diff"])

    # Should not raise NoPipelineError - discovery should have been called
    assert "No pipeline found" not in result.output, f"Output: {result.output}"
    assert result.exit_code == 0, f"Output: {result.output}"


# =============================================================================
# params.yaml keys are checked against the loaded stages
# =============================================================================


def _scale_pipeline(name: str) -> str:
    return (
        "import pandas as pd\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
        + "class ScaleParams(StageParams):\n    factor: int = 10\n\n\n"
        + "@stage\ndef scale(numbers: pd.DataFrame, params: ScaleParams) -> pd.DataFrame:\n"
        + "    return numbers * params.factor\n\n\n"
        + f'with Pipeline("{name}") as pipeline:\n'
        + '    scale(pipeline.input("numbers.csv"), params=ScaleParams())\n'
        + '    with pipeline.variant("big"):\n'
        + '        scale(pipeline.input("numbers.csv"), params=ScaleParams(factor=100))\n'
    )


def _write_scale_project(cwd: pathlib.Path, params_yaml: str, *names: str) -> None:
    """One scale pipeline per name: at the root for one name, in <name>/ for several."""
    (cwd / "data" / "raw").mkdir(parents=True)
    (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
    (cwd / "params.yaml").write_text(params_yaml)
    if len(names) == 1:
        (cwd / "pipeline.py").write_text(_scale_pipeline(names[0]))
        return
    for name in names:
        (cwd / name).mkdir()
        (cwd / name / "pipeline.py").write_text(_scale_pipeline(name))


@pytest.mark.parametrize(
    "args",
    [["repro"], ["status"], ["status", "--explain"], ["params", "show"], ["commit"]],
    ids=["repro", "status", "status-explain", "params-show", "commit"],
)
def test_bare_params_key_is_refused_naming_the_qualified_stage(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str]
) -> None:
    """Keys used to be bare stage names; a bare 'scale:' must not be dropped silently."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_scale_project(cwd, "scale:\n  factor: 3\n", "smoke")

        result = runner.invoke(cli.cli, args)

    assert result.exit_code != 0, result.output
    assert (
        "params.yaml key 'scale' names no stage; keys are '<pipeline>/<stage>', "
        + "e.g. 'smoke/scale'"
    ) in result.output, result.output


def test_misspelled_params_key_is_refused_with_close_matches(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A qualified key for a loaded pipeline that matches no stage or variant is a typo."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_scale_project(
            cwd, "smoke/scael:\n  factor: 3\nsmoke/scale@bgi:\n  factor: 4\n", "smoke"
        )

        result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code != 0, result.output
    assert (
        "params.yaml key 'smoke/scael' names no stage in pipeline 'smoke'; "
        + "did you mean 'smoke/scale' or 'smoke/scale@big'?"
    ) in result.output, result.output
    assert (
        "params.yaml key 'smoke/scale@bgi' names no stage in pipeline 'smoke'; "
        + "did you mean 'smoke/scale@big'"
    ) in result.output, result.output
    assert not (cwd / "data" / "smoke").exists(), "No stage may run with a refused params.yaml"


def test_bad_params_value_is_refused_before_any_stage_runs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot params show` refuses a value its StageParams field rejects at load."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_scale_project(cwd, "smoke/scale:\n  factor: not-an-int\n", "smoke")

        result = runner.invoke(cli.cli, ["params", "show"])

    assert result.exit_code != 0, result.output
    assert result.output.count("field 'factor' value 'not-an-int'") == 1, result.output
    assert (
        "params.yaml key 'smoke/scale': field 'factor' value 'not-an-int' is invalid for "
        + "ScaleParams: Input should be a valid integer, unable to parse string as an integer"
    ) in result.output, result.output
    assert not (cwd / "data" / "smoke").exists(), "No stage may run with a refused params.yaml"


@pytest.mark.parametrize(
    ("args", "exit_code"),
    [(["repro"], 1), (["status"], 0), (["commit"], 1)],
    ids=["repro", "status", "commit"],
)
def test_bad_params_value_makes_its_stages_cannot_run(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str], exit_code: int
) -> None:
    """A value its StageParams field rejects makes each stage that reads it cannot_run, with the
    rejection as its reason: `pivot status` lists them stale, `pivot repro` fails them, `pivot
    commit` fails them, and no stage runs."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_scale_project(cwd, "smoke/scale:\n  factor: not-an-int\n", "smoke")

        result = runner.invoke(cli.cli, args)

    assert result.exit_code == exit_code, result.output
    assert "Invalid params.yaml:" in result.output, result.output
    assert (
        "field 'factor' value 'not-an-int' is invalid for ScaleParams: Input should be a valid "
        + "integer, unable to parse string as an integer"
    ) in result.output, result.output
    assert not (cwd / "data" / "smoke").exists(), "No stage may run with an invalid params value"


@pytest.mark.parametrize(
    "args",
    [["repro"], ["status"], ["params", "show"], ["commit"]],
    ids=["repro", "status", "params-show", "commit"],
)
def test_misspelled_params_field_is_refused_with_close_matches(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str]
) -> None:
    """A field typo used to be dropped silently, so the stage ran with its code default."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_scale_project(cwd, "smoke/scale:\n  factr: 20\n", "smoke")

        result = runner.invoke(cli.cli, args)

    assert result.exit_code != 0, result.output
    assert result.output.count("field 'factr'") == 1, result.output
    assert (
        "params.yaml key 'smoke/scale': field 'factr' is not a field of ScaleParams; "
        + "did you mean 'factor'?"
    ) in result.output, result.output
    assert not (cwd / "data" / "smoke").exists(), "No stage may run with a refused params.yaml"


def _write_nested_project(cwd: pathlib.Path, params_yaml: str) -> None:
    """A stage whose params hold a plain BaseModel and one that allows extra fields."""
    (cwd / "data" / "raw").mkdir(parents=True)
    (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
    (cwd / "params.yaml").write_text(params_yaml)
    (cwd / "pipeline.py").write_text(
        "import pandas as pd\nimport pydantic\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
        + "class Opt(pydantic.BaseModel):\n    momentum: float = 0.9\n\n\n"
        + "class Loose(pydantic.BaseModel):\n"
        + '    model_config = pydantic.ConfigDict(extra="allow")\n'
        + "    momentum: float = 0.9\n\n\n"
        + "class TrainParams(StageParams):\n    optimizer: Opt = Opt()\n    loose: Loose = Loose()\n\n\n"
        + "@stage\ndef train(numbers: pd.DataFrame, params: TrainParams) -> dict:\n"
        + '    return {"momentum": params.optimizer.momentum, "loose": params.loose.model_dump()}\n\n\n'
        + 'with Pipeline("smoke") as pipeline:\n'
        + '    train(pipeline.input("numbers.csv"), params=TrainParams())\n'
    )


@pytest.mark.parametrize(
    "args",
    [["repro"], ["status"], ["params", "show"], ["commit"]],
    ids=["repro", "status", "params-show", "commit"],
)
def test_misspelled_field_of_a_plain_nested_model_is_refused(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str]
) -> None:
    """Pydantic ignores an unknown key in a plain BaseModel, so the stage ran with the default."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_nested_project(cwd, "smoke/train:\n  optimizer:\n    momentm: 0.5\n")

        result = runner.invoke(cli.cli, args)

    assert result.exit_code != 0, result.output
    assert (
        "params.yaml key 'smoke/train': field 'optimizer.momentm' is not a field of Opt; "
        + "did you mean 'momentum'?"
    ) in result.output, result.output
    assert not (cwd / "data" / "smoke").exists(), "No stage may run with a refused params.yaml"


def test_nested_model_that_allows_extra_fields_takes_one_from_params_yaml(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_nested_project(cwd, "smoke/train:\n  loose:\n    extra: 1\n")

        result = runner.invoke(cli.cli, ["repro"])

        assert result.exit_code == 0, result.output
        assert yaml.safe_load((cwd / "data" / "smoke" / "train.yaml").read_text()) == {
            "momentum": 0.9,
            "loose": {"momentum": 0.9, "extra": 1},
        }


def test_changing_a_secret_param_reruns_the_stage_without_recording_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Effective params showed a secret as '**********', so a new secret never reran."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
        (cwd / "pipeline.py").write_text(
            "import pandas as pd\nimport pydantic\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
            + "class FetchParams(StageParams):\n"
            + '    token: pydantic.SecretStr = pydantic.SecretStr("code-token")\n\n\n'
            + "@stage\ndef fetch(numbers: pd.DataFrame, params: FetchParams) -> dict:\n"
            + '    return {"length": len(params.token.get_secret_value())}\n\n\n'
            + 'with Pipeline("smoke") as pipeline:\n'
            + '    fetch(pipeline.input("numbers.csv"), params=FetchParams())\n'
        )
        lock_file = cwd / ".pivot" / "stages" / "smoke" / "fetch.lock"

        runs = list[str]()
        locks = list[str]()
        for token in ("first-token", "first-token", "second-token-longer"):
            (cwd / "params.yaml").write_text(f"smoke/fetch:\n  token: {token}\n")
            result = runner.invoke(cli.cli, ["repro"])
            assert result.exit_code == 0, result.output
            runs.append(result.output)
            locks.append(lock_file.read_text())
        output = yaml.safe_load((cwd / "data" / "smoke" / "fetch.yaml").read_text())
        key_file = cwd / ".pivot" / "secret.key"
        key_mode = key_file.stat().st_mode & 0o777

    assert "1 ran" in runs[0], runs[0]
    assert "0 ran, 1 cached" in runs[1], runs[1]
    assert "1 ran" in runs[2], runs[2]
    assert output == {"length": len("second-token-longer")}
    assert key_mode == 0o600
    for lock_text, token in zip(
        locks, ("first-token", "first-token", "second-token-longer"), strict=True
    ):
        assert "token: hmac:" in lock_text, lock_text
        assert token not in lock_text
        assert hashlib.sha256(token.encode()).hexdigest()[:16] not in lock_text
    assert locks[0] != locks[2]


_SECRET_PIPELINE = (
    "import pandas as pd\nimport pydantic\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
    + "class FetchParams(StageParams):\n"
    + "    pin: pydantic.Secret[int] = pydantic.Secret[int](424242)\n\n\n"
    + "@stage\ndef fetch(numbers: pd.DataFrame, params: FetchParams) -> dict:\n"
    + '    return {"pin_digits": len(str(params.pin.get_secret_value()))}\n\n\n'
    + 'with Pipeline("smoke") as pipeline:\n'
    + '    fetch(pipeline.input("numbers.csv"), params=FetchParams())\n'
)


def _secret_clone(path: pathlib.Path, home: pathlib.Path) -> None:
    """A git repository with `pivot init`, the secret pipeline and its input."""
    path.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    _pivot(path, home, "init")
    (path / "data" / "raw").mkdir(parents=True)
    (path / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
    (path / "pipeline.py").write_text(_SECRET_PIPELINE)


def _pivot(
    cwd: pathlib.Path, home: pathlib.Path, *args: str, extra_env: dict[str, str] | None = None
) -> str:
    ran = helpers.run_pivot(cwd, home, *args, extra_env=extra_env)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return ran.stdout + ran.stderr


def test_secret_digest_needs_the_key_and_a_shared_key_gives_equal_digests(
    tmp_path: pathlib.Path,
) -> None:
    """A 6-digit secret behind an unkeyed hash falls to a brute-force loop over the lock."""
    home = tmp_path / "home"
    own = tmp_path / "own"
    _secret_clone(own, home)
    _pivot(own, home, "repro")
    own_lock = (own / ".pivot" / "stages" / "smoke" / "fetch.lock").read_text()
    ignored = subprocess.run(
        ["git", "check-ignore", ".pivot/secret.key"], cwd=own, capture_output=True, text=True
    )
    shared_env = {"PIVOT_SECRET_KEY": "5e" * 32}
    shared_locks = list[str]()
    for name in ("first", "second"):
        clone = tmp_path / name
        _secret_clone(clone, home)
        _pivot(clone, home, "repro", extra_env=shared_env)
        shared_locks.append((clone / ".pivot" / "stages" / "smoke" / "fetch.lock").read_text())
        assert not (clone / ".pivot" / "secret.key").exists(), "the environment key is used"

    assert ignored.returncode == 0, "secret.key must be gitignored"
    assert (own / ".pivot" / "secret.key").stat().st_mode & 0o777 == 0o600
    digest = yaml.safe_load(own_lock)["params"]["pin"]
    assert digest.startswith("hmac:")
    unkeyed = {hashlib.sha256(str(n).encode()).hexdigest()[:16] for n in range(424000, 424500)}
    assert digest.removeprefix("hmac:") not in unkeyed
    assert shared_locks[0] == shared_locks[1]
    shared_digest = yaml.safe_load(shared_locks[0])["params"]["pin"]
    assert shared_digest == (
        "hmac:" + hmac.new(bytes.fromhex("5e" * 32), b"424242", hashlib.sha256).hexdigest()[:16]
    )


def test_qualified_params_keys_apply_to_base_and_variant(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_scale_project(
            cwd, "smoke/scale:\n  factor: 3\nsmoke/scale@big:\n  factor: 300\n", "smoke"
        )

        result = runner.invoke(cli.cli, ["params", "show", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "smoke/scale": {"factor": 3},
        "smoke/scale@big": {"factor": 300},
    }


def test_override_of_a_nested_model_used_twice_reaches_the_worker(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A model used by two fields gives the params schema definitions. The worker rebuilds the
    by-value pickled class from that schema, which pydantic before 2.13 got wrong: the class
    then refused every field, so any override failed in the worker."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
        (cwd / "params.yaml").write_text("smoke/train:\n  optimizer:\n    momentum: 0.5\n")
        (cwd / "pipeline.py").write_text(
            "import pandas as pd\nimport pydantic\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
            + "class Opt(pydantic.BaseModel):\n    momentum: float = 0.9\n\n\n"
            + "class TrainParams(StageParams):\n    optimizer: Opt = Opt()\n"
            + "    layers: list[Opt] = []\n\n\n"
            + "@stage\ndef train(numbers: pd.DataFrame, params: TrainParams) -> dict:\n"
            + '    return {"momentum": params.optimizer.momentum}\n\n\n'
            + 'with Pipeline("smoke") as pipeline:\n'
            + '    train(pipeline.input("numbers.csv"), params=TrainParams())\n'
        )

        result = runner.invoke(cli.cli, ["repro"])

        assert result.exit_code == 0, result.output
        assert yaml.safe_load((cwd / "data" / "smoke" / "train.yaml").read_text()) == {
            "momentum": 0.5
        }


def test_params_key_for_a_pipeline_not_loaded_is_skipped_at_debug(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running one pipeline of several, keys for the others are neither applied nor refused."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_scale_project(cwd, "a/scale:\n  factor: 2\nb/scale:\n  factor: 3\n", "a", "b")
        monkeypatch.chdir(cwd / "a")

        one = runner.invoke(cli.cli, ["--verbose", "params", "show", "--json"])
        every = runner.invoke(cli.cli, ["params", "show", "--all", "--json"])

    assert one.exit_code == 0, one.output
    assert (
        "params.yaml key 'b/scale': pipeline 'b' is not loaded in this run; skipping"
    ) in one.stderr, one.stderr
    # A key without '@' applies to every variant of the stage.
    assert json.loads(one.stdout) == {"a/scale": {"factor": 2}, "a/scale@big": {"factor": 2}}
    assert every.exit_code == 0, every.output
    assert json.loads(every.stdout) == {
        "a/scale": {"factor": 2},
        "a/scale@big": {"factor": 2},
        "b/scale": {"factor": 3},
        "b/scale@big": {"factor": 3},
    }


def test_params_keys_for_an_upstream_pipeline_reached_through_handles(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From report/, prep's reachable stage takes its key; prep's other stage is not loaded."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
        (cwd / "params.yaml").write_text(
            "prep/scale:\n  factor: 2\nprep/other:\n  factor: 5\nreport/total:\n  factor: 3\n"
        )
        (cwd / "prep").mkdir()
        (cwd / "prep" / "pipeline.py").write_text(
            "import pandas as pd\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
            + "class ScaleParams(StageParams):\n    factor: int = 10\n\n\n"
            + "@stage\ndef scale(numbers: pd.DataFrame, params: ScaleParams) -> pd.DataFrame:\n"
            + "    return numbers * params.factor\n\n\n"
            + "@stage\ndef other(numbers: pd.DataFrame, params: ScaleParams) -> pd.DataFrame:\n"
            + "    return numbers\n\n\n"
            + 'with Pipeline("prep") as pipeline:\n'
            + '    numbers = pipeline.input("numbers.csv")\n'
            + "    scaled = scale(numbers, params=ScaleParams())\n"
            + "    other(numbers, params=ScaleParams())\n"
        )
        (cwd / "report").mkdir()
        (cwd / "report" / "pipeline.py").write_text(
            "import pandas as pd\n\nfrom pivot import Pipeline, StageParams, stage\n"
            + "from prep.pipeline import scaled\n\n\n"
            + "class TotalParams(StageParams):\n    factor: int = 1\n\n\n"
            + "@stage\ndef total(rows: pd.DataFrame, params: TotalParams) -> dict:\n"
            + '    return {"sum": int(rows.to_numpy().sum()) * params.factor}\n\n\n'
            + 'with Pipeline("report") as pipeline:\n'
            + "    total(scaled, params=TotalParams())\n"
        )
        monkeypatch.chdir(cwd / "report")

        result = runner.invoke(cli.cli, ["params", "show", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"prep/scale": {"factor": 2}, "report/total": {"factor": 3}}


def _write_excluded_field_project(cwd: pathlib.Path, params_yaml: str) -> None:
    """Create two parameterized stages, one with an excluded required field."""
    (cwd / "params.yaml").write_text(params_yaml)
    (cwd / "pipeline.py").write_text(
        "import pydantic\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
        + "class P(StageParams):\n"
        + "    hidden: str = pydantic.Field(exclude=True)\n"
        + "    visible: int = 0\n\n\n"
        + "class Q(StageParams):\n"
        + "    n: int = 0\n\n\n"
        + "@stage\ndef alpha(params: P) -> str:\n"
        + '    return f"{params.hidden}:{params.visible}"\n\n\n'
        + "@stage\ndef beta(params: Q) -> str:\n"
        + "    return str(params.n)\n\n\n"
        + 'with Pipeline("p") as pipeline:\n'
        + '    alpha(params=P(hidden="present"))\n'
        + "    beta(params=Q())\n"
    )


def test_override_for_one_stage_does_not_revalidate_an_unrelated_excluded_field(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An override for beta must not validate alpha's excluded required field."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_excluded_field_project(cwd, "p/beta:\n  n: 1\n")

        shown = runner.invoke(cli.cli, ["params", "show", "--json"])
        repro = runner.invoke(cli.cli, ["repro"])

    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.stdout)["p/beta"] == {"n": 1}
    assert repro.exit_code == 0, repro.output
    assert (cwd / "data" / "p" / "beta.txt").read_text() == "1"


def test_override_for_excluded_field_stage_keeps_the_registered_value(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An alpha override merges onto its registered P instance instead of an excluded-field dump."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_excluded_field_project(cwd, "p/alpha:\n  visible: 7\n")

        repro = runner.invoke(cli.cli, ["repro"])

    assert repro.exit_code == 0, repro.output
    assert (cwd / "data" / "p" / "alpha.txt").read_text() == "present:7"


_DEEP_PARAMS_PIPELINE = """\
from typing import Any
import pydantic
from pivot import Pipeline, StageParams, stage
from pivot.decorators import no_fingerprint

def deep(depth):
    value = "private-leaf"
    for _ in range(depth):
        value = [value]
    return value

class P(StageParams):
    data: Any = None

@no_fingerprint()
@stage
def s(params: P) -> str:
    return "must not run"

with Pipeline("p") as pipeline:
    s(params=P(data=VALUE))
"""


def _helper_project_files(root: pathlib.Path) -> dict[str, bytes]:
    """Every project file but runtime state and coverage's data files (`.coverage*`), which a run
    under `--cov` writes into the project from each pivot process."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
        and not {".git", "__pycache__", "cache", "state.lmdb"} & set(path.relative_to(root).parts)
        and not (path.name == ".coverage" or path.name.startswith(".coverage."))
    }


def _helper_git_snapshot(root: pathlib.Path) -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def _helper_commit_deep_project(root: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
    (root / ".gitignore").write_text("__pycache__/\n.pivot/cache/\n.pivot/state.lmdb/\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )


@pytest.mark.parametrize("option", [[], ["--json"], ["--md"]], ids=["plain", "json", "md"])
def test_params_show_deep_stage_params_refuses_by_stage_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, option: list[str]
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "deep(255)"))
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "params", "show", *option])
        deep_input_support.assert_cli_refusal(
            result, "Parameters for stage 'p/s' are nested too deep to serialize"
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


@pytest.mark.parametrize("option", [[], ["--json"]], ids=["plain", "json"])
def test_repro_deep_stage_params_refuses_before_writing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, option: list[str]
) -> None:
    refusal = "Parameters for stage 'p/s' are nested too deep to serialize"
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "deep(255)"))
        before = _helper_project_files(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "repro", *option])
        deep_input_support.assert_no_generic_report(result.output)
        assert result.exit_code == 1
        if "--json" in option:
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            completed = {
                event["stage"]: event for event in events if event["type"] == "stage_complete"
            }
            assert completed["p/s"]["status"] == "failed"
            assert completed["p/s"]["reason"] == refusal
        else:
            assert refusal in result.output
        assert _helper_project_files(cwd) == before


@pytest.mark.parametrize("option", [[], ["--json"], ["--md"]], ids=["plain", "json", "md"])
def test_params_show_deep_secret_value_refuses_without_leaking_secret(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
) -> None:
    monkeypatch.setenv("PIVOT_SECRET_KEY", "ab" * 32)
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(
            _DEEP_PARAMS_PIPELINE.replace("data: Any = None", "data: pydantic.Secret[Any]").replace(
                "VALUE", "pydantic.Secret(deep(10005))"
            )
        )
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "params", "show", *option])
        deep_input_support.assert_cli_refusal(
            result, "Secret parameter for stage 'p/s' is nested too deep to hash"
        )
        assert "private-leaf" not in result.output
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


def test_params_show_stack_safe_secret_keeps_digest(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CPython 3.13 Py_C_RECURSION_LIMIT=10000; base measured max=9977 via CliRunner (stack=32).
    depth = 10_000 - recursion_support._helper_stack_depth() - 30
    monkeypatch.setenv("PIVOT_SECRET_KEY", "ab" * 32)
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(
            _DEEP_PARAMS_PIPELINE.replace("data: Any = None", "data: pydantic.Secret[Any]").replace(
                "VALUE", f"pydantic.Secret(deep({depth}))"
            )
        )
        result = runner.invoke(cli.cli, ["--quiet", "params", "show", "--json"])
    expected = (
        "hmac:"
        + hmac.new(
            bytes.fromhex("ab" * 32),
            ("[" * depth + '"private-leaf"' + "]" * depth).encode(),
            hashlib.sha256,
        ).hexdigest()[:16]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"p/s": {"data": expected}}
    assert result.stderr == ""


def test_deep_secret_status_refuses_without_leaking_secret(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIVOT_SECRET_KEY", "ab" * 32)
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(
            _DEEP_PARAMS_PIPELINE.replace("data: Any = None", "data: pydantic.Secret[Any]").replace(
                "VALUE", "pydantic.Secret(deep(10005))"
            )
        )
        lock_path = cwd / ".pivot" / "stages" / "p" / "s.lock"
        lock_path.parent.mkdir(parents=True)
        lock_path.write_text(
            "schema_version: 3\ncode_manifest: {}\nparams:\n  data: hmac:0000000000000000\n"
            + "deps: []\nouts: []\n"
        )
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "status"])
        assert result.exit_code == 1, result.output
        deep_input_support.assert_no_generic_report(result.output)
        assert "Secret parameter for stage 'p/s' is nested too deep to hash" in result.output
        assert "private-leaf" not in result.output
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


@pytest.mark.parametrize("force", [[], ["--force"]], ids=["normal", "force"])
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["repro"], id="plain"),
        pytest.param(["--quiet", "repro", "--json"], id="json"),
    ],
)
def test_deep_secret_repro_refuses_without_leaking_secret(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    force: list[str],
) -> None:
    refusal = "Secret parameter for stage 'p/s' is nested too deep to hash"
    monkeypatch.setenv("PIVOT_SECRET_KEY", "ab" * 32)
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(
            _DEEP_PARAMS_PIPELINE.replace("data: Any = None", "data: pydantic.Secret[Any]").replace(
                "VALUE", "pydantic.Secret(deep(10005))"
            )
        )
        before = _helper_project_files(cwd)
        result = runner.invoke(cli.cli, [*args, *force])
        assert result.exit_code == 1, result.output
        deep_input_support.assert_no_generic_report(result.output)
        if "--json" in args:
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            completed = {
                event["stage"]: event for event in events if event["type"] == "stage_complete"
            }
            assert completed["p/s"]["status"] == "failed"
            assert completed["p/s"]["reason"] == refusal
        else:
            assert result.output.splitlines().count(f"Stage p/s failed: {refusal}") == 1, (
                result.output
            )
        assert "private-leaf" not in result.output
        assert _helper_project_files(cwd) == before


@pytest.mark.parametrize("force", [[], ["--force"]], ids=["normal", "force"])
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["repro"], id="plain"),
        pytest.param(["--quiet", "repro", "--json"], id="json"),
    ],
)
def test_repro_deep_param_refuses_in_the_decision_naming_stage(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str], force: list[str]
) -> None:
    refusal = "Parameters for stage 'p/s' are nested too deep to serialize"
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        # 10,005 also exceeds the send's pickle limit (4,989/4,990 under pytest), but the decision
        # serializes the params first, before any artifact lock, and refuses them.
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "deep(10005)"))
        before = _helper_project_files(cwd)
        result = runner.invoke(cli.cli, [*args, *force])
        assert result.exit_code == 1, result.output
        deep_input_support.assert_no_generic_report(result.output)
        if "--json" in args:
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            completed = {
                event["stage"]: event for event in events if event["type"] == "stage_complete"
            }
            assert completed["p/s"]["status"] == "failed"
            assert completed["p/s"]["reason"] == refusal
        else:
            assert result.output.splitlines().count(f"Stage p/s failed: {refusal}") == 1, (
                result.output
            )
        assert "private-leaf" not in result.output
        assert _helper_project_files(cwd) == before


_SEND_REFUSAL = (
    "Pivot cannot send a value the stage carries to the worker: it is nested too deep to pickle"
)
_SECRET_KEY = "ab" * 32


def _helper_send_only_depth() -> int:
    """A depth past the send's pickle limit and within the hash's: the send pickles a nested list
    with two C frames a level (4,989 levels at stack 32), the hash encodes it with one (9,977).
    Halfway between them; each test checks both bounds."""
    stack = recursion_support._helper_stack_depth()
    return ((10_000 - stack) // 2 + 10_000 - stack) // 2


def _helper_send_only_pipeline(depth: int) -> str:
    return _DEEP_PARAMS_PIPELINE.replace("data: Any = None", "data: pydantic.Secret[Any]").replace(
        "VALUE", f"pydantic.Secret(deep({depth}))"
    )


def _helper_assert_hashed(shown_stdout: str, depth: int) -> None:
    """``params show --json`` gave the secret's digest: the decision's hash takes ``depth``."""
    digest = hmac.new(
        bytes.fromhex(_SECRET_KEY),
        ("[" * depth + '"private-leaf"' + "]" * depth).encode(),
        hashlib.sha256,
    ).hexdigest()[:16]
    assert json.loads(shown_stdout) == {"p/s": {"data": f"hmac:{digest}"}}, depth


def _helper_assert_only_lock_files_made(before: dict[str, bytes], after: dict[str, bytes]) -> None:
    """Every project file is as it was, but for new empty files under ``.pivot/locks/``.

    A stage the decision runs is sent with its artifact locks held: the settle takes READ and
    then WRITE locks before the send, and each lock makes an empty flock file under
    ``<state dir>/locks/``, which Pivot never deletes (``storage/AGENTS.md``)."""
    made = {path: data for path, data in after.items() if path not in before}
    assert all(path.startswith(".pivot/locks/") and data == b"" for path, data in made.items()), (
        made
    )
    assert {path: data for path, data in after.items() if path in before} == before


@pytest.mark.parametrize("force", [[], ["--force"]], ids=["normal", "force"])
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["repro"], id="plain"),
        pytest.param(["--quiet", "repro", "--json"], id="json"),
    ],
)
def test_repro_secret_the_decision_hashes_but_too_deep_to_send_refuses_sending_naming_stage(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    force: list[str],
) -> None:
    """A secret nested past the send's pickle limit but within the hash's passes the decision,
    which records only its digest, and is refused where the coordinator sends the stage to a
    worker, naming the stage, with no leak of the value. The only new files are the artifact
    locks' (``_helper_assert_only_lock_files_made``)."""
    depth = _helper_send_only_depth()
    monkeypatch.setenv("PIVOT_SECRET_KEY", _SECRET_KEY)
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_helper_send_only_pipeline(depth))
        shown = runner.invoke(cli.cli, ["--quiet", "params", "show", "--json"])
        assert shown.exit_code == 0, f"The hash must take depth {depth}: {shown.output}"
        _helper_assert_hashed(shown.stdout, depth)
        before = _helper_project_files(cwd)
        result = runner.invoke(cli.cli, [*args, *force])
        assert result.exit_code == 1, result.output
        deep_input_support.assert_no_generic_report(result.output)
        if "--json" in args:
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            completed = {
                event["stage"]: event for event in events if event["type"] == "stage_complete"
            }
            assert completed["p/s"]["status"] == "failed"
            assert completed["p/s"]["reason"] == _SEND_REFUSAL, f"Depth {depth} must fail the send"
        else:
            assert result.output.splitlines().count(f"Stage p/s failed: {_SEND_REFUSAL}") == 1, (
                f"Depth {depth} must fail the send: {result.output}"
            )
        assert "nested too deep to hash" not in result.output
        assert "Unexpected PicklingError" not in result.output
        assert "private-leaf" not in result.output
        _helper_assert_only_lock_files_made(before, _helper_project_files(cwd))


def test_repro_secret_too_deep_to_send_verbose_keeps_named_line_and_engine_traceback(
    tmp_path: pathlib.Path,
) -> None:
    """`--verbose` keeps the engine's traceback of the send's refusal beside the line that names
    the stage, in the installed CLI. The only new files are the artifact locks'
    (``_helper_assert_only_lock_files_made``)."""
    depth = _helper_send_only_depth()
    root = tmp_path / "project"
    home = tmp_path / "home"
    root.mkdir()
    home.mkdir()
    key = {"PIVOT_SECRET_KEY": _SECRET_KEY}
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "pipeline.py").write_text(_helper_send_only_pipeline(depth))
    shown = helpers.run_pivot(root, home, "--quiet", "params", "show", "--json", extra_env=key)
    assert shown.returncode == 0, f"The hash must take depth {depth}: {shown.stderr}"
    _helper_assert_hashed(shown.stdout, depth)
    before = _helper_project_files(root)

    result = helpers.run_pivot(root, home, "--verbose", "repro", extra_env=key)

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert output.splitlines().count(f"Stage p/s failed: {_SEND_REFUSAL}") == 1, (
        f"Depth {depth} must fail the send: {output}"
    )
    assert "Traceback (most recent call last)" in output, output
    assert "Unexpected PicklingError" not in output, output
    assert "nested too deep to hash" not in output
    assert "private-leaf" not in output
    _helper_assert_only_lock_files_made(before, _helper_project_files(root))


def test_repro_deep_param_verbose_keeps_named_line_and_engine_traceback(
    tmp_path: pathlib.Path,
) -> None:
    """`--verbose` keeps the engine's traceback of a stage failure beside the line that names the
    stage and the decision's refusal."""
    root = tmp_path / "project"
    home = tmp_path / "home"
    root.mkdir()
    home.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "deep(10005)"))
    before = _helper_project_files(root)

    result = helpers.run_pivot(root, home, "--verbose", "repro")

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert (
        output.splitlines().count(
            "Stage p/s failed: Parameters for stage 'p/s' are nested too deep to serialize"
        )
        == 1
    ), output
    assert "Traceback (most recent call last)" in output, output
    assert "Unexpected PicklingError" not in output, output
    assert "private-leaf" not in output
    assert _helper_project_files(root) == before


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(["status", "--json"], id="status-json"),
        pytest.param(["repro"], id="repro-plain"),
        pytest.param(["repro", "--json"], id="repro-json"),
    ],
)
def test_params_yaml_value_nested_too_deep_refuses_naming_key(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, command: list[str]
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "None"))
        (cwd / "params.yaml").write_text(
            "p/s:\n  data: &n0 [1]\n"
            + "".join(f"  unused{i}: &n{i} [*n{i - 1}]\n" for i in range(1, 490))
            + "  data: *n489\n"
        )
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", *command])
        refusal = "params.yaml key 'p/s' is nested too deep to merge"
        if command == ["repro", "--json"]:
            assert result.exit_code == 1, result.output
            deep_input_support.assert_no_generic_report(result.output)
            assert result.stderr == f"Error: {refusal}\n"
            events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
            assert events[0] == {"type": "schema_version", "version": 4}
            assert all(
                event["type"] in {"schema_version", "engine_state_changed"} for event in events
            ), events
        else:
            deep_input_support.assert_cli_refusal(result, refusal)
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


def test_params_default_nested_too_deep_with_override_refuses_naming_key(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "deep(489)"))
        (cwd / "params.yaml").write_text("p/s:\n  data: 1\n")
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])
        deep_input_support.assert_cli_refusal(
            result, "params.yaml key 'p/s' is nested too deep to merge"
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


def test_params_nested_mappings_too_deep_to_merge_refuses_naming_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        source = _DEEP_PARAMS_PIPELINE.replace("value = [value]", 'value = {"x": value}')
        (cwd / "pipeline.py").write_text(source.replace("VALUE", "deep(325)"))
        (cwd / "params.yaml").write_text(
            "p/s:\n  data: &n0 {x: 1}\n"
            + "".join(f"  unused{i}: &n{i} {{x: *n{i - 1}}}\n" for i in range(1, 325))
            + "  data: *n324\n"
        )
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])
        deep_input_support.assert_cli_refusal(
            result, "params.yaml key 'p/s' is nested too deep to merge"
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


@pytest.mark.parametrize(
    ("option", "key", "action", "depth_margin"),
    [
        pytest.param([], "data", "compare", -100, id="plain"),
        pytest.param(["--json"], "data", "compare", -100, id="json"),
        pytest.param(["--md"], "data", "compare", -100, id="md"),
        pytest.param([], "removed", "format", -100, id="removed-plain"),
        pytest.param(["--json"], "removed", "format", 14, id="removed-json"),
        pytest.param(["--md"], "removed", "format", -100, id="removed-md"),
    ],
)
def test_params_diff_deep_head_lock_refuses_naming_stage_and_key(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    option: list[str],
    key: str,
    action: str,
    depth_margin: int,
) -> None:
    # At test stack 32, the CLI formatter is at stack 42: depth 954 reaches JSON, not precision.
    depth = sys.getrecursionlimit() - recursion_support._helper_stack_depth() - depth_margin
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "1"))
        lock_path = cwd / ".pivot" / "stages" / "p" / "s.lock"
        lock_path.parent.mkdir(parents=True)
        lock_path.write_text(
            f"schema_version: 3\ncode_manifest: {{}}\ndeps: []\nouts: []\nparams:\n  {key}: &n0 [1]\n"
            + "".join(f"  unused{i}: &n{i} [*n{i - 1}]\n" for i in range(1, depth))
            + f"  {key}: *n{depth - 1}\n"
        )
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "params", "diff", *option])
        deep_input_support.assert_cli_refusal(
            result, f"Parameter '{key}' of stage 'p/s' is nested too deep to {action}"
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


@pytest.mark.parametrize("option", [[], ["--json"]], ids=["plain", "json"])
def test_params_diff_deep_head_yaml_under_safeloader_warns_and_treats_head_as_absent(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "1"))
        lock_path = cwd / ".pivot" / "stages" / "p" / "s.lock"
        lock_path.parent.mkdir(parents=True)
        lock_path.write_text(
            "schema_version: 3\ncode_manifest: {}\ndeps: []\nouts: []\nparams:\n"
            + "".join("  " * (level + 1) + f"unused: &n{level}\n" for level in range(550))
            + "  " * 551
            + "[1]\n  data: *n0\n"
        )
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "params", "diff", *option])
        assert result.exit_code == 0, result.output
        assert result.stderr == (
            "Failed to parse lock file .pivot/stages/p/s.lock at HEAD: YAML is nested too deep\n"
        )
        deep_input_support.assert_no_generic_report(result.output)
        if "--json" in option:
            assert json.loads(result.stdout) == [
                {"stage": "p/s", "key": "data", "old": None, "new": 1, "change_type": "added"}
            ]
        else:
            assert "p/s" in result.stdout
            assert "data" in result.stdout
            assert "added" in result.stdout
            assert "p/s data - 1 added" in " ".join(result.stdout.split())
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


@pytest.mark.parametrize("output_format", [None, OutputFormat.JSON, OutputFormat.MD])
def test_format_params_deep_value_refuses_naming_stage_and_key(
    output_format: OutputFormat | None,
) -> None:
    value: params_mod.ParamValue = 1
    for _ in range(1100):
        value = [value]
    with pytest.raises(exceptions.PivotError) as caught:
        params_mod.format_params_table({"p/s": {"data": value}}, output_format)
    assert str(caught.value) == "Parameter 'data' of stage 'p/s' is nested too deep to format"
    deep_input_support.assert_no_generic_report(str(caught.value))


def _helper_deep_param(depth: int) -> params_mod.ParamValue:
    value: params_mod.ParamValue = 1
    for _ in range(depth):
        value = [value]
    return value


def _helper_format_params_json(depth: int) -> str:
    return params_mod.format_params_table(
        {"a": {"ok": 1}, "p/s": {"data": _helper_deep_param(depth)}}, OutputFormat.JSON
    )


def _helper_format_param_diffs_json(depth: int) -> str:
    return params_mod.format_diff_table(
        [
            params_mod.ParamDiff(
                stage="a", key="ok", old=1, new=2, change_type=ChangeType.MODIFIED
            ),
            params_mod.ParamDiff(
                stage="p/s",
                key="data",
                old=None,
                new=_helper_deep_param(depth),
                change_type=ChangeType.ADDED,
            ),
        ],
        OutputFormat.JSON,
    )


def _helper_format_refusal(call: Callable[[int], str], depth: int) -> str | None:
    """The refusal ``call`` gives at ``depth``, or None when it formats; any other error escapes."""
    try:
        call(depth)
    except exceptions.PivotError as error:
        assert type(error) is exceptions.PivotError, f"Depth {depth}: {error!r}"
        return str(error)
    return None


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        pytest.param(
            _helper_format_params_json,
            '{\n  "a": {\n    "ok": 1\n  },\n  "p/s": {\n    "data": VALUE\n  }\n}',
            id="show",
        ),
        pytest.param(
            _helper_format_param_diffs_json,
            '[\n  {\n    "stage": "a",\n    "key": "ok",\n    "old": 1,\n    "new": 2,\n'
            + '    "change_type": "modified"\n  },\n  {\n    "stage": "p/s",\n    "key": "data",\n'
            + '    "old": null,\n    "new": VALUE,\n    "change_type": "added"\n  }\n]',
            id="diff",
        ),
    ],
)
def test_format_params_json_base_boundary_keeps_formatted_value(
    call: Callable[[int], str], expected: str
) -> None:
    # Highest passing offset at base 806b3ef, the same on CPython 3.13.5 and 3.13.18: -6 under
    # `pytest` and `python -m pytest` (962 levels at stack 32), -7 under coverage (`pytest --cov`
    # and CI's `pytest -n auto --cov`). Zero margin under coverage, so a frame the head adds to the
    # walk fails it in CI; a later 3.13 release that costs more frames per level fails it too.
    depth = sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 7
    value_json = (
        "[\n"
        + "".join("  " * (level + 2) + "[\n" for level in range(1, depth))
        + "  " * (depth + 2)
        + "1\n"
        + "\n".join("  " * (level + 2) + "]" for level in range(depth - 1, -1, -1))
    )
    assert call(depth) == expected.replace("VALUE", value_json)


@pytest.mark.parametrize(
    "call",
    [_helper_format_params_json, _helper_format_param_diffs_json],
    ids=["show", "diff"],
)
def test_format_params_json_boundary_window_names_deep_key(call: Callable[[int], str]) -> None:
    # Near the first failing depth the overflow moves between the JSON encoder and the precision
    # walk; each depth there must name the deep key, never the shallow sibling or a generic text.
    start = sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 100
    first = next(
        (depth for depth in range(start, start + 300) if _helper_format_refusal(call, depth)),
        None,
    )
    assert first is not None, f"No refusal between depths {start} and {start + 300}"
    expected = "Parameter 'data' of stage 'p/s' is nested too deep to format"
    outcomes = {
        depth: _helper_format_refusal(call, depth) for depth in range(first - 30, first + 31)
    }
    wrong = {
        depth: outcome for depth, outcome in outcomes.items() if outcome not in (None, expected)
    }
    assert wrong == {}, f"Window around first failing depth {first} gave other outcomes: {wrong}"
    assert _helper_format_refusal(call, first + 1) == expected


def test_params_comparison_stack_safe_value_keeps_outcome() -> None:
    depth = sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40
    value: params_mod.ParamValue = 1
    for _ in range(depth):
        value = [value]
    assert params_mod.diff_params({"p/s": {"data": value}}, {"p/s": {"data": value}}) == []


@pytest.mark.parametrize("args", [["params", "show"], ["status", "--json"]])
def test_params_show_deep_params_yaml_under_safeloader_refuses_by_name(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE.replace("VALUE", "1"))
        path = cwd / "params.yaml"
        path.write_text("".join("  " * index + "x:\n" for index in range(550)))
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", *args])
        deep_input_support.assert_cli_refusal(
            result, f"Failed to parse {path}: YAML is nested too deep"
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


_DEEP_ALIAS_PIPELINE = """\
from typing import Annotated, TypeAliasType
import pydantic
from pivot import Pipeline, StageParams, stage
from pivot.decorators import no_fingerprint

class IntValidator:
    def __get_pydantic_core_schema__(self, source, handler):
        return handler(int)

alias = pydantic.SecretStr
for i in range(1100):
    alias = TypeAliasType(f"A{i}", alias)

class P(StageParams):
    data: Annotated[alias, IntValidator()] = 1

@no_fingerprint()
@stage
def s(params: P) -> str:
    return "must not run"

with Pipeline("p") as pipeline:
    s(params=P())
"""


def test_cli_deep_param_annotation_refuses_without_leaking_input(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_DEEP_ALIAS_PIPELINE)
        (cwd / "params.yaml").write_text("p/s:\n  data: never-echo-this-secret\n")
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])
        deep_input_support.assert_cli_refusal(
            result,
            "params.yaml key 'p/s': parameter 'data' of stage 'p/s' "
            + "has an annotation nested too deep",
        )
        assert "never-echo-this-secret" not in result.output
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status


_INT_PARAM_PIPELINE = """\
from pivot import Pipeline, StageParams, stage

class P(StageParams):
    data: int = 1

@stage
def s(params: P) -> str:
    return "must not run"

with Pipeline("p") as pipeline:
    s(params=P())
"""


@pytest.mark.parametrize("option", [[], ["--json"]], ids=["plain", "json"])
def test_status_invalid_params_yaml_value_too_deep_to_describe_refuses_naming_key(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, option: list[str]
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_INT_PARAM_PIPELINE)
        # An earlier key holds every level, so deepcopy's memo keeps the merge shallow and only
        # repr() of the invalid value passes CPython's C recursion limit, in linear time.
        levels = ["&a0 [1]"] + [f"&a{i} [*a{i - 1}]" for i in range(1, 10010)]
        (cwd / "params.yaml").write_text(
            "p/s:\n  other: [" + ", ".join(levels) + "]\n  data: *a10009\n"
        )
        _helper_commit_deep_project(cwd)
        before, status = _helper_project_files(cwd), _helper_git_snapshot(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "status", *option])
        deep_input_support.assert_cli_refusal(
            result,
            "params.yaml key 'p/s': parameter 'data' of stage 'p/s' has a value nested too deep",
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_snapshot(cwd) == status
