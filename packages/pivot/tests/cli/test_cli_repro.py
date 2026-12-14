"""Tests for failed stages summary in pivot repro command."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, cast

import pandas  # noqa: TC002 - resolved at runtime by compose.stage
import pytest

from pivot import cli, compose, loaders
from pivot.storage import lock
from tests import deep_input_support

if TYPE_CHECKING:
    import pathlib

    from click.testing import CliRunner

# =============================================================================
# Module-level stage functions for testing (required for pickling)
# =============================================================================


@compose.stage
def failing(input_file: str) -> str:
    raise RuntimeError("Intentional failure")


@compose.stage
def succeeding(input_file: str) -> str:
    return "success"


@compose.stage
def downstream(failing_output: str) -> str:
    return "ran"


def _write_input(root: pathlib.Path) -> None:
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "input.txt").write_text("data")


def _helper_nested_list(depth: int) -> list[object]:
    value: object = 1
    for _ in range(depth):
        value = [value]
    assert isinstance(value, list)
    return cast("list[object]", value)


@compose.stage
def _helper_read_deep_yaml(raw: list[object]) -> str:
    return str(len(raw))


@compose.stage
def _helper_read_deep_jsonl_df(raw: pandas.DataFrame) -> str:
    return str(len(raw))


@compose.stage
def _helper_emit_deep_yaml() -> Annotated[
    list[object], loaders.YAML[list[object]](empty_factory=list)
]:
    return _helper_nested_list(350)


@compose.stage
def _helper_emit_deep_json() -> Annotated[
    list[object], loaders.JSON[list[object]](empty_factory=list)
]:
    return _helper_nested_list(1000)


@compose.stage
def _helper_emit_deep_jsonl() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"value": _helper_nested_list(10005)}]


@compose.stage
def _helper_emit_deep_pickle() -> Annotated[list[object], loaders.Pickle[list[object]]()]:
    return _helper_nested_list(5005)


# =============================================================================
# repro failed stages summary tests
# =============================================================================


def test_repro_failed_stages_listed_at_end(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
) -> None:
    """repro output contains 'Failed stages:' heading with failed stage name."""
    _write_input(mock_discovery.root)
    with mock_discovery:
        failing(mock_discovery.input("input.txt", t=str))

    result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 1, "repro exits non-zero when a stage fails"
    assert "Failed stages:" in result.output, "Output should contain 'Failed stages:' heading"
    assert "test/failing" in result.output, "Failed stage name should be listed"


def test_repro_no_failed_summary_when_all_succeed(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
) -> None:
    """repro output does NOT contain 'Failed stages:' when all stages succeed."""
    _write_input(mock_discovery.root)
    with mock_discovery:
        succeeding(mock_discovery.input("input.txt", t=str))

    result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 0, result.output
    assert "Failed stages:" not in result.output, (
        "Output should not contain 'Failed stages:' when all succeed"
    )


def test_repro_failed_stages_excludes_blocked(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
) -> None:
    """repro --keep-going lists only failed stages, not blocked downstream stages."""
    _write_input(mock_discovery.root)
    with mock_discovery:
        downstream(failing(mock_discovery.input("input.txt", t=str)))

    result = runner.invoke(cli.cli, ["repro", "--keep-going"])

    assert result.exit_code == 1, "repro exits non-zero when a stage fails"
    assert "Failed stages:" in result.output, "Output should contain 'Failed stages:' heading"
    assert "test/failing" in result.output, "Failed stage should be listed"
    # The downstream stage is blocked (skipped), not failed, so it should NOT be in the failed list
    # We check that "downstream" doesn't appear immediately after "Failed stages:" section
    lines = result.output.split("\n")
    failed_section_start = None
    for i, line in enumerate(lines):
        if "Failed stages:" in line:
            failed_section_start = i
            break
    assert failed_section_start is not None, "Failed stages section should exist"
    # Check that only "failing" is in the failed stages section (before next section or end)
    failed_section = "\n".join(lines[failed_section_start : failed_section_start + 5])
    assert "test/failing" in failed_section, "failing should be in failed stages section"
    assert "downstream" not in failed_section, (
        "downstream (blocked) should not be in failed stages section"
    )


def test_repro_jsonl_includes_failed_stages(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
) -> None:
    """repro --jsonl output includes failed_stages list in execution_result event."""
    _write_input(mock_discovery.root)
    with mock_discovery:
        raw = mock_discovery.input("input.txt", t=str)
        failing(raw)
        succeeding(raw)

    result = runner.invoke(cli.cli, ["repro", "--jsonl"])

    assert result.exit_code == 1, "repro exits non-zero when a stage fails"
    # Parse JSONL output
    lines = result.output.strip().split("\n")
    events = [json.loads(line) for line in lines if line.strip()]

    # Find the execution_result event
    execution_result = None
    for event in events:
        if event["type"] == "execution_result":
            execution_result = event
            break

    assert execution_result is not None, "Should have execution_result event in JSONL output"
    assert "failed_stages" in execution_result, "execution_result should have failed_stages field"
    assert isinstance(execution_result["failed_stages"], list), "failed_stages should be a list"
    assert "test/failing" in execution_result["failed_stages"], (
        "failing stage should be in failed_stages list"
    )
    assert "test/succeeding" not in execution_result["failed_stages"], (
        "succeeding stage should not be in failed_stages list"
    )


# =============================================================================
# Deep loader input/output refusals (W25, W26)
# =============================================================================


# `--quiet` prints no stage line in plain mode, so only the JSON run is quiet.
_REPRO_ARGV = (
    ("as_json", "argv"),
    [
        pytest.param(False, ["repro", "--keep-going"], id="plain"),
        pytest.param(True, ["--quiet", "repro", "--keep-going", "--json"], id="json"),
    ],
)


@pytest.mark.parametrize(*_REPRO_ARGV)
@pytest.mark.parametrize(
    ("filename", "content", "loader", "stage_func", "stage_name", "format_name"),
    [
        pytest.param(
            "raw.yaml",
            "[" * 490 + "1" + "]" * 490 + "\n",
            loaders.YAML[list[object]](empty_factory=list),
            _helper_read_deep_yaml,
            "test/_helper_read_deep_yaml",
            "YAML",
            id="yaml-490",
        ),
        pytest.param(
            "raw.jsonl",
            '{"value":0}\n{"value":' + "[" * 1030 + "1" + "]" * 1030 + "}\n",
            loaders.DataFrameJSONL(),
            _helper_read_deep_jsonl_df,
            "test/_helper_read_deep_jsonl_df",
            "DataFrameJSONL",
            id="headerless-jsonl-1030",
        ),
    ],
)
def test_repro_deep_yaml_and_headerless_jsonl_inputs_refuse_without_traceback(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
    as_json: bool,
    argv: list[str],
    filename: str,
    content: str,
    loader: loaders.Loader[object, object],
    stage_func: object,
    stage_name: str,
    format_name: str,
) -> None:
    """repro refuses deep YAML and headerless DataFrameJSONL inputs with one named reason."""
    root = mock_discovery.root.resolve()
    _write_input(root)
    raw_path = root / "data" / "raw" / filename
    raw_path.write_text(content)
    before = raw_path.read_bytes()
    with mock_discovery:
        assert callable(stage_func)
        stage_func(mock_discovery.input(filename, format=loader))
        succeeding(mock_discovery.input("input.txt", t=str))

    result = runner.invoke(cli.cli, argv)

    expected_reason = f"{format_name} file {raw_path} is nested too deep to load"
    assert result.exit_code == 1, result.output
    deep_input_support.assert_no_generic_report(result.output)
    assert "Reached object decoding depth limit" not in result.output
    if as_json:
        events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        completed = {e["stage"]: e for e in events if e["type"] == "stage_complete"}
        assert completed[stage_name]["status"] == "failed"
        assert completed[stage_name]["reason"] == expected_reason
        assert completed["test/succeeding"]["status"] == "ran"
    else:
        assert expected_reason in result.output, result.output
        assert stage_name in result.output, result.output
    assert raw_path.read_bytes() == before
    assert not (root / "data" / f"{stage_name}.txt").exists()
    assert not lock.StageLock(stage_name, lock.get_stages_dir(root / ".pivot")).path.exists()
    assert (root / "data" / "test" / "succeeding.txt").read_text() == "success"


@pytest.mark.parametrize(*_REPRO_ARGV)
@pytest.mark.parametrize(
    ("stage_func", "stage_name", "loader_name", "ext"),
    [
        pytest.param(
            _helper_emit_deep_yaml, "test/_helper_emit_deep_yaml", "YAML", "yaml", id="yaml"
        ),
        pytest.param(
            _helper_emit_deep_json, "test/_helper_emit_deep_json", "JSON", "json", id="json"
        ),
        pytest.param(
            _helper_emit_deep_jsonl, "test/_helper_emit_deep_jsonl", "JSONL", "dat", id="jsonl"
        ),
        pytest.param(
            _helper_emit_deep_pickle, "test/_helper_emit_deep_pickle", "Pickle", "pkl", id="pickle"
        ),
    ],
)
def test_repro_deep_stage_outputs_refuse_without_traceback(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
    as_json: bool,
    argv: list[str],
    stage_func: object,
    stage_name: str,
    loader_name: str,
    ext: str,
) -> None:
    """repro refuses deep stage outputs naming the real output path, leaving no staged file."""
    root = mock_discovery.root.resolve()
    _write_input(root)
    with mock_discovery:
        assert callable(stage_func)
        stage_func()
        succeeding(mock_discovery.input("input.txt", t=str))

    result = runner.invoke(cli.cli, argv)

    output_path = root / "data" / f"{stage_name}.{ext}"
    expected_reason = (
        f"Stage '{stage_name}' cannot write its {loader_name} output ({output_path}): "
        + "output is nested too deep to save"
    )
    assert result.exit_code == 1, result.output
    deep_input_support.assert_no_generic_report(result.output)
    assert ".pivot-staged" not in result.output
    if as_json:
        events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        completed = {e["stage"]: e for e in events if e["type"] == "stage_complete"}
        assert completed[stage_name]["status"] == "failed"
        assert completed[stage_name]["reason"] == expected_reason
        assert completed["test/succeeding"]["status"] == "ran"
    else:
        assert expected_reason in result.output, result.output
        assert stage_name in result.output, result.output
    assert not output_path.exists()
    assert list((root / "data").rglob(".pivot-staged*")) == []
    assert not lock.StageLock(stage_name, lock.get_stages_dir(root / ".pivot")).path.exists()
    assert (root / "data" / "test" / "succeeding.txt").read_text() == "success"
