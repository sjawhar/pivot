from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Annotated, cast

import pytest
import yaml

from pivot import cli, compose, git, loaders, project
from pivot.show import metrics
from pivot.storage import cache
from tests import deep_input_support, helpers, recursion_gc_support

if TYPE_CHECKING:
    import pathlib

    import click.testing
    from pytest_mock import MockerFixture

    from conftest import GitRepo
    from pivot.registry import PipelineLike

# =============================================================================
# Metrics Show Tests
# =============================================================================


def test_metrics_show_help(runner: click.testing.CliRunner) -> None:
    """Metrics show command should show help."""
    result = runner.invoke(cli.cli, ["metrics", "show", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.output
    assert "--md" in result.output
    assert "--precision" in result.output


def test_metrics_show_file(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show displays file contents."""
    metric_file = mock_discovery.root / "metrics.json"
    metric_file.write_text(json.dumps({"accuracy": 0.95, "loss": 0.05}))

    result = runner.invoke(cli.cli, ["metrics", "show", str(metric_file)])

    assert result.exit_code == 0
    assert "accuracy" in result.output
    assert "loss" in result.output


def test_metrics_show_json_format(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show --json outputs valid JSON."""
    metric_file = mock_discovery.root / "metrics.json"
    metric_file.write_text(json.dumps({"accuracy": 0.95}))

    result = runner.invoke(cli.cli, ["metrics", "show", "--json", str(metric_file)])

    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert "metrics.json" in parsed


def test_metrics_show_markdown_format(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show --md outputs markdown table."""
    metric_file = mock_discovery.root / "metrics.json"
    metric_file.write_text(json.dumps({"accuracy": 0.95}))

    result = runner.invoke(cli.cli, ["metrics", "show", "--md", str(metric_file)])

    assert result.exit_code == 0
    assert "|" in result.output
    assert "---" in result.output


def test_metrics_show_precision(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show respects --precision flag."""
    metric_file = mock_discovery.root / "metrics.json"
    metric_file.write_text(json.dumps({"accuracy": 0.123456789}))

    result = runner.invoke(cli.cli, ["metrics", "show", "--precision", "2", str(metric_file)])

    assert result.exit_code == 0
    assert "0.12" in result.output
    assert "0.123456789" not in result.output


def test_metrics_show_yaml_file(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show handles YAML files."""
    metric_file = mock_discovery.root / "metrics.yaml"
    metric_file.write_text(yaml.dump({"f1_score": 0.88}))

    result = runner.invoke(cli.cli, ["metrics", "show", str(metric_file)])

    assert result.exit_code == 0
    assert "f1_score" in result.output


def test_metrics_show_csv_file(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show handles CSV files."""
    metric_file = mock_discovery.root / "metrics.csv"
    metric_file.write_text("accuracy,0.95\nloss,0.05\n")

    result = runner.invoke(cli.cli, ["metrics", "show", str(metric_file)])

    assert result.exit_code == 0
    assert "accuracy" in result.output
    assert "loss" in result.output


def test_metrics_show_directory(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show handles directory target."""
    (mock_discovery.root / "a.json").write_text(json.dumps({"a": 1}))
    (mock_discovery.root / "b.json").write_text(json.dumps({"b": 2}))

    result = runner.invoke(cli.cli, ["metrics", "show", str(mock_discovery.root)])

    assert result.exit_code == 0
    assert "a.json" in result.output
    assert "b.json" in result.output


def test_metrics_show_recursive(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show -R searches recursively."""
    (mock_discovery.root / "a.json").write_text(json.dumps({"a": 1}))
    subdir = mock_discovery.root / "sub"
    subdir.mkdir()
    (subdir / "b.json").write_text(json.dumps({"b": 2}))

    result = runner.invoke(cli.cli, ["metrics", "show", "-R", str(mock_discovery.root)])

    assert result.exit_code == 0
    assert "a.json" in result.output
    assert "b.json" in result.output


def test_metrics_show_file_not_found(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Metrics show with missing file shows error."""
    result = runner.invoke(cli.cli, ["metrics", "show", str(tmp_path / "nonexistent.json")])

    assert result.exit_code != 0
    assert "not found" in result.output.lower() or "Error" in result.output


def test_metrics_show_no_targets_no_stages(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics show with no targets and no stages shows no metrics."""
    result = runner.invoke(cli.cli, ["metrics", "show"])

    assert result.exit_code == 0
    assert "No metrics found" in result.output


# =============================================================================
# Metrics Diff Tests
# =============================================================================


def test_metrics_diff_help(runner: click.testing.CliRunner) -> None:
    """Metrics diff command should show help."""
    result = runner.invoke(cli.cli, ["metrics", "diff", "--help"])
    assert result.exit_code == 0
    assert "TARGETS" in result.output
    assert "--json" in result.output
    assert "--no-path" in result.output
    assert "-R" in result.output


def test_metrics_diff_no_metrics(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Metrics diff with no registered stages should report empty."""
    result = runner.invoke(cli.cli, ["metrics", "diff"])
    assert result.exit_code == 0
    assert "No metrics found" in result.output


@pytest.mark.parametrize(
    ("options", "stdout"),
    [
        pytest.param(("--json",), "[]\n", id="json"),
        pytest.param((), "No metrics found in registered stages.\n", id="plain"),
        pytest.param(("--md",), "No metrics found in registered stages.\n", id="md"),
    ],
)
@pytest.mark.usefixtures("mock_discovery")
def test_metrics_diff_json_with_no_metrics_writes_an_empty_list(
    runner: click.testing.CliRunner, options: tuple[str, ...], stdout: str
) -> None:
    """With no Metric output to compare, `metrics diff --json` writes the empty list of changes
    it writes when none changed, so stdout holds one JSON document. The plain and --md forms say
    no metrics were found."""
    result = runner.invoke(cli.cli, ["metrics", "diff", *options])

    assert result.exit_code == 0, result.output
    assert result.stdout == stdout


def test_metrics_diff_explicit_file_no_stages(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
) -> None:
    """Issue #62: metrics diff TARGET should work with explicit file when no stages registered."""
    # Create a metrics file
    metrics_file = mock_discovery.root / "metrics.json"
    metrics_file.write_text(json.dumps({"accuracy": 0.95}))

    # Should work even with no stages registered
    result = runner.invoke(cli.cli, ["metrics", "diff", str(metrics_file)])

    # Should not fail with "stage not found" error
    assert result.exit_code == 0
    # Should show diff output (no prior commit, so shows as added)
    assert (
        "accuracy" in result.output
        or "No changes" in result.output
        or "No metrics found" in result.output
    )


# =============================================================================
# Command Group Tests
# =============================================================================


def test_metrics_group_help(runner: click.testing.CliRunner) -> None:
    """Metrics group shows subcommands."""
    result = runner.invoke(cli.cli, ["metrics", "--help"])
    assert result.exit_code == 0
    assert "show" in result.output
    assert "diff" in result.output


def test_metrics_in_main_help(runner: click.testing.CliRunner) -> None:
    """Metrics command appears in main help."""
    result = runner.invoke(cli.cli, ["--help"])
    assert result.exit_code == 0
    assert "metrics" in result.output


# =============================================================================
# Metrics Diff Integration Tests (using explicit file targets)
# =============================================================================


@pytest.mark.parametrize(
    ("head_metrics", "workspace_metrics", "cli_args", "test_id"),
    [
        pytest.param(
            {"accuracy": 0.85, "loss": 0.15},
            {"accuracy": 0.92, "loss": 0.08},
            [],
            "shows_changes",
            id="shows-changes",
        ),
        pytest.param(
            {"accuracy": 0.80},
            {"accuracy": 0.95},
            ["--json"],
            "json_output",
            id="json-output",
        ),
        pytest.param(
            {"accuracy": 0.90},
            {"accuracy": 0.90},
            [],
            "no_changes",
            id="no-changes",
        ),
        pytest.param(
            {"f1": 0.75},
            {"f1": 0.88},
            ["--md"],
            "markdown_format",
            id="markdown-format",
        ),
    ],
)
def test_metrics_diff_integration(
    mock_discovery: PipelineLike,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    head_metrics: dict[str, float],
    workspace_metrics: dict[str, float],
    cli_args: list[str],
    test_id: str,
) -> None:
    """Integration test: metrics diff with various formats and scenarios using file targets."""
    # Mock git.read_files_from_head to return HEAD version of metrics file
    mocker.patch.object(
        git,
        "read_files_from_head",
        return_value={
            "metrics.json": json.dumps(head_metrics).encode(),
        },
    )

    # Write workspace version of metrics file
    (mock_discovery.root / "metrics.json").write_text(json.dumps(workspace_metrics))

    # Use explicit file target instead of stage name
    result = runner.invoke(cli.cli, ["metrics", "diff", *cli_args, "metrics.json"])

    assert result.exit_code == 0

    match test_id:
        case "shows_changes":
            assert "0.85" in result.output, "Should show old HEAD value"
            assert "0.92" in result.output, "Should show new workspace value"
            assert "modified" in result.output.lower()
        case "json_output":
            parsed = cast("list[dict[str, object]]", json.loads(result.output))
            assert len(parsed) == 1
            assert parsed[0]["change_type"] == "modified"
            assert parsed[0]["old"] == 0.80, "Should include old value"
            assert parsed[0]["new"] == 0.95, "Should include new value"
        case "no_changes":
            assert "No metric changes" in result.output
        case "markdown_format":
            assert "f1" in result.output, "Should show metric name"
            assert "|" in result.output
            assert "---" in result.output
        case _:
            pytest.fail(f"Unknown test_id: {test_id}")


def _helper_metric_yaml(depth: int, *, lists: bool = False, leaf: int = 1) -> str:
    first = f"[{leaf}]" if lists else f"{{x: {leaf}}}"
    lines = [f"_a0: &a0 {first}\n"]
    lines.extend(
        f"_a{i}: &a{i} " + (f"[*a{i - 1}]\n" if lists else f"{{x: *a{i - 1}}}\n")
        for i in range(1, depth)
    )
    lines.append(f"top: *a{depth - 1}\n")
    return "".join(lines)


def _helper_metric_deep_list_yaml(depth: int, leaf: int) -> str:
    """Two-key anchored YAML whose ``_anchors`` differs at index 0 (O(1)) and ``top`` nests ``depth`` deep."""
    items = [f"  - &a0 [{leaf}]\n"]
    items.extend(f"  - &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    return "_anchors:\n" + "".join(items) + f"top: *a{depth - 1}\n"


def _helper_metric_single_list_yaml(depth: int, leaf: int) -> str:
    # Reusing the key retains only the deepest anchor, so formatting stays linear in depth.
    lines = [f"top: &a0 [{leaf}]\n"]
    lines.extend(f"top: &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    return "".join(lines)


def _helper_assert_nested_list(value: object, depth: int, leaf: int) -> None:
    current = value
    for _ in range(depth):
        assert isinstance(current, list)
        items = cast("list[object]", current)
        assert len(items) == 1
        current = items[0]
    assert current == leaf


def _helper_expected_table(headers: list[str], row: list[str], *, md: bool) -> str:
    widths = [max(len(header) + 2, len(cell)) for header, cell in zip(headers, row, strict=True)]
    if md:
        header_line = (
            "|" + "|".join(f" {h:<{w}} " for h, w in zip(headers, widths, strict=True)) + "|"
        )
        sep_line = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
        row_line = "|" + "|".join(f" {c:<{w}} " for c, w in zip(row, widths, strict=True)) + "|"
        return f"{header_line}\n{sep_line}\n{row_line}\n"
    header_line = "  ".join(f"{h:<{w}}" for h, w in zip(headers, widths, strict=True)).rstrip()
    row_line = "  ".join(f"{c:<{w}}" for c, w in zip(row, widths, strict=True)).rstrip()
    return f"{header_line}\n{row_line}\n"


def _helper_assert_single_error_line(stderr: str, message: str) -> None:
    error_line = f"Error: {message}"
    lines = stderr.splitlines()
    assert lines.count(error_line) == 1, stderr
    assert lines[-1] == error_line, stderr
    assert [line for line in lines if line.startswith("Error:")] == [error_line], stderr


def _helper_metric_snapshot(root: pathlib.Path) -> tuple[dict[str, bytes], list[str]]:
    files = {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
        and not ({".git", "__pycache__", "cache", "locks", "state.lmdb"} & set(path.parts))
    }
    status = [
        line
        for line in subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        if not any(
            skip in line
            for skip in (".pivot/state.lmdb/", ".pivot/cache/", ".pivot/locks/", "__pycache__/")
        )
    ]
    return files, status


def _helper_setup_metrics_project(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", None)
    (root / ".pivot").mkdir(exist_ok=True)
    (root / "pipeline.py").write_text('from pivot import Pipeline\npipeline = Pipeline("p")\n')


@pytest.mark.parametrize(
    "option",
    [
        pytest.param([], id="plain"),
        pytest.param(["--json"], id="json"),
        pytest.param(["--md"], id="md"),
    ],
)
@pytest.mark.parametrize("suffix", ["yaml", "json"])
@pytest.mark.parametrize(
    "verbosity", [pytest.param(["--quiet"], id="normal"), pytest.param(["--verbose"], id="verbose")]
)
def test_metrics_show_deep_yaml_and_json_refuse_naming_file(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
    suffix: str,
    verbosity: list[str],
) -> None:
    root, _ = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    path = root / f"m.{suffix}"
    path.write_text(
        _helper_metric_yaml(1000)
        if suffix == "yaml"
        else '{"top":' + '{"x":' * 1000 + "1" + "}" * 1000 + "}"
    )
    before = _helper_metric_snapshot(root)
    result = runner.invoke(cli.cli, [*verbosity, "metrics", "show", *option, path.name])
    refusal = f"Metric file {path.name} is nested too deep to parse"
    if verbosity == ["--quiet"]:
        deep_input_support.assert_cli_refusal(result, refusal)
    else:
        assert result.exit_code == 1
        assert result.stdout == ""
        _helper_assert_single_error_line(result.stderr, refusal)
        deep_input_support.assert_no_generic_report(result.stderr)
        assert "Unhandled exception" not in result.stderr
    assert _helper_metric_snapshot(root) == before


def test_metrics_show_json_deep_list_refuses_naming_file(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _ = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    (root / "m.yaml").write_text(_helper_metric_yaml(1000, lists=True))
    before = _helper_metric_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "metrics", "show", "--json", "m.yaml"])
    deep_input_support.assert_cli_refusal(
        result, "Metric file m.yaml is nested too deep to encode as JSON"
    )
    assert _helper_metric_snapshot(root) == before


@pytest.mark.parametrize(
    "option",
    [
        pytest.param([], id="plain"),
        pytest.param(["--json"], id="json"),
        pytest.param(["--md"], id="md"),
    ],
)
def test_metrics_diff_deep_list_refuses_naming_file(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    option: list[str],
) -> None:
    root, _ = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    (root / "m.yaml").write_text(_helper_metric_deep_list_yaml(10005, 2))
    old = _helper_metric_deep_list_yaml(10005, 1)
    # Git is the external read boundary for metric files not recorded as stage outputs.
    mocker.patch.object(
        git, "read_files_from_head", autospec=True, return_value={"m.yaml": old.encode()}
    )
    before = _helper_metric_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "metrics", "diff", *option, "m.yaml"])
    deep_input_support.assert_cli_refusal(
        result, "Metric file m.yaml is nested too deep to compare"
    )
    assert _helper_metric_snapshot(root) == before


@pytest.mark.parametrize("option", [pytest.param([], id="plain"), pytest.param(["--md"], id="md")])
def test_metrics_show_plain_deep_list_refuses_naming_file(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
) -> None:
    root, _ = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    # Anchors build each level without recursion; str() of a list 10,001 or more deep passes
    # CPython's C recursion limit in the table's value formatting.
    (root / "m.yaml").write_text(_helper_metric_yaml(10005, lists=True))
    before = _helper_metric_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "metrics", "show", *option, "m.yaml"])
    deep_input_support.assert_cli_refusal(result, "Metric file m.yaml is nested too deep to format")
    assert _helper_metric_snapshot(root) == before


@pytest.mark.parametrize(
    "option",
    [
        pytest.param([], id="plain"),
        pytest.param(["--md"], id="md"),
        pytest.param(["--json"], id="json"),
    ],
)
def test_metrics_diff_deep_list_refuses_naming_file_in_each_format(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
) -> None:
    root, commit = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    (root / "m.yaml").write_text("top: 1\n")
    commit("scalar metric")
    # Against HEAD's scalar the comparison ends at once, so only the formatter overflows.
    (root / "m.yaml").write_text(_helper_metric_yaml(10005, lists=True))
    before = _helper_metric_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "metrics", "diff", *option, "m.yaml"])
    deep_input_support.assert_cli_refusal(result, "Metric file m.yaml is nested too deep to format")
    assert _helper_metric_snapshot(root) == before


def test_metrics_diff_skips_deep_head_metric_as_absent(
    runner: click.testing.CliRunner, git_repo: GitRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A HEAD metric too deep to parse takes the malformed-HEAD outcome: it is skipped, so the
    workspace metric shows as added."""
    root, commit = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    (root / "m.yaml").write_text(_helper_metric_yaml(1000))
    commit("deep metric")
    (root / "m.yaml").write_text("top: 2\n")
    before = _helper_metric_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "metrics", "diff", "--json", "m.yaml"])
    assert result.exit_code == 0, result.output
    assert result.stderr == "", result.stderr
    assert json.loads(result.stdout) == [
        {"path": "m.yaml", "key": "top", "old": None, "new": 2, "change_type": "added"}
    ]
    assert _helper_metric_snapshot(root) == before


@pytest.mark.parametrize(
    "verbosity", [pytest.param(["--quiet"], id="normal"), pytest.param(["--verbose"], id="verbose")]
)
def test_metrics_show_invalid_json_normal_and_verbose_have_no_unexpected_or_traceback(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    verbosity: list[str],
) -> None:
    _helper_setup_metrics_project(pipeline_dir, monkeypatch)
    (pipeline_dir / "m.json").write_text("{")
    result = runner.invoke(cli.cli, [*verbosity, "metrics", "show", "m.json"])
    message = (
        "Failed to parse m.json: Expecting property name enclosed in double quotes: "
        "line 1 column 2 (char 1)"
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    if verbosity == ["--quiet"]:
        assert result.stderr == f"Error: {message}\n"
    else:
        _helper_assert_single_error_line(result.stderr, message)
    deep_input_support.assert_no_generic_report(result.stderr)
    assert "Unhandled exception" not in result.stderr
    assert (pipeline_dir / "m.json").read_text() == "{"


def test_metrics_show_keeps_stack_safe_deep_values(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _helper_setup_metrics_project(pipeline_dir, monkeypatch)
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40
    path = pipeline_dir / "m.json"
    # JSON parses in C; YAML's stack-safe form needs an anchor per level, each its own metric.
    text = '{"top":' + "[" * depth + "1" + "]" * depth + "}"
    path.write_text(text)
    result = runner.invoke(cli.cli, ["--quiet", "metrics", "show", "--json", "m.json"])
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == {"m.json": json.loads(text)}
    assert path.read_text() == text


def test_metrics_diff_json_keeps_stack_safe_deep_values(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, commit = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    # Base accepts 953 levels at stack 32 (overflows at 954); margin 20 leaves 5 spare frames.
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 20
    path = root / "m.yaml"
    path.write_text(_helper_metric_single_list_yaml(depth, 1))
    commit("nested metric")
    path.write_text(_helper_metric_single_list_yaml(depth, 2))
    before = _helper_metric_snapshot(root)

    result = runner.invoke(cli.cli, ["--quiet", "metrics", "diff", "--json", path.name])

    assert result.exit_code == 0, result.stderr
    assert result.stderr == ""
    parsed = cast("list[dict[str, object]]", json.loads(result.stdout))
    assert len(parsed) == 1
    change = parsed[0]
    assert change["path"] == path.name
    assert change["key"] == "top"
    assert change["change_type"] == "modified"
    _helper_assert_nested_list(change["old"], depth, 1)
    _helper_assert_nested_list(change["new"], depth, 2)
    assert _helper_metric_snapshot(root) == before


def test_metrics_diff_comparison_keeps_stack_safe_deep_values(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, commit = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    # Base accepts 9977 differing levels (9978 identical) at stack 32; margin 30 leaves 39 spare.
    depth = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 30
    path = root / "m.yaml"
    path.write_text(_helper_metric_single_list_yaml(depth, 1))
    commit("nested metric")
    path.write_text(_helper_metric_single_list_yaml(depth, 2))
    before = _helper_metric_snapshot(root)

    result = runner.invoke(cli.cli, ["--quiet", "metrics", "diff", path.name])

    assert result.exit_code == 0, result.stderr
    assert result.stderr == ""
    old_text = "[" * depth + "1" + "]" * depth
    new_text = "[" * depth + "2" + "]" * depth
    assert result.stdout == _helper_expected_table(
        ["Path", "Key", "Old", "New", "Change"],
        [path.name, "top", old_text, new_text, "modified"],
        md=False,
    )
    assert _helper_metric_snapshot(root) == before


@pytest.mark.parametrize("option", [pytest.param([], id="plain"), pytest.param(["--md"], id="md")])
def test_metrics_show_plain_keeps_stack_safe_deep_values(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
) -> None:
    root, _ = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    # Base accepts 9977 levels at stack 32 (overflows at 9978); margin 30 leaves 39 spare.
    depth = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 30
    path = root / "m.yaml"
    path.write_text(_helper_metric_single_list_yaml(depth, 2))
    before = _helper_metric_snapshot(root)

    result = runner.invoke(cli.cli, ["--quiet", "metrics", "show", *option, path.name])

    assert result.exit_code == 0, result.stderr
    assert result.stderr == ""
    rendered = "[" * depth + "2" + "]" * depth
    assert result.stdout == _helper_expected_table(
        ["Path", "Key", "Value"],
        [path.name, "top", rendered],
        md=option == ["--md"],
    )
    assert _helper_metric_snapshot(root) == before


@pytest.mark.parametrize("option", [pytest.param([], id="plain"), pytest.param(["--md"], id="md")])
def test_metrics_diff_plain_keeps_stack_safe_deep_values(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
) -> None:
    root, commit = git_repo
    _helper_setup_metrics_project(root, monkeypatch)
    # Base accepts 9977 levels at stack 32 (overflows at 9978); margin 30 leaves 39 spare.
    depth = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 30
    path = root / "m.yaml"
    path.write_text("top: 1\n")
    commit("scalar metric")
    # Scalar HEAD ends comparison at top level so only format_diff_table walks the depth.
    path.write_text(_helper_metric_single_list_yaml(depth, 2))
    before = _helper_metric_snapshot(root)

    result = runner.invoke(cli.cli, ["--quiet", "metrics", "diff", *option, path.name])

    assert result.exit_code == 0, result.stderr
    assert result.stderr == ""
    rendered = "[" * depth + "2" + "]" * depth
    assert result.stdout == _helper_expected_table(
        ["Path", "Key", "Old", "New", "Change"],
        [path.name, "top", "1", rendered, "modified"],
        md=option == ["--md"],
    )
    assert _helper_metric_snapshot(root) == before


def _helper_metric_stage() -> Annotated[
    dict[str, int], compose.metric, loaders.JSON[dict[str, int]]()
]:
    return {"value": 1}


@pytest.mark.parametrize(
    "verbosity", [pytest.param([], id="normal"), pytest.param(["--verbose"], id="verbose")]
)
def test_metrics_stage_warning_and_head_skip_unchanged(
    runner: click.testing.CliRunner,
    mock_discovery: PipelineLike,
    mocker: MockerFixture,
    verbosity: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = mock_discovery.root
    helpers.register_test_stage(_helper_metric_stage, name="metric", pipeline=mock_discovery)
    output = root / "metrics" / "test" / "metric.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("{")
    result = runner.invoke(cli.cli, [*verbosity, "metrics", "show"])
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "No metrics found.\n"
    assert "Failed to parse metrics from metrics/test/metric.json:" in (caplog.text + result.stderr)
    assert "Unhandled exception" not in result.stderr
    file_hash = "a" * 16
    cached = cache.get_cache_path(root / ".pivot" / "cache" / "files", file_hash)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text("{")
    mocker.patch.object(git, "read_files_from_head", autospec=True, return_value={"m.json": b"{"})
    assert metrics.collect_metrics_from_head(["m.json"], {"m.json": file_hash}) == {}
    assert output.read_text() == "{"
    assert cached.read_text() == "{"
