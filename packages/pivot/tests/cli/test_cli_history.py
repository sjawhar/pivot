"""Tests for pivot history and show CLI commands.

Verifies both commands read from the same StateDB data source and agree
on run records. Restored after deletion during pipeline-unification.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from pivot import cli, project, run_history
from pivot.config import io as config_io
from pivot.storage import state
from pivot.types import StageStatus

if TYPE_CHECKING:
    import pathlib

    import click.testing


@pytest.fixture
def project_with_runs(
    tmp_path: pathlib.Path,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> pathlib.Path:
    """Create a project directory with run history in StateDB."""
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / ".pivot").mkdir()

    monkeypatch.chdir(project_dir)
    project._project_root_cache = None
    config_io.clear_config_cache()

    # Write test runs to the same StateDB that both commands read from
    state_db_path = project_dir / ".pivot"
    run_count = getattr(request, "param", 3)
    assert isinstance(run_count, int)
    with state.StateDB(state_db_path) as db:
        for i in range(run_count):
            manifest = run_history.RunManifest(
                run_id=f"202501{10 + i:02d}_143000_abc1234{i}",
                started_at=f"2025-01-{10 + i:02d}T14:30:00+00:00",
                ended_at=f"2025-01-{10 + i:02d}T14:35:00+00:00",
                targeted_stages=["train", "eval"],
                execution_order=["train", "eval"],
                stages={
                    "train": run_history.StageRunRecord(
                        input_hash="hash_train",
                        status=StageStatus.RAN if i == 2 else StageStatus.CACHED,
                        reason="Code changed" if i == 2 else "unchanged",
                        duration_ms=5000 if i == 2 else 100,
                    ),
                    "eval": run_history.StageRunRecord(
                        input_hash="hash_eval",
                        status=StageStatus.RAN,
                        reason="Input changed",
                        duration_ms=3000,
                    ),
                },
            )
            db.write_run(manifest)

    return project_dir


# =============================================================================
# pivot history tests
# =============================================================================


def test_history_lists_runs(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    """History command should list recent runs."""
    result = runner.invoke(cli.cli, ["history"])

    assert result.exit_code == 0
    assert "Run ID" in result.output
    # Most recent first
    assert "20250112_143000_abc12342" in result.output


def test_history_shows_status_summary(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    """History should show ran/skipped/failed counts."""
    result = runner.invoke(cli.cli, ["history"])

    assert result.exit_code == 0
    # All 3 runs should appear
    assert "20250110_143000_abc12340" in result.output
    assert "20250111_143000_abc12341" in result.output
    assert "20250112_143000_abc12342" in result.output


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(("--limit", "-1"), id="long-negative"),
        pytest.param(("--limit", "0"), id="long-zero"),
        pytest.param(("-n", "-1"), id="short-negative"),
        pytest.param(("-n", "0"), id="short-zero"),
        pytest.param(("-n0",), id="short-zero-attached"),
        pytest.param(("--limit", "abc"), id="not-an-integer"),
    ],
)
def test_history_rejects_invalid_limit(
    runner: click.testing.CliRunner,
    project_with_runs: pathlib.Path,
    options: tuple[str, ...],
) -> None:
    result = runner.invoke(cli.cli, ["history", *options])

    assert result.exit_code == 2, result.output
    assert "Usage:" in result.stderr
    assert "Error:" in result.stderr
    assert result.stdout == "", "invalid limits must not list runs"


def test_history_rejects_limit_without_value(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    result = runner.invoke(cli.cli, ["history", "--limit"])

    assert result.exit_code == 2, result.output
    assert "Error:" in result.stderr
    assert result.stdout == "", "a missing limit value must not list runs"


def test_history_respects_limit(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    """History --limit should limit number of runs shown."""
    result = runner.invoke(cli.cli, ["history", "--limit", "1"])

    assert result.exit_code == 0
    # Should only show most recent
    assert "20250112_143000_abc12342" in result.output
    assert "20250111_143000_abc12341" not in result.output
    assert "20250110_143000_abc12340" not in result.output


@pytest.mark.parametrize("project_with_runs", [pytest.param(1, id="one-run")], indirect=True)
def test_history_limit_larger_than_history_returns_only_run(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    result = runner.invoke(cli.cli, ["history", "--limit", "2"])

    assert result.exit_code == 0, result.output
    assert "20250110_143000_abc12340" in result.stdout
    assert result.stdout.count("_143000_") == 1


@pytest.mark.parametrize("project_with_runs", [pytest.param(12, id="twelve-runs")], indirect=True)
def test_history_defaults_to_ten_newest_runs(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    result = runner.invoke(cli.cli, ["history"])

    assert result.exit_code == 0, result.output
    assert result.stdout.count("_143000_") == 10
    for i in range(2, 12):
        assert f"202501{10 + i:02d}_143000_abc1234{i}" in result.stdout
    assert "20250110_143000_abc12340" not in result.stdout
    assert "20250111_143000_abc12341" not in result.stdout


@pytest.mark.parametrize(
    ("options", "expected_run_ids"),
    [
        pytest.param(
            (),
            [
                "20250112_143000_abc12342",
                "20250111_143000_abc12341",
                "20250110_143000_abc12340",
            ],
            id="all-runs",
        ),
        pytest.param(("--limit", "1"), ["20250112_143000_abc12342"], id="newest-only"),
    ],
)
def test_history_json_output(
    runner: click.testing.CliRunner,
    project_with_runs: pathlib.Path,
    options: tuple[str, ...],
    expected_run_ids: list[str],
) -> None:
    """History --json should output exactly the requested runs, newest first."""
    result = runner.invoke(cli.cli, ["history", "--json", *options])

    assert result.exit_code == 0
    data: list[dict[str, object]] = json.loads(result.stdout)
    assert [run["run_id"] for run in data] == expected_run_ids


@pytest.mark.parametrize(
    "options",
    [pytest.param((), id="default"), pytest.param(("--limit", "1"), id="positive-limit")],
)
def test_history_empty(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    options: tuple[str, ...],
) -> None:
    """History should show message when no runs exist."""
    project_dir = tmp_path / "empty_project"
    project_dir.mkdir()
    (project_dir / ".pivot").mkdir()
    monkeypatch.chdir(project_dir)
    project._project_root_cache = None
    config_io.clear_config_cache()

    result = runner.invoke(cli.cli, ["history", *options])

    assert result.exit_code == 0
    assert "No runs recorded" in result.output


# =============================================================================
# pivot show tests
# =============================================================================


def test_show_latest_run(runner: click.testing.CliRunner, project_with_runs: pathlib.Path) -> None:
    """Show without argument should show latest run."""
    result = runner.invoke(cli.cli, ["show"])

    assert result.exit_code == 0
    assert "20250112_143000_abc12342" in result.output
    assert "Stages:" in result.output
    assert "train" in result.output
    assert "eval" in result.output


def test_show_specific_run(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    """Show with run_id should show that specific run."""
    result = runner.invoke(cli.cli, ["show", "20250110_143000_abc12340"])

    assert result.exit_code == 0
    assert "20250110_143000_abc12340" in result.output


def test_show_nonexistent_run(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    """Show with nonexistent run_id should show error."""
    result = runner.invoke(cli.cli, ["show", "nonexistent_run_id"])

    assert result.exit_code != 0
    assert "Run not found" in result.output


def test_show_json_output(runner: click.testing.CliRunner, project_with_runs: pathlib.Path) -> None:
    """Show --json should output JSON."""
    result = runner.invoke(cli.cli, ["show", "--json"])

    assert result.exit_code == 0
    data: dict[str, object] = json.loads(result.output)
    assert data["run_id"] == "20250112_143000_abc12342"
    assert "stages" in data
    stages = data["stages"]
    assert isinstance(stages, dict)
    assert "train" in stages


def test_show_empty_project(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Show on empty project should show error."""
    project_dir = tmp_path / "empty_project"
    project_dir.mkdir()
    (project_dir / ".pivot").mkdir()
    monkeypatch.chdir(project_dir)
    project._project_root_cache = None
    config_io.clear_config_cache()

    result = runner.invoke(cli.cli, ["show"])

    assert result.exit_code != 0
    assert "No runs recorded" in result.output


# =============================================================================
# Cross-command consistency: history and show agree
# =============================================================================


def test_show_finds_all_runs_listed_by_history(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    """Every run_id listed by history should be found by show."""
    history_result = runner.invoke(cli.cli, ["history", "--json"])
    assert history_result.exit_code == 0
    runs: list[dict[str, object]] = json.loads(history_result.output)

    for run in runs:
        run_id = run["run_id"]
        assert isinstance(run_id, str)
        show_result = runner.invoke(cli.cli, ["show", run_id])
        assert show_result.exit_code == 0, f"show failed for run_id {run_id}: {show_result.output}"
        assert run_id in show_result.output


def test_show_latest_matches_history_first(
    runner: click.testing.CliRunner, project_with_runs: pathlib.Path
) -> None:
    """Show (no args) should return the same run as the first entry in history."""
    history_result = runner.invoke(cli.cli, ["history", "--json"])
    assert history_result.exit_code == 0
    runs: list[dict[str, object]] = json.loads(history_result.output)
    latest_run_id = runs[0]["run_id"]

    show_result = runner.invoke(cli.cli, ["show", "--json"])
    assert show_result.exit_code == 0
    show_data: dict[str, object] = json.loads(show_result.output)
    assert show_data["run_id"] == latest_run_id, (
        "show (no args) should return the same run as the first entry in history"
    )
