from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Annotated, cast

import pandas as pd
import pytest
import yaml

from pivot import cli, compose, discovery, executor, loaders, project, yaml_config
from pivot.storage import cache, lock, workspace
from tests import deep_input_support, recursion_gc_cases, recursion_gc_support

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing
    from pytest import MonkeyPatch
    from pytest_mock import MockerFixture

    from conftest import GitRepo
    from pivot.types import DataDiffResult

# =============================================================================
# Module-level stage functions (required for pickling)
# =============================================================================


@compose.stage
def make_csv(source: pd.DataFrame) -> Annotated[pd.DataFrame, loaders.CSV()]:
    return source


@compose.stage
def make_output() -> str:
    return "stage output content"


@compose.stage
def make_json_object() -> Annotated[dict[str, object], loaders.JSON[dict[str, object]]()]:
    return {"rows": 3, "ok": True}


@compose.stage
def make_json_records() -> Annotated[
    list[dict[str, object]], loaders.JSON[list[dict[str, object]]](empty_factory=list)
]:
    return [{"rows": 3, "ok": True}]


@compose.stage
def make_jsonl_records() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"rows": 3, "ok": True}]


@compose.stage
def make_dataframe() -> pd.DataFrame:
    return pd.DataFrame({"rows": [3], "ok": [True]})


@compose.stage
def make_json_directory() -> Annotated[
    dict[str, dict[str, int]], compose.directory, loaders.JSON[dict[str, int]]()
]:
    return {"summary.json": {"rows": 1}}


@compose.stage
def make_json_summary() -> Annotated[dict[str, object], loaders.JSON[dict[str, object]]()]:
    return {"acc": 0.3, "run_id": "0042", "updated_at": 1700000000}


@compose.stage
def make_jsonl_summary() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"acc": 0.3, "run_id": "0042", "updated_at": 1700000000}]


@compose.stage
def make_json_by_day() -> Annotated[dict[str, object], loaders.JSON[dict[str, object]]()]:
    return {"2024-01-01": 3, "2024-01-02": 1}


@compose.stage
def make_jsonl_by_zip() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"02134": 3, "10001": 1}]


# A time.time_ns() value: an int above 2**53, which a float64 cannot hold exactly
_NS = 1732982400123456789


@compose.stage
def make_json_metrics() -> Annotated[dict[str, object], loaders.JSON[dict[str, object]]()]:
    return {"loss": 0.5, "rows": 3}


@compose.stage
def make_json_timed() -> Annotated[dict[str, object], loaders.JSON[dict[str, object]]()]:
    return {"loss": 0.5, "finished_ns": _NS}


@compose.stage
def make_jsonl_timed() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"loss": 0.5, "finished_ns": _NS}]


@compose.stage
def make_json_ids_with_null() -> Annotated[
    list[dict[str, object]], loaders.JSON[list[dict[str, object]]](empty_factory=list)
]:
    return [{"id": _NS, "v": 1}, {"id": None, "v": 2}]


@compose.stage
def make_jsonl_ids_with_null() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"id": _NS, "v": 1}, {"id": None, "v": 2}]


@compose.stage
def make_jsonl_big_id() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"id": 10**20, "v": 1}]


@compose.stage
def make_json_scores() -> Annotated[
    list[dict[str, object]], loaders.JSON[list[dict[str, object]]](empty_factory=list)
]:
    return [{"score": 0, "step": 1}, {"score": 0.5, "step": 2}]


@compose.stage
def make_jsonl_facts() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"name": "finished_ns", "value": _NS}, {"name": "loss", "value": 0.5}]


@compose.stage
def make_jsonl_tiny() -> Annotated[list[dict[str, object]], loaders.JSONL()]:
    return [{"v": 1e-310}]


@compose.stage
def make_jsonl_tiny_directory() -> Annotated[
    dict[str, list[dict[str, object]]], compose.directory, loaders.JSONL()
]:
    return {"p.jsonl": [{"v": 1e-310}]}


# make_csv writes its output here (WorkspaceStore layout data/<pipeline>/<stage>.<ext>)
_CSV_REL = "data/test/make_csv.csv"


def _run_csv_stage(
    pipeline: compose.Pipeline, commit_fn: Callable[[str], str], initial: str
) -> pathlib.Path:
    """Register make_csv, run it with `initial` as input, commit, and return the output path."""
    raw = pipeline.root / "data" / "raw" / "source.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(initial)
    with pipeline:
        make_csv(pipeline.input("source.csv", t=pd.DataFrame))
    results = executor.run(pipeline=pipeline)
    assert results["test/make_csv"]["status"] == "ran", results
    output = pipeline.root / _CSV_REL
    assert output.read_text() == initial, "CSV round-trip should reproduce the input"
    commit_fn("Initial CSV output")
    return output


_OLD_RENDER_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, loaders, stage


class Old(TypedDict):
    old: Annotated[str, loaders.Text()]


@stage
def render() -> Old:
    return {"old": "old revision"}


with Pipeline("rev") as pipeline:
    render()
"""

_REMOVED_KEY_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, loaders, stage


class New(TypedDict):
    new: Annotated[str, loaders.Text()]


@stage
def render() -> New:
    return {"new": "new revision"}


with Pipeline("rev") as pipeline:
    render()
"""

_OLD_FORMAT_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, loaders, stage


class Old(TypedDict):
    value: Annotated[str, loaders.Text()]


@stage
def render() -> Old:
    return {"value": "old revision"}


with Pipeline("rev") as pipeline:
    render()
"""

_NEW_FORMAT_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, loaders, stage


class New(TypedDict):
    value: Annotated[str, loaders.JSON()]


@stage
def render() -> New:
    return {"value": "new revision"}


with Pipeline("rev") as pipeline:
    render()
"""


def _commit_old_render_revision(
    runner: click.testing.CliRunner,
    repo_path: pathlib.Path,
    commit: Callable[[str], str],
    pipeline_source: str,
) -> tuple[str, pathlib.Path]:
    repo_path.joinpath("pipeline.py").write_text(pipeline_source)
    initialized = runner.invoke(cli.cli, ["init"])
    assert initialized.exit_code == 0, initialized.output
    repro = runner.invoke(cli.cli, ["repro"])
    assert repro.exit_code == 0, repro.output
    sha = commit("old render output")
    return sha, repo_path / "data" / "rev" / "render"


def test_get_stage_from_old_revision_after_output_key_removed(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
) -> None:
    """A v2 revision lock restores an old output even after the live pipeline removes its key."""
    repo_path, commit = git_repo
    monkeypatch.chdir(repo_path)
    monkeypatch.setattr(project, "_project_root_cache", repo_path)
    sha, output_dir = _commit_old_render_revision(runner, repo_path, commit, _OLD_RENDER_PIPELINE)
    old_path = output_dir / "old.txt"
    old_path.unlink()
    repo_path.joinpath("pipeline.py").write_text(_REMOVED_KEY_PIPELINE)
    live = discovery.discover_pipeline(repo_path)
    assert live is not None
    assert [ref.identity.key for ref in live.get_stage("rev/render")["outs"]] == ["new"]

    result = runner.invoke(cli.cli, ["get", "--rev", sha, "rev/render"])

    assert result.exit_code == 0, result.output
    assert old_path.read_text() == "old revision"
    assert not (output_dir / "new.txt").exists()

    old_path.unlink()
    redirected = repo_path / "from-old-revision.txt"
    redirected_result = runner.invoke(
        cli.cli, ["get", "--rev", sha, "--output", str(redirected), "rev/render"]
    )

    assert redirected_result.exit_code == 0, redirected_result.output
    assert redirected.read_text() == "old revision"


def test_get_pathless_old_lock_names_removed_key_and_revision(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
) -> None:
    """An older pathless lock cannot restore a key the current pipeline no longer defines."""
    repo_path, commit = git_repo
    monkeypatch.chdir(repo_path)
    monkeypatch.setattr(project, "_project_root_cache", repo_path)
    _sha, output_dir = _commit_old_render_revision(runner, repo_path, commit, _OLD_RENDER_PIPELINE)
    stage_lock = lock.StageLock("rev/render", repo_path / ".pivot" / "stages")
    lock_data = stage_lock.read(view=workspace.DISK, foresee=None)
    assert lock_data is not None
    assert "output_paths" in lock_data
    del lock_data["output_paths"]
    stage_lock.write(lock_data)
    pathless_sha = commit("pathless older lock")
    (output_dir / "old.txt").unlink()
    repo_path.joinpath("pipeline.py").write_text(_REMOVED_KEY_PIPELINE)
    live = discovery.discover_pipeline(repo_path)
    assert live is not None

    result = runner.invoke(cli.cli, ["get", "--rev", pathless_sha, "rev/render"])

    assert result.exit_code == 1, result.output
    assert "output key 'old'" in result.output
    assert pathless_sha in result.output


def test_get_stage_from_old_revision_uses_the_revisions_output_format(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
) -> None:
    """A v2 revision lock restores old bytes to its old extension, not the live format's path."""
    repo_path, commit = git_repo
    monkeypatch.chdir(repo_path)
    monkeypatch.setattr(project, "_project_root_cache", repo_path)
    sha, output_dir = _commit_old_render_revision(runner, repo_path, commit, _OLD_FORMAT_PIPELINE)
    old_path = output_dir / "value.txt"
    old_path.unlink()
    repo_path.joinpath("pipeline.py").write_text(_NEW_FORMAT_PIPELINE)
    live = discovery.discover_pipeline(repo_path)
    assert live is not None
    assert [ref.identity.key for ref in live.get_stage("rev/render")["outs"]] == ["value"]

    result = runner.invoke(cli.cli, ["get", "--rev", sha, "rev/render"])

    assert result.exit_code == 0, result.output
    assert old_path.read_text() == "old revision"
    assert not (output_dir / "value.json").exists()


def _rewrite(path: pathlib.Path, content: str) -> None:
    # Remove first: the workspace file may be a link into the cache
    path.unlink()
    path.write_text(content)


# =============================================================================
# Diff Help Tests
# =============================================================================


def test_diff_help(runner: click.testing.CliRunner) -> None:
    """Diff command should show help."""
    result = runner.invoke(cli.cli, ["diff", "--help"])
    assert result.exit_code == 0
    assert "TARGETS" in result.output
    assert "--key" in result.output
    assert "--positional" in result.output
    assert "--no-tui" in result.output
    assert "--json" in result.output
    assert "--md" in result.output
    assert "--summary" in result.output
    assert "--max-rows" in result.output


def test_diff_in_main_help(runner: click.testing.CliRunner) -> None:
    """diff command appears in main help."""
    result = runner.invoke(cli.cli, ["--help"])
    assert result.exit_code == 0
    assert "diff" in result.output


def test_get_in_main_help(runner: click.testing.CliRunner) -> None:
    """get command appears in main help."""
    result = runner.invoke(cli.cli, ["--help"])
    assert result.exit_code == 0
    assert "get" in result.output


# =============================================================================
# Diff - No Stage Tests
# =============================================================================


def test_diff_no_stages(runner: click.testing.CliRunner, mock_discovery: compose.Pipeline) -> None:
    """Diff with no registered stages should report no data files."""
    result = runner.invoke(cli.cli, ["diff", "--no-tui", "data.csv"])
    assert result.exit_code == 0
    assert "No data files found" in result.output


@pytest.mark.parametrize(
    ("options", "stdout"),
    [
        pytest.param(("--json",), "[]\n", id="json"),
        pytest.param((), "No data files found in registered stages.\n", id="plain"),
        pytest.param(("--md",), "No data files found in registered stages.\n", id="md"),
    ],
)
@pytest.mark.usefixtures("mock_discovery")
def test_diff_json_with_no_data_files_writes_an_empty_list(
    runner: click.testing.CliRunner, options: tuple[str, ...], stdout: str
) -> None:
    """With no CSV, JSON or JSONL output to compare, `diff --json` writes the empty list of
    changes it writes when none changed, so stdout holds one JSON document. The plain and --md
    forms say no data files were found."""
    result = runner.invoke(cli.cli, ["diff", *options, "data.csv"])

    assert result.exit_code == 0, result.output
    assert result.stdout == stdout


# =============================================================================
# Diff - Conflicting Options
# =============================================================================


def test_diff_key_and_positional_conflict(
    runner: click.testing.CliRunner, mock_discovery: compose.Pipeline
) -> None:
    """Diff should error when both --key and --positional are specified."""
    (mock_discovery.root / "data.csv").write_text("id,name\n1,alice\n")
    result = runner.invoke(cli.cli, ["diff", "--no-tui", "--key", "id", "--positional", "data.csv"])
    assert result.exit_code != 0
    assert "Cannot use both --key and --positional" in result.output


# =============================================================================
# Diff - Required Arguments
# =============================================================================


def test_diff_requires_targets(
    runner: click.testing.CliRunner, mock_discovery: compose.Pipeline
) -> None:
    """Diff requires at least one target."""
    result = runner.invoke(cli.cli, ["diff", "--no-tui"])
    assert result.exit_code != 0
    assert "Missing argument" in result.output or "required" in result.output.lower()


# =============================================================================
# Diff - CSV File Tests
# =============================================================================


def test_diff_csv_file(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """Diff CSV files against HEAD."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n2,20\n")

    _rewrite(csv_file, "id,value\n1,10\n2,25\n3,30\n")  # Changed row 2, added row 3

    result = runner.invoke(cli.cli, ["diff", "--no-tui", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _CSV_REL in result.output
    assert "Rows:" in result.output
    assert "(added)" not in result.output, (
        "File existed at HEAD; it must be diffed as modified, not reported as added"
    )


def test_diff_json_output(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """--json outputs structured diff."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n")

    _rewrite(csv_file, "id,value\n1,99\n")

    result = runner.invoke(cli.cli, ["diff", "--json", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    data: list[dict[str, object]] = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["path"] == _CSV_REL
    assert data[0]["old_rows"] == 1, "HEAD version (1 row) must be restored from cache"


def test_diff_key_columns(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """--key uses columns for row matching."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,name,value\n1,alice,10\n2,bob,20\n")

    # Modify: update alice's value, add charlie
    _rewrite(csv_file, "id,name,value\n1,alice,15\n2,bob,20\n3,charlie,30\n")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", "--key", "id", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _CSV_REL in result.output
    assert "(added)" not in result.output, result.output
    assert "Rows: 2 -> 3 (+1)" in result.output
    assert "+1 added" in result.output
    assert "~1 modified" in result.output


def test_diff_positional(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """--positional uses row position matching."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n2,20\n")

    # Reorder rows (positional diff will see changes, key-based might not)
    _rewrite(csv_file, "id,value\n2,20\n1,10\n")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", "--positional", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _CSV_REL in result.output
    assert "(added)" not in result.output, result.output
    assert "REORDER ONLY" in result.output
    assert "Same content, different row order" in result.output


def test_diff_does_not_label_a_type_change_in_place_a_reorder(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """A column whose values only changed type, with no row moved, shows its schema change and
    no reorder label."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n2,20\n")

    _rewrite(csv_file, "id,value\n1,10.0\n2,20.0\n")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "REORDER ONLY" not in result.output, result.output
    assert "~ value: int64 -> float64" in result.output, result.output


def test_diff_no_changes_message(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """No changes shows explicit message, not empty output."""
    _, commit = git_repo
    _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n")

    # Don't modify - workspace same as HEAD
    result = runner.invoke(cli.cli, ["diff", "--no-tui", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "No data file changes" in result.output


def test_diff_json_empty_returns_valid_json(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """Empty diff returns valid JSON, not empty string."""
    _, commit = git_repo
    _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n")

    # No changes - same content as HEAD
    result = runner.invoke(cli.cli, ["diff", "--json", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    # With --json flag, should always return valid JSON (empty list when no changes)
    data: list[dict[str, object]] = json.loads(result.output)
    assert data == []


@pytest.mark.parametrize(
    ("make", "rel_path", "loader", "changed"),
    [
        pytest.param(
            make_json_object,
            "data/test/make_json_object.json",
            loaders.JSON[dict[str, object]](),
            {"rows": 4, "ok": True},
            id="json-object",
        ),
        pytest.param(
            make_jsonl_records,
            "data/test/make_jsonl_records.dat",
            loaders.JSONL(),
            [{"rows": 4, "ok": True}],
            id="plain-jsonl-dat",
        ),
        pytest.param(
            make_json_records,
            "data/test/make_json_records.json",
            loaders.JSON[list[dict[str, object]]](empty_factory=list),
            [{"rows": 4, "ok": True}],
            id="json-records",
        ),
        pytest.param(
            make_dataframe,
            "data/test/make_dataframe.jsonl",
            loaders.DataFrameJSONL(),
            pd.DataFrame({"rows": [4], "ok": [True]}),
            id="dataframe-jsonl",
        ),
    ],
)
def test_diff_shows_the_changed_values_of_a_one_record_output(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
    make: Callable[[], object],
    rel_path: str,
    loader: loaders.Writer[object],
    changed: object,
) -> None:
    """A JSON object of plain values, and a plain JSONL output (written as .dat), diff as one
    changed record, as a JSON list of records and a DataFrame output do."""
    _, commit = git_repo
    with mock_discovery:
        make()
    results = executor.run(pipeline=mock_discovery)
    assert [result["status"] for result in results.values()] == ["ran"], results
    output = mock_discovery.root / rel_path
    assert output.is_file(), f"the stage must write its output at {rel_path}"
    [stage_name] = results
    lock_data = lock.StageLock(stage_name, mock_discovery.root / ".pivot" / "stages").read(
        view=workspace.DISK, foresee=None
    )
    assert lock_data is not None, "the run must write the stage's lock"
    assert "output_paths" in lock_data, lock_data
    assert list(lock_data["output_paths"].values()) == [rel_path], "the lock records that path"
    commit("Initial output")
    output.unlink()  # The workspace file may be a link into the cache
    loader.save(changed, output)

    as_json = runner.invoke(cli.cli, ["diff", "--json", rel_path])
    as_text = runner.invoke(cli.cli, ["diff", "--no-tui", rel_path])

    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output) == [
        {
            "path": rel_path,
            "change_type": "modified",
            "old_rows": 1,
            "new_rows": 1,
            "old_cols": ["rows", "ok"],
            "new_cols": ["rows", "ok"],
            "schema_changes": [],
            "row_changes": [
                {
                    "key": 0,
                    "change_type": "modified",
                    "old_values": {"rows": 3, "ok": True},
                    "new_values": {"rows": 4, "ok": True},
                }
            ],
            "reorder_only": False,
            "truncated": False,
            "summary_only": False,
        }
    ]
    assert as_text.exit_code == 0, as_text.output
    assert f"{rel_path}:\n  Rows: 1 -> 1 (0)\n" in as_text.output, as_text.output
    assert "Row changes: ~1 modified" in as_text.output, as_text.output


def test_diff_shows_a_directory_members_json_object(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """A directory output's JSON file that holds one object of plain values diffs as one
    changed record."""
    _, commit = git_repo
    with mock_discovery:
        make_json_directory()
    results = executor.run(pipeline=mock_discovery)
    assert [result["status"] for result in results.values()] == ["ran"], results
    rel_path = "data/test/make_json_directory/summary.json"
    member = mock_discovery.root / rel_path
    assert member.is_file(), f"the stage must write its member at {rel_path}"
    commit("Initial output")
    member.unlink()  # The workspace file may be a link into the cache
    member.write_text(json.dumps({"rows": 2}))

    result = runner.invoke(cli.cli, ["diff", "--json", "test/make_json_directory"])

    assert result.exit_code == 0, result.output
    assert [
        (entry["path"], entry["change_type"], entry["row_changes"])
        for entry in json.loads(result.output)
    ] == [
        (
            rel_path,
            "modified",
            [
                {
                    "key": 0,
                    "change_type": "modified",
                    "old_values": {"rows": 1},
                    "new_values": {"rows": 2},
                }
            ],
        )
    ], result.output


@pytest.mark.parametrize(
    ("make", "rel_path", "loader", "changed", "old_values", "new_values"),
    [
        pytest.param(
            make_json_summary,
            "data/test/make_json_summary.json",
            loaders.JSON[dict[str, object]](),
            {"acc": 0.30000000000000004, "run_id": "0042", "updated_at": 1700000000},
            {"acc": 0.3, "run_id": "0042", "updated_at": 1700000000},
            {"acc": 0.30000000000000004, "run_id": "0042", "updated_at": 1700000000},
            id="json-object-float-text-int",
        ),
        pytest.param(
            make_jsonl_summary,
            "data/test/make_jsonl_summary.dat",
            loaders.JSONL(),
            [{"acc": 0.30000000000000004, "run_id": "0042", "updated_at": 1700000000}],
            {"acc": 0.3, "run_id": "0042", "updated_at": 1700000000},
            {"acc": 0.30000000000000004, "run_id": "0042", "updated_at": 1700000000},
            id="plain-jsonl-float-text-int",
        ),
        pytest.param(
            make_json_by_day,
            "data/test/make_json_by_day.json",
            loaders.JSON[dict[str, object]](),
            {"2024-01-01": 4, "2024-01-02": 1},
            {"2024-01-01": 3, "2024-01-02": 1},
            {"2024-01-01": 4, "2024-01-02": 1},
            id="json-object-date-keys",
        ),
        pytest.param(
            make_jsonl_by_zip,
            "data/test/make_jsonl_by_zip.dat",
            loaders.JSONL(),
            [{"02134": 4, "10001": 1}],
            {"02134": 3, "10001": 1},
            {"02134": 4, "10001": 1},
            id="plain-jsonl-zip-keys",
        ),
    ],
)
def test_diff_shows_each_key_and_value_as_the_file_holds_it(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
    make: Callable[[], object],
    rel_path: str,
    loader: loaders.Writer[object],
    changed: object,
    old_values: dict[str, object],
    new_values: dict[str, object],
) -> None:
    """A JSON object of plain values and a plain JSONL output show each key and value as the
    file holds it: a float that changed in its last digit is a change (not "reorder only"), a
    number-like string stays that string, an int in a field named like a date stays that int,
    and date- or number-like keys keep their text."""
    _, commit = git_repo
    with mock_discovery:
        make()
    results = executor.run(pipeline=mock_discovery)
    assert [result["status"] for result in results.values()] == ["ran"], results
    output = mock_discovery.root / rel_path
    assert output.is_file(), f"the stage must write its output at {rel_path}"
    commit("Initial output")
    output.unlink()  # The workspace file may be a link into the cache
    loader.save(changed, output)

    result = runner.invoke(cli.cli, ["diff", "--json", rel_path])

    assert result.exit_code == 0, result.output
    [entry] = json.loads(result.output)
    assert (entry["old_cols"], entry["new_cols"]) == (list(old_values), list(new_values)), entry
    assert entry["reorder_only"] is False, entry
    assert entry["row_changes"] == [
        {"key": 0, "change_type": "modified", "old_values": old_values, "new_values": new_values}
    ], entry


@pytest.mark.parametrize(
    ("make", "rel_path", "loader", "changed", "old_values", "new_values"),
    [
        pytest.param(
            make_json_metrics,
            "data/test/make_json_metrics.json",
            loaders.JSON[dict[str, object]](),
            {"loss": 0.6, "rows": 3},
            {"loss": 0.5, "rows": 3},
            {"loss": 0.6, "rows": 3},
            id="json-object-int-beside-a-float",
        ),
        pytest.param(
            make_json_timed,
            "data/test/make_json_timed.json",
            loaders.JSON[dict[str, object]](),
            {"loss": 0.5, "finished_ns": _NS + 1},
            {"loss": 0.5, "finished_ns": _NS},
            {"loss": 0.5, "finished_ns": _NS + 1},
            id="json-object-big-int-beside-a-float",
        ),
        pytest.param(
            make_jsonl_timed,
            "data/test/make_jsonl_timed.dat",
            loaders.JSONL(),
            [{"loss": 0.5, "finished_ns": _NS + 1}],
            {"loss": 0.5, "finished_ns": _NS},
            {"loss": 0.5, "finished_ns": _NS + 1},
            id="plain-jsonl-big-int-beside-a-float",
        ),
        pytest.param(
            make_json_ids_with_null,
            "data/test/make_json_ids_with_null.json",
            loaders.JSON[list[dict[str, object]]](empty_factory=list),
            [{"id": _NS + 1, "v": 1}, {"id": None, "v": 2}],
            {"id": _NS, "v": 1},
            {"id": _NS + 1, "v": 1},
            id="json-records-big-int-column-with-a-null",
        ),
        pytest.param(
            make_jsonl_ids_with_null,
            "data/test/make_jsonl_ids_with_null.dat",
            loaders.JSONL(),
            [{"id": _NS + 1, "v": 1}, {"id": None, "v": 2}],
            {"id": _NS, "v": 1},
            {"id": _NS + 1, "v": 1},
            id="plain-jsonl-big-int-column-with-a-null",
        ),
        pytest.param(
            make_jsonl_big_id,
            "data/test/make_jsonl_big_id.dat",
            loaders.JSONL(),
            [{"id": 10**20 + 1, "v": 1}],
            {"id": 10**20, "v": 1},
            {"id": 10**20 + 1, "v": 1},
            id="plain-jsonl-int-beyond-64-bits",
        ),
    ],
)
def test_diff_shows_each_int_as_the_file_holds_it(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
    make: Callable[[], object],
    rel_path: str,
    loader: loaders.Writer[object],
    changed: object,
    old_values: dict[str, object],
    new_values: dict[str, object],
) -> None:
    """An int in a JSON or plain JSONL output is shown as that int: not as a float when its
    record also holds a float, and not rounded when it is above 2**53, beside a float or a
    null, so a change in its last digit is shown as a change of its first record."""
    _, commit = git_repo
    with mock_discovery:
        make()
    results = executor.run(pipeline=mock_discovery)
    assert [result["status"] for result in results.values()] == ["ran"], results
    output = mock_discovery.root / rel_path
    assert output.is_file(), f"the stage must write its output at {rel_path}"
    commit("Initial output")
    output.unlink()  # The workspace file may be a link into the cache
    loader.save(changed, output)

    result = runner.invoke(cli.cli, ["diff", "--json", rel_path])

    assert result.exit_code == 0, result.output
    [entry] = json.loads(result.output)
    assert entry["reorder_only"] is False, entry
    expected = [
        {"key": 0, "change_type": "modified", "old_values": old_values, "new_values": new_values}
    ]
    # Compared as JSON text, so 3.0 for an int 3 fails
    assert json.dumps(entry["row_changes"], sort_keys=True) == json.dumps(
        expected, sort_keys=True
    ), entry


@pytest.mark.parametrize(
    ("make", "rel_path", "target"),
    [
        pytest.param(
            make_jsonl_tiny, "data/test/make_jsonl_tiny.dat", "test/make_jsonl_tiny", id="plain"
        ),
        pytest.param(
            make_jsonl_tiny_directory,
            "data/test/make_jsonl_tiny_directory/p.jsonl",
            "test/make_jsonl_tiny_directory",
            id="directory-member",
        ),
    ],
)
def test_diff_shows_a_subnormal_float_of_a_headerless_jsonl_file(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
    make: Callable[[], object],
    rel_path: str,
    target: str,
) -> None:
    """A float below the smallest normal double, such as 1e-310, is read exactly, so its
    change to 5e-324 is shown."""
    _, commit = git_repo
    with mock_discovery:
        make()
    results = executor.run(pipeline=mock_discovery)
    assert [result["status"] for result in results.values()] == ["ran"], results
    output = mock_discovery.root / rel_path
    assert output.is_file(), f"the stage must write its output at {rel_path}"
    commit("Initial output")
    output.unlink()  # The workspace file may be a link into the cache
    output.write_text('{"v": 5e-324}\n')

    result = runner.invoke(cli.cli, ["diff", "--json", target])

    assert result.exit_code == 0, result.output
    [entry] = json.loads(result.output)
    assert (entry["path"], entry["row_changes"]) == (
        rel_path,
        [
            {
                "key": 0,
                "change_type": "modified",
                "old_values": {"v": 1e-310},
                "new_values": {"v": 5e-324},
            }
        ],
    ), entry


@pytest.mark.parametrize(
    ("make", "rel_path", "loader", "changed", "old_values", "new_values"),
    [
        pytest.param(
            make_json_scores,
            "data/test/make_json_scores.json",
            loaders.JSON[list[dict[str, object]]](empty_factory=list),
            [{"score": 0, "step": 9}, {"score": 0.5, "step": 2}],
            {"score": 0, "step": 1},
            {"score": 0, "step": 9},
            id="json-records-int-in-a-column-with-a-float",
        ),
        pytest.param(
            make_jsonl_facts,
            "data/test/make_jsonl_facts.dat",
            loaders.JSONL(),
            [{"name": "finished_ns", "value": _NS + 1}, {"name": "loss", "value": 0.5}],
            {"name": "finished_ns", "value": _NS},
            {"name": "finished_ns", "value": _NS + 1},
            id="plain-jsonl-big-int-in-a-column-with-a-float",
        ),
    ],
)
def test_diff_shows_an_int_in_a_column_that_also_holds_a_float(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
    make: Callable[[], object],
    rel_path: str,
    loader: loaders.Writer[object],
    changed: object,
    old_values: dict[str, object],
    new_values: dict[str, object],
) -> None:
    """An int keeps its type when another record holds a float in the same field, as in a
    facts table of names and values: 0 is shown as 0, not 0.0, and an int above 2**53 is not
    rounded, so a change in its last digit is shown as a change of its record."""
    _, commit = git_repo
    with mock_discovery:
        make()
    results = executor.run(pipeline=mock_discovery)
    assert [result["status"] for result in results.values()] == ["ran"], results
    output = mock_discovery.root / rel_path
    assert output.is_file(), f"the stage must write its output at {rel_path}"
    commit("Initial output")
    output.unlink()  # The workspace file may be a link into the cache
    loader.save(changed, output)

    result = runner.invoke(cli.cli, ["diff", "--json", rel_path])

    assert result.exit_code == 0, result.output
    [entry] = json.loads(result.output)
    assert entry["reorder_only"] is False, entry
    expected = [
        {"key": 0, "change_type": "modified", "old_values": old_values, "new_values": new_values}
    ]
    # Compared as JSON text, so 0.0 for an int 0 fails
    assert json.dumps(entry["row_changes"], sort_keys=True) == json.dumps(
        expected, sort_keys=True
    ), entry


# =============================================================================
# Get - Stage and Mode Tests
# =============================================================================


def test_get_stage_output(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """get with stage name target restores the stage's outputs at their workspace paths."""
    _, commit = git_repo
    with mock_discovery:
        make_output()
    results = executor.run(pipeline=mock_discovery)
    assert results["test/make_output"]["status"] == "ran", results
    output_file = mock_discovery.root / "data" / "test" / "make_output.txt"
    sha = commit("Stage output")

    # Delete output file
    output_file.unlink()

    result = runner.invoke(cli.cli, ["get", "--rev", sha[:7], "test/make_output"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Restored" in result.output
    assert output_file.read_text() == "stage output content"


def test_get_checkout_mode(
    runner: click.testing.CliRunner, git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """--checkout-mode affects file restoration."""
    repo_path, commit = git_repo
    (repo_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    (repo_path / ".pivot" / "stages").mkdir(parents=True)

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    # Create file and cache it
    data_file = repo_path / "data.txt"
    data_file.write_text("cached content")
    cache_dir = repo_path / ".pivot" / "cache" / "files"
    output_hash = cache.save_to_cache(data_file, cache_dir)
    assert output_hash is not None

    # Create .pvt file to track it
    pvt_content = f"""path: data.txt
hash: {output_hash["hash"]}
size: 14
"""
    pvt_path = repo_path / "data.txt.pvt"
    pvt_path.write_text(pvt_content)

    sha = commit("Track data file")

    # Delete data file
    data_file.unlink()
    assert not data_file.exists()

    # Test copy mode
    result = runner.invoke(
        cli.cli,
        ["get", "--rev", sha[:7], "--checkout-mode", "copy", "data.txt"],
    )

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Restored" in result.output
    assert data_file.exists()
    # With copy mode, file should not be a symlink
    assert not data_file.is_symlink()
    assert data_file.read_text() == "cached content"


# =============================================================================
# Diff/Get - Pipeline Discovery Tests
# =============================================================================


def test_diff_without_prior_run_discovers_pipeline(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """pivot diff discovers pipeline without needing prior command."""
    repo_path, commit = git_repo
    monkeypatch.chdir(repo_path)
    (repo_path / ".pivot").mkdir()

    # Mock discovery to return a pipeline rooted at the git repo
    pipeline = compose.Pipeline("test", root=repo_path)
    discover = mocker.patch.object(discovery, "discover_pipeline", return_value=pipeline)
    mocker.patch.object(project, "_project_root_cache", repo_path)
    # IMPORTANT: Do NOT mock get_pipeline_from_context - we want to test that
    # ensure_stages_registered() is called and populates the context

    (repo_path / "output.csv").write_text("x,y\n3,4")

    commit("Initial setup")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", "output.csv"])

    # Should not raise NoPipelineError - discovery should have been called
    assert "No pipeline found" not in result.output
    discover.assert_called()
    # With no registered stages it reports no data files
    assert result.exit_code == 0, result.output
    assert "No data files found" in result.output


def test_get_without_prior_run_discovers_pipeline(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
) -> None:
    """pivot get works in a project with a pipeline without needing prior command."""
    repo_path, commit = git_repo
    monkeypatch.chdir(repo_path)
    (repo_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    # Reset cache so discovery finds this project root
    monkeypatch.setattr(project, "_project_root_cache", None)
    (repo_path / ".pivot" / "stages").mkdir(parents=True)

    (repo_path / "pipeline.py").write_text(
        "from pivot.compose import Pipeline\n\nwith Pipeline('test') as pipeline:\n    pass\n"
    )

    # Create output and cache it
    output_file = repo_path / "output.csv"
    output_file.write_text("x,y\n3,4")
    cache_dir = repo_path / ".pivot" / "cache" / "files"
    output_hash = cache.save_to_cache(output_file, cache_dir)
    assert output_hash is not None

    # Create .pvt file to track it
    pvt_content = f"""path: output.csv
hash: {output_hash["hash"]}
size: 8
"""
    (repo_path / "output.csv.pvt").write_text(pvt_content)

    sha = commit("Initial setup with tracked output")

    # Delete output file
    output_file.unlink()
    assert not output_file.exists()

    result = runner.invoke(cli.cli, ["get", "--rev", sha[:7], "output.csv"])

    # Should not raise NoPipelineError - may fail for other reasons but not discovery
    assert "No pipeline" not in result.output
    # Should restore the file successfully
    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Restored" in result.output
    assert output_file.read_text() == "x,y\n3,4"


# =============================================================================
# Diff - Additional Output Format Tests
# =============================================================================


def test_diff_summary_flag(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """--summary flag shows only schema and counts, not detailed rows."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n2,20\n")

    _rewrite(csv_file, "id,value,new_col\n1,10,100\n2,25,200\n3,30,300\n")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", "--summary", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _CSV_REL in result.output
    assert "(added)" not in result.output, result.output
    assert "Rows: 2 -> 3 (+1)" in result.output
    assert "Columns: 2 -> 3 (+1 added, -0 removed)" in result.output


def test_diff_markdown_output(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """--md outputs Markdown-formatted diff."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n")

    _rewrite(csv_file, "id,value\n1,99\n")

    result = runner.invoke(cli.cli, ["diff", "--md", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _CSV_REL in result.output
    assert "(added)" not in result.output, result.output
    assert "Rows: 1 -> 1 (0)" in result.output
    assert "~1 modified" in result.output


def test_diff_max_rows_parameter(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """--max-rows limits comparison rows."""
    _, commit = git_repo
    rows = "\n".join([f"{i},{i * 10}" for i in range(1, 101)])
    csv_file = _run_csv_stage(mock_discovery, commit, f"id,value\n{rows}\n")

    # Modify one row
    rows_modified = "\n".join([f"{i},{i * 10 if i != 50 else 9999}" for i in range(1, 101)])
    _rewrite(csv_file, f"id,value\n{rows_modified}\n")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", "--max-rows", "10", _CSV_REL])

    # The comparison must use the HEAD file, not render the workspace file as newly added.
    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _CSV_REL in result.output
    assert "(added)" not in result.output, result.output
    assert "Rows: 100 -> 100 (0)" in result.output
    assert "~1 modified" in result.output


def test_diff_empty_csv_file(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    """Diff handles empty CSV files gracefully."""
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n")  # Header only

    _rewrite(csv_file, "id,value\n1,10\n")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", _CSV_REL])

    # The header-only HEAD file must be compared with the workspace file, not treated as absent.
    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _CSV_REL in result.output
    assert "(added)" not in result.output, result.output
    assert "Rows: 0 -> 1 (+1)" in result.output
    assert "+1 added" in result.output


# =============================================================================
# Get - Multiple Targets Tests
# =============================================================================


def test_get_multiple_files(
    runner: click.testing.CliRunner, git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """Get multiple files in single invocation."""
    repo_path, commit = git_repo
    (repo_path / ".pivot" / "cache" / "files").mkdir(parents=True)

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    # Create and commit multiple files
    (repo_path / "file1.txt").write_text("content1")
    (repo_path / "file2.txt").write_text("content2")
    sha = commit("Multiple files")

    # Modify files
    (repo_path / "file1.txt").write_text("modified1")
    (repo_path / "file2.txt").write_text("modified2")

    result = runner.invoke(cli.cli, ["get", "--rev", sha[:7], "--force", "file1.txt", "file2.txt"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Restored" in result.output
    # Verify files restored
    assert (repo_path / "file1.txt").read_text() == "content1"
    assert (repo_path / "file2.txt").read_text() == "content2"


def test_get_output_with_multiple_targets_fails(
    runner: click.testing.CliRunner, git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """Get with -o output path and multiple targets should fail with clear error."""
    repo_path, commit = git_repo
    (repo_path / ".pivot" / "cache" / "files").mkdir(parents=True)

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    (repo_path / "file1.txt").write_text("content1")
    (repo_path / "file2.txt").write_text("content2")
    sha = commit("Multiple files")

    result = runner.invoke(
        cli.cli,
        ["get", "--rev", sha[:7], "-o", "output.txt", "file1.txt", "file2.txt"],
    )

    # Should fail - can't use -o with multiple targets
    assert result.exit_code != 0
    assert "output" in result.output.lower() or "multiple" in result.output.lower()
    assert not (repo_path / "output.txt").exists()


@pytest.mark.parametrize(
    ("mode", "expect_symlink"),
    [
        pytest.param("symlink", True, id="symlink"),
        pytest.param("hardlink", False, id="hardlink"),
    ],
)
def test_get_link_checkout_modes(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
    mode: str,
    expect_symlink: bool,
) -> None:
    """--checkout-mode symlink/hardlink restores via the requested link type."""
    repo_path, commit = git_repo
    (repo_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    (repo_path / ".pivot" / "stages").mkdir(parents=True)

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    # Create file and cache it
    data_file = repo_path / "data.txt"
    data_file.write_text("cached content")
    cache_dir = repo_path / ".pivot" / "cache" / "files"
    output_hash = cache.save_to_cache(data_file, cache_dir)
    assert output_hash is not None

    # Create .pvt file to track it
    pvt_content = f"""path: data.txt
hash: {output_hash["hash"]}
size: 14
"""
    (repo_path / "data.txt.pvt").write_text(pvt_content)

    sha = commit("Track data file")

    # Delete data file
    data_file.unlink()
    assert not data_file.exists()

    result = runner.invoke(
        cli.cli,
        ["get", "--rev", sha[:7], "--checkout-mode", mode, "data.txt"],
    )

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Restored" in result.output
    assert data_file.is_symlink() is expect_symlink
    assert data_file.read_text() == "cached content"


def _helper_data_snapshot(root: pathlib.Path) -> tuple[dict[str, bytes], list[str]]:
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


def _helper_seed_diff(
    runner: click.testing.CliRunner,
    monkeypatch: MonkeyPatch,
    root: pathlib.Path,
    commit: Callable[[str], str],
    suffix: str,
    old: str,
) -> tuple[pathlib.Path, pathlib.Path]:
    monkeypatch.setattr(project, "_project_root_cache", None)
    (root / ".pivot").mkdir(exist_ok=True)
    if suffix == "json":
        (root / "pipeline.py").write_text(
            "from typing import Annotated\n"
            + "from pivot import Pipeline, loaders, stage\n"
            + "@stage\n"
            + "def make_data() -> Annotated[\n"
            + "    list[dict[str, object]], loaders.JSON[list[dict[str, object]]](empty_factory=list)\n"
            + "]:\n"
            + '    return [{"id": 1, "val": 1}]\n'
            + 'with Pipeline("p") as pipeline:\n'
            + "    make_data()\n"
        )
    else:
        (root / "pipeline.py").write_text(
            "import pandas as pd\n"
            + "from pivot import Pipeline, stage\n"
            + "@stage\n"
            + "def make_data() -> pd.DataFrame:\n"
            + '    return pd.DataFrame([{"id": 1, "val": 1}])\n'
            + 'with Pipeline("p") as pipeline:\n'
            + "    make_data()\n"
        )
    output = root / "data" / "p" / f"make_data.{suffix}"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(old)
    old_hash, _ = cache.hash_file(output)
    committed = runner.invoke(cli.cli, ["--quiet", "commit"])
    assert committed.exit_code == 0, committed.output
    commit("Seed data without executing a stage")
    old_blob = cache.resolve_cache_object_path(root / ".pivot" / "cache" / "files", old_hash)
    assert old_blob is not None
    assert old_blob.read_bytes() == old.encode()
    return output, old_blob


def _helper_nested_record(depth: int, leaf: int) -> str:
    return '{"id":1,"val":' + "[" * depth + str(leaf) + "]" * depth + "}"


@pytest.mark.parametrize(
    ("suffix", "depth", "header"),
    [
        pytest.param("json", 500, "", id="json-500"),
        pytest.param("jsonl", 500, "", id="jsonl-500"),
        pytest.param("json", 15000, "", id="json-15000"),
        pytest.param(
            "jsonl",
            15000,
            '{"__pivot_dataframe_metadata__":{"version":1,'
            + '"columns":[{"name":"id","dtype":"int64"},{"name":"val","dtype":"object"}],'
            + '"temporal_columns":{}}}\n',
            id="jsonl-header-15000",
        ),
    ],
)
@pytest.mark.parametrize(
    "option",
    [
        pytest.param([], id="plain"),
        pytest.param(["--json"], id="json"),
        pytest.param(["--md"], id="md"),
        pytest.param(["--positional"], id="positional"),
        pytest.param(["--key", "id"], id="key"),
        pytest.param(["--summary"], id="summary"),
    ],
)
def test_diff_deep_json_and_jsonl_refuse_naming_file(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
    suffix: str,
    depth: int,
    header: str,
    option: list[str],
) -> None:
    root, commit = git_repo
    monkeypatch.chdir(root)
    old = _helper_nested_record(depth, 1)
    old = "[" + old + "]" if suffix == "json" else header + old + "\n"
    output, old_blob = _helper_seed_diff(runner, monkeypatch, root, commit, suffix, old)
    old_bytes = old_blob.read_bytes()
    new = _helper_nested_record(depth, 2)
    output.unlink()
    output.write_text("[" + new + "]" if suffix == "json" else header + new + "\n")
    before = _helper_data_snapshot(root)
    rel_path = f"data/p/make_data.{suffix}"
    result = runner.invoke(cli.cli, ["--quiet", "diff", "--no-tui", *option, rel_path])
    deep_input_support.assert_cli_refusal(
        result, f"Data file {rel_path} is nested too deep to compare"
    )
    assert _helper_data_snapshot(root) == before
    assert old_blob.read_bytes() == old_bytes


def _helper_seed_added_deep_row(
    runner: click.testing.CliRunner,
    monkeypatch: MonkeyPatch,
    root: pathlib.Path,
    commit: Callable[[str], str],
    suffix: str,
    depth: int,
) -> tuple[pathlib.Path, pathlib.Path]:
    shallow = '{"id":0,"val":0}'
    old = "[" + shallow + "]" if suffix == "json" else shallow + "\n"
    output, old_blob = _helper_seed_diff(runner, monkeypatch, root, commit, suffix, old)
    deep = _helper_nested_record(depth, 2)
    output.unlink()
    # Unequal row counts bypass reorder comparison, leaving the deep value for the formatter.
    output.write_text(
        "[" + shallow + "," + deep + "]" if suffix == "json" else shallow + "\n" + deep + "\n"
    )
    return output, old_blob


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize(
    "option",
    [
        pytest.param(["--json"], id="json"),
        pytest.param(["--json", "--positional"], id="json-positional"),
        pytest.param(["--json", "--key", "id"], id="json-key"),
    ],
)
def test_diff_added_deep_row_refuses_json_format_naming_file(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
    suffix: str,
    option: list[str],
) -> None:
    root, commit = git_repo
    monkeypatch.chdir(root)
    _, old_blob = _helper_seed_added_deep_row(runner, monkeypatch, root, commit, suffix, 1200)
    old_bytes = old_blob.read_bytes()
    before = _helper_data_snapshot(root)
    rel_path = f"data/p/make_data.{suffix}"

    result = runner.invoke(cli.cli, ["--quiet", "diff", "--no-tui", *option, rel_path])

    deep_input_support.assert_cli_refusal(
        result, f"Data file {rel_path} is nested too deep to format"
    )
    assert _helper_data_snapshot(root) == before
    assert old_blob.read_bytes() == old_bytes


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("option", [pytest.param([], id="plain"), pytest.param(["--md"], id="md")])
def test_diff_added_deep_row_keeps_plain_and_markdown_summary(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
    suffix: str,
    option: list[str],
) -> None:
    root, commit = git_repo
    monkeypatch.chdir(root)
    _, old_blob = _helper_seed_added_deep_row(runner, monkeypatch, root, commit, suffix, 1200)
    old_bytes = old_blob.read_bytes()
    before = _helper_data_snapshot(root)
    rel_path = f"data/p/make_data.{suffix}"

    result = runner.invoke(cli.cli, ["--quiet", "diff", "--no-tui", *option, rel_path])

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert result.stdout == (
        f"{rel_path}:\n"
        "  Rows: 1 -> 2 (+1)\n"
        "  Columns: 2 -> 2 (+0 added, -0 removed)\n"
        "  Schema changes:\n"
        "    ~ val: int64 -> object\n"
        "  Row changes: +1 added\n"
    )
    assert _helper_data_snapshot(root) == before
    assert old_blob.read_bytes() == old_bytes


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_diff_added_row_keeps_json_format_boundary_value(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
    suffix: str,
) -> None:
    root, commit = git_repo
    monkeypatch.chdir(root)
    # Base accepts margin 20 under pytest stack depth and overflows at margin 16.
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 20
    _, old_blob = _helper_seed_added_deep_row(runner, monkeypatch, root, commit, suffix, depth)
    old_bytes = old_blob.read_bytes()
    before = _helper_data_snapshot(root)
    rel_path = f"data/p/make_data.{suffix}"

    result = runner.invoke(cli.cli, ["--quiet", "diff", "--no-tui", "--json", rel_path])

    assert result.exit_code == 0, f"depth {depth}: {result.output}"
    assert result.stderr == ""
    diffs: list[DataDiffResult] = json.loads(result.stdout)
    assert len(diffs) == 1
    diff = diffs[0]
    assert diff["path"] == rel_path
    assert (diff["old_rows"], diff["new_rows"], diff["reorder_only"]) == (1, 2, False)
    assert len(diff["row_changes"]) == 1
    change = diff["row_changes"][0]
    assert (change["key"], change["change_type"], change["old_values"]) == (1, "added", None)
    new_values = change["new_values"]
    assert new_values is not None
    assert new_values["id"] == 1
    value: object = new_values["val"]
    for _ in range(depth):
        assert isinstance(value, list)
        items = cast("list[object]", value)
        assert len(items) == 1
        value = items[0]
    assert value == 2
    assert _helper_data_snapshot(root) == before
    assert old_blob.read_bytes() == old_bytes


@pytest.mark.parametrize("verbosity", [[], ["--verbose"]])
def test_diff_existing_data_error_normal_and_verbose_have_no_unexpected_or_traceback(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
    verbosity: list[str],
) -> None:
    root, commit = git_repo
    monkeypatch.chdir(root)
    output, old_blob = _helper_seed_diff(
        runner, monkeypatch, root, commit, "json", '[{"id":1,"val":1},{"id":1,"val":2}]'
    )
    old_bytes = old_blob.read_bytes()
    output.unlink()
    output.write_text('[{"id":1,"val":3}]')
    before = _helper_data_snapshot(root)
    result = runner.invoke(
        cli.cli, [*verbosity, "diff", "--no-tui", "--key", "id", "data/p/make_data.json"]
    )
    message = (
        "Duplicate key [1] in old file at rows 0 and 1. "
        "Key columns must be unique for key-based diff."
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.endswith(f"Error: {message}\n")
    deep_input_support.assert_no_generic_report(result.stderr)
    assert "Unhandled exception" not in result.stderr
    assert _helper_data_snapshot(root) == before
    assert old_blob.read_bytes() == old_bytes


def test_get_deep_git_tree_path_refuses_by_name(
    runner: click.testing.CliRunner, git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    repo_path, _ = git_repo
    (repo_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    monkeypatch.chdir(repo_path)
    monkeypatch.setattr(project, "_project_root_cache", repo_path)
    deep_path = recursion_gc_cases._helper_storage_git_tree(repo_path, 1200)
    before = recursion_gc_cases._helper_storage_snapshot(repo_path)
    result = runner.invoke(cli.cli, ["--quiet", "get", "--rev", "HEAD", deep_path, "-o", "out.txt"])
    deep_input_support.assert_cli_refusal(
        result, f"Git path '{deep_path}.pvt' is nested too deep to read"
    )
    assert not (repo_path / "out.txt").exists()
    assert recursion_gc_cases._helper_storage_snapshot(repo_path) == before


def test_get_rev_deep_pvt_under_safeloader_reports_target_error_and_restores_valid_sibling(
    runner: click.testing.CliRunner, git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    repo_path, commit = git_repo
    (repo_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    monkeypatch.chdir(repo_path)
    monkeypatch.setattr(project, "_project_root_cache", repo_path)
    (repo_path / "good.txt").write_text("good content")
    bad_pvt = repo_path / "bad.txt.pvt"
    bad_pvt_bytes = recursion_gc_cases._helper_storage_yaml(550).encode()
    bad_pvt.write_bytes(bad_pvt_bytes)
    head_sha = commit("Add good file and deep pvt")
    (repo_path / "good.txt").unlink()
    before_files, _ = _helper_data_snapshot(repo_path)
    result = runner.invoke(cli.cli, ["--quiet", "get", "--rev", "HEAD", "bad.txt", "good.txt"])
    assert result.exit_code == 1, result.output
    assert result.stderr == ""
    assert (
        f"Error: {repo_path / 'bad.txt'} - bad.txt.pvt at HEAD is not a valid .pvt file: "
        + "YAML is nested too deep"
    ) in result.stdout
    deep_input_support.assert_no_generic_report(result.output)
    assert not (repo_path / "bad.txt").exists()
    assert (repo_path / "good.txt").read_text() == "good content"
    assert bad_pvt.read_bytes() == bad_pvt_bytes
    committed_pvt = subprocess.run(
        ["git", "show", "HEAD:bad.txt.pvt"], cwd=repo_path, check=True, capture_output=True
    ).stdout
    assert committed_pvt == bad_pvt_bytes
    after_files, after_status = _helper_data_snapshot(repo_path)
    assert after_files == {**before_files, "good.txt": b"good content"}
    assert after_status == []
    actual_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_path, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert actual_head == head_sha


def test_get_rev_deep_stage_lock_under_safeloader_names_lock_and_revision(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    monkeypatch: MonkeyPatch,
) -> None:
    root, commit = git_repo
    monkeypatch.chdir(root)
    output, old_blob = _helper_seed_diff(
        runner, monkeypatch, root, commit, "json", '[{"id":1,"val":1}]'
    )
    old_bytes = old_blob.read_bytes()
    stage = "p/make_data"
    lock_path = root / ".pivot" / "stages" / f"{stage}.lock"
    deep_lock_bytes = recursion_gc_cases._helper_storage_yaml(550).encode()
    lock_path.write_bytes(deep_lock_bytes)
    head_sha = commit("Commit deep stage lock")
    output.unlink()
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    before = _helper_data_snapshot(root)

    result = runner.invoke(cli.cli, ["--quiet", "get", "--rev", "HEAD", stage])

    warning = (
        f"Failed to parse lock file .pivot/stages/{stage}.lock at HEAD: YAML is nested too deep"
    )
    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert result.stderr == (
        f"{warning}\nError: Stage '{stage}' has no lock file at revision 'HEAD'\n"
    )
    deep_input_support.assert_no_generic_report(result.output)
    assert not output.exists()
    assert lock_path.read_bytes() == deep_lock_bytes
    assert old_blob.read_bytes() == old_bytes
    assert _helper_data_snapshot(root) == before
    actual_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert actual_head == head_sha
