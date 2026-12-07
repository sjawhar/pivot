"""`pivot diff` and `pivot get` on stage outputs whose lock is committed at HEAD.

The diff and get tests are lane 13b's restored tests from test_cli_data.py, carried here
without their xfail markers.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated

import pandas as pd

from pivot import cli, compose, executor, loaders
from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing

    from conftest import GitRepo


@compose.stage
def make_csv(source: pd.DataFrame) -> Annotated[pd.DataFrame, loaders.CSV()]:
    return source


@compose.stage
def make_output() -> str:
    return "stage output content"


_CSV_REL = "data/test/make_csv.csv"


def _run_csv_stage(
    pipeline: compose.Pipeline, commit_fn: Callable[[str], str], initial: str
) -> pathlib.Path:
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


def _rewrite(path: pathlib.Path, content: str) -> None:
    path.unlink()
    path.write_text(content)


def test_diff_csv_file(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n2,20\n")

    _rewrite(csv_file, "id,value\n1,10\n2,25\n3,30\n")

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
    _, commit = git_repo
    csv_file = _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n")

    _rewrite(csv_file, "id,value\n1,99\n")

    result = runner.invoke(cli.cli, ["diff", "--json", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    data: list[dict[str, object]] = json.loads(result.output)
    assert len(data) == 1
    assert data[0]["path"] == _CSV_REL
    assert data[0]["old_rows"] == 1, "HEAD version (1 row) must be restored from cache"


def test_diff_no_changes_message(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    _, commit = git_repo
    _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n")

    result = runner.invoke(cli.cli, ["diff", "--no-tui", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "No data file changes" in result.output


def test_diff_json_empty_returns_valid_json(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    _, commit = git_repo
    _run_csv_stage(mock_discovery, commit, "id,value\n1,10\n")

    result = runner.invoke(cli.cli, ["diff", "--json", _CSV_REL])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert json.loads(result.output) == []


def test_get_stage_output(
    runner: click.testing.CliRunner,
    git_repo: GitRepo,
    mock_discovery: compose.Pipeline,
) -> None:
    _, commit = git_repo
    with mock_discovery:
        make_output()
    results = executor.run(pipeline=mock_discovery)
    assert results["test/make_output"]["status"] == "ran", results
    output_file = mock_discovery.root / "data" / "test" / "make_output.txt"
    sha = commit("Stage output")

    output_file.unlink()

    result = runner.invoke(cli.cli, ["get", "--rev", sha[:7], "test/make_output"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Restored" in result.output
    assert output_file.read_text() == "stage output content"


_JSON_MAPPED_PIPELINE = map_removal_project.ONE_FILE_MAPPED.replace(
    "loaders.YAML[dict[str, int]]()", "loaders.JSON[dict[str, int]]()"
).replace('f"{name}.yaml"', 'f"{name}.json"')
"""`map_removal_project.ONE_FILE_MAPPED` with `p/plan` writing one JSON file per key, a file
`pivot diff` compares."""


def _diff_changes(stdout: str) -> list[tuple[object, ...]] | str:
    """Each file `pivot diff --json` reports: its path, change type, row counts and row
    changes; ``stdout`` itself when it holds no JSON document (the command failed before it
    printed one)."""
    try:
        entries = json.loads(stdout)
    except json.JSONDecodeError:
        return stdout
    return [
        (e["path"], e["change_type"], e["old_rows"], e["new_rows"], e["row_changes"])
        for e in entries
    ]


def test_diff_reads_the_listing_committed_at_head_beside_the_lock_it_read_there(
    tmp_path: pathlib.Path,
) -> None:
    """The mapped project is committed at HEAD while `p/plan`'s only lock is in `.pivot/stages`;
    then `core.state_dir` is set to `.state`, a run over keys a (now 10), b and c writes
    `p/plan`'s next lock and listing in `.state/stages`, and the cache loses the object of the
    listing HEAD's lock records. `pivot diff` reads `p/plan`'s lock at HEAD from `.pivot/stages`,
    and its directory's members at HEAD from the listing committed beside that lock there: a, b
    and c with their hashes. So only `a.json` differs, from the value 1 it holds at HEAD to 10,
    and nothing says that a committed listing does not hash to its lock's record."""
    root, home = map_removal_project.project(tmp_path, _JSON_MAPPED_PIPELINE)
    (root / ".gitignore").write_text("/data/p/\n")
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "before the move"))
    map_removal_project.move_state_dir(root, home)
    map_removal_project.write_plan(root, {"a": 10, "b": 2, "c": 3})
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    # The run wrote its lock in `.state/stages`: the lock in `.pivot/stages` is HEAD's
    map_removal_project.drop_cached_listing(root)

    proc = helpers.run_pivot(root, home, "diff", "--json", "p/plan")
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "changes": _diff_changes(proc.stdout),
        "stale_listing": map_removal_project.STALE_LISTING in out,
    } == {
        "exit": 0,
        "changes": [
            (
                "data/p/plan/a.json",
                "modified",
                1,
                1,
                [
                    {
                        "key": 0,
                        "change_type": "modified",
                        "old_values": {"value": 1},
                        "new_values": {"value": 10},
                    }
                ],
            )
        ],
        "stale_listing": False,
    }, out
