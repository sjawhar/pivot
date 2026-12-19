from __future__ import annotations

import json
import os
import pathlib
import shutil
from typing import TYPE_CHECKING

import pytest

from pivot import cli, compose, exceptions, executor, project
from pivot.storage import cache, listing, lock, track, workspace
from pivot.types import is_dir_hash
from tests import conftest, helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import click.testing
    from pytest_mock import MockerFixture


def _setup_mock_remote(mocker: MockerFixture, *, files_exist_on_remote: bool) -> None:
    """Set up mocks for remote configuration and S3Remote.bulk_exists."""
    mocker.patch("pivot.remote.config.list_remotes", return_value={"default": "s3://bucket/cache"})
    mocker.patch("pivot.remote.config.get_default_remote", return_value="default")
    mocker.patch("pivot.remote.config.get_remote_url", return_value="s3://bucket/cache")

    mock_remote_class = mocker.patch("pivot.remote.storage.S3Remote")
    mock_remote = mock_remote_class.return_value

    async def mock_bulk_exists(hashes: list[str], concurrency: int = 20) -> dict[str, bool]:
        return dict.fromkeys(hashes, files_exist_on_remote)

    mock_remote.bulk_exists = mock_bulk_exists


# =============================================================================
# Module-level stage functions (required for pickling)
# =============================================================================


@compose.stage
def process(input_file: str) -> str:
    return "done"


@compose.stage
def stage_a(input_file: str) -> str:
    return "output a"


@compose.stage
def stage_b(a_file: str) -> str:
    return "output b"


# Raw input "input.txt" lives at data/raw/input.txt (Pipeline.input default path)
_INPUT_REL = pathlib.Path("data", "raw", "input.txt")
_OUTPUT_REL = pathlib.Path("data", "test", "process.txt")


def _write_input(root: pathlib.Path, content: str = "data") -> pathlib.Path:
    path = root / _INPUT_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def _register_process(pipeline: compose.Pipeline) -> None:
    with pipeline:
        process(pipeline.input("input.txt", t=str))


def _register_a_b(pipeline: compose.Pipeline) -> None:
    with pipeline:
        stage_b(stage_a(pipeline.input("input.txt", t=str)))


def _process_lock(pipeline: compose.Pipeline) -> lock.StageLock:
    return lock.StageLock("test/process", lock.get_stages_dir(pipeline.state_dir))


def _run_process(pipeline: compose.Pipeline) -> None:
    """Register `process`, write its input, and run it to completion."""
    _write_input(pipeline.root)
    _register_process(pipeline)
    results = executor.run(pipeline=pipeline)
    assert results["test/process"]["status"] == "ran", results


def _delete_output_and_cache_entry(pipeline: compose.Pipeline) -> None:
    lock_data = _process_lock(pipeline).read(view=workspace.DISK, foresee=None)
    assert lock_data is not None
    output_hash = next(iter(lock_data["output_hashes"].values()))
    (pipeline.root / _OUTPUT_REL).unlink()
    cache_path = cache.get_cache_path(
        pipeline.root / ".pivot" / "cache" / "files", output_hash["hash"]
    )
    if cache_path.exists():
        cache_path.unlink()


# =============================================================================
# Help and Basic Tests
# =============================================================================


def test_verify_help(runner: click.testing.CliRunner) -> None:
    """Verify command should show help."""
    result = runner.invoke(cli.cli, ["verify", "--help"])

    assert result.exit_code == 0
    assert "--json" in result.output
    assert "--allow-missing" in result.output


def test_verify_no_stages(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify with no stages shows appropriate error."""
    # Create an empty pipeline.py so the pipeline can be discovered
    (tmp_path / ".pivot").mkdir()
    (tmp_path / "pipeline.py").write_text(
        "from pivot.compose import Pipeline\n\nwith Pipeline('test') as pipeline:\n    pass\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(project, "_project_root_cache", None)

    result = runner.invoke(cli.cli, ["verify"])

    assert result.exit_code != 0
    assert "No stages registered" in result.output


# =============================================================================
# Basic Verification Tests
# =============================================================================


def test_verify_all_cached_exits_0(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify with all stages cached and files present exits 0."""
    _run_process(mock_discovery)

    result = runner.invoke(cli.cli, ["verify"])

    assert result.exit_code == 0, result.output
    assert "Verification passed" in result.output


def test_verify_stale_code_exits_1(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify with stale stage (code changed) exits 1."""
    _run_process(mock_discovery)

    # Modify the lock file to simulate code change
    stage_lock = _process_lock(mock_discovery)
    lock_data = stage_lock.read(view=workspace.DISK, foresee=None)
    assert lock_data is not None
    lock_data["code_manifest"]["process"] = "changed_hash"
    stage_lock.write(lock_data)

    result = runner.invoke(cli.cli, ["verify"])

    assert result.exit_code == 1, result.output
    assert "Code changed" in result.output


def test_verify_stale_params_exits_1(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify with stale stage (params changed) exits 1."""
    _run_process(mock_discovery)

    # Modify the lock file to simulate params change
    stage_lock = _process_lock(mock_discovery)
    lock_data = stage_lock.read(view=workspace.DISK, foresee=None)
    assert lock_data is not None
    lock_data["params"]["new_param"] = "value"
    stage_lock.write(lock_data)

    result = runner.invoke(cli.cli, ["verify"])

    assert result.exit_code == 1, result.output
    assert "Params changed" in result.output


def test_verify_stale_deps_exits_1(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify with stale stage (deps changed) exits 1."""
    _run_process(mock_discovery)

    # Modify input file to change deps
    _write_input(mock_discovery.root, "modified data")

    result = runner.invoke(cli.cli, ["verify"])

    assert result.exit_code == 1, result.output
    assert "Input dependencies changed" in result.output


def test_verify_missing_dep_file_exits_1(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify with missing dependency file exits 1."""
    _run_process(mock_discovery)

    # Delete the dependency file
    (mock_discovery.root / _INPUT_REL).unlink()

    result = runner.invoke(cli.cli, ["verify"])

    assert result.exit_code == 1, result.output
    assert "Missing deps" in result.output and "input.txt" in result.output


def test_verify_never_run_exits_1(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify with stage that was never run exits 1."""
    _write_input(mock_discovery.root)
    _register_process(mock_discovery)

    # Don't run - no lock file exists
    result = runner.invoke(cli.cli, ["verify"])

    assert result.exit_code == 1, result.output
    assert "No previous run" in result.output


# =============================================================================
# Stage Filtering Tests
# =============================================================================


def test_verify_specific_stage(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify train verifies only the train stage."""
    _write_input(mock_discovery.root)
    _register_a_b(mock_discovery)

    # Run to cache both
    executor.run(pipeline=mock_discovery)

    # Verify only stage_a
    result = runner.invoke(cli.cli, ["verify", "test/stage_a"])

    assert result.exit_code == 0, result.output
    assert "test/stage_a" in result.output
    assert "test/stage_b" not in result.output


def test_verify_bare_stage_name_resolves(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify accepts a bare stage name in a single-pipeline project (names.py design)."""
    _write_input(mock_discovery.root)
    _register_a_b(mock_discovery)
    executor.run(pipeline=mock_discovery)

    result = runner.invoke(cli.cli, ["verify", "stage_a"])

    assert result.exit_code == 0, result.output
    assert "test/stage_a" in result.output


def test_verify_multiple_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify stage_a stage_b verifies both stages."""
    _write_input(mock_discovery.root)
    _register_a_b(mock_discovery)

    # Run to cache both
    executor.run(pipeline=mock_discovery)

    # Verify both
    result = runner.invoke(cli.cli, ["verify", "test/stage_a", "test/stage_b"])

    assert result.exit_code == 0, result.output
    assert "test/stage_a" in result.output
    assert "test/stage_b" in result.output


def test_verify_nonexistent_stage_errors(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify nonexistent exits non-zero with stage not found error."""
    _write_input(mock_discovery.root)
    _register_process(mock_discovery)

    result = runner.invoke(cli.cli, ["verify", "nonexistent"])

    assert result.exit_code != 0
    assert "nonexistent" in result.output.lower()


# =============================================================================
# Allow-Missing Mode Tests
# =============================================================================


def test_verify_allow_missing_no_remote_errors(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot verify --allow-missing with no remote configured exits non-zero."""
    _run_process(mock_discovery)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    assert result.exit_code != 0
    assert "remote" in result.output.lower()


def test_verify_allow_missing_file_on_remote_passes(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """pivot verify --allow-missing with missing local file that exists on remote exits 0."""
    _run_process(mock_discovery)

    # Delete output file and its cache entry
    _delete_output_and_cache_entry(mock_discovery)

    _setup_mock_remote(mocker, files_exist_on_remote=True)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    assert result.exit_code == 0, result.output


def test_verify_allow_missing_file_not_on_remote_fails(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """pivot verify --allow-missing with missing local file not on remote exits 1."""
    _run_process(mock_discovery)

    # Delete output file and its cache entry
    _delete_output_and_cache_entry(mock_discovery)

    _setup_mock_remote(mocker, files_exist_on_remote=False)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    assert result.exit_code == 1, result.output
    assert "Missing files:" in result.output
    assert str(_OUTPUT_REL) in result.output


def test_verify_allow_missing_code_changed_still_fails(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """pivot verify --allow-missing with code changes still exits 1."""
    _run_process(mock_discovery)

    # Modify the lock file to simulate code change
    stage_lock = _process_lock(mock_discovery)
    lock_data = stage_lock.read(view=workspace.DISK, foresee=None)
    assert lock_data is not None
    lock_data["code_manifest"]["process"] = "changed_hash"
    stage_lock.write(lock_data)

    _setup_mock_remote(mocker, files_exist_on_remote=True)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    assert result.exit_code == 1, result.output
    assert "Code changed" in result.output


def test_verify_allow_missing_without_prior_run(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """verify --allow-missing works when dep files missing (CI scenario).

    This tests the fix for the bug where DAG validation raised
    DependencyNotFoundError before --allow-missing logic could run.

    Scenario: CI clone has no dep files yet, but they would exist after setup.
    With validate=False, DAG building doesn't error on missing deps.
    """
    _register_process(mock_discovery)

    _setup_mock_remote(mocker, files_exist_on_remote=True)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    # Should NOT raise DependencyNotFoundError during DAG building
    assert "does not exist on disk" not in result.output, f"Got error: {result.output}"
    # Verification fails (exit 1) because stage is stale, but command completes
    assert result.exit_code == 1, result.output


# =============================================================================
# JSON Output Tests
# =============================================================================


def test_verify_json_output_passed(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--json outputs valid JSON with passed=true when all cached."""
    _run_process(mock_discovery)

    result = runner.invoke(cli.cli, ["verify", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "passed" in data
    assert data["passed"] is True
    assert "stages" in data
    assert len(data["stages"]) == 1
    assert data["stages"][0]["name"] == "test/process"


def test_verify_json_output_failed(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--json outputs valid JSON with passed=false and reasons when stale."""
    _write_input(mock_discovery.root)
    _register_process(mock_discovery)

    # Don't run - stage is stale
    result = runner.invoke(cli.cli, ["verify", "--json"])

    assert result.exit_code == 1, result.output
    data = json.loads(result.output)
    assert "passed" in data
    assert data["passed"] is False
    assert "stages" in data
    assert len(data["stages"]) == 1
    assert data["stages"][0]["name"] == "test/process"
    assert "reason" in data["stages"][0]


def test_verify_json_includes_all_keys(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--json output always includes passed, stages, and failure reasons."""
    _run_process(mock_discovery)

    # Modify deps to make stale
    _write_input(mock_discovery.root, "modified")

    result = runner.invoke(cli.cli, ["verify", "--json"])

    assert result.exit_code == 1, result.output
    data = json.loads(result.output)
    assert "passed" in data
    assert "stages" in data
    # Each stage should have name, status, and reason
    for stage in data["stages"]:
        assert "name" in stage
        assert "status" in stage
        assert "reason" in stage


# =============================================================================
# Quiet Mode Tests
# =============================================================================


def test_verify_quiet_no_output_when_passed(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot --quiet verify produces no output when all stages are cached."""
    _run_process(mock_discovery)

    result = runner.invoke(cli.cli, ["--quiet", "verify"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "", "Quiet mode should suppress output when passing"


def test_verify_quiet_exits_1_when_failed(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """pivot --quiet verify exits 1 when verification fails."""
    _write_input(mock_discovery.root)
    _register_process(mock_discovery)

    # Don't run - stage is stale
    result = runner.invoke(cli.cli, ["--quiet", "verify"])

    assert result.exit_code == 1
    assert result.output.strip() == "", "Quiet mode should suppress output"


# =============================================================================
# PVT Hash Fallback Tests
# =============================================================================


def test_verify_allow_missing_uses_pvt_hash_for_deps(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """verify --allow-missing uses .pvt hash when dep file is missing."""
    _run_process(mock_discovery)
    input_path = mock_discovery.root / _INPUT_REL

    # Track the input file (create .pvt)
    input_hash, _ = cache.hash_file(input_path)
    pvt_data = track.PvtData(path="input.txt", hash=input_hash, size=4)
    track.write_pvt_file(input_path.parent / "input.txt.pvt", pvt_data)

    # Delete the actual input file (simulating CI without data)
    input_path.unlink()

    _setup_mock_remote(mocker, files_exist_on_remote=True)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    # Should NOT fail with "Missing deps" - should use .pvt hash
    assert "Missing deps" not in result.output, f"Got: {result.output}"
    assert result.exit_code == 0, f"Expected pass, got: {result.output}"


def test_verify_allow_missing_uses_lock_hash_when_no_pvt(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """verify --allow-missing uses lock file hash when dep missing and no .pvt exists.

    This is the key CI scenario: dep files don't exist locally, no .pvt tracking,
    but the dep hashes are available in the remote cache.
    """
    _run_process(mock_discovery)

    # Delete the input file (simulating CI without data) - NO .pvt file created
    (mock_discovery.root / _INPUT_REL).unlink()

    _setup_mock_remote(mocker, files_exist_on_remote=True)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    # Should NOT fail with "Missing deps" - should use lock file hash and verify on remote
    assert "Missing deps" not in result.output, f"Got: {result.output}"
    assert result.exit_code == 0, f"Expected pass, got: {result.output}"


def test_verify_allow_missing_fails_when_dep_not_on_remote(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """verify --allow-missing fails when dep hash not on remote (no .pvt)."""
    _run_process(mock_discovery)

    # Delete the input file - NO .pvt file
    (mock_discovery.root / _INPUT_REL).unlink()

    _setup_mock_remote(mocker, files_exist_on_remote=False)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    # Should fail - dep hash not on remote
    assert result.exit_code == 1, result.output
    assert "Missing files:" in result.output or "input.txt" in result.output


def test_verify_allow_missing_uses_pvt_hash_for_nested_dep(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """verify --allow-missing reads a nested dependency hash from its listing."""
    # Raw data directory with one file the stage depends on
    data_dir = mock_discovery.root / "data" / "raw"
    data_dir.mkdir(parents=True)
    (data_dir / "file.csv").write_text("content")

    with mock_discovery:
        process(mock_discovery.input("file.csv", t=str))
    run_result = runner.invoke(cli.cli, ["repro"])
    assert run_result.exit_code == 0, f"Run failed: {run_result.output}"

    # Track the directory with a compact record and committed member listing.
    hashed = cache.hash_directory(data_dir, view=workspace.DISK)
    record = hashed["record"]
    pvt_path = data_dir.parent / "raw.pvt"
    pvt_data = track.PvtData(
        path="raw",
        hash=record["hash"],
        size=record["size"],
        nfiles=record["nfiles"],
    )
    listing.write(listing.tracked_listing_path(pvt_path), hashed["data"])
    track.write_pvt_file(pvt_path, pvt_data)

    # Delete the actual data directory (simulating CI without data).
    shutil.rmtree(data_dir)

    _setup_mock_remote(mocker, files_exist_on_remote=True)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    # The sidecar listing supplies the hash for data/raw/file.csv.
    assert "Missing deps" not in result.output, f"Got: {result.output}"
    assert result.exit_code == 0, f"Expected pass, got: {result.output}"


# =============================================================================
# Path Resolution and Remote Error Wrapping Tests
# =============================================================================


def test_verify_allow_missing_resolves_paths_relative_to_project_root(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify --allow-missing resolves dep paths against project root, not cwd."""
    _run_process(mock_discovery)

    # Delete the input file to trigger allow-missing path
    (mock_discovery.root / _INPUT_REL).unlink()

    # Change cwd into a subdirectory (away from project root)
    subdir = mock_discovery.root / "sub"
    subdir.mkdir()
    monkeypatch.chdir(subdir)

    _setup_mock_remote(mocker, files_exist_on_remote=True)

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    # Should not error about missing deps — path resolution uses project root
    assert "Missing deps" not in result.output, f"Got: {result.output}"


def test_verify_allow_missing_wraps_remote_creation_error(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """verify --allow-missing wraps non-RemoteError from create_remote_from_name."""
    _write_input(mock_discovery.root)
    _register_process(mock_discovery)

    mocker.patch("pivot.remote.config.list_remotes", return_value={"default": "s3://bucket/cache"})
    mocker.patch(
        "pivot.remote.sync.create_remote_from_name",
        side_effect=RuntimeError("connection refused"),
    )

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    assert result.exit_code != 0
    assert "Failed to create remote connection" in result.output


def test_verify_allow_missing_preserves_remote_error_subclass(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
) -> None:
    """verify --allow-missing preserves RemoteError subclasses (not re-wrapped)."""
    _write_input(mock_discovery.root)
    _register_process(mock_discovery)

    mocker.patch("pivot.remote.config.list_remotes", return_value={"default": "s3://bucket/cache"})
    mocker.patch(
        "pivot.remote.sync.create_remote_from_name",
        side_effect=exceptions.RemoteNotFoundError("no-such"),
    )

    result = runner.invoke(cli.cli, ["verify", "--allow-missing"])

    assert result.exit_code != 0
    assert "no-such" in result.output


# =============================================================================
# A Stage With a Lock in Both Stages Directories
# =============================================================================


_WHOLE_DIRECTORY_PIPELINE = map_removal_project.ONE_FILE_OR_ALL.replace(
    "\n\n\nwith Pipeline",
    "\n\n\n@stage\ndef whole(files: dict[str, dict[str, int]]) -> dict[str, int]:\n"
    + '    return {"n": len(files)}\n\n\nwith Pipeline',
).replace("CALLS", "pack(pipeline.map(planned))\n    whole(planned)")
"""`p/pack` mapped over `p/plan`'s directory, one instance per key, and `p/whole`, which reads
that whole directory and writes how many files it got."""


_CORPUS_PIPELINE = """\
import pathlib

from pivot import Pipeline, stage


@stage
def note(corpus: pathlib.Path) -> dict[str, list[str]]:
    return {"files": sorted(path.name for path in corpus.iterdir())}


with Pipeline("p") as pipeline:
    note(pipeline.input("corpus", t=pathlib.Path))
"""
"""`p/note` reads the directory input `data/raw/corpus`, whose listing its lock records in
`=inputs/` beside it."""


def _verified_stages(stdout: str) -> dict[str, tuple[str, str]] | str:
    """Each stage `pivot verify --json` reports, with its status and reason; ``stdout`` itself
    when it holds no JSON document (the command failed before it printed one)."""
    try:
        document = json.loads(stdout)
    except json.JSONDecodeError:
        return stdout
    return {stage["name"]: (stage["status"], stage["reason"]) for stage in document["stages"]}


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
@pytest.mark.parametrize(
    ("cached", "plan_row", "exit_code"),
    [
        pytest.param(True, ("passed", ""), 0, id="listing-in-the-cache"),
        pytest.param(False, ("failed", "Missing files: data/p/plan"), 1, id="no-cache-copy"),
    ],
)
def test_verify_reads_a_directory_dependency_beside_its_producers_current_lock(
    tmp_path: pathlib.Path, cached: bool, plan_row: tuple[str, str], exit_code: int
) -> None:
    """After a run that fell back to `.pivot` while `.state` could not be written
    (`map_removal_project.fallen_back_project`), `p/plan`'s current lock is its `.pivot` one, over
    keys a and c, and `.state/stages` keeps the older lock and listing over a, b and c. `p/whole`
    reads the whole of `p/plan`'s directory. `pivot verify` takes that directory's listing, for
    `p/whole`'s dependency, from beside `p/plan`'s current lock, the one committed in
    `.pivot/stages`, never the older one in `.state/stages`: `p/whole` and `p/pack`'s instances
    pass, and nothing says that a committed listing does not hash to its lock's record.

    Verify refuses a committed listing that does not hash to its record whether or not the cache
    holds a copy, so this holds in both cases. Without the cache's copy `p/plan` itself fails,
    naming its output: verify needs a directory's listing object in the cache, and the
    committed listing does not stand in for it."""
    root, home = map_removal_project.fallen_back_project(tmp_path, _WHOLE_DIRECTORY_PIPELINE)
    if not cached:
        map_removal_project.drop_cached_listing(root)

    proc = helpers.run_pivot(root, home, "verify", "--json")
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "stages": _verified_stages(proc.stdout),
        "stale_listing": map_removal_project.STALE_LISTING in out,
    } == {
        "exit": exit_code,
        "stages": {
            "p/plan": plan_row,
            "p/pack@a": ("passed", ""),
            "p/pack@c": ("passed", ""),
            "p/whole": ("passed", ""),
        },
        "stale_listing": False,
    }, out


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
def test_verify_reads_a_directory_input_listing_beside_the_stages_current_lock(
    tmp_path: pathlib.Path,
) -> None:
    """`p/note` reads the directory input `data/raw/corpus`. It runs under `.pivot`; then
    `core.state_dir` is set to `.state`, a file is added to the input, and a run writes
    `p/note`'s lock and the input's listing in `.state/stages`; then another file is added and a
    run falls back to `.pivot` while `.state` cannot be written (its `locks` directory made
    first, the mode of `.state` alone set to 0o555), and `.state` is made writable again.
    `p/note`'s current lock is then its `.pivot` one, and `.state/stages` keeps the older lock
    and input listing. `pivot verify` takes the input's listing from beside that current lock,
    in `.pivot/stages`, never the older one in `.state/stages`: `p/note` passes, and nothing
    says that a committed listing does not hash to its lock's record."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_CORPUS_PIPELINE)
    corpus = root / "data" / "raw" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("a")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    map_removal_project.move_state_dir(root, home)
    (corpus / "b.txt").write_text("b")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    with map_removal_project.state_dir_unwritable(root):
        (corpus / "c.txt").write_text("c")
        helpers.ok(helpers.run_pivot(root, home, "repro"))

    proc = helpers.run_pivot(root, home, "verify", "--json")
    out = proc.stdout + proc.stderr

    assert {
        "exit": proc.returncode,
        "stages": _verified_stages(proc.stdout),
        "stale_listing": map_removal_project.STALE_LISTING in out,
    } == {"exit": 0, "stages": {"p/note": ("passed", "")}, "stale_listing": False}, out


# =============================================================================
# An Imported Directory Whose Sidecar the Run's Start Removes
# =============================================================================

_NOTE_HEADER = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def note(corpus: pathlib.Path) -> dict[str, list[str]]:
    return {"files": sorted(path.name for path in corpus.iterdir())}


"""

_NOTE_MAPPED = (
    _NOTE_HEADER
    + """\
@stage
def T(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"own.txt": "own\\n"}


with Pipeline("q") as pipeline:
    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    note(pipeline.input("corpus", t=pathlib.Path))
"""
)
"""`q/T` mapped over `q/plan`'s files, so `q/T@x` writes the directory `data/q/T@x`, and `q/note`
reading the directory input `data/raw/corpus`."""

_NOTE_PLAIN = (
    _NOTE_HEADER
    + """\
@stage
def T(
    entries: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"t": len(entries)}


with Pipeline("q") as pipeline:
    T(pipeline.input("plan.yaml", t=dict[str, int]))
    note(pipeline.input("corpus", t=pathlib.Path))
"""
)
"""`_NOTE_MAPPED` with `q/T` no longer mapped (a plot)."""

_NOTE_NESTED = (
    _NOTE_PLAIN
    + """

@stage
def f(entries: dict[str, int]) -> str:
    return "f\\n"


with Pipeline("q/T@x") as inner:
    f(inner.input("plan.yaml", t=dict[str, int]))

pipeline.include(inner)
"""
)
"""`_NOTE_PLAIN` with stage `f` of a pipeline named `q/T@x`, which writes `data/q/T@x/f.txt`,
inside the output of the old instance `q/T@x`."""


def _helper_seeded(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """`_NOTE_MAPPED`'s project at ``root``, run whole."""
    corpus = root / "data" / "raw" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("a")
    (root / "data" / "raw" / "plan.yaml").write_text("x: 1\n")
    (root / "pipeline.py").write_text(_NOTE_MAPPED)
    seeded = runner.invoke(cli.cli, ["repro"])
    assert seeded.exit_code == 0, seeded.output


def _helper_instance_linked(root: pathlib.Path, keep: pathlib.Path) -> None:
    """Move the output of the old instance `q/T@x` to ``keep`` and put a symlink to it there."""
    instance = root / "data" / "q" / "T@x"
    instance.rename(keep)
    instance.symlink_to(keep, target_is_directory=True)


def test_verify_reads_an_imported_directorys_sidecar_as_the_starts_removal_leaves_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`q/note` reads the directory input `data/raw/corpus`, which `pivot import` recorded: its
    `.pvt` names the content `q/note`'s lock records, and the `.pvt.listing` beside it does not
    hash to that record. The `.pvt` is a symlink through `data/q/T@x`, the output of an old
    instance of `q/T`, which is now plain, and that output is a symlink to `keep`, which holds
    the record. The start of a run of `q/T` and `q/note` removes `q/T@x`, the link with it, so
    the `.pvt` dangles when `q/note` is decided: its dry run skips `q/note`, and `pivot verify
    q/T q/note`, reading the `.pvt` as that removal leaves it, passes `q/note`, as the walk
    decides it. `pivot verify q/note` alone, whose run removes no instance, reads the `.pvt`
    standing and fails `q/note` with the refusal of its listing."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_seeded(runner, root)
        locked = lock.StageLock("q/note", lock.get_stages_dir(root / ".pivot")).read(
            view=workspace.DISK, foresee=None
        )
        assert locked is not None
        (recorded,) = locked["dep_hashes"].values()
        assert is_dir_hash(recorded)
        keep = tmp_path / "keep"
        _helper_instance_linked(root, keep)
        record = track.PvtData(
            path="corpus",
            hash=recorded["hash"],
            size=recorded["size"],
            nfiles=recorded["nfiles"],
            source=track.ImportSource(
                repo="https://example.com/source.git",
                rev="main",
                rev_lock="0" * 40,
                stage="p/corpus",
                path="data/p/corpus",
                remote="s3://bucket/cache",
            ),
        )
        track.write_pvt_file(keep / "corpus.pvt", record)
        corpus = root / "data" / "raw" / "corpus"
        (corpus.parent / "corpus.pvt").symlink_to(os.path.join("..", "q", "T@x", "corpus.pvt"))
        (corpus.parent / "corpus.pvt.listing").write_text("not a listing\n")
        (root / "pipeline.py").write_text(_NOTE_PLAIN)
        files_dir = root / ".pivot" / "cache" / "files"
        with pytest.raises(exceptions.CorruptListingError) as refused:
            track.tracked_members(
                corpus,
                record,
                files_dir,
                on_stale=listing.OnStale.REFUSE,
                published=cache.Published(files_dir),
            )

        both = runner.invoke(cli.cli, ["verify", "q/T", "q/note", "--json"])
        alone = runner.invoke(cli.cli, ["verify", "q/note", "--json"])
        dry = json.loads(runner.invoke(cli.cli, ["repro", "--dry-run", "--json"]).stdout)

    assert {
        "both": (both.exit_code, _verified_stages(both.stdout)),
        "alone": (alone.exit_code, _verified_stages(alone.stdout)),
        "dry run": (dry["stages"]["q/note"]["outcome"], sorted(dry["would_remove"])),
    } == {
        "both": (1, {"q/T": ("failed", "No previous run"), "q/note": ("passed", "")}),
        "alone": (1, {"q/note": ("failed", refused.value.with_remedy())}),
        "dry run": ("skip", ["q/T@x"]),
    }, both.output + alone.output


def test_verify_reads_an_output_below_an_instance_the_start_removes_as_missing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`q/T` was mapped over key x, and `q/T@x` wrote `data/q/T@x`; `q/T` is now plain. Stage
    `f` of a pipeline named `q/T@x` wrote `data/q/T@x/f.txt`, inside that output, which then
    became a symlink to `keep`, holding all of it. The start of a run of `q/T` and `q/T@x/f`
    removes `q/T@x`, the link with it, so `f`'s output is missing under its matching lock and
    the run restores it: its dry run says so, and `pivot verify q/T q/T@x/f`, reading the
    workspace as that removal leaves it, fails `f` for that missing file, as it fails a stage
    whose output a restore must bring back, never passing it for the file the link reaches."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_seeded(runner, root)
        (root / "pipeline.py").write_text(_NOTE_NESTED)
        seeded = runner.invoke(cli.cli, ["repro", "q/T@x/f"])
        assert seeded.exit_code == 0, seeded.output
        _helper_instance_linked(root, tmp_path / "keep")
        assert (root / "data" / "q" / "T@x" / "f.txt").read_text() == "f\n"

        verified = runner.invoke(cli.cli, ["verify", "q/T", "q/T@x/f", "--json"])
        dry = json.loads(runner.invoke(cli.cli, ["repro", "--dry-run", "--json"]).stdout)

    assert {
        "verify": (verified.exit_code, _verified_stages(verified.stdout)),
        "dry run": (dry["stages"]["q/T@x/f"]["outcome"], sorted(dry["would_remove"])),
    } == {
        "verify": (
            1,
            {
                "q/T": ("failed", "No previous run"),
                "q/T@x/f": ("failed", "Missing files: data/q/T@x/f.txt"),
            },
        ),
        "dry run": ("restore", ["q/T@x"]),
    }, verified.output
