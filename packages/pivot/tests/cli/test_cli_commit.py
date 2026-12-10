"""Tests for pivot commit command."""

from __future__ import annotations

import json
import pathlib
import stat
import time
from typing import TYPE_CHECKING, NamedTuple

import anyio
import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import cli, compose, executor, types
from pivot.engine import agent_rpc
from pivot.engine import engine as engine_mod
from pivot.storage import cache, lock, state

if TYPE_CHECKING:
    import click.testing


# =============================================================================
# Module-level stage functions (required for pickling)
# =============================================================================


@compose.stage
def process(input_file: str) -> str:
    return "done"


@compose.stage
def stage_a() -> str:
    return "output a"


_OUTPUT_REL = pathlib.Path("data", "test", "process.txt")


def _register_process(pipeline: compose.Pipeline) -> None:
    raw_dir = pipeline.root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "input.txt").write_text("data")
    with pipeline:
        process(pipeline.input("input.txt", t=str))


def _process_lock(pipeline: compose.Pipeline) -> lock.StageLock:
    return lock.StageLock("test/process", lock.get_stages_dir(pipeline.state_dir))


def _cache_file_count(pipeline: compose.Pipeline) -> int:
    files_dir = pipeline.state_dir / "cache" / "files"
    if not files_dir.exists():
        return 0
    return sum(1 for f in files_dir.glob("*/*") if cache.is_valid_hash(f.parent.name + f.name))


# =============================================================================
# Empty Pipeline
# =============================================================================


def test_commit_empty_pipeline(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """commit command with no stages reports nothing to commit."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(
            "from pivot.compose import Pipeline\n\nwith Pipeline('test') as pipeline:\n    pass\n"
        )
        result = runner.invoke(cli.cli, ["commit"])

        assert result.exit_code == 0, result.output
        assert "Nothing to commit" in result.output


# =============================================================================
# Commit Stale Stages (no args)
# =============================================================================


def test_commit_no_args_commits_stale_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """commit with no args commits stages whose output exists but has no lock."""
    _register_process(mock_discovery)

    # Create output on disk manually (simulating a --no-commit run)
    output_path = mock_discovery.root / _OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("done")

    result = runner.invoke(cli.cli, ["commit"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Committed 1 stage(s)" in result.output
    assert "test/process" in result.output

    # Verify production lock was written with output hashes
    stage_lock = _process_lock(mock_discovery)
    assert stage_lock.path.exists(), "Production lock should be written"
    lock_data = stage_lock.read()
    assert lock_data is not None, "Lock data should be readable"
    assert list(lock_data["output_hashes"]) == [types.ArtifactIdentity("test/process", None)], (
        "Lock should record exactly the stage's single output"
    )
    out_hash = next(iter(lock_data["output_hashes"].values()))
    assert out_hash["hash"], "Output hash should not be empty"


# =============================================================================
# Commit Specific Stage (unconditional)
# =============================================================================


def test_commit_specific_stage_unconditionally_commits(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """commit <stage> re-commits even when lock already matches."""
    _register_process(mock_discovery)

    # Run normally to create lock
    executor.run(pipeline=mock_discovery)

    stage_lock = _process_lock(mock_discovery)
    assert stage_lock.path.exists(), "Lock should exist after normal run"

    # Explicit commit <stage> should re-commit even though lock matches
    result = runner.invoke(cli.cli, ["commit", "test/process"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Committed 1 stage(s)" in result.output
    assert "test/process" in result.output

    # Verify lock was actually re-written (not just left from previous run)
    lock_data = stage_lock.read()
    assert lock_data is not None, "Lock data should be readable after re-commit"
    assert lock_data["output_hashes"], "Lock should have output hashes after re-commit"


def test_commit_bare_stage_name_resolves(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """commit accepts a bare stage name in a single-pipeline project (names.py design)."""
    _register_process(mock_discovery)
    executor.run(pipeline=mock_discovery)

    result = runner.invoke(cli.cli, ["commit", "process"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Committed 1 stage(s)" in result.output


# =============================================================================
# Commit Skips Unchanged Stages (no args)
# =============================================================================


def test_commit_skips_unchanged_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """commit with no args skips stages whose lock already matches."""
    _register_process(mock_discovery)

    # Run normally - creates lock and caches outputs
    executor.run(pipeline=mock_discovery)

    # Commit with no args should skip (nothing changed)
    result = runner.invoke(cli.cli, ["commit"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Nothing to commit" in result.output


# =============================================================================
# Commit Errors on Missing Output
# =============================================================================


def test_commit_errors_on_missing_output(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """commit <stage> exits non-zero when output file doesn't exist on disk."""
    _register_process(mock_discovery)

    # Don't create the output on disk - it's missing

    result = runner.invoke(cli.cli, ["commit", "test/process"])

    assert result.exit_code == 1, f"Expected exit code 1, got: {result.exit_code}\n{result.output}"
    assert "Failed 1 stage(s)" in result.output

    # Verify no lock was written
    assert not _process_lock(mock_discovery).path.exists(), (
        "Lock should NOT be written when output is missing"
    )


# =============================================================================
# Commit After --no-commit Run
# =============================================================================


def test_commit_after_no_commit_run_writes_lock(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """Run with --no-commit, then pivot commit writes the lock."""
    _register_process(mock_discovery)

    # Run with --no-commit
    executor.run(pipeline=mock_discovery, no_commit=True)

    # Output should exist on disk
    assert (mock_discovery.root / _OUTPUT_REL).exists(), "Output should exist after --no-commit run"

    # Production lock should NOT exist
    stage_lock = _process_lock(mock_discovery)
    assert not stage_lock.path.exists(), "Lock should NOT exist after --no-commit run"

    # Now run pivot commit
    result = runner.invoke(cli.cli, ["commit"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Committed 1 stage(s)" in result.output
    assert "test/process" in result.output

    # Verify production lock was written
    assert stage_lock.path.exists(), "Lock should be written after commit"
    lock_data = stage_lock.read()
    assert lock_data is not None, "Lock data should be readable"
    assert lock_data["output_hashes"], "Lock should have output hashes"


def test_commit_after_no_commit_run_caches_outputs(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """Run with --no-commit, then pivot commit caches outputs."""
    _register_process(mock_discovery)

    # Run with --no-commit (--no-commit skips the cache)
    executor.run(pipeline=mock_discovery, no_commit=True)
    cache_file_count_before = _cache_file_count(mock_discovery)

    result = runner.invoke(cli.cli, ["commit"])
    assert result.exit_code == 0, f"Failed: {result.output}"

    # Verify cache now has files (commit caches outputs)
    assert _cache_file_count(mock_discovery) > cache_file_count_before, (
        "Cache should have files after commit"
    )


# =============================================================================
# Commit After --no-commit: subsequent run skips
# =============================================================================


def test_commit_after_no_commit_makes_subsequent_run_skip(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """After --no-commit + commit, a normal run should skip (unchanged)."""
    _register_process(mock_discovery)

    # Run with --no-commit
    executor.run(pipeline=mock_discovery, no_commit=True)

    # Commit
    result = runner.invoke(cli.cli, ["commit"])
    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "Committed 1 stage(s)" in result.output

    # Now run normally - should skip because commit recorded the state
    results = executor.run(pipeline=mock_discovery)
    assert results["test/process"]["status"] == "cached", (
        f"Stage should skip after commit, got: {results['test/process']}"
    )


# =============================================================================
# Commit After --no-commit: inputs changed since that run
# =============================================================================

_COPY_PIPELINE = """\
from pivot import Pipeline, StageParams, stage


class CopyParams(StageParams):
    suffix: str = ""
    note: str = ""  # changes no output


@stage
def copy(text: str, params: CopyParams) -> str:
    return text.upper() + params.suffix


with Pipeline("demo") as pipeline:
    copy(pipeline.input("input.txt"), params=CopyParams())
"""

_TREE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree(text: str) -> Annotated[dict[str, str], directory]:
    return {"value.txt": text.upper()}


with Pipeline("demo") as pipeline:
    tree(pipeline.input("input.txt"))
"""


class _NoCommitSetup(NamedTuple):
    """How a `repro --no-commit` of demo/copy over the input "alpha" comes by its output: the runs
    committed before it (each an input and the params.yaml it ran with) and its summary line."""

    prior: tuple[tuple[str, str], ...]
    summary: str


# The run runs the stage, or the run cache serves it: alpha and then beta, with another suffix,
# were committed first, so the lock records beta's inputs and params.
_HOW = [
    pytest.param(_NoCommitSetup((), "1 ran, 0 cached"), id="ran"),
    pytest.param(
        _NoCommitSetup(
            (("alpha", 'demo/copy:\n  suffix: ""\n'), ("beta", 'demo/copy:\n  suffix: "?"\n')),
            "0 ran, 1 cached",
        ),
        id="restored",
    ),
]


def _helper_no_commit_run(
    runner: click.testing.CliRunner, root: pathlib.Path, how: _NoCommitSetup
) -> None:
    (root / "pipeline.py").write_text(_COPY_PIPELINE)
    raw = root / "data" / "raw" / "input.txt"
    raw.parent.mkdir(parents=True)
    params = root / "params.yaml"
    for text, overrides in how.prior:
        raw.write_text(text)
        params.write_text(overrides)
        committed = runner.invoke(cli.cli, ["repro"])
        assert committed.exit_code == 0, committed.output
    params.unlink(missing_ok=True)
    raw.write_text("alpha")
    pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
    assert pending.exit_code == 0, pending.output
    assert how.summary in pending.output, pending.output
    assert (root / "data" / "demo" / "copy.txt").read_text() == "ALPHA"


def _helper_lock_bytes(root: pathlib.Path, stage: str = "copy") -> bytes | None:
    path = root / ".pivot" / "stages" / "demo" / f"{stage}.lock"
    return path.read_bytes() if path.exists() else None


def _helper_run_cache_rows(root: pathlib.Path) -> list[tuple[str, bytes]]:
    with state.StateDB(root / ".pivot", readonly=True) as db:
        return db.list_run_cache_rows()


def _helper_refusal(stage: str, named: str) -> str:
    return (
        f"Stage '{stage}': inputs changed since the --no-commit run that wrote its outputs: "
        + f"{named}; run it again — skipping"
    )


@pytest.mark.parametrize("how", _HOW)
@pytest.mark.parametrize(
    ("changes", "named", "rerun_output"),
    [
        pytest.param({"data/raw/input.txt": "gamma"}, "input.txt", "GAMMA", id="input"),
        pytest.param(
            {"params.yaml": 'demo/copy:\n  suffix: "!"\n'}, "params.suffix", "ALPHA!", id="params"
        ),
        pytest.param(
            {"data/raw/input.txt": "gamma", "params.yaml": 'demo/copy:\n  suffix: "!"\n'},
            "input.txt, params.suffix",
            "GAMMA!",
            id="input-and-params",
        ),
    ],
)
def test_commit_refuses_a_no_commit_run_whose_inputs_changed_since(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    how: _NoCommitSetup,
    changes: dict[str, str],
    named: str,
    rerun_output: str,
) -> None:
    """The outputs a `--no-commit` run wrote (or restored from the run cache) came from the inputs
    it read. An input or param changed since, so `pivot commit`, named or bare, refuses the stage,
    naming what changed, and writes no lock and no run-cache row; the next run runs the stage on
    the inputs of now."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(runner, root, how)
        lock_before = _helper_lock_bytes(root)
        rows_before = _helper_run_cache_rows(root)
        for rel, text in changes.items():
            (root / rel).write_text(text)

        named_commit = runner.invoke(cli.cli, ["commit", "demo/copy"])
        bare_commit = runner.invoke(cli.cli, ["commit"])

        for result in (named_commit, bare_commit):
            assert result.exit_code == 1, result.output
            assert _helper_refusal("demo/copy", named) in " ".join(result.output.split())
            assert "Failed 1 stage(s)" in result.output
        assert _helper_lock_bytes(root) == lock_before
        assert _helper_run_cache_rows(root) == rows_before
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "1 ran, 0 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == rerun_output


_ONE_INPUT_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def copy(text: str) -> str:
    return text.upper()


with Pipeline("demo") as pipeline:
    copy(pipeline.input("input.txt"))
"""

_TWO_INPUT_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def copy(text: str, extra: str) -> str:
    return text.upper()


with Pipeline("demo") as pipeline:
    copy(pipeline.input("input.txt"), pipeline.input("extra.txt"))
"""


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(_ONE_INPUT_PIPELINE, _TWO_INPUT_PIPELINE, id="dependency-added"),
        pytest.param(_TWO_INPUT_PIPELINE, _ONE_INPUT_PIPELINE, id="dependency-removed"),
    ],
)
def test_commit_refuses_a_no_commit_run_whose_dependency_set_changed_since(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, before: str, after: str
) -> None:
    """A dependency the stage reads now and the `--no-commit` run did not, or one the run read and
    the stage no longer does, is a changed input: `pivot commit` refuses, naming it."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        raw = root / "data" / "raw"
        raw.mkdir(parents=True)
        (raw / "input.txt").write_text("alpha")
        (raw / "extra.txt").write_text("more")
        (root / "pipeline.py").write_text(before)
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert "1 ran, 0 cached" in pending.output, pending.output
        (root / "pipeline.py").write_text(after)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 1, result.output
        assert _helper_refusal("demo/copy", "extra.txt") in " ".join(result.output.split())
        assert _helper_lock_bytes(root) is None


@pytest.mark.parametrize(
    ("prior", "summary"),
    [
        pytest.param((), "1 ran, 0 cached", id="ran"),
        pytest.param(("alpha", "beta"), "0 ran, 1 cached", id="restored"),
    ],
)
def test_commit_refuses_a_no_commit_run_of_a_directory_output_whose_input_changed(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    prior: tuple[str, ...],
    summary: str,
) -> None:
    """A directory output is compared with the run's record by its listing's hash, whether the
    `--no-commit` run wrote it or restored it from the run cache (``restored``: alpha and then
    beta were committed first), so the refusal holds for it too."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_TREE_PIPELINE)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        for text in prior:
            raw.write_text(text)
            committed = runner.invoke(cli.cli, ["repro"])
            assert committed.exit_code == 0, committed.output
        raw.write_text("alpha")
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert summary in pending.output, pending.output
        assert (root / "data" / "demo" / "tree" / "value.txt").read_text() == "ALPHA"
        lock_before = _helper_lock_bytes(root, "tree")
        raw.write_text("gamma")

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert _helper_refusal("demo/tree", "input.txt") in " ".join(result.output.split())
        assert _helper_lock_bytes(root, "tree") == lock_before


_CHAIN_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def up(text: str) -> str:
    return text.upper()


@stage
def down(text: str) -> str:
    return text[::-1]


with Pipeline("demo") as pipeline:
    down(up(pipeline.input("input.txt")))
"""


def test_commit_refuses_a_no_commit_run_whose_upstream_output_changed_since(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A dependency on another stage's output is an input like any other: after the upstream
    stage ran again on a new input, `pivot commit` of the downstream stage refuses, naming the
    upstream output, and the next run runs it on that output."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_CHAIN_PIPELINE)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("alpha")
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert "2 ran, 0 cached" in pending.output, pending.output
        raw.write_text("beta")
        upstream = runner.invoke(cli.cli, ["repro", "demo/up"])
        assert "1 ran" in upstream.output, upstream.output

        result = runner.invoke(cli.cli, ["commit", "demo/down"])

        assert result.exit_code == 1, result.output
        assert _helper_refusal("demo/down", "demo/up") in " ".join(result.output.split())
        assert _helper_lock_bytes(root, "down") is None
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "1 ran, 1 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "down.txt").read_text() == "ATEB"


def test_rpc_commit_refuses_a_no_commit_run_whose_inputs_changed_since(
    mock_discovery: compose.Pipeline,
) -> None:
    """The RPC `commit` (a `--watch --serve` session) runs the same commit, so it refuses the
    stage too: it reports it failed and writes no lock."""
    _register_process(mock_discovery)
    executor.run(pipeline=mock_discovery, no_commit=True)
    (mock_discovery.root / "data" / "raw" / "input.txt").write_text("changed")

    async def commit_over_rpc() -> object:
        async with engine_mod.Engine(pipeline=mock_discovery) as eng:
            return await agent_rpc.AgentRpcHandler(engine=eng).handle_query("commit")

    result = anyio.run(commit_over_rpc)

    assert result == {"committed": [], "failed": ["test/process"]}
    assert not _process_lock(mock_discovery).path.exists()


@pytest.mark.parametrize("how", _HOW)
def test_commit_records_a_no_commit_run_whose_inputs_are_unchanged(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, how: _NoCommitSetup
) -> None:
    """With the inputs that `--no-commit` run read, `pivot commit` records its outputs, and the next
    run restores them from the lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(runner, root, how)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == "ALPHA"


@pytest.mark.parametrize("how", _HOW)
def test_commit_of_outputs_edited_since_a_no_commit_run_trusts_the_user_on_new_inputs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, how: _NoCommitSetup
) -> None:
    """Outputs edited by hand after the `--no-commit` run are not that run's, so a changed input
    does not refuse them: `pivot commit` records them against the inputs of now (the "trust me"
    commit), and the next run restores them from the lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(runner, root, how)
        output = root / "data" / "demo" / "copy.txt"
        output.unlink()  # a restored output links to a read-only cache object
        output.write_text("EDITED")
        (root / "data" / "raw" / "input.txt").write_text("gamma")

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in rerun.output, rerun.output
        assert output.read_text() == "EDITED"


def _helper_stale_record(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """demo/copy committed over "alpha"; then a `--no-commit` run with a param that changes no
    output, which leaves a record; then that param reverted and a run that skips the stage from its
    lock, which leaves the record in place."""
    (root / "pipeline.py").write_text(_COPY_PIPELINE)
    raw = root / "data" / "raw" / "input.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("alpha")
    assert runner.invoke(cli.cli, ["repro"]).exit_code == 0
    params = root / "params.yaml"
    params.write_text('demo/copy:\n  note: "x"\n')
    pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
    assert "1 ran, 0 cached" in pending.output, pending.output
    params.unlink()
    skipped = runner.invoke(cli.cli, ["repro"])
    assert "0 ran, 1 cached" in skipped.output, skipped.output


def test_commit_records_a_stage_whose_lock_records_a_left_no_commit_runs_outputs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A run that skips a stage from its lock leaves an earlier `--no-commit` run's record. When
    that run wrote the outputs the lock records and the lock records the inputs of now, the outputs
    are the lock's: `pivot commit` records the stage, which retires the record, instead of refusing
    it. Running it again would only skip it again."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_stale_record(runner, root)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert db.get_no_commit_record("demo/copy") is None
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == "ALPHA"


def test_bare_commit_takes_a_stage_whose_lock_is_current_but_holds_a_no_commit_record(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A bare `pivot commit` commits the stale stages, and a stage whose lock matches the code,
    params and inputs on disk is one of them while a `--no-commit` record is left for it: only
    hashing its outputs says whether they are that run's. It is committed, which retires the
    record, instead of being skipped with the record still in place."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_stale_record(runner, root)

        result = runner.invoke(cli.cli, ["commit"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert db.get_no_commit_record("demo/copy") is None


def test_commit_of_a_left_no_commit_record_keeps_the_code_its_lock_records(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The outputs the lock records came from the code it records, so committing them over a stale
    record keeps that code, not the code on disk now: after an edit to the stage, the next run runs
    it."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_stale_record(runner, root)
        (root / "pipeline.py").write_text(_COPY_PIPELINE.replace("text.upper()", "text.lower()"))

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "1 ran, 0 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == "alpha"


def test_commit_of_a_left_record_of_other_code_with_the_same_inputs_keeps_the_lock_code(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A `--no-commit` run of edited code that wrote the same output, then the edit reverted and a
    run that skips the stage from its lock, leaves a record of code no longer on disk, with the
    inputs of now. The lock records these outputs with those inputs, so `pivot commit` records the
    lock's code, not the record's, and the next run is cached."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_COPY_PIPELINE)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("alpha")
        assert runner.invoke(cli.cli, ["repro"]).exit_code == 0
        edited = _COPY_PIPELINE.replace("text.upper()", "text.upper().upper()")
        (root / "pipeline.py").write_text(edited)
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert "1 ran, 0 cached" in pending.output, pending.output
        (root / "pipeline.py").write_text(_COPY_PIPELINE)
        skipped = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in skipped.output, skipped.output
        lock_before = _helper_lock_bytes(root)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        # The run cache would serve the next run either way, so the lock itself is the evidence.
        assert _helper_lock_bytes(root) == lock_before


def test_commit_of_a_fresh_no_commit_run_of_refactored_code_records_its_code(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A refactor that keeps the output, then a `--no-commit` run of it: the lock still records
    these outputs with the inputs of now, but the record is of the code on disk and those inputs,
    so it is where the outputs came from. `pivot commit` records the run's code, not the lock's,
    and the next run is cached."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_COPY_PIPELINE)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("alpha")
        assert runner.invoke(cli.cli, ["repro"]).exit_code == 0
        (root / "pipeline.py").write_text(
            _COPY_PIPELINE.replace("text.upper()", "text.upper().upper()")
        )
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert "1 ran, 0 cached" in pending.output, pending.output

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == "ALPHA"


def test_commit_refuses_when_only_a_param_that_changes_no_output_differs_from_the_run(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The lock records `note: ""`, the `--no-commit` run read `note: x` and wrote the same output,
    and now `note: y`. The lock does not record these outputs with the params of now, so it vouches
    for nothing: `pivot commit` refuses, naming the param, and the lock is unchanged."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_COPY_PIPELINE)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("alpha")
        assert runner.invoke(cli.cli, ["repro"]).exit_code == 0
        params = root / "params.yaml"
        params.write_text('demo/copy:\n  note: "x"\n')
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert "1 ran, 0 cached" in pending.output, pending.output
        params.write_text('demo/copy:\n  note: "y"\n')
        lock_before = _helper_lock_bytes(root)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 1, result.output
        assert _helper_refusal("demo/copy", "params.note") in " ".join(result.output.split())
        assert _helper_lock_bytes(root) == lock_before


# =============================================================================
# Commit and the executable bit
# =============================================================================


@pytest.mark.parametrize("how", _HOW)
def test_commit_refuses_a_no_commit_run_whose_input_mode_changed_since(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, how: _NoCommitSetup
) -> None:
    """The `--no-commit` run read input.txt without its executable bit. A `chmod` that gives the
    input that bit, its bytes the same, is an input change: `pivot commit`, named or bare,
    refuses the stage, naming the input, and writes no lock and no run-cache row; the next run
    runs the stage."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(runner, root, how)
        lock_before = _helper_lock_bytes(root)
        rows_before = _helper_run_cache_rows(root)
        raw = root / "data" / "raw" / "input.txt"
        raw.chmod(raw.stat().st_mode | stat.S_IXUSR)

        named_commit = runner.invoke(cli.cli, ["commit", "demo/copy"])
        bare_commit = runner.invoke(cli.cli, ["commit"])

        for result in (named_commit, bare_commit):
            assert result.exit_code == 1, result.output
            assert _helper_refusal("demo/copy", "input.txt") in " ".join(result.output.split())
            assert "Failed 1 stage(s)" in result.output
        assert _helper_lock_bytes(root) == lock_before
        assert _helper_run_cache_rows(root) == rows_before
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "1 ran, 0 cached" in rerun.output, rerun.output


def test_commit_after_an_output_mode_edit_records_the_bit_on_disk(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A `chmod` that gives the output of a `--no-commit` run the executable bit makes it another
    output than the run wrote, as an edit does: `pivot commit` records the output as it is on
    disk, its bit included (the "trust me" commit), and the next run is cached."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(runner, root, _NoCommitSetup((), "1 ran, 0 cached"))
        output = root / "data" / "demo" / "copy.txt"
        output.chmod(output.stat().st_mode | stat.S_IXUSR)
        output_hash, _ = cache.hash_file(output)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        document = yaml.safe_load((root / ".pivot" / "stages" / "demo" / "copy.lock").read_text())
        assert document["outs"] == [
            {"key": None, "hash": output_hash, "isexec": True, "path": "data/demo/copy.txt"}
        ]
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in rerun.output, rerun.output


@pytest.mark.parametrize("how", _HOW)
@pytest.mark.parametrize(
    ("removed", "replaced"),
    [
        pytest.param(("dep_isexec", "output_isexec"), {}, id="pivot-0.14.0"),
        pytest.param((), {"dep_isexec": "false"}, id="dependency-bits-not-a-map"),
        pytest.param((), {"output_isexec": {"demo/copy": "false"}}, id="output-bit-not-a-boolean"),
    ],
)
def test_commit_refuses_a_no_commit_record_without_bits(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    how: _NoCommitSetup,
    removed: tuple[str, ...],
    replaced: dict[str, object],
) -> None:
    """A `--no-commit` record Pivot 0.14.0 wrote holds no executable bits, so nothing says its
    outputs came from inputs with the bits they have now. `pivot commit`, named or bare, refuses
    the stage, saying that an older Pivot wrote the record, and writes no lock. A bit map that is
    not one of booleans reads as absent, so the commit refuses the same way."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(runner, root, how)
        lock_before = _helper_lock_bytes(root)
        with state.StateDB(root / ".pivot") as db:
            stored = db.get_raw(b"nocommit:demo/copy")
            assert stored is not None, "the --no-commit run left its record"
            record = {key: value for key, value in json.loads(stored).items() if key not in removed}
            db.put_raw(b"nocommit:demo/copy", json.dumps({**record, **replaced}).encode())

        named_commit = runner.invoke(cli.cli, ["commit", "demo/copy"])
        bare_commit = runner.invoke(cli.cli, ["commit"])

        for result in (named_commit, bare_commit):
            assert result.exit_code == 1, result.output
            flat = " ".join(result.output.split())
            assert "Stage 'demo/copy': its --no-commit record" in flat, result.output
            assert "an older Pivot" in flat, result.output
            assert "Failed 1 stage(s)" in result.output
        assert _helper_lock_bytes(root) == lock_before


@pytest.mark.parametrize(
    "args",
    [pytest.param(["commit"], id="bare"), pytest.param(["commit", "demo/copy"], id="named")],
)
def test_commit_rewrites_a_lock_without_bits_with_bits(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str]
) -> None:
    """demo/copy's lock with its bits taken out, as Pivot 0.14.0 writes it. `pivot commit`, bare
    (such a lock is stale) or named, writes the lock again with the bit of each file it
    records."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_ONE_INPUT_PIPELINE)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("alpha")
        ran = runner.invoke(cli.cli, ["repro"])
        assert ran.exit_code == 0, ran.output
        path = root / ".pivot" / "stages" / "demo" / "copy.lock"
        document = yaml.safe_load(path.read_text())
        for entry in (*document["deps"], *document["outs"]):
            entry.pop("isexec", None)
        path.write_text(yaml.safe_dump(document))

        result = runner.invoke(cli.cli, args)

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        rewritten = yaml.safe_load(path.read_text())
        assert (rewritten["deps"], rewritten["outs"]) == (
            [{**entry, "isexec": False} for entry in document["deps"]],
            [{**entry, "isexec": False} for entry in document["outs"]],
        )


# =============================================================================
# The run-cache row a commit files, and the prune of run history
# =============================================================================

_RETENTION = 3
_COMMIT = (("repro", "--no-commit"), ("commit",))
_RUN = (("repro",),)


def _helper_next_second() -> None:
    """Wait for the clock to reach the next whole second, so that every run started after this
    carries a later time in its run ID than any run ID made before (``run_history.run_id_time``)."""
    started = int(time.time())
    while int(time.time()) == started:
        time.sleep(0.05)


@pytest.mark.parametrize(
    ("target", "later_runs", "summary"),
    [
        pytest.param(_COMMIT, 1, "0 ran, 1 cached", id="commit-kept"),
        pytest.param(_RUN, 1, "0 ran, 1 cached", id="run-kept"),
        pytest.param(_COMMIT, _RETENTION + 1, "1 ran, 0 cached", id="commit-pruned"),
        pytest.param(_RUN, _RETENTION + 1, "1 ran, 0 cached", id="run-pruned"),
    ],
)
def test_a_committed_row_lives_as_long_as_a_runs_row_of_its_age(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    target: tuple[tuple[str, ...], ...],
    later_runs: int,
    summary: str,
) -> None:
    """`pivot commit` files its run-cache row under a run ID that no recorded run has. With the
    run history full, each later run prunes it to `core.run_history_retention`. The prune keeps
    the commit's row while it keeps the row a plain `pivot repro` of the same state files (the
    `run` controls), so a return to the committed state after one later run restores the stage
    from the run cache; after retention + 1 later runs it drops both rows, and the stage runs."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text(
            f"core:\n  run_history_retention: {_RETENTION}\n"
        )
        (root / "pipeline.py").write_text(_ONE_INPUT_PIPELINE)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        for index in range(_RETENTION):
            raw.write_text(f"before {index}")
            filled = runner.invoke(cli.cli, ["repro"])
            assert "1 ran, 0 cached" in filled.output, filled.output
        raw.write_text("target")
        for args in target:
            reached = runner.invoke(cli.cli, list(args))
            assert reached.exit_code == 0, reached.output
        _helper_next_second()
        for index in range(later_runs):
            raw.write_text(f"later {index}")
            pruning = runner.invoke(cli.cli, ["repro"])
            assert "1 ran, 0 cached" in pruning.output, pruning.output
        raw.write_text("target")

        back = runner.invoke(cli.cli, ["repro"])

        assert summary in back.output, back.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == "TARGET"


# =============================================================================
# Unknown Stage Error
# =============================================================================


def test_commit_unknown_stage_errors(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """commit with unknown stage name errors with helpful message."""
    with mock_discovery:
        stage_a()

    result = runner.invoke(cli.cli, ["commit", "nonexistent_stage"])

    assert result.exit_code != 0
    assert "nonexistent_stage" in result.output
