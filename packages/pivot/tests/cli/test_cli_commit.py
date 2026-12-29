"""Tests for pivot commit command."""

from __future__ import annotations

import errno
import functools
import hashlib
import json
import os
import pathlib
import shutil
import stat
import time
from typing import TYPE_CHECKING, Any, NamedTuple

import anyio
import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import api, cli, compose, discovery, executor, types
from pivot.engine import agent_rpc
from pivot.engine import engine as engine_mod
from pivot.storage import artifact_lock, cache, disk, lock, state
from pivot.storage import store as store_mod
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable

    import click.testing

    from pivot.storage import listing, ownership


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
    lock_data = stage_lock.read(foresee=None)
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
    lock_data = stage_lock.read(foresee=None)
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
    assert "output missing: test/process" in " ".join(result.output.split()), result.output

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
    lock_data = stage_lock.read(foresee=None)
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


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "cli-commit-projects")


def _helper_no_commit_build(root: pathlib.Path, home: pathlib.Path, how: _NoCommitSetup) -> None:
    (root / "pipeline.py").write_text(_COPY_PIPELINE)
    raw = root / "data" / "raw" / "input.txt"
    raw.parent.mkdir(parents=True)
    params = root / "params.yaml"
    for text, overrides in how.prior:
        raw.write_text(text)
        params.write_text(overrides)
        helpers.ok(helpers.run_pivot(root, home, "repro"))
    params.unlink(missing_ok=True)
    raw.write_text("alpha")
    pending = helpers.ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    assert how.summary in pending, pending


def _helper_no_commit_run(
    projects: helpers.SharedProjects, root: pathlib.Path, how: _NoCommitSetup
) -> None:
    """demo/copy's `repro --no-commit` over "alpha" in ``root``, as ``how`` says, built once a
    session (``helpers.SharedProjects.isolated_project``)."""
    projects.isolated_project(
        f"no-commit-after-{len(how.prior)}",
        functools.partial(_helper_no_commit_build, how=how),
        root,
    )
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
    projects: helpers.SharedProjects,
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
        _helper_no_commit_run(projects, root, how)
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


def _helper_tree_output(root: pathlib.Path, modes: str = "symlink, hardlink, copy") -> pathlib.Path:
    """demo/tree over the input "alpha", its output written by hand, with ``modes`` setting the
    checkout order (``symlink`` first by default); return the output."""
    (root / "pipeline.py").write_text(_TREE_PIPELINE)
    (root / ".pivot" / "config.yaml").write_text(f"cache:\n  checkout_mode: [{modes}]\n")
    raw = root / "data" / "raw" / "input.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("alpha")
    out = root / "data" / "demo" / "tree"
    out.mkdir(parents=True)
    (out / "value.txt").write_text("ALPHA")
    return out


def _helper_member_object(root: pathlib.Path, member: pathlib.Path) -> pathlib.Path:
    """The cache object that holds ``member``'s bytes in ``root``'s project cache."""
    return cache.get_cache_path(
        (root / ".pivot" / "cache" / "files").resolve(), cache.hash_file(member)[0]
    )


def _helper_commit_tree(runner: click.testing.CliRunner, root: pathlib.Path) -> pathlib.Path:
    """``_helper_tree_output`` committed, which publishes and marks its tree and links the
    output to it; return the tree."""
    out = _helper_tree_output(root)
    first = runner.invoke(cli.cli, ["commit"])
    assert first.exit_code == 0, first.output
    assert out.is_symlink(), "the first commit links the output to its published tree"
    return out.resolve()


def _helper_write_tree_output(root: pathlib.Path) -> pathlib.Path:
    """demo/tree's output, in place of its link to the tree, written again as a directory that
    holds the bytes its listing records; return the output."""
    out = root / "data" / "demo" / "tree"
    out.unlink()
    out.mkdir()
    (out / "value.txt").write_text("ALPHA")
    return out


@pytest.mark.parametrize(
    "member_name",
    [
        pytest.param("value.txt", id="ordinary"),
        pytest.param(".pivot_restore_lock_user", id="restore-lock-like"),
    ],
)
def test_commit_reports_a_missing_member_of_a_directory_output(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    member_name: str,
) -> None:
    """A member removed before its copy into the cache fails the commit of its directory output,
    whose directory stays on disk: the commit reports the output missing, naming the member that
    is gone, and writes no lock. A user's member named like a restore lock is named the same
    way, never taken for a staging file."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root)
        member = (out / "value.txt").rename(out / member_name)
        removed = helpers.remove_before(monkeypatch, cache, "copy_to_cache", member)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert removed == [member], "the member was not removed at its copy"
        assert out.is_dir(), "the directory itself remains on disk"
        output = " ".join(result.output.split())
        assert "output missing: demo/tree" in output, result.output
        assert f"output missing: demo/tree ({member} is gone) — skipping" in output, result.output
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_reports_an_output_whose_parent_disappears_between_commit_phases(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkout cannot place its link when the output's parent directory is gone."""
    _register_process(mock_discovery)
    output = mock_discovery.root / _OUTPUT_REL
    output.parent.mkdir(parents=True)
    output.write_text("done")
    finish_commit = store_mod.WorkspaceStore.finish_commit

    def remove_parent_then_finish(
        self: store_mod.WorkspaceStore,
        ref: types.ArtifactRef,
        path: pathlib.Path,
        hashed: types.FileHash | listing.HashedDirectory,
        *,
        state_dir: pathlib.Path | None = None,
        claims: ownership.StageClaims | None = None,
        written: ownership.StageMembers | None = None,
    ) -> types.HashInfo:
        shutil.rmtree(output.parent)
        return finish_commit(
            self, ref, path, hashed, state_dir=state_dir, claims=claims, written=written
        )

    monkeypatch.setattr(store_mod.WorkspaceStore, "finish_commit", remove_parent_then_finish)

    result = runner.invoke(cli.cli, ["commit", "test/process"])

    assert result.exit_code == 1, result.output
    assert not output.parent.exists(), "the parent directory was not removed"
    assert "output missing: test/process" in " ".join(result.output.split()), result.output
    assert not _process_lock(mock_discovery).path.exists()


def test_commit_names_the_fifo_it_refuses_in_a_directory_output_whose_tree_exists(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """With ``symlink`` first, `pivot commit` of demo/tree publishes its whole tree. The output is
    then written again with the same file and a FIFO, which its listing leaves out, so its tree
    exists: the commit refuses before it removes the output, and its message names the FIFO and
    its kind, which is the one thing the user must remove. The output stays a directory holding
    its FIFO, and the lock is not written again."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_commit_tree(runner, root)
        out = _helper_write_tree_output(root)
        os.mkfifo(out / "pipe")
        lock_before = _helper_lock_bytes(root, "tree")

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert f"Is a FIFO, not a regular file: {out / 'pipe'}" in " ".join(
            result.output.split()
        ), result.output
        assert not out.is_symlink()
        assert (out / "pipe").is_fifo()
        assert _helper_lock_bytes(root, "tree") == lock_before


def test_commit_names_the_link_error_that_fails_a_tree_publish(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``symlink`` first, `pivot commit` of demo/tree publishes its whole tree, and the link
    of value.txt to its cache object fails with ENOSPC, an errno outside the set that makes a
    private copy: the commit fails, and its message names that error and the object, where the
    user must clear it. No tree is published and no lock is written."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root)
        cache_object = _helper_member_object(root, out / "value.txt")
        helpers.refuse_links_to(monkeypatch, cache_object, errno.ENOSPC)

        result = runner.invoke(cli.cli, ["commit"])

        assert result.exit_code == 1, result.output
        output = " ".join(result.output.split())
        assert os.strerror(errno.ENOSPC) in output, result.output
        assert str(cache_object) in output, result.output
        assert not out.is_symlink()
        trees = root / ".pivot" / "cache" / "trees"
        assert [p for p in trees.glob("*/*") if cache.is_valid_hash(p.parent.name + p.name)] == []
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_names_the_object_gone_at_a_tree_repairs_link(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``symlink`` first, `pivot commit` of demo/tree publishes and marks its tree. The tree
    then loses its mark and its member value.txt, and the output is written again: the commit's
    repair finds value.txt's cache object, which is removed outside Pivot before its link. The
    output is on disk, so the commit fails naming that error and the object, never a missing
    output."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        tree = _helper_commit_tree(runner, root)
        cache_object = _helper_member_object(root, tree / "value.txt")
        cache._tree_layout_marker(tree).unlink()
        with helpers.writable_directory(tree):
            (tree / "value.txt").unlink()
        _helper_write_tree_output(root)
        helpers.remove_before(monkeypatch, os, "link", cache_object)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        output = " ".join(result.output.split())
        assert f"{os.strerror(errno.ENOENT)}: {cache_object}" in output, result.output
        assert "output missing" not in output, result.output


def test_commit_names_the_object_gone_at_a_directory_members_hardlink(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``hardlink`` first, `pivot commit` of demo/tree publishes value.txt's cache object,
    then links the member to it through a staging name inside the output; the object is removed
    outside Pivot before that link. The output and its member are on disk, so the commit fails
    naming that error and the object, never a missing output, and writes no lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root, "hardlink, copy")
        member = out / "value.txt"
        cache_object = _helper_member_object(root, member)
        removed = helpers.remove_before(monkeypatch, os, "link", cache_object)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert removed == [cache_object], "the object was not removed at the member's link"
        output = " ".join(result.output.split())
        assert f"{os.strerror(errno.ENOENT)}: {cache_object}" in output, result.output
        assert "output missing" not in output, result.output
        assert member.read_text() == "ALPHA", "the output and its member stay on disk"
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_names_the_staging_source_gone_at_a_directory_members_rename(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hardlink-first commit loses its staged source just before the real rename over a
    directory member. The output and member remain, so the failure gives the OS error, which the
    replace names by the member alone (``cache._replace_staged``: the staged name is a temporary
    one), never a missing output, and writes no lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root, "hardlink, copy")
        member = out / "value.txt"
        cache_object = _helper_member_object(root, member)
        staging = cache.restore_staging_path(member)
        removed = helpers.remove_before(monkeypatch, pathlib.Path, "replace", staging)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert removed == [staging], "the staging source was not removed at its rename"
        output = " ".join(result.output.split())
        error = f"{os.strerror(errno.ENOENT)}: {member}"
        assert f"cannot commit output demo/tree: {error} — skipping" in output, result.output
        assert "output missing" not in output, result.output
        assert out.is_dir() and not out.is_symlink(), "the output stays a directory on disk"
        assert member.read_bytes() == b"ALPHA", "the member keeps its bytes"
        assert cache_object.read_bytes() == b"ALPHA", "the cache object keeps its bytes"
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_names_the_staging_file_gone_before_a_directory_members_stat(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staged hard link lost before its stat is not a missing output or member."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root, "hardlink, copy")
        member = out / "value.txt"
        cache_object = _helper_member_object(root, member)
        staging = cache.restore_staging_path(member)
        removed = helpers.remove_before(monkeypatch, cache, "_fstat_staged", staging)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert removed == [staging], "the staged hard link was not removed before its stat"
        output = " ".join(result.output.split())
        error = f"{os.strerror(errno.ENOENT)}: {staging}"
        assert f"cannot commit output demo/tree: {error} — skipping" in output, result.output
        assert "output missing" not in output, result.output
        assert out.is_dir() and not out.is_symlink(), "the output stays a directory on disk"
        assert member.read_bytes() == b"ALPHA", "the member keeps its bytes"
        assert cache_object.read_bytes() == b"ALPHA", "the cache object keeps its bytes"
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_names_the_object_gone_at_a_directory_members_symlink_fallback(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``hardlink`` first, `pivot commit` of demo/tree publishes value.txt's cache object,
    then links the member to it through a staging name inside the output. The hard link is
    refused with EXDEV, so the member falls back to a symlink, and the object is removed outside
    Pivot before it: the symlink is made all the same and cannot be followed. The output and its
    member are on disk, so the commit fails naming that error and the object, never a missing
    output, and writes no lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root, "hardlink, symlink, copy")
        member = out / "value.txt"
        cache_object = _helper_member_object(root, member)
        helpers.refuse_links_to(monkeypatch, cache_object, errno.EXDEV)
        removed = helpers.remove_before(monkeypatch, os, "symlink", cache_object)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert removed == [cache_object], "the object was not removed at the member's symlink"
        output = " ".join(result.output.split())
        assert f"{os.strerror(errno.ENOENT)}: {cache_object}" in output, result.output
        assert "output missing" not in output, result.output
        assert member.read_text() == "ALPHA", "the output and its member stay on disk"
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_reports_output_missing_when_a_members_directory_vanishes_at_its_hardlink(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``hardlink`` first, `pivot commit` of demo/tree publishes sub/value.txt's cache
    object, then links the member to it through a staging name in sub, which is removed before
    that link: the link fails naming the object, which is there, and the staging name, whose
    directory is gone. The output's directory is on disk, so the commit reports the output
    missing, naming sub as the directory that is gone, never the object, and writes no lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root, "hardlink, copy")
        sub = out / "sub"
        sub.mkdir()
        member = (out / "value.txt").rename(sub / "value.txt")
        cache_object = _helper_member_object(root, member)
        real_link = os.link

        def remove_sub_then_link(source: str, dest: str, **kwargs: Any) -> None:
            if pathlib.Path(source) == cache_object and sub.exists():
                shutil.rmtree(sub)
            real_link(source, dest, **kwargs)

        monkeypatch.setattr(os, "link", remove_sub_then_link)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert not sub.exists(), "sub was not removed at its member's link"
        assert out.is_dir(), "the output's directory stays on disk"
        assert cache_object.exists(), "the object the link names is there"
        output = " ".join(result.output.split())
        assert "output missing: demo/tree" in output, result.output
        assert f"output missing: demo/tree ({sub} is gone) — skipping" in output, result.output
        assert _helper_lock_bytes(root, "tree") is None


def _helper_remove_directory_then_stat(
    directory: pathlib.Path,
    staging: pathlib.Path,
    real_stat: Callable[[pathlib.Path], os.stat_result],
    path: pathlib.Path,
) -> os.stat_result:
    if path == staging:
        assert path.is_file(), "the hard link must be staged before its directory is removed"
        shutil.rmtree(directory)
    return real_stat(path)


def test_commit_reports_output_missing_when_a_members_directory_vanishes_before_its_stat(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A member's directory lost after its staged hard link is missing, not the staging name."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root, "hardlink, copy")
        sub = out / "sub"
        sub.mkdir()
        member = (out / "value.txt").rename(sub / "value.txt")
        standing = out / "standing.txt"
        standing.write_bytes(b"kept")
        cache_object = _helper_member_object(root, member)
        staging = cache.restore_staging_path(member)
        monkeypatch.setattr(
            cache,
            "_fstat_staged",
            functools.partial(
                _helper_remove_directory_then_stat, sub, staging, cache._fstat_staged
            ),
        )

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert not sub.exists(), "sub was not removed before its staged member's stat"
        output = " ".join(result.output.split())
        assert f"output missing: demo/tree ({sub} is gone) — skipping" in output, result.output
        assert ".pivot_restore_" not in output, result.output
        assert out.is_dir() and not out.is_symlink(), "the output stays a directory on disk"
        assert standing.read_bytes() == b"kept", "the surviving member keeps its bytes"
        assert cache_object.read_bytes() == b"ALPHA", "the removed member's cache bytes remain"
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_reports_output_missing_when_a_members_directory_vanishes_at_its_replace(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A member's directory lost just before its staged entry replaces the member: the replace
    names the member (``cache._replace_staged``), and the commit reports the output missing,
    naming that directory as gone, as it does where the error names the staging name."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        out = _helper_tree_output(root, "hardlink, copy")
        sub = out / "sub"
        sub.mkdir()
        member = (out / "value.txt").rename(sub / "value.txt")
        _helper_member_object(root, member)
        real_replace = cache._replace_staged

        def remove_sub_then_replace(staged: pathlib.Path, path: pathlib.Path) -> None:
            if path == member and sub.exists():
                shutil.rmtree(sub)
            real_replace(staged, path)

        monkeypatch.setattr(cache, "_replace_staged", remove_sub_then_replace)

        result = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert result.exit_code == 1, result.output
        assert not sub.exists(), "sub was not removed at its member's replace"
        output = " ".join(result.output.split())
        assert f"output missing: demo/tree ({sub} is gone) — skipping" in output, result.output
        assert _helper_lock_bytes(root, "tree") is None


def test_commit_refused_at_a_tree_it_cannot_repair_gives_the_commands_that_remove_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """With ``symlink`` first, `pivot commit` of demo/tree publishes and marks its tree. The
    tree then loses its mark and its member value.txt, whose cache object then holds other bytes
    of the same size (changed in place outside Pivot, its mode and time put back, so that the
    change does not show), and the output is written again with the
    bytes its listing records: the commit's repair cannot make the tree whole, so the commit
    fails, naming the tree, saying to remove it and giving the three commands that do, and
    leaves the output as written and the lock as it was. Each command exits 0; the next commit
    then links the output to the tree it publishes again, and the object keeps its bytes."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        tree = _helper_commit_tree(runner, root)
        cache_object = _helper_member_object(root, tree / "value.txt")
        cache._tree_layout_marker(tree).unlink()
        with helpers.writable_directory(tree):
            (tree / "value.txt").unlink()
        helpers.write_in_place(cache_object, b"OMEGA", hidden=True)
        out = _helper_write_tree_output(root)
        lock_before = _helper_lock_bytes(root, "tree")

        refused = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert refused.exit_code == 1, refused.output
        refusal = " ".join(refused.output.split())
        assert str(tree) in refusal, refused.output
        assert "remove the tree" in refusal, refused.output
        assert not out.is_symlink()
        assert (out / "value.txt").read_text() == "ALPHA"
        assert _helper_lock_bytes(root, "tree") == lock_before
        helpers.run_refusal_commands(refused.output, tree)
        assert cache_object.read_text() == "OMEGA"

        again = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert again.exit_code == 0, again.output
        assert out.resolve() == tree
        assert (out / "value.txt").read_text() == "ALPHA"
        assert cache_object.read_text() == "OMEGA"


def test_commit_refused_at_a_tree_marked_for_another_listing_gives_the_commands_that_remove_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """With ``symlink`` first, `pivot commit` of demo/tree publishes its tree and marks it with
    its listing's bytes. The marker then holds another listing's bytes, as a listing whose hash
    is the same leaves it, and the output is written again: the commit fails, naming the tree,
    saying it is marked for another listing and giving the three commands that remove the tree
    and its marker, and leaves the output as written and the lock as it was. Each command exits
    0; the next commit then links the output to the tree it publishes again, marked with the
    output's own listing's bytes."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        tree = _helper_commit_tree(runner, root)
        marker = cache._tree_layout_marker(tree)
        own = marker.read_bytes()
        helpers.mark_for_another_listing(tree)
        out = _helper_write_tree_output(root)
        lock_before = _helper_lock_bytes(root, "tree")

        refused = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert refused.exit_code == 1, refused.output
        refusal = " ".join(refused.output.split())
        assert str(tree) in refusal, refused.output
        assert "marked for another listing" in refusal, refused.output
        assert not out.is_symlink()
        assert _helper_lock_bytes(root, "tree") == lock_before
        helpers.run_refusal_commands(refused.output, tree)

        again = runner.invoke(cli.cli, ["commit", "demo/tree"])

        assert again.exit_code == 0, again.output
        assert out.resolve() == tree
        assert marker.read_bytes() == own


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
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    how: _NoCommitSetup,
) -> None:
    """With the inputs that `--no-commit` run read, `pivot commit` records its outputs, and the next
    run restores them from the lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(projects, root, how)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == "ALPHA"


@pytest.mark.parametrize("how", _HOW)
def test_commit_of_outputs_edited_since_a_no_commit_run_trusts_the_user_on_new_inputs(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    how: _NoCommitSetup,
) -> None:
    """Outputs edited by hand after the `--no-commit` run are not that run's, so a changed input
    does not refuse them: `pivot commit` records them against the inputs of now (the "trust me"
    commit), and the next run restores them from the lock."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(projects, root, how)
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


def _helper_stale_record_build(root: pathlib.Path, home: pathlib.Path) -> None:
    (root / "pipeline.py").write_text(_COPY_PIPELINE)
    raw = root / "data" / "raw" / "input.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("alpha")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    params = root / "params.yaml"
    params.write_text('demo/copy:\n  note: "x"\n')
    pending = helpers.ok(helpers.run_pivot(root, home, "repro", "--no-commit"))
    assert "1 ran, 0 cached" in pending, pending
    params.unlink()
    skipped = helpers.ok(helpers.run_pivot(root, home, "repro"))
    assert "0 ran, 1 cached" in skipped, skipped


def _helper_stale_record(projects: helpers.SharedProjects, root: pathlib.Path) -> None:
    """demo/copy committed over "alpha"; then a `--no-commit` run with a param that changes no
    output, which leaves a record; then that param reverted and a run that skips the stage from its
    lock, which leaves the record in place; built once a session
    (``helpers.SharedProjects.isolated_project``)."""
    projects.isolated_project("stale-record", _helper_stale_record_build, root)


def test_commit_records_a_stage_whose_lock_records_a_left_no_commit_runs_outputs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A run that skips a stage from its lock leaves an earlier `--no-commit` run's record. When
    that run wrote the outputs the lock records and the lock records the inputs of now, the outputs
    are the lock's: `pivot commit` records the stage, which retires the record, instead of refusing
    it. Running it again would only skip it again."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_stale_record(projects, root)

        result = runner.invoke(cli.cli, ["commit", "demo/copy"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert db.get_no_commit_record("demo/copy") is None
        rerun = runner.invoke(cli.cli, ["repro"])
        assert "0 ran, 1 cached" in rerun.output, rerun.output
        assert (root / "data" / "demo" / "copy.txt").read_text() == "ALPHA"


def test_bare_commit_takes_a_stage_whose_lock_is_current_but_holds_a_no_commit_record(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A bare `pivot commit` commits the stale stages, and a stage whose lock matches the code,
    params and inputs on disk is one of them while a `--no-commit` record is left for it: only
    hashing its outputs says whether they are that run's. It is committed, which retires the
    record, instead of being skipped with the record still in place."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_stale_record(projects, root)

        result = runner.invoke(cli.cli, ["commit"])

        assert result.exit_code == 0, result.output
        assert "Committed 1 stage(s)" in result.output
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert db.get_no_commit_record("demo/copy") is None


_DECISIONS_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, StageParams, metric, stage


class NoteParams(StageParams):
    note: str = ""  # changes no output


@stage
def same(text: str) -> str:
    return text.upper()


@stage
def edited(text: str) -> str:
    return text.upper()


@stage
def changed(text: str) -> str:
    return text.upper()


@stage
def revisited(text: str) -> str:
    return text.upper()


@stage
def recorded(text: str, params: NoteParams) -> str:
    return text.upper()


@stage
def scored(text: str) -> Annotated[dict[str, int], metric]:
    return {"chars": len(text)}


with Pipeline("demo") as pipeline:
    same(pipeline.input("same.txt"))
    edited(pipeline.input("edited.txt"))
    changed(pipeline.input("changed.txt"))
    revisited(pipeline.input("revisited.txt"))
    recorded(pipeline.input("recorded.txt"), params=NoteParams())
    scored(pipeline.input("scored.txt"))
"""
"""Six stages, each over an input of its own, so each is decided alone."""


def _helper_repro(runner: click.testing.CliRunner, summary: str, *options: str) -> None:
    result = runner.invoke(cli.cli, ["repro", *options])
    assert result.exit_code == 0, result.output
    assert summary in result.output, result.output


def _helper_one_stage_per_decision(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """Run `_DECISIONS_PIPELINE`, then leave demo/same unchanged (skip), demo/edited's output
    edited by hand (restore), demo/changed's input edited (run), demo/revisited's input back to
    bytes an earlier run read (run_cache), demo/recorded matching its lock while a
    `--no-commit` run's record is left for it (skip), and demo/scored's metric output edited by
    hand under its matching lock (run: a metric is produced, never restored)."""
    (root / "pipeline.py").write_text(_DECISIONS_PIPELINE)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    for name in ("same", "edited", "changed", "revisited", "recorded", "scored"):
        (raw / f"{name}.txt").write_text(name)
    _helper_repro(runner, "6 ran, 0 cached")
    params = root / "params.yaml"
    params.write_text('demo/recorded:\n  note: "x"\n')
    _helper_repro(runner, "1 ran, 5 cached", "--no-commit")
    params.unlink()
    _helper_repro(runner, "0 ran, 6 cached")
    (raw / "revisited.txt").write_text("revisited again")
    _helper_repro(runner, "1 ran, 5 cached")
    (raw / "revisited.txt").write_text("revisited")
    output = root / "data" / "demo" / "edited.txt"
    output.unlink()  # the output links to a read-only cache object
    output.write_text("HAND EDITED")
    (raw / "changed.txt").write_text("changed again")
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None, "the project defines a pipeline"
    metric_output = helpers.get_output_path("demo/scored", pipeline=pipeline)
    metric_output.unlink()
    metric_output.write_text('{"chars": 0}\n')


def _helper_inputs_key(
    pipeline: api.PipelineLike,
    root: pathlib.Path,
    stage: str,
    params: dict[str, object],
    *,
    cached: bool = True,
) -> str:
    """The run key of the inputs of ``stage``, a stage of `_DECISIONS_PIPELINE` named for its
    function, built here from those inputs and not by the code under test: the SHA-256 of the
    JSON record of a run key (tests/test_run_history.py pins its encoding), holding the
    fingerprint of the stage's code, ``params``, its one input, data/raw/<function>.txt, by that
    input's name with the hash and executable bit of the bytes on disk there, and its one output,
    under the stage's name, restorable from the run cache unless ``cached`` is false."""
    function = stage.rpartition("/")[2]
    raw = cache.hash_file_record(
        root / "data" / "raw" / f"{function}.txt", view=disk.DISK, published=None
    )
    record = {
        "code_manifest": pipeline.ensure_fingerprint(stage),
        "deps": [[f"{function}.txt", None, raw["hash"], raw["isexec"]]],
        "directories": "listing",
        "files": "isexec",
        "out_specs": [[stage, cached]],
        "params": params,
    }
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_commit_with_no_stage_named_commits_exactly_what_stage_decisions_does_not_skip_or_restore(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A bare `pivot commit` commits each stage that `pivot.api.stage_decisions` with
    `single_stage` and no target (as `pivot run` naming every stage decides them) neither skips
    nor restores, a stage whose metric output was edited by hand under its matching lock
    included, and the stage whose lock matches while it holds a `--no-commit` record. No stage
    here reads another, so each decision is the one commit makes deciding the stage alone; where
    one does, the decisions differ
    (``test_commit_decides_each_stage_of_a_chain_alone_from_the_workspace_bytes``). Each lock it
    writes records the run key of the stage's inputs on disk (``_helper_inputs_key``), which
    `stage_decisions` gave the stage before and gives it as it skips it after. The stages it
    skips or restores, and their locks, it leaves as they are, an output edited by hand
    included."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_one_stage_per_decision(runner, root)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        decisions = api.stage_decisions(pipeline, single_stage=True)
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert db.get_no_commit_record("demo/recorded") is not None
        left = ("same", "edited")
        locks_before = {name: _helper_lock_bytes(root, name) for name in left}

        result = runner.invoke(cli.cli, ["commit"])

        outcomes = {row["stage"]: row["outcome"] for row in decisions}
        assert outcomes == {
            "demo/same": "skip",
            "demo/edited": "restore",
            "demo/changed": "run",
            "demo/revisited": "run_cache",
            "demo/recorded": "skip",
            "demo/scored": "run",
        }
        committed = {
            stage for stage, outcome in outcomes.items() if outcome not in ("skip", "restore")
        } | {"demo/recorded"}
        assert result.exit_code == 0, result.output
        keys = {
            "demo/changed": _helper_inputs_key(pipeline, root, "demo/changed", {}),
            "demo/revisited": _helper_inputs_key(pipeline, root, "demo/revisited", {}),
            "demo/recorded": _helper_inputs_key(pipeline, root, "demo/recorded", {"note": ""}),
            "demo/scored": _helper_inputs_key(pipeline, root, "demo/scored", {}, cached=False),
        }
        assert {row["stage"]: row["run_key"] for row in decisions if row["stage"] in committed} == (
            keys
        ), decisions
        after = api.stage_decisions(pipeline, single_stage=True)
        assert {row["stage"]: row["outcome"] for row in after} == {
            **outcomes,
            **dict.fromkeys(committed, "skip"),
        }, after
        assert {row["stage"]: row["run_key"] for row in after if row["stage"] in committed} == (
            keys
        ), after
        assert {stage for stage in outcomes if f"  {stage}\n" in result.output} == committed
        assert {name: _helper_lock_bytes(root, name) for name in left} == locks_before
        assert (root / "data" / "demo" / "edited.txt").read_text() == "HAND EDITED"
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert db.get_no_commit_record("demo/recorded") is None


_THREE_STAGE_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def a(text: str) -> str:
    return text.upper()


@stage
def b(text: str) -> str:
    return text + "!"


@stage
def c(text: str) -> str:
    return text + "?"


with Pipeline("test") as pipeline:
    c(b(a(pipeline.input("input.txt"))))
"""
"""test/a reads data/raw/input.txt, test/b reads test/a's output, test/c reads test/b's."""

_THREE_STAGE_METRIC_PIPELINE = _THREE_STAGE_PIPELINE.replace(
    "from pivot import Pipeline, stage",
    "from typing import Annotated\n\nfrom pivot import Pipeline, metric, stage",
).replace(
    'def c(text: str) -> str:\n    return text + "?"',
    'def c(text: str) -> Annotated[dict[str, int], metric]:\n    return {"chars": len(text)}',
)

_THREE_STAGES = ("test/a", "test/b", "test/c")


def _helper_edit_by_hand(output: pathlib.Path) -> None:
    output.unlink()  # the output links to a read-only cache object
    output.write_text("HAND EDITED")


def _helper_leave(output: pathlib.Path) -> None:
    del output


def _helper_edit_metric(output: pathlib.Path) -> None:
    output.unlink()
    output.write_text('{"chars": 0}\n')


@pytest.mark.parametrize(
    (
        "pipeline_code",
        "edited_stage",
        "edit",
        "alone",
        "together",
        "committed",
        "a_text",
        "edited_text",
    ),
    [
        pytest.param(
            _THREE_STAGE_PIPELINE,
            "test/a",
            _helper_edit_by_hand,
            {"test/a": "restore", "test/b": "run", "test/c": "skip"},
            {"test/a": "restore", "test/b": "skip", "test/c": "skip"},
            {"test/b"},
            "HAND EDITED",
            "HAND EDITED",
            id="a-output-edited",
        ),
        pytest.param(
            _THREE_STAGE_PIPELINE,
            "test/a",
            _helper_leave,
            dict.fromkeys(_THREE_STAGES, "skip"),
            dict.fromkeys(_THREE_STAGES, "skip"),
            set[str](),
            "ALPHA",
            "ALPHA",
            id="control-no-edit",
        ),
        pytest.param(
            _THREE_STAGE_METRIC_PIPELINE,
            "test/c",
            _helper_edit_metric,
            {"test/a": "skip", "test/b": "skip", "test/c": "run"},
            {"test/a": "skip", "test/b": "skip", "test/c": "run"},
            {"test/c"},
            "ALPHA",
            '{"chars": 0}\n',
            id="terminal-metric-edited",
        ),
    ],
)
def test_commit_decides_each_stage_of_a_chain_alone_from_the_workspace_bytes(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    pipeline_code: str,
    edited_stage: str,
    edit: Callable[[pathlib.Path], None],
    alone: dict[str, str],
    together: dict[str, str],
    committed: set[str],
    a_text: str,
    edited_text: str,
) -> None:
    """Commit judges each stage against the workspace bytes without applying its producer's
    restore. A cached output edited by hand is decided `restore`: commit neither commits its stage
    nor restores the output, which keeps the edited bytes, and it commits the consumer whose input
    those bytes changed. An edited terminal metric, which is not cached, is committed even when its
    code, params, dependency hashes and output identities match the lock.
    """
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(pipeline_code)
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("alpha")
        _helper_repro(runner, "3 ran, 0 cached")
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        output_a = helpers.get_output_path("test/a", pipeline=pipeline)
        edited_output = helpers.get_output_path(edited_stage, pipeline=pipeline)
        edit(edited_output)
        decided_alone = {
            stage: {
                row["stage"]: row["outcome"]
                for row in api.stage_decisions(pipeline, [stage], single_stage=True)
            }[stage]
            for stage in _THREE_STAGES
        }
        decided_together = {
            row["stage"]: row["outcome"] for row in api.stage_decisions(pipeline, single_stage=True)
        }
        with state.StateDB(root / ".pivot", readonly=True) as db:
            recorded = {
                stage for stage in _THREE_STAGES if db.get_no_commit_record(stage) is not None
            }
        locks = {
            stage: lock.StageLock(stage, root / ".pivot" / "stages").path for stage in _THREE_STAGES
        }
        locks_before = {stage: path.read_bytes() for stage, path in locks.items()}

        result = runner.invoke(cli.cli, ["commit"])

        assert result.exit_code == 0, result.output
        assert (decided_alone, decided_together, recorded) == (alone, together, set())
        expected = {
            stage for stage, outcome in decided_alone.items() if outcome not in ("skip", "restore")
        } | recorded
        assert expected == committed
        assert {stage for stage in _THREE_STAGES if f"  {stage}\n" in result.output} == committed, (
            result.output
        )
        assert {
            stage for stage, path in locks.items() if path.read_bytes() != locks_before[stage]
        } == committed
        assert output_a.read_text() == a_text
        assert edited_output.read_text() == edited_text


def test_commit_of_a_left_no_commit_record_keeps_the_code_its_lock_records(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """The outputs the lock records came from the code it records, so committing them over a stale
    record keeps that code, not the code on disk now: after an edit to the stage, the next run runs
    it."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_stale_record(projects, root)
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
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    how: _NoCommitSetup,
) -> None:
    """The `--no-commit` run read input.txt without its executable bit. A `chmod` that gives the
    input that bit, its bytes the same, is an input change: `pivot commit`, named or bare,
    refuses the stage, naming the input, and writes no lock and no run-cache row; the next run
    runs the stage."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(projects, root, how)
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
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """A `chmod` that gives the output of a `--no-commit` run the executable bit makes it another
    output than the run wrote, as an edit does: `pivot commit` records the output as it is on
    disk, its bit included (the "trust me" commit), and the next run is cached."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(projects, root, _NoCommitSetup((), "1 ran, 0 cached"))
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
    projects: helpers.SharedProjects,
    how: _NoCommitSetup,
    removed: tuple[str, ...],
    replaced: dict[str, object],
) -> None:
    """A `--no-commit` record Pivot 0.14.0 wrote holds no executable bits, so nothing says its
    outputs came from inputs with the bits they have now. `pivot commit`, named or bare, refuses
    the stage, saying that an older Pivot wrote the record, and writes no lock. A bit map that is
    not one of booleans reads as absent, so the commit refuses the same way."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_no_commit_run(projects, root, how)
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


_SCRIPT_AND_NOTE_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def script(text: str) -> str:
    return "#!/bin/sh\\n" + text


@stage
def note(text: str) -> str:
    return text.upper()


with Pipeline("demo") as pipeline:
    script(pipeline.input("input.txt"))
    note(pipeline.input("input.txt"))
"""


def _helper_reported(output: str) -> dict[str, list[str]]:
    """The stages `pivot commit`'s report lists, by the first word of the line heading their list
    ("Committed", "Failed")."""
    reported = dict[str, list[str]]()
    listed: list[str] | None = None
    for line in output.splitlines():
        heading = line.split(" ", 1)[0]
        if heading in ("Committed", "Failed"):
            listed = reported.setdefault(heading, [])
        elif listed is not None and line.startswith("  "):
            listed.append(line.strip())
        else:
            listed = None
    return reported


@pytest.mark.parametrize("modes", ["hardlink", "symlink"])
def test_commit_fails_only_the_stage_whose_file_its_cache_object_cannot_link(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, modes: str
) -> None:
    """With no ``copy`` in the checkout mode order, the cache already holds demo/script's output
    bytes as a non-executable object (0444), as `pivot pull` publishes one, and the output on
    disk is executable: the commit cannot link the file to that object without taking its mode.
    `pivot commit` fails demo/script alone, naming the file, still commits demo/note after it,
    reports both and exits 1. demo/script's file keeps its bytes and mode and is not linked, the
    object keeps its mode, and no lock is written for demo/script."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_SCRIPT_AND_NOTE_PIPELINE)
        (root / ".pivot" / "config.yaml").write_text(f"cache:\n  checkout_mode: [{modes}]\n")
        raw = root / "data" / "raw" / "input.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("echo hi\n")
        outputs = root / "data" / "demo"
        outputs.mkdir(parents=True)
        script = outputs / "script.txt"
        script.write_text("#!/bin/sh\necho hi\n")
        script.chmod(0o755)
        (outputs / "note.txt").write_text("ECHO HI\n")
        cache_object = _helper_member_object(root, script)
        cache.copy_to_cache(script, cache_object, executable=False)
        assert stat.S_IMODE(cache_object.stat().st_mode) == 0o444

        result = runner.invoke(cli.cli, ["commit"])

        assert result.exit_code == 1, result.output
        assert _helper_reported(result.output) == {
            "Committed": ["demo/note"],
            "Failed": ["demo/script"],
        }, result.output
        refusal = (
            f"Stage 'demo/script': cannot commit output demo/script: Cache object {cache_object} "
            + f"is recorded non-executable, but {script} needs isexec=True. — skipping"
        )
        assert refusal in " ".join(result.output.split()), result.output
        assert not script.is_symlink()
        assert script.stat().st_ino != cache_object.stat().st_ino
        assert script.read_text() == "#!/bin/sh\necho hi\n"
        assert stat.S_IMODE(script.stat().st_mode) == 0o755
        assert stat.S_IMODE(cache_object.stat().st_mode) == 0o444
        assert _helper_lock_bytes(root, "script") is None
        assert _helper_lock_bytes(root, "note") is not None


_SUFFIXED_PIPELINE = """\
from pivot import Pipeline, StageParams, stage


class SuffixParams(StageParams):
    suffix: str = ""


@stage
def script(text: str, params: SuffixParams) -> str:
    return text + params.suffix


@stage
def note(text: str, params: SuffixParams) -> str:
    return text.upper() + params.suffix


with Pipeline("demo") as pipeline:
    script(pipeline.input("input.txt"), params=SuffixParams())
    note(pipeline.input("input.txt"), params=SuffixParams())
"""


def _helper_suffixed_outputs(root: pathlib.Path) -> None:
    """`_SUFFIXED_PIPELINE`, its input and both outputs on disk as a run with no params.yaml
    writes them, and no lock."""
    (root / "pipeline.py").write_text(_SUFFIXED_PIPELINE)
    raw = root / "data" / "raw" / "input.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("echo hi\n")
    outputs = root / "data" / "demo"
    outputs.mkdir(parents=True)
    (outputs / "script.txt").write_text("echo hi\n")
    (outputs / "note.txt").write_text("ECHO HI\n")


def _helper_invalid_params(root: pathlib.Path) -> None:
    """params.yaml gives demo/script a value its params class rejects."""
    (root / "params.yaml").write_text("demo/script:\n  suffix: 3\n")


def _helper_lock_path_a_directory(root: pathlib.Path) -> None:
    """demo/script's lock path is a directory, so its lock cannot be read."""
    (root / ".pivot" / "stages" / "demo" / "script.lock").mkdir(parents=True)


def _helper_kind(path: pathlib.Path) -> str:
    """What is at ``path``: "directory", "file" or "nothing"."""
    if path.is_dir():
        return "directory"
    return "file" if path.exists() else "nothing"


@pytest.mark.parametrize(
    ("make", "error", "script_lock"),
    [
        pytest.param(
            _helper_invalid_params,
            "Stage 'demo/script': Invalid params.yaml: field 'suffix' value 3 is invalid for "
            + "SuffixParams:",
            "nothing",
            id="params_do_not_validate",
        ),
        pytest.param(
            _helper_lock_path_a_directory,
            "Stage 'demo/script': Is a directory",
            "directory",
            id="lock_cannot_be_read",
        ),
    ],
)
def test_commit_fails_only_the_stage_a_run_fails_alone(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    make: Callable[[pathlib.Path], None],
    error: str,
    script_lock: str,
) -> None:
    """``make`` gives demo/script params that do not validate, or a lock that cannot be read,
    which a run fails that stage alone for. `pivot commit` fails demo/script, naming the error,
    still commits demo/note after it, reports both and exits 1, and leaves demo/script's lock
    path as ``make`` left it (``script_lock``): no lock is written, and a directory stays."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_suffixed_outputs(root)
        make(root)

        result = runner.invoke(cli.cli, ["commit"])

        assert result.exit_code == 1, result.output
        assert _helper_reported(result.output) == {
            "Committed": ["demo/note"],
            "Failed": ["demo/script"],
        }, result.output
        assert error in " ".join(result.output.split()), result.output
        assert _helper_kind(root / ".pivot" / "stages" / "demo" / "script.lock") == script_lock
        assert _helper_lock_bytes(root, "note") is not None


def _helper_errors(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if line.startswith("Error: ")]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any file mode")
@pytest.mark.parametrize(
    "args",
    [pytest.param(["commit"], id="bare"), pytest.param(["commit", "demo/script"], id="named")],
)
def test_commit_refuses_with_the_runs_line_where_the_state_database_cannot_be_written(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, args: list[str]
) -> None:
    """Both stages committed, then their input changed, and the state database's data file made
    read-only, as in a replica copied from another user: `pivot repro` refuses before any stage
    in one line, and `pivot commit`, bare or naming a stage, refuses with that line before it
    records any stage."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_suffixed_outputs(root)
        first = runner.invoke(cli.cli, ["commit"])
        assert first.exit_code == 0, first.output
        (root / "data" / "raw" / "input.txt").write_text("echo bye\n")
        locks = {stage: _helper_lock_bytes(root, stage) for stage in ("script", "note")}
        data = root / ".pivot" / "state.lmdb" / "data.mdb"
        data.chmod(0o444)
        try:
            ran = runner.invoke(cli.cli, ["repro"])
            committed = runner.invoke(cli.cli, args)
        finally:
            data.chmod(0o644)

        refused = _helper_errors(ran.stderr)
        assert (ran.exit_code, len(refused)) == (1, 1), ran.output
        assert "this user cannot open the state database to write" in refused[0], ran.output
        assert (committed.exit_code, _helper_errors(committed.stderr)) == (1, refused), (
            committed.output
        )
        assert _helper_reported(committed.output) == {}, committed.output
        assert {stage: _helper_lock_bytes(root, stage) for stage in locks} == locks


_GROW_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, incremental, stage


@stage
def grow(raw: str, previous: str) -> Annotated[str, incremental]:
    return previous + raw


with Pipeline("p") as pipeline:
    grow(pipeline.input("in.txt"), pipeline.previous())
"""
"""`p/grow` appends its input to the output it wrote last: an incremental file output."""


def _helper_grow_lock(root: pathlib.Path) -> pathlib.Path:
    return root / ".pivot" / "stages" / "p" / "grow.lock"


def _helper_restart_refused(
    runner: click.testing.CliRunner, root: pathlib.Path, *, no_commit_record: bool
) -> None:
    """Run `p/grow`, with ``no_commit_record`` run it again with `--no-commit` on a new input,
    then rewrite its lock as an older pivot writes it (the same entries at the top level, under
    schema 2), with this pivot's restart proof still beside it: each decision of `p/grow`
    refuses it."""
    (root / "pipeline.py").write_text(_GROW_PIPELINE)
    raw = root / "data" / "raw" / "in.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("a")
    first = runner.invoke(cli.cli, ["repro"])
    assert first.exit_code == 0, first.output
    if no_commit_record:
        raw.write_text("b")
        pending = runner.invoke(cli.cli, ["repro", "--no-commit"])
        assert pending.exit_code == 0, pending.output
    document = yaml.safe_load(_helper_grow_lock(root).read_text())
    document.update(document.pop("records", {}))
    document["schema_version"] = 2
    _helper_grow_lock(root).write_text(yaml.safe_dump(document, sort_keys=False))


@pytest.mark.parametrize("no_commit_record", [False, True], ids=["lock", "no-commit-record"])
def test_bare_commit_fails_a_stage_stage_decisions_names_cannot_run(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, no_commit_record: bool
) -> None:
    """An older pivot rewrote `p/grow`'s lock with this pivot's restart proof beside it, with or
    without a `--no-commit` run's record left for it: `stage_decisions` names it cannot_run. A
    bare `pivot commit` fails it with that decision's reason, exits 1 and leaves its lock and
    record as they were."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_restart_refused(runner, root, no_commit_record=no_commit_record)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        (decided,) = api.stage_decisions(pipeline)
        lock_before = _helper_grow_lock(root).read_bytes()

        result = runner.invoke(cli.cli, ["commit"])

        assert decided["outcome"] == "cannot_run", decided
        assert result.exit_code == 1, result.output
        assert _helper_reported(result.output) == {"Failed": ["p/grow"]}, result.output
        flat = " ".join(result.output.split())
        assert f"Stage 'p/grow': {' '.join(decided['reason'].split())}" in flat, result.output
        assert _helper_grow_lock(root).read_bytes() == lock_before
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert (db.get_no_commit_record("p/grow") is not None) == no_commit_record


def _helper_locks_a_file(root: pathlib.Path) -> None:
    """A regular file stands where the state directory's artifact-lock directory goes."""
    locks = root / ".pivot" / "locks"
    shutil.rmtree(locks, ignore_errors=True)
    locks.write_text("")


def _helper_script_output_lock_a_directory(root: pathlib.Path) -> None:
    """A directory stands where the artifact lock file of demo/script's output goes."""
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None, "the project defines a pipeline"
    outs = pipeline.get_stage("demo/script")["outs"]
    for request in artifact_lock.expand_lock_requests({}, outs, root):
        artifact_lock.lock_path(root / ".pivot" / "locks", request["key"]).mkdir(parents=True)


@pytest.mark.parametrize(
    ("make", "reported"),
    [
        pytest.param(
            _helper_locks_a_file,
            {"Failed": ["demo/script", "demo/note"]},
            id="lock_directory_a_file",
        ),
        pytest.param(
            _helper_script_output_lock_a_directory,
            {"Committed": ["demo/note"], "Failed": ["demo/script"]},
            id="lock_file_a_directory",
        ),
    ],
)
def test_bare_commit_fails_a_stage_whose_artifact_locks_cannot_be_taken(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    make: Callable[[pathlib.Path], None],
    reported: dict[str, list[str]],
) -> None:
    """Both stages committed, then demo/note's params changed, so a bare commit takes it again,
    and ``make`` leaves the artifact locks of demo/script, or of both stages, impossible to take:
    a run fails each such stage where it takes them, before its decision, and `stage_decisions`
    names it cannot_run with that error, demo/script though its lock is current. A bare
    `pivot commit` fails each with that same reason, commits the others, exits 1 and leaves
    demo/script's lock as it was."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_suffixed_outputs(root)
        first = runner.invoke(cli.cli, ["commit"])
        assert first.exit_code == 0, first.output
        (root / "params.yaml").write_text("demo/note:\n  suffix: '!'\n")
        script_lock = _helper_lock_bytes(root, "script")
        make(root)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        decided = {row["stage"]: row for row in api.stage_decisions(pipeline)}

        result = runner.invoke(cli.cli, ["commit"])

        failed = reported["Failed"]
        assert {name: decided[name]["outcome"] for name in failed} == dict.fromkeys(
            failed, "cannot_run"
        ), decided
        assert result.exit_code == 1, result.output
        assert _helper_reported(result.output) == reported, result.output
        flat = " ".join(result.output.split())
        for name in failed:
            line = f"Stage '{name}': {' '.join(decided[name]['reason'].split())}"
            assert line in flat, result.output
        assert _helper_lock_bytes(root, "script") == script_lock


def test_named_commit_still_commits_a_stage_whose_lock_an_older_pivot_rewrote(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot commit p/grow` names the stage, so it records the outputs on disk without asking
    the decision: the restart proof refuses nothing, and the lock it writes is this pivot's."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_restart_refused(runner, root, no_commit_record=False)

        result = runner.invoke(cli.cli, ["commit", "p/grow"])

        assert result.exit_code == 0, result.output
        assert _helper_reported(result.output) == {"Committed": ["p/grow"]}, result.output
        written = lock.StageLock("p/grow", _helper_grow_lock(root).parent.parent).read(foresee=None)
        assert written is not None
        assert "older_format" not in written, written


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


def _helper_filled_history(root: pathlib.Path, home: pathlib.Path) -> None:
    """demo/copy run `_RETENTION` times, over another input each time, with the run history
    kept to `_RETENTION` runs: the history is full."""
    (root / ".pivot" / "config.yaml").write_text(f"core:\n  run_history_retention: {_RETENTION}\n")
    (root / "pipeline.py").write_text(_ONE_INPUT_PIPELINE)
    raw = root / "data" / "raw" / "input.txt"
    raw.parent.mkdir(parents=True)
    for index in range(_RETENTION):
        raw.write_text(f"before {index}")
        filled = helpers.ok(helpers.run_pivot(root, home, "repro"))
        assert "1 ran, 0 cached" in filled, filled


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
    projects: helpers.SharedProjects,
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
        projects.isolated_project("filled-history", _helper_filled_history, root)
        raw = root / "data" / "raw" / "input.txt"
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
# Mapped stages: commit removes nothing
# =============================================================================


# p/count is mapped over p/plan's files, each instance writing data/p/count@<key>.yaml
_COUNTED = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": 1}


with Pipeline("p") as pipeline:
    count(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""

# p/count registered again under the same name with no map, reading p/plan's whole directory;
# p/look reads what p/count@a wrote and writes a directory, and p/use is mapped over its files
_LOOKED_OVER = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(files: dict[str, dict[str, int]]) -> dict[str, int]:
    return {"count": len(files)}


@stage
def look(
    seen: pathlib.Path,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"y.yaml": {"value": int(seen.exists())}}


@stage
def use(entry: dict[str, int]) -> dict[str, int]:
    return entry


with Pipeline("p") as pipeline:
    count(plan(pipeline.input("plan.yaml", t=dict[str, int])))
    use(pipeline.map(look(pipeline.input("seen", path="data/p/count@a.yaml", t=pathlib.Path))))
"""


def test_bare_commit_commits_a_mapped_stage_over_a_reader_of_an_old_instances_output(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """p/count was mapped over p/plan's files and is not now, so p/count@a is an instance a run
    removes before any stage. p/look reads p/count@a's output, which `pivot commit` leaves on
    disk, as it removes nothing: it commits p/count and p/look, then expands p/use, mapped over
    p/look's directory, as a run would, removing nothing either, and commits p/use@y."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_COUNTED)
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "plan.yaml").write_text("a: 1\n")
        (root / "data" / "p" / "plan").mkdir(parents=True)
        (root / "data" / "p" / "plan" / "a.yaml").write_text("value: 1\n")
        seen = root / "data" / "p" / "count@a.yaml"
        seen.write_text("count: 1\n")
        for target in ("p/plan", "p/count"):
            committed = runner.invoke(cli.cli, ["commit", target])
            assert committed.exit_code == 0, committed.output
        (root / "pipeline.py").write_text(_LOOKED_OVER)
        (root / "data" / "p" / "count.yaml").write_text("count: 1\n")
        (root / "data" / "p" / "look").mkdir()
        (root / "data" / "p" / "look" / "y.yaml").write_text("value: 1\n")
        (root / "data" / "p" / "use@y.yaml").write_text("value: 1\n")

        result = runner.invoke(cli.cli, ["commit"])
        locks = sorted(path.name for path in (root / ".pivot" / "stages" / "p").glob("*.lock"))
        kept = seen.is_file()

    assert result.exit_code == 0, result.output
    assert result.stdout == "Committed 3 stage(s):\n  p/count\n  p/look\n  p/use@y\n"
    assert locks == ["count.lock", "count@a.lock", "look.lock", "plan.lock", "use@y.lock"]
    assert kept, "commit removes no instance"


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
