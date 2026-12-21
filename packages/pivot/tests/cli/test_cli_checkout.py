from __future__ import annotations

import asyncio
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
from typing import TYPE_CHECKING

import click.testing
import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import cli, config, discovery, types
from pivot.cli import _checkout_restore
from pivot.cli import checkout as checkout_mod
from pivot.cli import helpers as cli_helpers
from pivot.storage import cache, lock, restore_record, store, track, workspace
from tests import deep_input_support, helpers, recursion_gc_cases, recursion_gc_support

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

_EMPTY_PIPELINE = (
    "from pivot.compose import Pipeline\n\nwith Pipeline('test') as pipeline:\n    pass\n"
)

# One stage `process` reading data/raw/input.txt, written to data/test/process.txt
_PROCESS_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def process(input_file: str) -> str:
    return "processed output"


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt"))
"""

# Stage with a cached data output and a metric output
_MIXED_PIPELINE = """\
from __future__ import annotations

from typing import Annotated, TypedDict

from pivot.compose import Pipeline, metric, stage


class MixedOutputs(TypedDict):
    output: str
    metrics: Annotated[dict[str, float], metric]


@stage
def mixed(input_file: str) -> MixedOutputs:
    return {"output": "cached output", "metrics": {"accuracy": 0.95}}


with Pipeline("test") as pipeline:
    mixed(pipeline.input("input.txt"))
"""

_TWO_OUTPUTS_PIPELINE = """\
from __future__ import annotations

from typing import TypedDict

from pivot.compose import Pipeline, stage


class TwoOutputs(TypedDict):
    output1: str
    output2: str


@stage
def two_stage(input_file: str) -> TwoOutputs:
    return {"output1": "output 1", "output2": "output 2"}


with Pipeline("test") as pipeline:
    two_stage(pipeline.input("input.txt"))
"""

_PROCESS_OUT = pathlib.Path("data", "test", "process.txt")


def _setup_test_project() -> pathlib.Path:
    """Set up minimal project structure for checkout tests.

    Note: .pivot and .git directories are created by isolated_pivot_dir,
    so this only creates an empty pipeline.py and the cache directory.
    """
    pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)
    cache_dir = pathlib.Path(".pivot") / "cache" / "files"
    cache_dir.mkdir(parents=True)
    return cache_dir


def _setup_stage_project(pipeline_code: str) -> None:
    pathlib.Path(".pivot/cache/files").mkdir(parents=True, exist_ok=True)
    raw = pathlib.Path("data", "raw")
    raw.mkdir(parents=True)
    (raw / "input.txt").write_text("data")
    pathlib.Path("pipeline.py").write_text(pipeline_code)


def _stage_lock_path(stage_name: str) -> pathlib.Path:
    return lock.get_stages_dir(pathlib.Path(".pivot")) / f"{stage_name}.lock"


# =============================================================================
# Help and Basic Tests
# =============================================================================


def test_checkout_help(runner: click.testing.CliRunner) -> None:
    """Checkout command should show help."""
    result = runner.invoke(cli.cli, ["checkout", "--help"])

    assert result.exit_code == 0
    assert "--checkout-mode" in result.output
    assert "--force" in result.output
    assert "symlink" in result.output
    assert "hardlink" in result.output
    assert "copy" in result.output


def test_checkout_accepts_all_flag(runner: click.testing.CliRunner) -> None:
    """Checkout should accept the --all flag."""
    result = runner.invoke(cli.cli, ["checkout", "--all", "--help"])
    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "--all" in result.output, "Checkout should show --all option in help"


# =============================================================================
# Tracked File Tests
# =============================================================================


def test_checkout_tracked_file(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """Checkout restores a .pvt tracked file from cache."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        # Create a file, save to cache, then track it
        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None

        # Create .pvt tracking file
        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        # Delete original file (save_to_cache replaced it with symlink/hardlink)
        data_file.unlink()
        assert not data_file.exists()

        # Checkout should restore it
        result = runner.invoke(cli.cli, ["checkout", "data.txt"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert data_file.read_text() == "tracked content"
        assert "Restored" in result.output


def test_checkout_accepts_pvt_file_path(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout accepts .pvt file paths and restores the corresponding data file."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        data_file.unlink()
        assert not data_file.exists()

        # Checkout using .pvt path should restore the data file
        result = runner.invoke(cli.cli, ["checkout", "data.txt.pvt"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert data_file.read_text() == "tracked content"
        assert "Restored" in result.output


def test_checkout_all_tracked_files(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout with no targets restores all tracked files."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        # Create and track two files
        for name in ["data1.txt", "data2.txt"]:
            path = pathlib.Path(name)
            path.write_text(f"content of {name}")
            output_hash = cache.save_to_cache(path, cache_dir)
            assert output_hash is not None
            pvt_data = track.PvtData(
                path=name, hash=output_hash["hash"], size=len(f"content of {name}")
            )
            track.write_pvt_file(pathlib.Path(f"{name}.pvt"), pvt_data)
            # Remove the symlink/hardlink
            path.unlink()

        # Checkout all
        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert pathlib.Path("data1.txt").read_text() == "content of data1.txt"
        assert pathlib.Path("data2.txt").read_text() == "content of data2.txt"


# =============================================================================
# Tracked Directory Tests
# =============================================================================


def test_checkout_tracked_directory(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout restores a tracked directory from cache."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        data_dir = pathlib.Path("images")
        data_dir.mkdir()
        (data_dir / "cat.jpg").write_bytes(b"cat image")
        (data_dir / "dog.jpg").write_bytes(b"dog image")

        # Track the directory (creates .pvt and caches content)
        result = runner.invoke(cli.cli, ["track", "images"])
        assert result.exit_code == 0, f"Track failed: {result.output}"

        shutil.rmtree(data_dir)
        assert not data_dir.exists()

        result = runner.invoke(cli.cli, ["checkout", "images"])

        assert result.exit_code == 0, f"Checkout failed: {result.output}"
        assert (data_dir / "cat.jpg").read_bytes() == b"cat image"
        assert (data_dir / "dog.jpg").read_bytes() == b"dog image"


def _helper_dir_set(root: pathlib.Path) -> set[str]:
    """Every directory under root (following root itself if it is a symlink, nothing below)."""
    return {
        str(pathlib.Path(dirpath, name).relative_to(root))
        for dirpath, dirnames, _ in os.walk(root)
        for name in dirnames
        if not pathlib.Path(dirpath, name).is_symlink()
    }


@pytest.mark.parametrize("mode", ["hardlink", "symlink", "copy"])
def test_checkout_tracked_directory_keeps_empty_dirs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mode: str
) -> None:
    """`pivot track` records a directory's empty directories and checkout recreates them."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()
        data_dir = pathlib.Path("images")
        (data_dir / "raw" / "unsorted").mkdir(parents=True)
        (data_dir / "cat.jpg").write_bytes(b"cat image")
        (data_dir / "empty").mkdir()
        expected_dirs = _helper_dir_set(data_dir)

        result = runner.invoke(cli.cli, ["track", "images"])
        assert result.exit_code == 0, f"Track failed: {result.output}"
        pvt_data = track.read_pvt_file(track.get_pvt_path(data_dir))
        assert pvt_data is not None
        record = track.pvt_to_hash_info(pvt_data)
        assert types.is_dir_hash(record)
        members = track.tracked_members(
            data_dir, pvt_data, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK
        )
        assert members["empty_dirs"] == ["empty", "raw/unsorted"]
        assert cache.cached_listing(cache_dir, record, published=None) == members

        shutil.rmtree(data_dir)
        result = runner.invoke(cli.cli, ["checkout", "--checkout-mode", mode, "images"])

        assert result.exit_code == 0, f"Checkout failed: {result.output}"
        assert _helper_dir_set(data_dir) == expected_dirs
        assert (
            cache.hash_directory(
                data_dir, cache_dir=cache_dir, view=workspace.DISK, published=None
            )["record"]
            == record
        )


_EMPTY_DIRS_PIPELINE = """\
from __future__ import annotations

import pathlib
import tempfile
from typing import Annotated, TypedDict

from pivot import loaders
from pivot.compose import Pipeline, stage


class Made(TypedDict):
    tree: pathlib.Path


@stage
def make() -> Made:
    tree = pathlib.Path(tempfile.mkdtemp(prefix="pivot-empty-dirs-"))
    (tree / "keep.txt").write_text("keep\\n")
    (tree / "bundle" / "classifier_source").mkdir(parents=True)
    (tree / "logs").mkdir()
    return {"tree": tree}


@stage
def pack(tree: pathlib.Path) -> Annotated[dict, loaders.JSON()]:
    return {
        "entries": sorted(
            str(p.relative_to(tree)) + ("/" if p.is_dir() else "") for p in tree.rglob("*")
        )
    }


with Pipeline("empty") as pipeline:
    made = make()
    pack(made.tree)
"""
_EMPTY_DIRS_TREE = pathlib.Path("data", "empty", "make", "tree.dat")
_EMPTY_DIRS_PACK = pathlib.Path("data", "empty", "pack.json")


@pytest.mark.parametrize("mode", ["hardlink", "symlink", "copy"])
def test_restored_directory_output_keeps_empty_dirs_for_its_consumer(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mode: str
) -> None:
    """A directory output restored from the cache, by `pivot checkout` or by a cached
    `pivot repro`, is the tree the stage built: a consumer that packs it produces the same
    bytes as it did from the freshly built tree."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_stage_project(_EMPTY_DIRS_PIPELINE)
        result = runner.invoke(cli.cli, ["config", "set", "cache.checkout_mode", mode])
        assert result.exit_code == 0, result.output
        result = runner.invoke(cli.cli, ["repro"])
        assert result.exit_code == 0, result.output
        fresh_dirs = _helper_dir_set(_EMPTY_DIRS_TREE)
        fresh_pack = _EMPTY_DIRS_PACK.read_text()
        assert fresh_dirs == {"bundle", "bundle/classifier_source", "logs"}
        assert "bundle/classifier_source/" in fresh_pack

        cache.remove_output(_EMPTY_DIRS_TREE)
        result = runner.invoke(cli.cli, ["checkout", str(_EMPTY_DIRS_TREE)])
        assert result.exit_code == 0, result.output
        assert _helper_dir_set(_EMPTY_DIRS_TREE) == fresh_dirs, "checkout"

        cache.remove_output(_EMPTY_DIRS_TREE)
        result = runner.invoke(cli.cli, ["repro"])
        assert result.exit_code == 0, result.output
        assert _helper_dir_set(_EMPTY_DIRS_TREE) == fresh_dirs, "cached repro"
        result = runner.invoke(cli.cli, ["run", "--force", "empty/pack"])
        assert result.exit_code == 0, result.output

        assert _EMPTY_DIRS_PACK.read_text() == fresh_pack
        result = runner.invoke(cli.cli, ["status"])
        assert result.exit_code == 0, result.output
        assert "2 stages: 2 cached, 0 stale" in result.output, result.output


def test_checkout_only_missing_restores_directory_with_missing_file(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--only-missing restores directory when files inside are missing (issue 274).

    Previously, --only-missing skipped directories entirely if they existed,
    even when files inside were missing. The fix allows directory restoration
    to proceed so missing files are restored.
    """
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        data_dir = pathlib.Path("images")
        data_dir.mkdir()
        (data_dir / "cat.jpg").write_bytes(b"cat image")
        (data_dir / "dog.jpg").write_bytes(b"dog image")

        result = runner.invoke(cli.cli, ["track", "images"])
        assert result.exit_code == 0, f"Track failed: {result.output}"

        # Delete one file, leaving directory partially populated
        (data_dir / "dog.jpg").unlink()
        assert (data_dir / "cat.jpg").exists(), "cat.jpg should still exist"
        assert not (data_dir / "dog.jpg").exists(), "dog.jpg should be missing"

        result = runner.invoke(cli.cli, ["checkout", "--only-missing", "images"])

        assert result.exit_code == 0, f"Checkout failed: {result.output}"
        assert (data_dir / "cat.jpg").read_bytes() == b"cat image"
        assert (data_dir / "dog.jpg").read_bytes() == b"dog image", (
            "Missing file should be restored"
        )
        assert "Restored" in result.output, "Should show restoration message"


def test_checkout_mode_collision_renders_tip_and_names_real_path(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A CacheModeCollisionError surfacing through `pivot checkout` must render its
    actionable suggestion (not a bare message) and name the real workspace path, not the
    restore's internal staging directory.
    """
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        data_dir = pathlib.Path("tools")
        data_dir.mkdir()
        script = data_dir / "run.sh"
        script.write_text("#!/bin/sh\necho hi\n")
        script.chmod(0o755)

        result = runner.invoke(cli.cli, ["track", "tools"])
        assert result.exit_code == 0, f"Track failed: {result.output}"

        pvt_data = track.read_pvt_file(pathlib.Path("tools.pvt"))
        assert pvt_data is not None
        cache_dir = pathlib.Path(".pivot") / "cache" / "files"
        members = track.tracked_members(
            data_dir, pvt_data, cache_dir, published=cache.Published(cache_dir), view=workspace.DISK
        )
        entry_hash = next(
            entry["hash"] for entry in members["files"] if entry["relpath"] == "run.sh"
        )

        # Simulate an object an older pivot (or `pivot pull`) cached non-executable.
        cache_path = cache.get_cache_path(cache_dir, entry_hash)
        cache_path.chmod(0o444)

        shutil.rmtree(data_dir)

        # --checkout-mode accepts a single mode with no fallback, so there is no COPY to
        # resolve the mismatch: the mode-collision error must surface.
        result = runner.invoke(cli.cli, ["checkout", "--checkout-mode", "hardlink", "tools"])

        assert result.exit_code != 0, result.output
        assert "Tip:" in result.output, (
            f"CacheModeCollisionError's suggestion must render: {result.output}"
        )
        assert ".pivot_restore_" not in result.output, (
            f"must not name the restore's internal staging path: {result.output}"
        )
        assert str(script) in result.output, (
            f"must name the real workspace path 'tools/run.sh': {result.output}"
        )


def test_checkout_replaces_file_with_directory(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout replaces a file with a directory when types mismatch."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        data_dir = pathlib.Path("images")
        data_dir.mkdir()
        (data_dir / "cat.jpg").write_bytes(b"cat image")
        (data_dir / "dog.jpg").write_bytes(b"dog image")

        result = runner.invoke(cli.cli, ["track", "images"])
        assert result.exit_code == 0, f"Track failed: {result.output}"

        # Replace directory with a file (simulates accidental overwrite)
        shutil.rmtree(data_dir)
        pathlib.Path("images").write_bytes(b"oops, this is a file now")
        assert pathlib.Path("images").is_file(), "images should be a file"

        result = runner.invoke(cli.cli, ["checkout", "--force", "images"])

        assert result.exit_code == 0, f"Checkout failed: {result.output}"
        assert data_dir.is_dir(), "images should be restored as directory"
        assert (data_dir / "cat.jpg").read_bytes() == b"cat image"
        assert (data_dir / "dog.jpg").read_bytes() == b"dog image"


# =============================================================================
# Stage Output Tests
# =============================================================================


def test_checkout_stage_output(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """Checkout restores a stage output from cache using lock file hash."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_stage_project(_PROCESS_PIPELINE)

        run_result = runner.invoke(cli.cli, ["repro"])
        assert run_result.exit_code == 0, f"Run failed: {run_result.output}"
        assert _PROCESS_OUT.exists()

        _PROCESS_OUT.unlink()

        result = runner.invoke(cli.cli, ["checkout", "test/process"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert _PROCESS_OUT.read_text() == "processed output"


def test_checkout_stage_output_by_path(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout restores a stage output when targeted by its workspace path."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_stage_project(_PROCESS_PIPELINE)

        run_result = runner.invoke(cli.cli, ["repro"])
        assert run_result.exit_code == 0, f"Run failed: {run_result.output}"

        _PROCESS_OUT.unlink()

        result = runner.invoke(cli.cli, ["checkout", str(_PROCESS_OUT)])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert _PROCESS_OUT.read_text() == "processed output"


# p/plan writes the directory data/p/plan; p/cut is mapped over it, one instance per file
_MAPPED_PLAN_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str) -> str:
    return entry + "!"


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()))
"""


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_checkout_expands_a_mapped_stage_over_a_directory_a_tracked_restore_lets_it_restore(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """data/p is this user's, with its owner write bit clear. The tracked data/p/raw.csv is
    missing, a dangling symlink in its place; p/plan's directory output data/p/plan is gone, its
    lock matching, and so are the outputs of p/cut's instances. An untargeted `pivot checkout`
    restores raw.csv before any stage output: a file restore that replaces an entry, so it makes
    data/p writable, and p/plan's restore can then make its directory there. Its expansion takes
    that bit (``Effects.writable`` of ``cli_helpers.restorable_tracked_files``), finds p/plan
    current, expands p/cut and restores each instance's output, as the run after it would: that
    run then has nothing to do, and `pivot status --json` gives each stage the run's outcome."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_MAPPED_PLAN_PIPELINE)
        folder = root / "data" / "p"
        folder.mkdir(parents=True)
        tracked = folder / "raw.csv"
        tracked.write_text("x,y\n1,2\n")
        result = runner.invoke(cli.cli, ["track", "data/p/raw.csv"])
        assert result.exit_code == 0, result.output
        result = runner.invoke(cli.cli, ["repro"])
        assert result.exit_code == 0, result.output
        instances = [folder / f"cut@{key}.txt" for key in ("a", "b")]
        assert [instance.read_text() for instance in instances] == ["a!", "b!"]
        tracked.unlink()
        tracked.symlink_to("gone.csv")
        shutil.rmtree(folder / "plan")
        for instance in instances:
            instance.unlink()
        folder.chmod(0o555)

        checked_out = runner.invoke(cli.cli, ["checkout"])
        restored = [path.is_file() for path in (tracked, *instances)]
        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])

    assert checked_out.exit_code == 0, checked_out.output
    assert restored == [True, True, True], checked_out.output
    assert ran.exit_code == 0, ran.output
    ran_outcomes = {
        stage: event["outcome"] for stage, event in helpers.completed_stages(ran.stdout).items()
    }
    assert ran_outcomes == dict.fromkeys(("p/plan", "p/cut@a", "p/cut@b"), "skip"), ran.stdout
    assert shown.exit_code == 0, shown.output
    shown_outcomes = {row["name"]: row["outcome"] for row in json.loads(shown.stdout)["stages"]}
    assert {stage: shown_outcomes.get(stage) for stage in ran_outcomes} == ran_outcomes


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_forced_checkout_expands_over_a_directory_a_tracked_replacement_makes_writable(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """data/p is this user's, with its owner write bit clear. The tracked data/p/raw.csv is
    present with other bytes than its record's; p/plan's directory output data/p/plan is gone,
    its lock matching, and so are the outputs of p/cut's instances. `pivot checkout --force`
    replaces raw.csv before any stage output: a file restore that replaces an entry, so it makes
    data/p writable, and p/plan's restore can then make its directory there. Its expansion
    foresees that replacement too (``cli_helpers.restorable_tracked_files`` with ``force``), takes
    its bit, finds p/plan current, expands p/cut and restores each instance's output, as the run
    after it would: that run then has nothing to do, and `pivot status --json` gives each stage
    the run's outcome."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_MAPPED_PLAN_PIPELINE)
        folder = root / "data" / "p"
        folder.mkdir(parents=True)
        tracked = folder / "raw.csv"
        tracked.write_text("x,y\n1,2\n")
        result = runner.invoke(cli.cli, ["track", "data/p/raw.csv"])
        assert result.exit_code == 0, result.output
        result = runner.invoke(cli.cli, ["repro"])
        assert result.exit_code == 0, result.output
        instances = [folder / f"cut@{key}.txt" for key in ("a", "b")]
        assert [instance.read_text() for instance in instances] == ["a!", "b!"]
        # A new file: the tracked one may be a hard link to its read-only cache object
        tracked.unlink()
        tracked.write_text("x,y\n3,4\n")
        shutil.rmtree(folder / "plan")
        for instance in instances:
            instance.unlink()
        folder.chmod(0o555)

        checked_out = runner.invoke(cli.cli, ["checkout", "--force"])
        restored = [tracked.read_text(), *(instance.is_file() for instance in instances)]
        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])

    assert checked_out.exit_code == 0, checked_out.output
    assert restored == ["x,y\n1,2\n", True, True], checked_out.output
    assert ran.exit_code == 0, ran.output
    ran_outcomes = {
        stage: event["outcome"] for stage, event in helpers.completed_stages(ran.stdout).items()
    }
    assert ran_outcomes == dict.fromkeys(("p/plan", "p/cut@a", "p/cut@b"), "skip"), ran.stdout
    assert shown.exit_code == 0, shown.output
    shown_outcomes = {row["name"]: row["outcome"] for row in json.loads(shown.stdout)["stages"]}
    assert {stage: shown_outcomes.get(stage) for stage in ran_outcomes} == ran_outcomes


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_forced_checkout_foresees_no_bit_for_a_tracked_file_its_checkout_leaves_in_place(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """data/p is this user's, with its owner write bit clear. The tracked data/p/raw.csv is a hard
    link of its cache object, its content unchanged since `pivot track`; p/plan's
    directory output data/p/plan is gone, its lock matching, and so are the outputs of p/cut's
    instances. `pivot checkout --force` replaces raw.csv with the default modes, HARDLINK first,
    whose checkout finds that hard link already in place and leaves it as it is, making nothing
    writable. The checkout's foresight (``cli_helpers.restorable_tracked_files``) reads the same
    test, so it foresees no bit and the stage outputs do not wait for the tracked restores. Its
    expansion (``cli_helpers.expand_mapped_stages``) then finds that p/plan's restore cannot make
    its directory in data/p, as the run after it finds, and expands p/cut to no instance, as that
    run does; the checkout fails on that restore."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_MAPPED_PLAN_PIPELINE)
        folder = root / "data" / "p"
        folder.mkdir(parents=True)
        tracked = folder / "raw.csv"
        tracked.write_text("x,y\n1,2\n")
        result = runner.invoke(cli.cli, ["track", "data/p/raw.csv"])
        assert result.exit_code == 0, result.output
        result = runner.invoke(cli.cli, ["repro"])
        assert result.exit_code == 0, result.output
        instances = [folder / f"cut@{key}.txt" for key in ("a", "b")]
        assert [instance.read_text() for instance in instances] == ["a!", "b!"]
        record = track.read_pvt_file(track.get_pvt_path(tracked))
        assert record is not None
        cache_path = cache.get_cache_path(config.get_cache_dir() / "files", record["hash"])
        tracked.unlink()
        os.link(cache_path, tracked)
        linked = tracked.stat()
        shutil.rmtree(folder / "plan")
        for instance in instances:
            instance.unlink()
        folder.chmod(0o555)
        foresight = mocker.spy(cli_helpers, "restorable_tracked_files")
        expansion = mocker.spy(cli_helpers, "expand_mapped_stages")

        checked_out = runner.invoke(cli.cli, ["checkout", "--force"])
        calls = (foresight.call_count, expansion.call_count)
        restorable = foresight.spy_return
        expanded = expansion.spy_return[0]["expanded"]
        kept = tracked.stat()
        mode = stat.S_IMODE(folder.stat().st_mode)
        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])

    assert calls == (1, 1), "the checkout foresees its tracked restores and expands once"
    assert restorable is not None
    removals = [write.path for write in restorable.writes if write.entry is None]
    assert (removals, restorable.writable) == ([], set())
    assert (kept.st_dev, kept.st_ino) == (linked.st_dev, linked.st_ino)
    assert mode == 0o555, "the checkout's restore of raw.csv made nothing writable"
    assert checked_out.exit_code == 1, checked_out.output
    assert "Permission denied" in checked_out.output
    reason = f"Permission denied: {folder}"
    assert ran.exit_code == 1, ran.output
    completed = helpers.completed_stages(ran.stdout)
    assert (completed["p/plan"]["status"], completed["p/plan"]["reason"]) == ("failed", reason)
    ran_instances = sorted(name for name in completed if name.startswith("p/cut@"))
    assert expanded.get("p/cut", []) == ran_instances == [], (expanded, ran.stdout)
    shown_rows = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}
    assert shown_rows["p/plan"]["reason"] == reason, shown_rows["p/plan"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_checkout_foresees_a_tracked_restore_through_the_bit_one_started_before_it_sets(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """data/p is this user's, with its owner write bit clear. Two tracked paths are missing
    there, in the order an untargeted checkout starts their restores: data/p/raw.csv, a dangling
    symlink in its place, whose restore replaces that entry and so makes data/p writable; then
    the directory data/p/images, whose whole tree the cache holds, which a SYMLINK-first restore
    links as it is by a symlink it makes in data/p, a write only that bit allows. The checkout's
    foresight (``cli_helpers.restorable_tracked_files``) foresees the second restore after the
    first, through one ``cache.ForeseenRestores``: images is linked as the cache's tree, as the
    checkout's expansion then counts it, and data/p is the directory the restores make
    writable."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        folder = root / "data" / "p"
        images = folder / "images"
        images.mkdir(parents=True)
        (images / "a.png").write_bytes(b"png bytes")
        raw = folder / "raw.csv"
        raw.write_text("x,y\n1,2\n")
        for name in ("data/p/raw.csv", "data/p/images"):
            result = runner.invoke(cli.cli, ["track", name])
            assert result.exit_code == 0, result.output
        helpers.cache_whole_tree(root, images)
        tracked = dict[str, track.PvtData]()
        for path in (raw, images):
            record = track.read_pvt_file(track.get_pvt_path(path))
            assert record is not None
            tracked[str(path)] = record
        raw.unlink()
        raw.symlink_to("gone.csv")
        shutil.rmtree(images)
        folder.chmod(0o555)
        files = config.get_cache_dir() / "files"
        raw_object = cache.get_cache_path(files, tracked[str(raw)]["hash"]).resolve()
        tree = cache.tree_path(files, tracked[str(images)]["hash"]).resolve()
        try:
            restorable = cli_helpers.restorable_tracked_files(
                files,
                tracked,
                checkout_modes=[cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY],
                view=workspace.DISK,
            )
        finally:
            folder.chmod(0o755)

    assert restorable is not None
    restored = [
        (write.path, write.entry)
        for write in restorable.writes
        if isinstance(write.entry, restore_record.Restored)
    ]
    assert [(path, tuple(entry.links())) for path, entry in restored] == [
        (raw, (("", raw_object),)),
        (images, (("", tree),)),
    ]
    assert restorable.writable == {folder}


def test_checkout_without_a_pipeline_restores_tracked_files_without_foreseeing_them(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """A project with no pipeline has no stage output to wait for the tracked restores, so an
    untargeted `pivot checkout` foresees none of them (``cli_helpers.restorable_tracked_files``),
    and it still restores the missing tracked file."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        data = root / "data.txt"
        data.write_text("tracked content")
        result = runner.invoke(cli.cli, ["track", "data.txt"])
        assert result.exit_code == 0, result.output
        data.unlink()
        foresight = mocker.spy(cli_helpers, "restorable_tracked_files")

        checked_out = runner.invoke(cli.cli, ["checkout"])
        restored = data.read_text()

    assert checked_out.exit_code == 0, checked_out.output
    assert restored == "tracked content"
    assert foresight.call_count == 0


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
@pytest.mark.parametrize(
    ("mode", "in_order"),
    [
        pytest.param(0o555, True, id="a-tracked-restore-sets-a-bit"),
        pytest.param(0o755, False, id="no-bit"),
    ],
)
def test_checkout_restores_stage_outputs_after_the_tracked_paths_only_where_they_set_a_bit(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    mode: int,
    in_order: bool,
) -> None:
    """data/p holds p/make's output data/p/make.txt, committed (`pivot commit`, which runs
    nothing) and now gone, and the tracked data/p/raw.csv, missing with a dangling symlink in its
    place. An untargeted `pivot checkout` restores both. Where data/p is this user's with its
    owner write bit clear, raw.csv's restore replaces that symlink and so makes data/p writable,
    which make.txt's restore needs: the checkout foresees that bit
    (``cli_helpers.restorable_tracked_files``) and restores the stage outputs only once the
    tracked paths are back (``_checkout_restore.restore_groups``' ``in_order``). Where data/p is
    writable no tracked restore sets a bit, so both groups run at once. Which of two groups run at
    once reaches data/p first is a matter of timing, so the test reads the order the checkout asks
    for rather than which restores land."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(helpers.MAKE_USE_PIPELINE)
        for relative, text in (
            ("data/raw/in.txt", "text"),
            ("data/p/make.txt", "TEXT"),
            ("data/p/use.txt", "TEXT!"),
        ):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(text)
        result = runner.invoke(cli.cli, ["commit"])
        assert result.exit_code == 0, result.output
        folder = root / "data" / "p"
        raw = folder / "raw.csv"
        raw.write_text("x,y\n1,2\n")
        result = runner.invoke(cli.cli, ["track", "data/p/raw.csv"])
        assert result.exit_code == 0, result.output
        raw.unlink()
        raw.symlink_to("gone.csv")
        (folder / "make.txt").unlink()
        folder.chmod(mode)
        groups = mocker.spy(_checkout_restore, "restore_groups")

        checked_out = runner.invoke(cli.cli, ["checkout"])
        restored = [path.is_file() for path in (raw, folder / "make.txt")]

    assert groups.call_count == 1
    assert groups.call_args.kwargs["in_order"] is in_order
    assert checked_out.exit_code == 0, checked_out.output
    assert restored == [True, True]


# =============================================================================
# Checkout Mode Tests
# =============================================================================


def test_checkout_mode_symlink(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """--checkout-mode symlink creates symlinks."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None and "hash" in output_hash

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)
        data_file.unlink()

        result = runner.invoke(cli.cli, ["checkout", "--checkout-mode", "symlink", "data.txt"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert data_file.exists()
        assert data_file.is_symlink(), "Should be symlink with symlink mode"


def test_checkout_mode_copy(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """--checkout-mode copy creates independent copies."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None and "hash" in output_hash

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)
        data_file.unlink()

        result = runner.invoke(cli.cli, ["checkout", "--checkout-mode", "copy", "data.txt"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert data_file.exists()
        assert not data_file.is_symlink(), "Should not be symlink with copy mode"


# =============================================================================
# Skip and Force Tests
# =============================================================================


def test_checkout_skips_existing_file_with_matching_hash(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout silently skips existing files whose content matches the expected hash."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None and "hash" in output_hash

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        # File exists with correct content — should skip, not error
        result = runner.invoke(cli.cli, ["checkout", "data.txt"])

        assert result.exit_code == 0, f"Should skip matching file: {result.output}"
        assert "Skipped" in result.output


def test_checkout_errors_on_existing_file_with_different_content(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout errors when existing file has different content than expected hash."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("original content")
        output_hash = cache.save_to_cache(
            data_file, cache_dir, checkout_mode=cache.CheckoutMode.COPY
        )
        assert output_hash is not None and "hash" in output_hash

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=16)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        # Modify file so content no longer matches
        data_file.write_text("modified content")

        result = runner.invoke(cli.cli, ["checkout", "data.txt"])

        assert result.exit_code == 1
        assert "already exists" in result.output
        assert "--force" in result.output
        assert "--only-missing" in result.output
        assert data_file.read_text() == "modified content", "Local edit must not be clobbered"


def test_checkout_only_missing_skips_existing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--only-missing skips existing files and shows 'Skipped' message."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None and "hash" in output_hash

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        # File exists, --only-missing should skip it
        result = runner.invoke(cli.cli, ["checkout", "--only-missing", "data.txt"])

        assert result.exit_code == 0, result.output
        assert "Skipped" in result.output


def test_checkout_force_overwrites(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """--force replaces existing files."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("original content")
        # Use copy mode so we can modify the file
        output_hash = cache.save_to_cache(
            data_file, cache_dir, checkout_mode=cache.CheckoutMode.COPY
        )
        assert output_hash is not None and "hash" in output_hash

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=16)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        # Modify file locally (possible since it's a copy)
        data_file.write_text("modified content")

        # Force checkout should restore original
        result = runner.invoke(cli.cli, ["checkout", "--force", "data.txt"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert "Restored" in result.output
        assert data_file.read_text() == "original content"


_TOOL_CONTENT = "#!/bin/sh\necho hi\n"


def _helper_track_executable_file(runner: click.testing.CliRunner) -> pathlib.Path:
    """Track tool.sh, written executable, with the real `pivot track`; return its path."""
    _setup_test_project()
    tool = pathlib.Path("tool.sh")
    tool.write_text(_TOOL_CONTENT)
    tool.chmod(0o755)
    tracked = runner.invoke(cli.cli, ["track", str(tool)])
    assert tracked.exit_code == 0, tracked.output
    return tool


def _helper_commit_executable_output(runner: click.testing.CliRunner) -> pathlib.Path:
    """Write stage test/process's single-file output executable, commit it as a run does
    (``helpers.commit_output``) and write a lock recording it, without running the stage;
    return its path relative to the project root."""
    _setup_stage_project(_PROCESS_PIPELINE)
    root = pathlib.Path.cwd()
    pipeline = discovery.discover_pipeline(project_root=root)
    assert pipeline is not None
    ref = pipeline.get_stage("test/process")["outs"][0]
    workspace = store.WorkspaceStore(
        project_root=root,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
        cache_dir=root / ".pivot" / "cache" / "files",
    )
    output = workspace.prepare_output(ref)
    output.write_text(_TOOL_CONTENT)
    output.chmod(0o755)
    record = helpers.commit_output(workspace, ref, output)
    lock.StageLock("test/process", lock.get_stages_dir(root / ".pivot")).write(
        types.LockData(
            code_manifest={}, params={}, dep_hashes={}, output_hashes={ref.identity: record}
        )
    )
    return output.relative_to(root)


@pytest.mark.parametrize(
    "record_executable",
    [
        pytest.param(_helper_track_executable_file, id="tracked-file"),
        pytest.param(_helper_commit_executable_output, id="stage-output"),
    ],
)
@pytest.mark.parametrize(
    ("flags", "exit_code", "shown", "executable_after"),
    [
        pytest.param((), 1, "executable bit", False, id="default-refuses"),
        pytest.param(("--force",), 0, "Restored", True, id="force-restores-the-recorded-bit"),
        pytest.param(("--only-missing",), 0, "Skipped", False, id="only-missing-skips"),
    ],
)
def test_checkout_of_a_file_whose_bit_differs(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    record_executable: Callable[[click.testing.CliRunner], pathlib.Path],
    flags: tuple[str, ...],
    exit_code: int,
    shown: str,
    executable_after: bool,
) -> None:
    """A tracked file or a stage output recorded executable, on disk with those bytes but
    without its owner execute bit: the default refuses, naming the executable bit rather than
    different content, and leaves the file as it is; --force restores the recorded bit;
    --only-missing skips the file."""
    with isolated_pivot_dir(runner, tmp_path):
        path = record_executable(runner)
        path.unlink()
        path.write_text(_TOOL_CONTENT)
        path.chmod(0o644)

        result = runner.invoke(cli.cli, ["checkout", *flags, str(path)])

        assert result.exit_code == exit_code, result.output
        assert shown in result.output
        assert "different content" not in result.output
        assert path.read_text() == _TOOL_CONTENT
        assert bool(path.stat().st_mode & stat.S_IXUSR) is executable_after


@pytest.mark.parametrize("refused", [False, True], ids=["links_allowed", "links_refused"])
def test_checkout_force_reads_a_whole_tree_where_the_restore_starts_from_it(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    refused: bool,
) -> None:
    """`checkout --force images`: images is a tracked directory, on disk, whose whole tree the
    cache holds, complete and marked, and whose member b.txt's object is gone, with SYMLINK,
    HARDLINK and COPY the checkout modes. With links into the cache allowed the restore links
    the tree as it is: images is restored as a link to it. With the cache's register on a
    read-only mount (``helpers.register_on_a_read_only_mount``) the restore links nothing and
    copies each file, which needs b.txt's object: checkout names that object as missing and
    leaves images as it was. pivot 0.10.4 read the tree as complete there too, and reported only
    that files of images are missing."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _setup_test_project()
        (cwd / ".pivot" / "config.yaml").write_text(
            "cache:\n  checkout_mode: [symlink, hardlink, copy]\n"
        )
        images = cwd / "images"
        images.mkdir()
        (images / "a.txt").write_text("a")
        (images / "b.txt").write_text("b")
        tracking = runner.invoke(cli.cli, ["track", "images"])
        assert tracking.exit_code == 0, tracking.output
        b_hash = helpers.cache_whole_tree_lacking(cwd, images, "b.txt")
        if refused:
            helpers.register_on_a_read_only_mount(monkeypatch, cwd / ".pivot" / "cache")
        before = sorted(path.relative_to(cwd).as_posix() for path in images.rglob("*"))

        result = runner.invoke(cli.cli, ["checkout", "--force", "images"])

        if refused:
            assert result.exit_code == 1, result.output
            assert (
                f"Cannot overwrite 'images': cache object missing: {b_hash}. The workspace "
                + "output was not changed."
            ) in result.output
            assert sorted(path.relative_to(cwd).as_posix() for path in images.rglob("*")) == before
        else:
            assert result.exit_code == 0, result.output
            assert "Restored 2 file(s)" in result.output
            record = track.read_pvt_file(track.get_pvt_path(images))
            assert record is not None
            tree = cache.tree_path(cwd / ".pivot" / "cache" / "files", record["hash"])
            assert images.resolve() == tree.resolve()


# =============================================================================
# Error Handling and UX Tests
# =============================================================================


def test_checkout_cache_miss_suggests_pull(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Missing cache entry error suggests 'pivot pull'."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        # Create pvt file pointing to non-existent cache entry
        pvt_data = track.PvtData(path="data.txt", hash="deadbeef12345678", size=100)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        result = runner.invoke(cli.cli, ["checkout", "data.txt"])

        assert result.exit_code != 0
        assert "pivot pull" in result.output


def test_checkout_unknown_target_suggests_list_and_track(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Unknown target suggests 'pivot list' and 'pivot track'."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        result = runner.invoke(cli.cli, ["checkout", "unknown_file.txt"])

        assert result.exit_code != 0
        assert "pivot list" in result.output
        assert "pivot track" in result.output


def test_checkout_uncached_output_suggests_run_or_pull(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Uncached stage output suggests 'pivot repro' (or pull) as remediation."""
    with isolated_pivot_dir(runner, tmp_path):
        # Create pipeline but don't run it (so no cached output)
        _setup_stage_project(_PROCESS_PIPELINE)

        result = runner.invoke(cli.cli, ["checkout", "test/process"])

        assert result.exit_code != 0
        assert "pivot repro" in result.output or "pivot pull" in result.output, result.output


def test_checkout_path_traversal_rejected(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout rejects paths with traversal components."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        result = runner.invoke(cli.cli, ["checkout", "../outside.txt"])

        assert result.exit_code != 0
        assert "traversal" in result.output.lower()


def test_checkout_no_targets_no_files_shows_nothing_restored(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout with nothing to restore completes without error."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        # No tracked files, no stages - should complete successfully
        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, result.output


# =============================================================================
# Partial Success and Parallel Checkout Tests
# =============================================================================


def test_checkout_partial_success_some_missing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout continues with partial success, reports cache misses at end."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        # Create first file - will be in cache
        data1 = pathlib.Path("data1.txt")
        data1.write_text("content1")
        output_hash1 = cache.save_to_cache(data1, cache_dir)
        assert output_hash1 is not None
        pvt_data1 = track.PvtData(path="data1.txt", hash=output_hash1["hash"], size=8)
        track.write_pvt_file(pathlib.Path("data1.txt.pvt"), pvt_data1)
        data1.unlink()

        # Create second file - will NOT be in cache (fake hash)
        pvt_data2 = track.PvtData(path="data2.txt", hash="deadbeef12345678", size=100)
        track.write_pvt_file(pathlib.Path("data2.txt.pvt"), pvt_data2)

        # Checkout all (no targets) should restore data1, fail on data2
        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, (
            f"Expected exit code 1, got {result.exit_code}: {result.output}"
        )
        assert data1.read_text() == "content1"
        # Summary should indicate both success and failure
        assert "Restored 1 file(s)" in result.output
        assert "Missing 1 file(s)" in result.output
        assert "pivot pull" in result.output


def test_checkout_duplicate_targets_deduplicated(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """data.txt and data.txt.pvt resolve to same file, only restored once."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None
        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)
        data_file.unlink()

        # Checkout both data.txt and data.txt.pvt (duplicate targets)
        result = runner.invoke(cli.cli, ["checkout", "data.txt", "data.txt.pvt"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert data_file.read_text() == "tracked content"
        # Only one "Restored" message
        assert result.output.count("Restored") == 1


def test_checkout_quiet_with_failures_shows_summary(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--quiet still shows failure summary when cache misses occur."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        pvt_data = track.PvtData(path="data.txt", hash="deadbeef12345678", size=100)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        result = runner.invoke(cli.cli, ["--quiet", "checkout"])

        assert result.exit_code == 1
        # Failure summary still shown even with --quiet
        assert "Missing 1 file(s)" in result.output
        assert "pivot pull" in result.output


def test_checkout_multiple_matching_files_skipped(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Multiple existing files with matching hashes are silently skipped."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        # Create and track two files that already exist with correct content
        for name in ["data1.txt", "data2.txt"]:
            path = pathlib.Path(name)
            path.write_text(f"content of {name}")
            output_hash = cache.save_to_cache(path, cache_dir)
            assert output_hash is not None
            pvt_data = track.PvtData(
                path=name, hash=output_hash["hash"], size=len(f"content of {name}")
            )
            track.write_pvt_file(pathlib.Path(f"{name}.pvt"), pvt_data)

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, f"Should skip matching files: {result.output}"
        assert "Skipped 2 file(s)" in result.output


def test_checkout_multiple_modified_files_errors_aggregated(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Multiple existing files with different content produce aggregated errors."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        for name in ["data1.txt", "data2.txt"]:
            path = pathlib.Path(name)
            path.write_text(f"content of {name}")
            output_hash = cache.save_to_cache(
                path, cache_dir, checkout_mode=cache.CheckoutMode.COPY
            )
            assert output_hash is not None
            pvt_data = track.PvtData(
                path=name, hash=output_hash["hash"], size=len(f"content of {name}")
            )
            track.write_pvt_file(pathlib.Path(f"{name}.pvt"), pvt_data)
            # Modify files so content no longer matches
            path.write_text(f"modified {name}")

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1
        assert "data1.txt" in result.output
        assert "data2.txt" in result.output
        assert "already exists" in result.output


def test_checkout_shows_aggregate_counts(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout shows aggregate counts, not interleaved file names."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = _setup_test_project()

        for i in range(1, 4):
            name = f"data{i}.txt"
            path = pathlib.Path(name)
            path.write_text(f"content{i}")
            output_hash = cache.save_to_cache(path, cache_dir)
            assert output_hash is not None
            pvt_data = track.PvtData(path=name, hash=output_hash["hash"], size=8)
            track.write_pvt_file(pathlib.Path(f"{name}.pvt"), pvt_data)
            path.unlink()

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        # Should show count, not individual file names
        assert "Restored 3 file(s)" in result.output
        assert "Restored: data" not in result.output


# =============================================================================
# Non-Cached Output (Metric) Checkout Tests
# =============================================================================


def test_checkout_restores_only_cached_outputs_not_metrics(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout restores data outputs but skips metric outputs.

    Metric outputs are not cached — they're git-tracked and not Pivot's
    responsibility to restore.
    """
    with isolated_pivot_dir(runner, tmp_path):
        _setup_stage_project(_MIXED_PIPELINE)

        run_result = runner.invoke(cli.cli, ["repro"])
        assert run_result.exit_code == 0, f"Repro failed: {run_result.output}"
        data_out = pathlib.Path("data", "test", "mixed", "output.txt")
        metric_out = pathlib.Path("metrics", "test", "mixed", "metrics.yaml")
        assert data_out.exists(), "Data output should exist after repro"
        assert metric_out.exists(), "Metric output should exist after repro"

        data_out.unlink()
        metric_out.unlink()

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, f"Checkout failed: {result.output}"
        assert data_out.read_text() == "cached output", (
            "Cached data output should be restored by checkout"
        )
        assert not metric_out.exists(), "Non-cached metric output should NOT be restored"


# =============================================================================
# No-Pipeline Checkout Tests
# =============================================================================


def test_checkout_pvt_without_pipeline(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout restores .pvt tracked files even without pipeline."""
    with isolated_pivot_dir(runner, tmp_path):
        # Set up cache directory but NO pipeline file
        cache_dir = pathlib.Path(".pivot") / "cache" / "files"
        cache_dir.mkdir(parents=True)

        data_file = pathlib.Path("data.txt")
        data_file.write_text("tracked content")
        output_hash = cache.save_to_cache(data_file, cache_dir)
        assert output_hash is not None

        pvt_data = track.PvtData(path="data.txt", hash=output_hash["hash"], size=15)
        track.write_pvt_file(pathlib.Path("data.txt.pvt"), pvt_data)

        data_file.unlink()
        assert not data_file.exists()

        result = runner.invoke(cli.cli, ["checkout", "data.txt"])

        assert result.exit_code == 0, f"Failed: {result.output}"
        assert data_file.read_text() == "tracked content"
        assert "Restored" in result.output
        assert "no pipeline" not in result.output.lower()


def test_a_second_checkout_in_one_process_warns_again_about_an_unreadable_pvt_once_it_changes(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot checkout` commands run in one process, as an embedder or a test does: the first
    says once that it skips `junk.pvt`, a second says nothing more while the file is unchanged on
    disk, and a third, once it changed, says it again."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot", "cache", "files").mkdir(parents=True)
        junk = pathlib.Path("junk.pvt")
        junk.write_text("not a pvt\n")
        os.utime(junk, ns=(1_000_000_000, 1_000_000_000))

        outputs = [runner.invoke(cli.cli, ["checkout"]).output for _ in range(2)]
        os.utime(junk, ns=(2_000_000_000, 2_000_000_000))
        outputs.append(runner.invoke(cli.cli, ["checkout"]).output)

    skipped = [
        [line for line in out.splitlines() if "Skipping" in line and "junk.pvt" in line]
        for out in outputs
    ]
    assert [len(lines) for lines in skipped] == [1, 0, 1], outputs


def test_checkout_all_without_pipeline(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Checkout all restores .pvt files and silently skips stage outputs without pipeline."""
    with isolated_pivot_dir(runner, tmp_path):
        cache_dir = pathlib.Path(".pivot") / "cache" / "files"
        cache_dir.mkdir(parents=True)

        for name in ["data1.txt", "data2.txt"]:
            path = pathlib.Path(name)
            path.write_text(f"content of {name}")
            output_hash = cache.save_to_cache(path, cache_dir)
            assert output_hash is not None
            pvt_data = track.PvtData(
                path=name, hash=output_hash["hash"], size=len(f"content of {name}")
            )
            track.write_pvt_file(pathlib.Path(f"{name}.pvt"), pvt_data)
            path.unlink()

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, f"Checkout failed: {result.output}"
        assert pathlib.Path("data1.txt").read_text() == "content of data1.txt"
        assert pathlib.Path("data2.txt").read_text() == "content of data2.txt"
        assert "no pipeline" not in result.output.lower()


# =============================================================================
# Null/Empty Hash Handling Tests
# =============================================================================


@pytest.mark.parametrize(
    "bad_hash",
    [
        pytest.param(None, id="null"),
        pytest.param("", id="empty"),
    ],
)
def test_checkout_rejects_lock_with_invalid_hash(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bad_hash: str | None,
) -> None:
    """Lock files with null/empty hashes are rejected at deserialization boundary.

    is_lock_data() rejects the entire lock file, so checkout treats the stage
    as having no lock data.
    """
    with isolated_pivot_dir(runner, tmp_path):
        _setup_stage_project(_PROCESS_PIPELINE)

        run_result = runner.invoke(cli.cli, ["repro"])
        assert run_result.exit_code == 0, f"Run failed: {run_result.output}"

        lock_path = _stage_lock_path("test/process")
        assert lock_path.exists(), f"Lock file not found at {lock_path}"

        lock_yaml = yaml.safe_load(lock_path.read_text())
        lock_yaml["outs"][0]["hash"] = bad_hash
        lock_path.write_text(yaml.dump(lock_yaml))

        _PROCESS_OUT.unlink()

        result = runner.invoke(cli.cli, ["checkout", "test/process"])

        assert result.exit_code != 0, "Corrupted lock file should cause checkout to fail"
        assert "pivot repro test/process" in result.output
        assert not _PROCESS_OUT.exists()


def test_checkout_rejects_entire_lock_when_any_hash_invalid(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A single null hash invalidates the entire lock file — no partial trust."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_stage_project(_TWO_OUTPUTS_PIPELINE)

        run_result = runner.invoke(cli.cli, ["repro"])
        assert run_result.exit_code == 0, f"Run failed: {run_result.output}"

        lock_path = _stage_lock_path("test/two_stage")
        lock_yaml = yaml.safe_load(lock_path.read_text())
        assert len(lock_yaml["outs"]) == 2
        lock_yaml["outs"][1]["hash"] = None
        lock_path.write_text(yaml.dump(lock_yaml))

        out_dir = pathlib.Path("data", "test", "two_stage")
        (out_dir / "output1.txt").unlink()
        (out_dir / "output2.txt").unlink()

        result = runner.invoke(cli.cli, ["checkout", "test/two_stage:output1"])

        assert result.exit_code != 0, (
            "Valid output should also fail — lock file is rejected entirely"
        )
        assert "pivot repro test/two_stage" in result.output
        assert not (out_dir / "output1.txt").exists()
        assert not (out_dir / "output2.txt").exists()


def test_verbose_traceback_on_unhandled_error(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verbose mode logs full traceback for unhandled exceptions at DEBUG level."""
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()

        def _raise_on_discover(_root: pathlib.Path, **_kwargs: object) -> dict[str, track.PvtData]:
            raise RuntimeError("boom")

        monkeypatch.setattr(track, "discover_pvt_files", _raise_on_discover)

        result = runner.invoke(cli.cli, ["--verbose", "checkout"])

        assert result.exit_code != 0
        assert "RuntimeError" in result.output, "Should show exception repr"
        assert "boom" in result.output, "Should show exception message"
        assert "Traceback" in result.output, "Should include traceback with --verbose"


@pytest.mark.parametrize("targets", [(), ("data/b/tree",)], ids=["all", "target"])
def test_checkout_refuses_stage_output_with_tracked_child(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, targets: tuple[str, ...]
) -> None:
    """A forced checkout refuses to replace a stage output that holds a tracked file."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        output_path = root / "data" / "b" / "tree"
        tracked_path = output_path / "saved.txt"
        tracked_path.parent.mkdir(parents=True)
        tracked_path.write_text("user input")
        sidecar_path = track.get_pvt_path(tracked_path)
        track.write_pvt_file(
            sidecar_path,
            track.PvtData(path="saved.txt", hash="abc1230000000000", size=10),
        )

        with pytest.raises(click.ClickException, match="user-owned"):
            asyncio.run(
                checkout_mod._checkout_main_async(
                    targets,
                    {},
                    {
                        str(output_path): _checkout_restore.Expected(
                            types.DirHash(hash="abc1230000000000", size=0, nfiles=0)
                        )
                    },
                    root / ".pivot" / "cache" / "files",
                    [cache.CheckoutMode.COPY],
                    _checkout_restore.CheckoutBehavior.FORCE,
                    state_dir=root / ".pivot",
                )
            )

        assert tracked_path.read_text() == "user input"
        assert sidecar_path.exists()


def test_checkout_only_missing_deep_directory_refuses_by_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()
        data_dir = pathlib.Path("images")
        data_dir.mkdir()
        (data_dir / "cat.jpg").write_bytes(b"cat image")
        (data_dir / "dog.jpg").write_bytes(b"dog image")
        tracked = runner.invoke(cli.cli, ["--quiet", "track", "images"])
        assert tracked.exit_code == 0, tracked.output
        pvt = pathlib.Path("images.pvt")
        pvt_listing = pathlib.Path("images.pvt.listing")
        pvt_bytes = pvt.read_bytes()
        listing_bytes = pvt_listing.read_bytes()
        (data_dir / "dog.jpg").unlink()
        extra = data_dir / "untracked"
        with recursion_gc_cases._helper_storage_directory(extra, 1200) as leaf:
            result = runner.invoke(cli.cli, ["--quiet", "checkout", "--only-missing", "images"])
            deep_input_support.assert_cli_refusal(
                result, f"Directory '{data_dir.resolve()}' is nested too deep to scan"
            )
            assert (data_dir / "cat.jpg").read_bytes() == b"cat image"
            assert not (data_dir / "dog.jpg").exists()
            assert leaf.read_bytes() == b"keep"
            assert pvt.read_bytes() == pvt_bytes
            assert pvt_listing.read_bytes() == listing_bytes


def test_checkout_only_missing_stack_allowed_directory_keeps_local_changes_refusal(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        _setup_test_project()
        data_dir = pathlib.Path("images")
        data_dir.mkdir()
        (data_dir / "cat.jpg").write_bytes(b"cat image")
        tracked = runner.invoke(cli.cli, ["--quiet", "track", "images"])
        assert tracked.exit_code == 0, tracked.output
        depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 60
        extra = data_dir / "untracked"
        with recursion_gc_cases._helper_storage_directory(extra, depth) as leaf:
            result = runner.invoke(cli.cli, ["--quiet", "checkout", "--only-missing", "images"])
            assert result.exit_code == 1, result.output
            assert "untracked" in result.output and "leaf.txt" in result.output
            deep_input_support.assert_no_generic_report(result.output)
            assert leaf.read_bytes() == b"keep"


def _helper_git_status(root: pathlib.Path) -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def _helper_setup_deep_pvt_project(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[pathlib.Path, bytes]:
    monkeypatch.setattr(track, "_Loader", yaml.SafeLoader)
    _setup_stage_project(_PROCESS_PIPELINE)
    pvt = pathlib.Path("data", "raw", "x.csv.pvt")
    content = recursion_gc_cases._helper_storage_yaml(550).encode()
    pvt.write_bytes(content)
    # isolated_pivot_dir creates an empty .git placeholder; replace it with a real repository.
    shutil.rmtree(root / ".git")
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
    return pvt, content


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--quiet", "checkout"], id="checkout"),
        pytest.param(["--quiet", "verify"], id="verify"),
        pytest.param(["--quiet", "verify", "--json"], id="verify-json"),
    ],
)
def test_checkout_deep_pvt_under_safeloader_refuses_by_name(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as root:
        pvt, content = _helper_setup_deep_pvt_project(root, monkeypatch)
        before = recursion_gc_cases._helper_storage_snapshot(root)
        git_before = _helper_git_status(root)
        result = runner.invoke(cli.cli, args)
        expected = (
            f"Cannot read .pvt file {pvt.resolve()}: YAML is nested too deep; restore the "
            + "sidecar from version control or run `pivot track --force "
            + f"{pvt.resolve().with_suffix('')}` to repair it"
        )
        assert result.exit_code == 1, result.output
        assert result.stdout == ""
        assert result.stderr == (
            f"Skipping {pvt.resolve()}: YAML is nested too deep\nError: {expected}\n"
        )
        deep_input_support.assert_no_generic_report(result.output)
        assert pvt.read_bytes() == content
        assert not pvt.with_suffix("").exists()
        assert recursion_gc_cases._helper_storage_snapshot(root) == before
        assert _helper_git_status(root) == git_before == b""


def test_status_deep_pvt_under_safeloader_warns_and_falls_back(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as root:
        pvt, content = _helper_setup_deep_pvt_project(root, monkeypatch)
        before = recursion_gc_cases._helper_storage_snapshot(root)
        git_before = _helper_git_status(root)
        result = runner.invoke(cli.cli, ["status"])
        assert result.exit_code == 0, result.output
        assert "Tracked Files\n  No tracked files\n" in result.stdout
        assert result.stderr == (
            f"Discovered {root / 'pipeline.py'}\n"
            + f"Skipping {pvt.resolve()}: YAML is nested too deep\n"
        )
        deep_input_support.assert_no_generic_report(result.output)
        assert pvt.read_bytes() == content
        assert not pvt.with_suffix("").exists()
        assert recursion_gc_cases._helper_storage_snapshot(root) == before
        assert _helper_git_status(root) == git_before == b""


def test_status_json_deep_pvt_under_safeloader_warns_and_falls_back(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as root:
        pvt, content = _helper_setup_deep_pvt_project(root, monkeypatch)
        before = recursion_gc_cases._helper_storage_snapshot(root)
        git_before = _helper_git_status(root)
        result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])
        assert result.exit_code == 0, result.output
        assert result.stderr == f"Skipping {pvt.resolve()}: YAML is nested too deep\n"
        payload = json.loads(result.stdout)
        assert payload["tracked_files"] == []
        assert [
            (stage["name"], stage["status"], stage["reason"]) for stage in payload["stages"]
        ] == [("test/process", "stale", "No previous run")]
        deep_input_support.assert_no_generic_report(result.output)
        assert pvt.read_bytes() == content
        assert not pvt.with_suffix("").exists()
        assert recursion_gc_cases._helper_storage_snapshot(root) == before
        assert _helper_git_status(root) == git_before == b""
