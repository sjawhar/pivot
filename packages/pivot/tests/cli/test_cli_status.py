from __future__ import annotations

import contextlib
import functools
import io
import itertools
import json
import logging
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast
from unittest.mock import AsyncMock

import boto3
import pytest
import yaml

from conftest import isolated_pivot_dir
from pivot import (
    api,
    cli,
    compose,
    discovery,
    exceptions,
    executor,
    import_artifact,
    project,
    read_warnings,
    types,
    yaml_config,
)
from pivot import status as status_mod
from pivot.cli import console
from pivot.cli import status as cli_status
from pivot.engine import graph as engine_graph
from pivot.storage import cache, lock, state, track
from pivot.types import RemoteSyncInfo
from tests import deep_input_support, helpers, recursion_gc_cases, recursion_gc_support
from tests import test_orphan_removal as orphan_removal
from tests.cli import map_removal_project

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    import click.testing
    from pytest_mock import MockerFixture


# =============================================================================
# Module-level stage functions (required for pickling)
# =============================================================================


@compose.stage
def process(input_file: str) -> str:
    return "done"


# =============================================================================
# pipeline.py templates (for tests that go through real CLI discovery)
# =============================================================================

_EMPTY_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline

with Pipeline("test") as pipeline:
    pass
"""

# PROCESS_RESULT is substituted so tests can change the stage's code
_PROCESS_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def process(input_file: str) -> str:
    return PROCESS_RESULT


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt"))
"""


_RESOURCE_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage(resources={"gpu": CAPACITY})
def process(input_file: str) -> str:
    return "done"


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt"))
"""

_EXEC_DIR_PIPELINE = """\
from __future__ import annotations

import os
import pathlib
import tempfile
from typing import Annotated, TypedDict

from pivot import loaders
from pivot.compose import Pipeline, stage


class Made(TypedDict):
    d: pathlib.Path


@stage
def make() -> Made:
    d = pathlib.Path(tempfile.mkdtemp(prefix="pivot-exec-"))
    (d / "x.sh").write_text("#!/bin/sh\\necho hi\\n")
    os.chmod(d / "x.sh", 0o755)
    (d / "y.txt").write_text("y\\n")
    return {"d": d}


@stage
def use(d: pathlib.Path) -> Annotated[dict, loaders.JSON()]:
    return {"exec": os.access(d / "x.sh", os.X_OK)}


with Pipeline("exec") as pipeline:
    m = make()
    use(m.d)
"""


_ALIASED_RESOURCE_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage as task


@task(resources={"gpu": CAPACITY})
def process(input_file: str) -> str:
    return "done"


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt"))
"""


_NESTED_RESOURCE_DECORATOR_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage(resources={"gpu": 1})
def process(input_file: str) -> str:
    class Other:
        @staticmethod
        def stage(*, resources: dict[str, int]):
            def decorate(func):
                return func
            return decorate

    other = Other()

    @other.stage(resources={"delta": DELTA})
    def nested() -> str:
        return "done"

    return nested()


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt"))
"""


_USER_DECORATOR_RESOURCE_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


def marker_one(func):
    return func


def marker_two(func):
    return func


@MARKER
@stage(resources={"gpu": 1})
def process(input_file: str) -> str:
    return "done"


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt"))
"""


_HOSTILE_RESOURCE_DECORATOR_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


class Bomb:
    def __getattribute__(self, name):
        if name == "__dict__":
            raise RuntimeError("fingerprinting evaluated unrelated decorator")
        return object.__getattribute__(self, name)

    def stage(self, *, resources: dict[str, int]):
        def decorate(func):
            return func
        return decorate


bomb = Bomb()


@bomb.stage(resources={"delta": DELTA})
@stage(resources={"gpu": 1})
def process(input_file: str) -> str:
    return "done"


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt"))
"""

_STAGE_DECORATOR_FORMS = {
    "bare": ("from pivot.compose import Pipeline, stage\n", "@stage"),
    "called": ("from pivot.compose import Pipeline, stage\n", '@stage(resources={"gpu": 1})'),
    "module-bare": (
        "from pivot import compose\nfrom pivot.compose import Pipeline\n",
        "@compose.stage",
    ),
    "module-called": (
        "from pivot import compose\nfrom pivot.compose import Pipeline\n",
        '@compose.stage(resources={"gpu": 1})',
    ),
}


def _stage_decorator_pipeline(imports: str, decorator: str) -> str:
    return (
        f"from __future__ import annotations\n\n{imports}\n\n{decorator}\n"
        + 'def process(input_file: str) -> str:\n    return "done"\n\n\n'
        + 'with Pipeline("test") as pipeline:\n    process(pipeline.input("input.txt"))\n'
    )


_STAGES_A_B_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def stage_a(input_file: str) -> str:
    return "output a"


@stage
def stage_b(input_file: str) -> str:
    return "output b"


with Pipeline("test") as pipeline:
    raw = pipeline.input("input.txt")
    stage_a(raw)
    stage_b(raw)
"""

# stage_b consumes stage_a's output; STAGE_A_RESULT is substituted to change stage_a's code
_UPSTREAM_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def stage_a(input_file: str) -> str:
    return STAGE_A_RESULT


@stage
def stage_b(a_output: str) -> str:
    return "b"


with Pipeline("test") as pipeline:
    stage_b(stage_a(pipeline.input("input.txt")))
"""


def _write_input(root: pathlib.Path, content: str = "data") -> None:
    """Write data/raw/input.txt, where ``pipeline.input("input.txt")`` reads."""
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "input.txt").write_text(content)


def _write_process_pipeline(result: str = "done") -> None:
    pathlib.Path("pipeline.py").write_text(
        _PROCESS_PIPELINE.replace("PROCESS_RESULT", repr(result))
    )


def _write_upstream_pipeline(stage_a_result: str) -> None:
    pathlib.Path("pipeline.py").write_text(
        _UPSTREAM_PIPELINE.replace("STAGE_A_RESULT", repr(stage_a_result))
    )


def _register_process(pipeline: compose.Pipeline) -> None:
    _write_input(pipeline.root)
    with pipeline:
        process(pipeline.input("input.txt", t=str))


def _write_tracked_file(content: str, path: str = "data.txt") -> None:
    """Write ``path`` and the .pvt that `pivot track` records for it."""
    data_file = pathlib.Path(path)
    data_file.write_text(content)
    file_hash, _ = cache.hash_file(data_file)
    pvt_data = track.PvtData(path=data_file.name, hash=file_hash, size=len(content))
    track.write_pvt_file(track.get_pvt_path(data_file), pvt_data)


def _write_import_pvt() -> None:
    """Write total.txt and the .pvt that `pivot import` records for it."""
    data_file = pathlib.Path("total.txt")
    data_file.write_text("v1\n")
    file_hash, _ = cache.hash_file(data_file)
    pvt_data = track.PvtData(
        path="total.txt",
        hash=file_hash,
        size=3,
        source=track.ImportSource(
            repo="https://github.com/org/repo",
            rev="main",
            rev_lock="abc123def456",
            stage="smoke/total",
            path="smoke/total",
            remote="s3://bucket/cache",
        ),
    )
    track.write_pvt_file(pathlib.Path("total.txt.pvt"), pvt_data)


# =============================================================================
# Help and Basic Tests
# =============================================================================


def test_status_help(runner: click.testing.CliRunner) -> None:
    """Status command should show help."""
    result = runner.invoke(cli.cli, ["status", "--help"])

    assert result.exit_code == 0
    assert "--verbose" in result.output
    assert "--json" in result.output
    assert "--stages-only" in result.output
    assert "--tracked-only" in result.output
    assert "--remote-only" in result.output
    assert "--remote" in result.output


def test_status_no_stages(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """Status with no stages shows appropriate message."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0
        assert "No stages registered" in result.output


# =============================================================================
# Pipeline Status Tests
# =============================================================================


def test_status_shows_stale_stages(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """Status shows stale stages."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_process_pipeline()

        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0
        assert "Pipeline Status" in result.output
        assert "stale" in result.output
        assert "test/process" in result.output


def test_status_shows_cached_stages(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Status shows cached stages after run."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_process_pipeline()

        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0
        assert "Pipeline Status" in result.output
        assert "1 cached" in result.output
        assert "0 stale" in result.output


_NAN_PARAMS_PIPELINE = """\
import pandas as pd

from pivot import Pipeline, StageParams, stage


class ScaleParams(StageParams):
    factor: int = 10
    ceiling: float = float("nan")


@stage
def scale(numbers: pd.DataFrame, params: ScaleParams) -> pd.DataFrame:
    return numbers * params.factor


@stage
def total(scaled: pd.DataFrame, params: ScaleParams) -> dict:
    return {"sum": int(scaled.to_numpy().sum())}


with Pipeline("nan") as pipeline:
    total(scale(pipeline.input("numbers.csv"), params=ScaleParams()), params=ScaleParams())
"""


def test_status_keeps_a_stage_with_a_nan_param_cached(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The lock records NaN, and nan != nan; params compare by their canonical JSON text."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
        pathlib.Path("pipeline.py").write_text(_NAN_PARAMS_PIPELINE)
        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        status = runner.invoke(cli.cli, ["status", "--explain"])
        again = runner.invoke(cli.cli, ["--quiet", "repro", "--json"])

    assert status.exit_code == 0, status.output
    assert "2 unchanged" in status.output, status.output
    assert "Params changed" not in status.output, status.output
    assert again.exit_code == 0, again.output
    reasons = {
        event["stage"]: event["reason"]
        for event in map(json.loads, again.output.strip().splitlines())
        if event["type"] == "stage_complete"
    }
    assert reasons == {"nan/scale": "unchanged", "nan/total": "unchanged"}, reasons


def test_status_keeps_stage_cached_when_only_resources_change(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Scheduler resource declarations do not invalidate a stage fingerprint."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pipeline_path = pathlib.Path("pipeline.py")
        pipeline_path.write_text(_RESOURCE_PIPELINE.replace("CAPACITY", "1"))

        repro = runner.invoke(cli.cli, ["repro", "--resources", "gpu=2"])
        assert repro.exit_code == 0, repro.output

        pipeline_path.write_text(_RESOURCE_PIPELINE.replace("CAPACITY", "2"))
        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0, result.output
        assert "1 cached" in result.output
        assert "0 stale" in result.output


def test_status_keeps_aliased_resource_stage_cached(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An aliased Pivot stage decorator excludes resources from its fingerprint."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pipeline_path = pathlib.Path("pipeline.py")
        pipeline_path.write_text(_ALIASED_RESOURCE_PIPELINE.replace("CAPACITY", "1"))

        repro = runner.invoke(cli.cli, ["repro", "--resources", "gpu=2"])
        assert repro.exit_code == 0, repro.output

        pipeline_path.write_text(_ALIASED_RESOURCE_PIPELINE.replace("CAPACITY", "2"))
        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0, result.output
        assert "1 cached" in result.output
        assert "0 stale" in result.output


def test_status_detects_nested_unrelated_resource_decorator_change(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A nested decorator that is not Pivot's stage decorator remains fingerprinted."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pipeline_path = pathlib.Path("pipeline.py")
        pipeline_path.write_text(_NESTED_RESOURCE_DECORATOR_PIPELINE.replace("DELTA", "1"))

        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        pipeline_path.write_text(_NESTED_RESOURCE_DECORATOR_PIPELINE.replace("DELTA", "2"))
        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0, result.output
        assert "0 cached" in result.output
        assert "1 stale" in result.output


def test_status_detects_user_decorator_change_on_resource_stage(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A user decorator remains in a resource stage's fingerprint."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pipeline_path = pathlib.Path("pipeline.py")
        pipeline_path.write_text(_USER_DECORATOR_RESOURCE_PIPELINE.replace("MARKER", "marker_one"))

        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        pipeline_path.write_text(_USER_DECORATOR_RESOURCE_PIPELINE.replace("MARKER", "marker_two"))
        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0, result.output
        assert "0 cached" in result.output
        assert "1 stale" in result.output


def test_status_keeps_hostile_decorator_unevaluated_and_hashed(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Fingerprinting does not inspect an unrelated decorator owner."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pipeline_path = pathlib.Path("pipeline.py")
        pipeline_path.write_text(_HOSTILE_RESOURCE_DECORATOR_PIPELINE.replace("DELTA", "1"))

        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        pipeline_path.write_text(_HOSTILE_RESOURCE_DECORATOR_PIPELINE.replace("DELTA", "2"))
        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0, result.output
        assert "0 cached" in result.output
        assert "1 stale" in result.output


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param("bare", "called", id="add-resources"),
        pytest.param("called", "bare", id="remove-resources"),
        pytest.param("module-bare", "module-called", id="module-add-resources"),
        pytest.param("bare", "module-called", id="import-style-change"),
    ],
)
def test_status_keeps_stage_cached_across_stage_decorator_forms(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, before: str, after: str
) -> None:
    """`@stage`, `@stage(resources=...)` and `@compose.stage` hash the same."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pipeline_path = pathlib.Path("pipeline.py")
        pipeline_path.write_text(_stage_decorator_pipeline(*_STAGE_DECORATOR_FORMS[before]))

        repro = runner.invoke(cli.cli, ["repro", "--resources", "gpu=2"])
        assert repro.exit_code == 0, repro.output

        pipeline_path.write_text(_stage_decorator_pipeline(*_STAGE_DECORATOR_FORMS[after]))
        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0, result.output
        assert "1 cached" in result.output
        assert "0 stale" in result.output


def test_status_verbose_shows_all_stages(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Verbose status shows all stages including cached."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pathlib.Path("pipeline.py").write_text(_STAGES_A_B_PIPELINE)

        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        result = runner.invoke(cli.cli, ["status", "--verbose"])

        assert result.exit_code == 0
        assert "test/stage_a" in result.output
        assert "test/stage_b" in result.output


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param("producer", id="list-producer"),
        pytest.param("params", id="list-params"),
        pytest.param("out-hash", id="short-out-hash"),
        pytest.param("dep-hash", id="short-dep-hash"),
        pytest.param("delete", id="deleted-lock-control"),
    ],
)
def test_status_and_repro_treat_a_wrongly_shaped_lock_as_missing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, corrupt: str
) -> None:
    """A hand-edited lock that fails validation behaves exactly like a deleted one.

    status predicts the local row restore; repro processes the stage as one with no lock,
    restores its unchanged inputs from the run cache and writes a valid lock.
    """
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_upstream_pipeline("a")
        first = runner.invoke(cli.cli, ["repro"])
        assert first.exit_code == 0, first.output

        lock_path = cwd / ".pivot" / "stages" / "test" / "stage_b.lock"
        document = yaml.safe_load(lock_path.read_text())
        if corrupt == "delete":
            lock_path.unlink()
        else:
            if corrupt == "producer":
                assert document["deps"][0]["producer"] == "test/stage_a"
                document["deps"][0]["producer"] = ["test/stage_a"]
            elif corrupt == "out-hash":
                document["outs"][0]["hash"] = "abc"
            elif corrupt == "dep-hash":
                document["deps"][0]["hash"] = "abc"
            else:
                document["params"] = []
            lock_path.write_text(yaml.safe_dump(document))

        status = runner.invoke(cli.cli, ["status", "--verbose"])
        repro = runner.invoke(cli.cli, ["repro", "--json"])
        repaired = yaml.safe_load(lock_path.read_text())
        status_after = runner.invoke(cli.cli, ["status"])

    assert status.exit_code == 0, status.output
    assert "2 cached, 0 stale" in status.output, status.output
    assert f"\u2713 {'test/stage_b':<20} local run cache\n" in status.output, status.output
    assert "No previous run" not in status.output, status.output

    assert repro.exit_code == 0, repro.output
    events = [json.loads(line) for line in repro.output.splitlines() if line.startswith("{")]
    stage_b = next(
        e for e in events if e["type"] == "stage_complete" and e["stage"] == "test/stage_b"
    )
    assert stage_b["reason"] == "local run cache", stage_b

    assert repaired["deps"][0]["producer"] == "test/stage_a"
    assert repaired["params"] == {}
    assert len(repaired["deps"][0]["hash"]) == cache.XXHASH64_HEX_LENGTH, repaired
    assert len(repaired["outs"][0]["hash"]) == cache.XXHASH64_HEX_LENGTH, repaired
    assert status_after.exit_code == 0, status_after.output
    assert "2 cached, 0 stale" in status_after.output, status_after.output


def test_status_specific_stages(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """Status with stage argument filters to specific stage."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pathlib.Path("pipeline.py").write_text(_STAGES_A_B_PIPELINE)

        result = runner.invoke(cli.cli, ["status", "test/stage_a"])

        assert result.exit_code == 0, result.output
        assert "test/stage_a" in result.output
        assert "test/stage_b" not in result.output


def test_status_bare_stage_name_resolves(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Status accepts a bare stage name in a single-pipeline project (names.py design)."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        pathlib.Path("pipeline.py").write_text(_STAGES_A_B_PIPELINE)

        result = runner.invoke(cli.cli, ["status", "stage_a"])

        assert result.exit_code == 0, result.output
        assert "test/stage_a" in result.output
        assert "test/stage_b" not in result.output


def test_status_unknown_stage_errors(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Status with unknown stage shows error."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["status", "nonexistent"])

        assert result.exit_code != 0
        assert "nonexistent" in result.output.lower()


# =============================================================================
# Tracked Files Tests
# =============================================================================


def test_status_shows_tracked_files(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Status shows tracked files section with verbose."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)
        _write_tracked_file("content")

        result = runner.invoke(cli.cli, ["status", "--verbose"])

        assert result.exit_code == 0
        assert "Tracked Files" in result.output
        assert "data.txt" in result.output
        assert "clean" in result.output


def test_status_shows_modified_tracked_files(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Status shows modified tracked files."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)
        _write_tracked_file("original")

        pathlib.Path("data.txt").write_text("modified content")

        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0
        assert "modified" in result.output


def test_status_counts_missing_tracked_file_and_explain_lists_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A tracked file deleted from the workspace is reported missing in text and explain modes."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)
        _write_tracked_file("tracked")
        pathlib.Path("data.txt").unlink()

        plain = runner.invoke(cli.cli, ["status", "--tracked-only"])
        explained = runner.invoke(cli.cli, ["status", "--explain"])

        assert plain.exit_code == 0, plain.output
        assert "1 files: 0 clean, 0 modified, 1 missing" in plain.output
        assert "data.txt" in plain.output
        assert explained.exit_code == 0, explained.output
        assert "No stages to run" in explained.output
        assert "1 missing" in explained.output


def test_status_remote_counts_files_absent_from_a_real_remote(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    moto_patch_session: None,
) -> None:
    """--remote compares the local cache with the configured S3 remote and suggests a push."""
    bucket = f"pivot-status-{tmp_path.name[-8:].lower().replace('_', '-')}"
    boto3.Session(region_name="us-east-1").client("s3").create_bucket(Bucket=bucket)  # pyright: ignore[reportAttributeAccessIssue] - boto3 ships no stubs
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)
        pathlib.Path(".pivot", "config.yaml").write_text(f"remotes:\n  origin: s3://{bucket}/c\n")
        pathlib.Path("data.txt").write_text("to push")
        assert runner.invoke(cli.cli, ["track", "data.txt"]).exit_code == 0

        text = runner.invoke(cli.cli, ["status", "--remote"])
        explained = runner.invoke(cli.cli, ["--quiet", "status", "--remote", "--explain", "--json"])
        assert runner.invoke(cli.cli, ["push"]).exit_code == 0
        after_push = runner.invoke(cli.cli, ["--quiet", "status", "--remote-only", "--json"])

    assert text.exit_code == 0, text.output
    assert f"Remote Status (origin \u2192 s3://{bucket}/c)" in text.output
    assert "\u2191 1 to push" in text.output
    assert "Run `pivot push` to upload 1 file" in text.output
    assert explained.exit_code == 0, explained.output
    assert json.loads(explained.output)["remote"]["push_count"] == 1
    assert after_push.exit_code == 0, after_push.output
    assert json.loads(after_push.output)["remote"]["push_count"] == 0


def test_status_remote_with_unusable_remote_url_fails(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path(".pivot", "config.yaml").write_text("remotes:\n  origin: https://x/c\n")

        result = runner.invoke(cli.cli, ["status", "--remote"])

    assert result.exit_code != 0
    assert (
        "Remote 'origin': Invalid remote URL: https://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    ) in result.output


def test_status_remote_without_remotes_still_shows_local_sections(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--remote (unlike --remote-only) notes the missing remote and keeps going."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["status", "--remote"])

    assert result.exit_code == 0, result.output
    assert "No remotes configured" in result.stdout
    assert "Tracked Files" in result.stdout
    assert "No remotes configured" not in result.stderr


def test_status_quiet_remote_json_without_remotes_writes_only_json(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--quiet --remote --json omits the missing-remote note and preserves one JSON document."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["--quiet", "status", "--remote", "--json"])

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    assert "remote" not in json.loads(result.stdout), result.stdout


def test_status_quiet_remote_without_remotes_prints_nothing(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--quiet leaves out the missing-remote note, as it leaves out every section."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["--quiet", "status", "--remote"])

    assert result.exit_code == 0, result.output
    assert result.output == ""


# =============================================================================
# Filter Options Tests
# =============================================================================


def test_status_stages_only(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """--stages-only shows only pipeline status."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_tracked_file("content")
        _write_process_pipeline()

        result = runner.invoke(cli.cli, ["status", "--stages-only"])

        assert result.exit_code == 0
        assert "Pipeline Status" in result.output
        assert "Tracked Files" not in result.output


def test_status_tracked_only(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """--tracked-only shows only tracked files."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_tracked_file("content")
        _write_process_pipeline()

        result = runner.invoke(cli.cli, ["status", "--tracked-only"])

        assert result.exit_code == 0
        assert "Tracked Files" in result.output
        assert "Pipeline Status" not in result.output


def test_status_remote_only_no_remotes(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--remote-only without configured remotes shows error."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["status", "--remote-only"])

        assert result.exit_code != 0
        assert "No remotes configured" in result.output


# =============================================================================
# JSON Output Tests
# =============================================================================


def test_status_json_output(
    runner: click.testing.CliRunner, mock_discovery: compose.Pipeline
) -> None:
    """--json outputs valid JSON."""
    _register_process(mock_discovery)

    result = runner.invoke(cli.cli, ["status", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "stages" in data
    assert len(data["stages"]) == 1
    assert data["stages"][0]["name"] == "test/process"
    assert data["stages"][0]["status"] == "stale"


def test_status_json_includes_suggestions(
    runner: click.testing.CliRunner, mock_discovery: compose.Pipeline
) -> None:
    """--json includes suggestions when applicable."""
    _register_process(mock_discovery)

    result = runner.invoke(cli.cli, ["status", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "suggestions" in data
    assert any("pivot repro" in s for s in data["suggestions"])


_JSON_STATUS_OPTIONS = (
    "--check-imports",
    "--remote",
    "--explain",
    "--stages-only",
    "--tracked-only",
    "--remote-only",
)


_JSON_STATUS_OPTION_SETS = [
    list[str](options)
    for size in range(len(_JSON_STATUS_OPTIONS) + 1)
    for options in itertools.combinations(_JSON_STATUS_OPTIONS, size)
]


def _option_set_id(options: list[str]) -> str:
    return "+".join(o.removeprefix("--") for o in options) or "plain"


def _patch_import_update(mocker: MockerFixture) -> None:
    """Make the source of every import report a newer commit than the one its .pvt records."""
    mocker.patch.object(
        import_artifact,
        "check_for_update",
        new=AsyncMock(
            return_value=import_artifact.UpdateCheck(
                available=True, current_rev="abc123def456", latest_rev="def456abc789"
            )
        ),
    )


def _setup_project_with_import_update(
    mock_discovery: compose.Pipeline, mocker: MockerFixture
) -> None:
    """A stale stage, a tracked file and an import whose source has a newer commit."""
    _register_process(mock_discovery)
    _write_tracked_file("content")
    _write_import_pvt()
    _patch_import_update(mocker)


@pytest.mark.parametrize(
    ("options", "remote_configured"),
    [
        pytest.param(
            options,
            remote_configured,
            id=f"{_option_set_id(options)}-{'remote' if remote_configured else 'no-remote'}",
        )
        for remote_configured in (False, True)
        for options in _JSON_STATUS_OPTION_SETS
        if remote_configured or "--remote-only" not in options
    ],
)
def test_status_json_is_one_document_for_every_option_combination(
    runner: click.testing.CliRunner,
    mock_discovery: compose.Pipeline,
    mocker: MockerFixture,
    options: list[str],
    remote_configured: bool,
) -> None:
    """With --json, standard output is exactly one JSON document, whatever else is asked for.

    The project has a stale stage, a tracked file and an import with an update, so each option
    has something to report: import status is a field of the document, and notes go to stderr.
    """
    _setup_project_with_import_update(mock_discovery, mocker)
    if remote_configured:
        pathlib.Path(".pivot", "config.yaml").write_text("remotes:\n  origin: s3://bucket/c\n")
        mocker.patch.object(
            status_mod,
            "get_remote_status",
            autospec=True,
            return_value=RemoteSyncInfo(
                name="origin", url="s3://bucket/c", push_count=1, pull_count=0
            ),
        )

    result = runner.invoke(cli.cli, ["status", *options, "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert ("imports" in data) == ("--check-imports" in options), result.stdout


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(options, id=_option_set_id(options))
        for options in _JSON_STATUS_OPTION_SETS
        if "--remote-only" in options
    ],
)
def test_status_remote_only_json_without_remotes_writes_nothing_to_stdout(
    runner: click.testing.CliRunner,
    mock_discovery: compose.Pipeline,
    mocker: MockerFixture,
    options: list[str],
) -> None:
    """--remote-only --json with no remote configured fails with nothing on standard output."""
    _setup_project_with_import_update(mock_discovery, mocker)

    result = runner.invoke(cli.cli, ["status", *options, "--json"])

    assert result.exit_code == 1, result.output
    assert result.stdout == "", "a failed run writes nothing to standard output"


# =============================================================================
# One JSON Document on stdout for Every --json Form
# =============================================================================

_PREP_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def shout(words: str) -> str:
    return words.upper()


with Pipeline("prep") as pipeline:
    shouted = shout(pipeline.input("input.txt", t=str))
"""

# work/exclaim reads prep/shout's output through the handle it imports, so pipeline work holds
# prep/shout as well as its own stage
_WORK_PIPELINE = """\
from pivot import Pipeline, stage

from prep.pipeline import shouted


@stage
def exclaim(text: str) -> str:
    return text + "!"


with Pipeline("work") as pipeline:
    exclaim(shouted)
"""

# --all discovery logs each pipeline it loads, in path order, with the stages the pipeline holds
# (work holds prep/shout, which it reads)
_PREP_LOADED = "  prep: {root}/prep/pipeline.py (1 stages)"
_WORK_LOADED = "  work: {root}/work/pipeline.py (2 stages)"

# Discovery without --all logs the one pipeline.py it loads
_ROOT_LOADED = "Discovered {root}/pipeline.py"

_DIRECTORY_OUTPUT_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree() -> Annotated[dict[str, str], directory]:
    return {"generated.txt": "generated"}


with Pipeline("test") as pipeline:
    tree()
"""

_MODULE_PRINT = "made by the pipeline module"


class _Ran(NamedTuple):
    """What one pivot command wrote to each stream and how it exited, whichever runner ran it."""

    stdout: str
    stderr: str
    exit_code: int


class _Pivot(Protocol):
    """Runs pivot with ``argv`` in a row's project, as the row's runner runs it."""

    def __call__(self, *argv: str) -> _Ran: ...


class _Project(NamedTuple):
    """The project a row's runner made, and how pivot runs in it. At first it holds `.pivot` and
    `.git` (and, for the installed runner, the files `pivot init` writes), but no pipeline or
    data."""

    root: pathlib.Path
    """Resolved, as discovery names the files it loads."""
    pivot: _Pivot


class _Stderr(NamedTuple):
    """The lines a row's stderr holds, in order; ``str.format`` fills ``{root}`` with the project
    root."""

    lines: tuple[str, ...] = ()
    among_others: bool = False
    """Whether stderr may hold other lines too, before, between and after ``lines``."""

    def compared(self, stderr: str, root: pathlib.Path) -> tuple[list[str], list[str]]:
        """The lines of ``stderr`` to compare, and the ``lines`` they must equal: every line, or
        with ``among_others`` each line that is one of ``lines``."""
        expected = [line.format(root=root) for line in self.lines]
        held = [line for line in stderr.splitlines() if not self.among_others or line in expected]
        return held, expected


_NO_STDERR = _Stderr()
_BOTH_LOADED = _Stderr((_PREP_LOADED, _WORK_LOADED))
_ONLY_ROOT_LOADED = _Stderr((_ROOT_LOADED,))


class _JsonStatusRow(NamedTuple):
    """One form of `pivot status --json`, the project it runs in, and what it must write. The
    installed pivot runs a form with --all (``_installed``), this process the others
    (``_in_process``)."""

    argv: tuple[str, ...]
    """The command after `pivot`."""
    build: Callable[[_Project], None]
    """Fills the project before the command runs."""
    exit_code: int
    keys: tuple[str, ...]
    """The top-level keys the document holds."""
    absent_keys: tuple[str, ...]
    """The top-level keys the document must not hold."""
    stage_names: tuple[str, ...]
    """The names of the document's `stages` rows; empty when it holds none."""
    tracked_paths: tuple[str, ...]
    """The paths of the document's `tracked_files` rows; empty when it holds none."""
    stderr: _Stderr
    """What stderr holds."""


def _run_installed(root: pathlib.Path, home: pathlib.Path, *argv: str) -> _Ran:
    proc = helpers.run_pivot(root, home, *argv)
    return _Ran(proc.stdout, proc.stderr, proc.returncode)


@contextlib.contextmanager
def _installed(tmp_path: pathlib.Path) -> Iterator[_Project]:
    """A git project at tmp_path/project where `pivot init` ran (``helpers.git_project``), the
    current directory while the context is open, where the installed pivot runs with HOME at
    tmp_path/home (``helpers.run_pivot``)."""
    root, home = helpers.git_project(tmp_path)
    with contextlib.chdir(root):
        yield _Project(root.resolve(), functools.partial(_run_installed, root, home))


def _isolated_env(home: pathlib.Path) -> dict[str, str | None]:
    """What ``runner.invoke`` changes in this process's environment while a command runs, as
    ``helpers.cli_env`` does for the installed pivot: HOME at ``home``, so the developer's global
    config does not apply, and every ``PIVOT*`` variable unset (a None value)."""
    return {"HOME": str(home), **{key: None for key in os.environ if key.startswith("PIVOT")}}


def _invoke(runner: click.testing.CliRunner, env: Mapping[str, str | None], *argv: str) -> _Ran:
    result = runner.invoke(cli.cli, argv, env=env)
    return _Ran(result.stdout, result.stderr, result.exit_code)


@contextlib.contextmanager
def _in_process(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mocker: MockerFixture
) -> Iterator[_Project]:
    """An ``isolated_pivot_dir`` project, where pivot runs in this process (``runner.invoke``)
    with HOME at tmp_path/home and no ``PIVOT*`` variable (``_isolated_env``), and the source of
    every import reports a newer commit (``_patch_import_update``)."""
    _patch_import_update(mocker)
    home = tmp_path / "home"
    home.mkdir()
    env = _isolated_env(home)
    with isolated_pivot_dir(runner, tmp_path) as root:
        yield _Project(root.resolve(), functools.partial(_invoke, runner, env))


def _build_prep_and_work(project: _Project) -> None:
    """Pipelines prep/ and work/, where work's stage reads prep's output, both run."""
    _write_input(project.root, "words\n")
    helpers.write_pipeline(project.root, "prep", _PREP_PIPELINE)
    helpers.write_pipeline(project.root, "work", _WORK_PIPELINE)
    ran = project.pivot("repro", "--all")
    assert ran.exit_code == 0, ran.stdout + ran.stderr


def _build_prep_and_broken_work(project: _Project) -> None:
    """``_build_prep_and_work``, then work/pipeline.py raises when discovery imports it."""
    _build_prep_and_work(project)
    (project.root / "work" / "pipeline.py").write_text('raise RuntimeError("work is broken")\n')


def _build_stale_stage(project: _Project) -> None:
    """Pipeline test, whose one stage test/process never ran."""
    _write_input(project.root)
    _write_process_pipeline()


def _build_two_stages(project: _Project) -> None:
    """Pipeline test, whose stages test/stage_a and test/stage_b never ran."""
    _write_input(project.root)
    (project.root / "pipeline.py").write_text(_STAGES_A_B_PIPELINE)


def _build_tracked_file(project: _Project) -> None:
    """One tracked file, data.txt, and no pipeline."""
    _write_tracked_file("content")


def _build_import(project: _Project) -> None:
    """One import, total.txt, and no pipeline."""
    _write_import_pvt()


def _build_saved_input_in_output(project: _Project) -> None:
    """Pipeline test, whose stage test/tree never ran and declares the directory output
    data/test/tree, and a tracked file saved inside that output. Its .pvt is written by hand, as
    if saved before the output was declared: `pivot track` refuses a path inside one."""
    (project.root / "pipeline.py").write_text(_DIRECTORY_OUTPUT_PIPELINE)
    (project.root / "data" / "test" / "tree").mkdir(parents=True)
    _write_tracked_file("user input", "data/test/tree/saved.txt")


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--all", "--stages-only", "--json"),
                build=_build_prep_and_work,
                exit_code=0,
                keys=("stages",),
                absent_keys=("tracked_files",),
                stage_names=("prep/shout", "work/exclaim"),
                tracked_paths=(),
                stderr=_BOTH_LOADED,
            ),
            id="all-stages-only",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--all", "--json"),
                build=_build_prep_and_work,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("prep/shout", "work/exclaim"),
                tracked_paths=(),
                stderr=_BOTH_LOADED,
            ),
            id="all",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--json"),
                build=_build_stale_stage,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("test/process",),
                tracked_paths=(),
                stderr=_ONLY_ROOT_LOADED,
            ),
            id="one-pipeline",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "test/stage_a", "--json"),
                build=_build_two_stages,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("test/stage_a",),
                tracked_paths=(),
                stderr=_ONLY_ROOT_LOADED,
            ),
            id="named-stage",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--explain", "--json"),
                build=_build_stale_stage,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("test/process",),
                tracked_paths=(),
                stderr=_ONLY_ROOT_LOADED,
            ),
            id="explain",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--all", "--explain", "--json"),
                build=_build_prep_and_work,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("prep/shout", "work/exclaim"),
                tracked_paths=(),
                stderr=_BOTH_LOADED,
            ),
            id="all-explain",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--tracked-only", "--json"),
                build=_build_tracked_file,
                exit_code=0,
                keys=("tracked_files",),
                absent_keys=("stages", "remote", "imports"),
                stage_names=(),
                tracked_paths=("data.txt",),
                stderr=_NO_STDERR,
            ),
            id="tracked-only",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--remote", "--json"),
                build=_build_stale_stage,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("test/process",),
                tracked_paths=(),
                # --remote, unlike --remote-only, notes a missing remote and goes on
                stderr=_Stderr((_ROOT_LOADED, "No remotes configured")),
            ),
            id="remote-without-remote",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--check-imports", "--json"),
                build=_build_import,
                exit_code=0,
                keys=("stages", "tracked_files", "imports"),
                absent_keys=("remote",),
                stage_names=(),
                # an import is a tracked file too, whose .pvt records its source
                tracked_paths=("total.txt",),
                stderr=_NO_STDERR,
            ),
            id="check-imports",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("--quiet", "status", "--json"),
                build=_build_stale_stage,
                # --quiet alone exits 1 on a stale stage; with --json the document reports it
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("test/process",),
                tracked_paths=(),
                # --quiet logs warnings only, so discovery's line is left out too
                stderr=_NO_STDERR,
            ),
            id="quiet",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("--verbose", "status", "--all", "--json"),
                build=_build_prep_and_work,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("prep/shout", "work/exclaim"),
                tracked_paths=(),
                # --verbose adds DEBUG lines from many modules; the combined pipeline holds
                # prep/shout once, though both pipelines hold it
                stderr=_Stderr(
                    (_PREP_LOADED, _WORK_LOADED, "Discovered 2 pipelines with 2 total stages"),
                    among_others=True,
                ),
            ),
            id="verbose-all",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--all", "--json"),
                build=_build_prep_and_broken_work,
                # the document covers the pipelines that loaded; the skipped one fails the run
                exit_code=1,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("prep/shout",),
                tracked_paths=(),
                stderr=_Stderr(
                    (
                        _PREP_LOADED,
                        "--all: failed to load pipeline from {root}/work/pipeline.py, skipping "
                        + "(work is broken)",
                    )
                ),
            ),
            id="all-one-pipeline-fails",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--json"),
                build=_build_tracked_file,
                exit_code=0,
                # with no pipeline found, the document still holds stages, empty
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=(),
                tracked_paths=("data.txt",),
                stderr=_NO_STDERR,
            ),
            id="no-pipeline-tracked-file",
        ),
        pytest.param(
            _JsonStatusRow(
                argv=("status", "--json"),
                build=_build_saved_input_in_output,
                exit_code=0,
                keys=("stages", "tracked_files"),
                absent_keys=("remote", "imports"),
                stage_names=("test/tree",),
                tracked_paths=("data/test/tree/saved.txt",),
                # status warns of a tracked file inside a declared output, run or not
                stderr=_Stderr(
                    (
                        _ROOT_LOADED,
                        "Warning: tracked path 'data/test/tree/saved.txt' (sidecar "
                        + "'data/test/tree/saved.txt.pvt') is inside output 'data/test/tree' of "
                        + "stage 'test/tree'. Move the tracked path and its sidecar outside every "
                        + "stage output (for example under data/raw/); until then Pivot refuses "
                        + "to replace that output.",
                    )
                ),
            ),
            id="saved-input-warning",
        ),
    ],
)
def test_status_json_writes_one_document_to_stdout(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    row: _JsonStatusRow,
) -> None:
    """With --json, stdout is exactly one JSON document, and every note goes to stderr.

    stdout must be exactly the document and its newline, so any line before or after it,
    blank lines included, fails the row; stderr must hold the row's lines: exactly those, or in
    order among others.
    """
    made = _installed(tmp_path) if "--all" in row.argv else _in_process(runner, tmp_path, mocker)
    with made as project:
        row.build(project)
        ran = project.pivot(*row.argv)

    assert ran.exit_code == row.exit_code, ran.stdout + ran.stderr
    # json.loads skips whitespace, so a blank line around the document would pass it alone
    assert ran.stdout == ran.stdout.strip() + "\n", ran.stdout
    document = json.loads(ran.stdout)
    assert [key for key in row.keys if key not in document] == [], ran.stdout
    assert [key for key in row.absent_keys if key in document] == [], ran.stdout
    names = sorted(stage["name"] for stage in document.get("stages", []))
    assert names == sorted(row.stage_names), ran.stdout
    tracked = sorted(tracked_file["path"] for tracked_file in document.get("tracked_files", []))
    assert tracked == sorted(row.tracked_paths), ran.stdout
    held, expected = row.stderr.compared(ran.stderr, project.root)
    assert held == expected, ran.stderr


def test_status_json_failure_writes_nothing_to_stdout(tmp_path: pathlib.Path) -> None:
    """A --json form that fails writes nothing to stdout; its error goes to stderr alone.

    It runs the installed `pivot`, the real console entry point, writing to the process's own
    stdout and stderr, where
    `test_status_remote_only_json_without_remotes_writes_nothing_to_stdout` runs, in this
    process, each option set that holds --remote-only."""
    root, home = helpers.git_project(tmp_path)

    proc = helpers.run_pivot(root, home, "status", "--remote-only", "--json")

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert proc.stdout == "", "a failed run writes nothing to stdout"
    assert proc.stderr == (
        "Error: No remotes configured. Use `pivot config set remotes.<name> <url>`.\n"
    ), proc.stderr


def test_status_json_keeps_a_pipeline_modules_own_print_on_stdout(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Pivot does not redirect a pipeline module's own stdout, and adds nothing of its own: the
    line the module prints when discovery imports it, then the one JSON document."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(
            helpers.one_stage_pipeline_code("test", "made") + f"print({_MODULE_PRINT!r})\n"
        )

        result = runner.invoke(cli.cli, ["status", "--json"])

    assert result.exit_code == 0, result.output
    printed, _, document = result.stdout.partition("\n")
    assert printed == _MODULE_PRINT, result.stdout
    assert document == document.strip() + "\n", result.stdout
    names = [stage["name"] for stage in json.loads(document)["stages"]]
    assert names == ["test/made"], result.stdout


# =============================================================================
# Suggestions Tests
# =============================================================================


def test_status_shows_suggestions(
    runner: click.testing.CliRunner, mock_discovery: compose.Pipeline
) -> None:
    """Status shows actionable suggestions."""
    _register_process(mock_discovery)

    result = runner.invoke(cli.cli, ["status"])

    assert result.exit_code == 0, result.output
    assert "Suggestions" in result.output
    assert "pivot repro" in result.output


# =============================================================================
# Empty Section Behavior Tests
# =============================================================================


def test_status_tracked_only_no_files(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--tracked-only with no tracked files shows explicit message."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["status", "--tracked-only"])

        assert result.exit_code == 0
        assert "Tracked Files" in result.output
        assert "No tracked files" in result.output


def test_status_stages_only_no_stages(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """--stages-only with no stages shows explicit message."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(cli.cli, ["status", "--stages-only"])

        assert result.exit_code == 0
        assert "Pipeline Status" in result.output
        assert "No stages registered" in result.output


def test_status_json_includes_empty_arrays(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """--json includes empty arrays for requested sections."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(cli.cli, ["status", "--json"])

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "stages" in data, "Should include stages key even if empty"
        assert data["stages"] == []
        assert "tracked_files" in data, "Should include tracked_files key even if empty"
        assert data["tracked_files"] == []


def test_status_json_stages_only_empty(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """--json --stages-only includes empty stages array."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(cli.cli, ["status", "--json", "--stages-only"])

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "stages" in data
        assert data["stages"] == []
        assert "tracked_files" not in data, "Should not include unrequested sections"


# =============================================================================
# Quiet Mode Tests
# =============================================================================


def test_status_quiet_no_output_when_clean(
    runner: click.testing.CliRunner,
    mock_discovery: compose.Pipeline,
) -> None:
    """pivot --quiet status produces no output when all stages are cached."""
    _register_process(mock_discovery)

    # Run once to cache via CLI
    repro = runner.invoke(cli.cli, ["repro"])
    assert repro.exit_code == 0, repro.output

    result = runner.invoke(cli.cli, ["--quiet", "status"])

    assert result.exit_code == 0
    assert result.output.strip() == "", "Quiet mode should suppress output when clean"


def test_status_quiet_exits_1_when_stale(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """pivot --quiet status exits 1 when stages are stale."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        _register_process(mock_discovery)

        # Don't run - stage is stale
        result = runner.invoke(cli.cli, ["--quiet", "status"])

        assert result.exit_code == 1, "Should exit 1 when stages are stale"
        assert result.output.strip() == "", "Quiet mode should suppress output"


def test_status_quiet_exits_1_when_modified(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """pivot --quiet status exits 1 when files are modified."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        _register_process(mock_discovery)

        # Run to cache via CLI
        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        # Modify input file
        _write_input(mock_discovery.root, "modified data")

        result = runner.invoke(cli.cli, ["--quiet", "status"])

        # Stage should now be stale due to modified input
        assert result.exit_code == 1, "Should exit 1 when files are modified"
        assert result.output.strip() == "", "Quiet mode should suppress output"


# =============================================================================
# Remote Status Tests
# =============================================================================


def test_status_remote_with_configured_remote(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    mock_discovery: compose.Pipeline,
) -> None:
    """--remote shows sync status when remote is configured."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        # Mock the remote status function
        mock_remote_status = RemoteSyncInfo(
            name="default",
            url="s3://mybucket/cache",
            push_count=5,
            pull_count=3,
        )
        mocker.patch.object(
            status_mod, "get_remote_status", autospec=True, return_value=mock_remote_status
        )

        result = runner.invoke(cli.cli, ["status", "--remote"])

        assert result.exit_code == 0
        assert "Remote Status" in result.output
        assert "5 to push" in result.output
        assert "3 to pull" in result.output


def test_status_remote_only_with_remote(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    mock_discovery: compose.Pipeline,
) -> None:
    """--remote-only shows only remote sync counts."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        _register_process(mock_discovery)

        mock_remote_status = RemoteSyncInfo(
            name="myremote",
            url="s3://bucket/path",
            push_count=10,
            pull_count=2,
        )
        mocker.patch.object(
            status_mod, "get_remote_status", autospec=True, return_value=mock_remote_status
        )

        result = runner.invoke(cli.cli, ["status", "--remote-only"])

        assert result.exit_code == 0
        assert "Remote Status" in result.output
        # Should NOT show pipeline or tracked files sections
        assert "Pipeline Status" not in result.output
        assert "Tracked Files" not in result.output


def test_status_json_with_remote(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    mock_discovery: compose.Pipeline,
) -> None:
    """JSON output includes remote status when --remote is used."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        mock_remote_status = RemoteSyncInfo(
            name="default",
            url="s3://bucket/cache",
            push_count=7,
            pull_count=4,
        )
        mocker.patch.object(
            status_mod, "get_remote_status", autospec=True, return_value=mock_remote_status
        )

        result = runner.invoke(cli.cli, ["status", "--json", "--remote"])

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "remote" in data
        assert data["remote"]["name"] == "default"
        assert data["remote"]["push_count"] == 7
        assert data["remote"]["pull_count"] == 4


# =============================================================================
# --explain Flag Tests
# =============================================================================


def test_status_explain_flag_in_help(runner: click.testing.CliRunner) -> None:
    """--explain flag should appear in status help output."""
    result = runner.invoke(cli.cli, ["status", "--help"])

    assert result.exit_code == 0
    assert "--explain" in result.output


def test_status_explain_shows_detailed_output(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """--explain shows detailed change information."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        _register_process(mock_discovery)

        result = runner.invoke(cli.cli, ["status", "--explain"])

        assert result.exit_code == 0, result.output
        assert "test/process" in result.output
        # Should show detailed info like reason
        assert "No previous run" in result.output
        assert "WILL RUN" in result.output


def test_status_explain_shows_code_changes(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--explain shows code changes when code differs."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_process_pipeline("v1")
        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        # Rewrite the stage body to simulate a code change
        _write_process_pipeline("v2_different")

        result = runner.invoke(cli.cli, ["status", "--explain"])

        assert result.exit_code == 0, result.output
        assert "Code Changes:" in result.output


def test_explain_names_a_bit_only_input_change(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A `chmod` that gives the stage's input its executable bit, its bytes the same, makes the
    stage stale with `Input dependencies changed`. `pivot status --explain` says the input's
    executable bit changed, rather than that its hash went from one value to the same value."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_process_pipeline()
        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output
        input_path = cwd / "data" / "raw" / "input.txt"
        input_hash, _ = cache.hash_file(input_path)
        input_path.chmod(input_path.stat().st_mode | stat.S_IXUSR)

        result = runner.invoke(cli.cli, ["status", "--explain"])

        assert result.exit_code == 0, result.output
        assert "WILL RUN" in result.output, result.output
        assert "Reason: Input dependencies changed" in result.output, result.output
        assert "executable bit" in result.output.lower(), result.output
        assert f"Old: {input_hash}" not in result.output, result.output


def test_status_explain_short_flag(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """-e short flag works like --explain."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        _register_process(mock_discovery)

        result = runner.invoke(cli.cli, ["status", "-e"])

        assert result.exit_code == 0, result.output
        assert "test/process" in result.output
        assert "WILL RUN" in result.output


def test_status_explain_json_format(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """--explain --json returns extended format with change arrays."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        _register_process(mock_discovery)

        result = runner.invoke(cli.cli, ["status", "--explain", "--json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert "stages" in data
        assert len(data["stages"]) == 1
        stage = data["stages"][0]
        assert "code_changes" in stage, "Explain JSON should include code_changes"
        assert "param_changes" in stage, "Explain JSON should include param_changes"
        assert "dep_changes" in stage, "Explain JSON should include dep_changes"


def test_status_json_without_explain_no_changes(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mock_discovery: compose.Pipeline
) -> None:
    """--json without --explain does NOT include change arrays."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        _register_process(mock_discovery)

        result = runner.invoke(cli.cli, ["status", "--json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert "stages" in data
        assert len(data["stages"]) == 1
        stage = data["stages"][0]
        # Regular status JSON should NOT include change arrays
        assert "code_changes" not in stage, "Regular status JSON should not include code_changes"


# =============================================================================
# Upstream Propagation Consistency Tests
# =============================================================================


def test_status_upstream_propagation(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Status shows B as stale when upstream A is stale."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_upstream_pipeline("a_v1")
        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        # Modify stage_a's code
        _write_upstream_pipeline("a_v2_different_code")

        result = runner.invoke(cli.cli, ["status", "--verbose"])

        assert result.exit_code == 0, result.output
        # Both stages should show as stale
        assert "test/stage_a" in result.output
        assert "test/stage_b" in result.output
        assert "2 stale" in result.output
        # B should show upstream stale reason
        assert "Upstream stale" in result.output or "upstream" in result.output.lower()


def test_status_explain_upstream_propagation(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--explain shows B with upstream_stale when A is stale."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_upstream_pipeline("a_v1")
        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        _write_upstream_pipeline("a_v2_different_code")

        result = runner.invoke(cli.cli, ["status", "--explain"])

        assert result.exit_code == 0, result.output
        # B should show upstream stale reason
        assert "Upstream stale" in result.output or "upstream" in result.output.lower()


def test_status_explain_json_upstream_propagation(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--explain --json shows upstream_stale in stage info."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_input(cwd)
        _write_upstream_pipeline("a_v1")
        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        _write_upstream_pipeline("a_v2_different_code")

        result = runner.invoke(cli.cli, ["--quiet", "status", "--explain", "--json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert "stages" in data

        # Find stage_b in output
        stage_b = next((s for s in data["stages"] if s["name"] == "test/stage_b"), None)
        assert stage_b is not None, "stage_b should be in output"
        assert "upstream_stale" in stage_b, "stage_b should have upstream_stale field"
        assert "test/stage_a" in stage_b["upstream_stale"], (
            "stage_a should be in stage_b's upstream_stale"
        )


# =============================================================================
# Explain Command Removal Tests
# =============================================================================


def test_explain_command_removed(runner: click.testing.CliRunner, tmp_path: pathlib.Path) -> None:
    """pivot explain command should no longer exist."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["explain"])

        assert result.exit_code != 0
        assert "No such command" in result.output or "Error" in result.output


# =============================================================================
# No Pipeline Tests
# =============================================================================


def test_status_works_without_pipeline(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Status should succeed in a Pivot project without a pipeline definition."""
    with isolated_pivot_dir(runner, tmp_path):
        result = runner.invoke(cli.cli, ["status"])
        assert result.exit_code == 0, f"Status should succeed without pipeline: {result.output}"
        # Should show tracked files section (even if empty)
        assert "Tracked Files" in result.output or "No tracked files" in result.output, (
            "Should show tracked files section"
        )


def test_status_agrees_with_repro_for_directory_output_with_executable(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A directory output holding an executable file must not leave its consumer stale.

    Checkout (hardlink or symlink, the default order) must preserve the executable bit a
    directory output's manifest recorded. Otherwise the consumer re-hashes the checked-out
    file as non-executable, that hash never matches the producer's recorded output hash, and
    `pivot status` reports the consumer stale forever even though `pivot repro` just ran clean.
    """
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EXEC_DIR_PIPELINE)

        repro = runner.invoke(cli.cli, ["repro"])
        assert repro.exit_code == 0, repro.output

        result = runner.invoke(cli.cli, ["status"])

        assert result.exit_code == 0, result.output
        assert "2 stages: 2 cached, 0 stale" in result.output, result.output
        assert "Input dependencies changed" not in result.output, result.output


_DEEP_LOCK_PIPELINE = """\
from pivot import Pipeline, StageParams, stage

class Params(StageParams):
    x: int = 1

@stage
def s(params: Params) -> str:
    return "ok"

with Pipeline("p") as pipeline:
    s(params=Params())
"""


def _helper_status_snapshot(root: pathlib.Path) -> tuple[dict[str, bytes], list[str]]:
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
            for skip in (
                ".pivot/state.lmdb/",
                ".pivot/cache/",
                ".pivot/locks/",
                ".pivot-custom/state.lmdb/",
                ".pivot-custom/cache/",
                ".pivot-custom/locks/",
                "__pycache__/",
            )
        )
    ]
    return files, status


def _helper_deep_status_lock(
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    root: pathlib.Path,
    depth: int,
    key: str,
    *,
    local_row: bool = True,
) -> None:
    """Commit the stage, then nest its lock's param ``key`` ``depth`` lists deep. The commit
    files a local run-cache row at the current params' key, which restores the stage once its
    lock does not match; without ``local_row`` that row is deleted."""
    monkeypatch.setattr(project, "_project_root_cache", None)
    (root / ".pivot").mkdir(exist_ok=True)
    (root / "pipeline.py").write_text(_DEEP_LOCK_PIPELINE)
    output = root / "data" / "p" / "s.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("ok")
    committed = runner.invoke(cli.cli, ["--quiet", "commit"])
    assert committed.exit_code == 0, committed.output
    if not local_row:
        with state.StateDB(root / ".pivot") as db:
            ((name, _),) = db.list_run_cache_rows()
            stage_name, _, input_hash = name.rpartition(":")
            db.apply_deferred_writes(
                stage_name, types.DeferredWrites(run_cache_delete_input_hashes=[input_hash])
            )
            assert db.list_run_cache_rows() == []
    lock_path = root / ".pivot" / "stages" / "p" / "s.lock"
    document = yaml.safe_load(lock_path.read_text())
    del document["params"]
    anchors = "_a0: &a0 [1]\n" + "".join(f"_a{i}: &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    lock_path.write_text(anchors + yaml.safe_dump(document) + f"params:\n  {key}: *a{depth - 1}\n")


@pytest.mark.parametrize("depth", [980, 981, 982, 1000])
def test_status_explain_json_deep_removed_param_refuses_naming_stage_and_key(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    depth: int,
) -> None:
    root, _ = git_repo
    monkeypatch.chdir(root)
    _helper_deep_status_lock(runner, monkeypatch, root, depth, "a_deep")
    before = _helper_status_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "status", "--explain", "--json"])
    deep_input_support.assert_cli_refusal(
        result, "Parameter 'a_deep' of stage 'p/s' is nested too deep to encode as JSON"
    )
    assert _helper_status_snapshot(root) == before


def test_status_json_deep_lock_under_safeloader_is_cached_from_the_local_row(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock too deep to parse is no lock: the commit's local row at the current key restores
    the stage. With no row, the stage is stale for no previous run
    (``test_status_json_dual_state_dir_deep_lock_under_safeloader_keeps_malformed_lock_outcome``,
    whose state directory holds no row)."""
    root, _ = git_repo
    monkeypatch.chdir(root)
    _helper_deep_status_lock(runner, monkeypatch, root, 1, "x")
    lock_path = root / ".pivot" / "stages" / "p" / "s.lock"
    content = recursion_gc_cases._helper_storage_lock_yaml(550).encode()
    lock_path.write_bytes(content)
    before = _helper_status_snapshot(root)
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)

    result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])

    assert result.exit_code == 0, result.stderr
    assert result.stderr == f"Failed to parse lock file {lock_path}: YAML is nested too deep\n"
    stages = json.loads(result.stdout)["stages"]
    assert [
        (stage["name"], stage["status"], stage["outcome"], stage["reason"]) for stage in stages
    ] == [("p/s", "cached", "run_cache", "local run cache")]
    deep_input_support.assert_no_generic_report(result.output)
    assert lock_path.read_bytes() == content
    assert _helper_status_snapshot(root) == before


def test_status_json_dual_state_dir_deep_lock_under_safeloader_keeps_malformed_lock_outcome(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _ = git_repo
    monkeypatch.chdir(root)
    _helper_deep_status_lock(runner, monkeypatch, root, 1, "x")
    other_lock = root / ".pivot" / "stages" / "p" / "s.lock"
    other_before = other_lock.read_bytes()
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: .pivot-custom\n")
    deep_lock = root / ".pivot-custom" / "stages" / "p" / "s.lock"
    deep_lock.parent.mkdir(parents=True, exist_ok=True)
    content = recursion_gc_cases._helper_storage_lock_yaml(550).encode()
    deep_lock.write_bytes(content)
    before = _helper_status_snapshot(root)
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)

    result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])

    assert result.exit_code == 0, result.stderr
    assert result.stderr == f"Failed to parse lock file {deep_lock}: YAML is nested too deep\n"
    stages = json.loads(result.stdout)["stages"]
    assert [(stage["name"], stage["status"], stage["reason"]) for stage in stages] == [
        ("p/s", "stale", "No previous run")
    ]
    deep_input_support.assert_no_generic_report(result.output)
    assert deep_lock.read_bytes() == content
    assert other_lock.read_bytes() == other_before
    assert _helper_status_snapshot(root) == before


@pytest.mark.parametrize("option", [[], ["--json"]], ids=["plain", "json"])
def test_status_deep_modified_lock_param_with_a_local_row_is_cached(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
) -> None:
    """A lock param nested too deep to compare does not match, and the commit's local row at the
    current key restores the stage."""
    root, _ = git_repo
    monkeypatch.chdir(root)
    _helper_deep_status_lock(runner, monkeypatch, root, 10005, "x")
    before = _helper_status_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "status", *option])
    assert result.exit_code == 0, result.stderr
    assert result.stderr == ""
    if option == ["--json"]:
        stages = json.loads(result.stdout)["stages"]
        assert [(s["name"], s["status"], s["outcome"], s["reason"]) for s in stages] == [
            ("p/s", "cached", "run_cache", "local run cache")
        ]
    deep_input_support.assert_no_generic_report(result.output)
    assert _helper_status_snapshot(root) == before


@pytest.mark.parametrize(
    ("option", "expected_exit"),
    [pytest.param([], 1, id="plain"), pytest.param(["--json"], 0, id="json")],
)
def test_status_deep_modified_lock_param_with_no_local_row_marks_stage_stale(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    option: list[str],
    expected_exit: int,
) -> None:
    root, _ = git_repo
    monkeypatch.chdir(root)
    _helper_deep_status_lock(runner, monkeypatch, root, 10005, "x", local_row=False)
    before = _helper_status_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "status", *option])
    assert result.exit_code == expected_exit, result.stderr
    assert result.stderr == ""
    if option == ["--json"]:
        stages = json.loads(result.stdout)["stages"]
        assert [(s["name"], s["status"], s["reason"]) for s in stages] == [
            ("p/s", "stale", "Params changed")
        ]
    deep_input_support.assert_no_generic_report(result.output)
    assert _helper_status_snapshot(root) == before


@pytest.mark.parametrize("command", ["status", "repro"])
@pytest.mark.parametrize("key", ["a_deep", "x"])
def test_status_explain_plain_deep_param_refuses_naming_stage_and_key(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    key: str,
) -> None:
    root, _ = git_repo
    monkeypatch.chdir(root)
    _helper_deep_status_lock(runner, monkeypatch, root, 10005, key)
    before = _helper_status_snapshot(root)
    result = runner.invoke(cli.cli, [command, "--explain"])
    assert result.exit_code == 1
    assert result.stdout == ""
    expected_line = f"Error: Parameter '{key}' of stage 'p/s' is nested too deep to display"
    lines = result.stderr.splitlines()
    assert lines.count(expected_line) == 1, result.stderr
    assert lines[-1] == expected_line, result.stderr
    assert [line for line in lines if line.startswith("Error:")] == [expected_line], result.stderr
    deep_input_support.assert_no_generic_report(result.output)
    assert _helper_status_snapshot(root) == before


def test_status_explain_json_keeps_stack_safe_removed_param(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _ = git_repo
    monkeypatch.chdir(root)
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40
    _helper_deep_status_lock(runner, monkeypatch, root, depth, "a_deep")
    before = _helper_status_snapshot(root)
    result = runner.invoke(cli.cli, ["--quiet", "status", "--explain", "--json"])
    assert result.exit_code == 0, result.stderr
    assert result.stderr == ""
    changes = json.loads(result.stdout)["stages"][0]["param_changes"]
    assert changes[0]["key"] == "a_deep"
    assert changes[0]["change_type"] == "removed"
    value = changes[0]["old_value"]
    for _ in range(depth):
        assert isinstance(value, list)
        (value,) = cast("list[object]", value)
    assert value == 1
    assert _helper_status_snapshot(root) == before


@pytest.mark.parametrize(
    ("local_row", "expected_exit"),
    [pytest.param(True, 0, id="local-row"), pytest.param(False, 1, id="no-row")],
)
def test_status_plain_keeps_encoder_boundary(
    runner: click.testing.CliRunner,
    git_repo: tuple[pathlib.Path, object],
    monkeypatch: pytest.MonkeyPatch,
    local_row: bool,
    expected_exit: int,
) -> None:
    """A lock param just inside the encoder's limit is compared and does not match: the stage is
    cached from the commit's local row at the current key, and stale with no row."""
    root, _ = git_repo
    monkeypatch.chdir(root)
    # CPython 3.13 C JSON encoder limit is 10 * sys.getrecursionlimit() (measured base max 9983
    # direct at stack 31, 9995 standalone CLI); margin 50 covers Click/CliRunner/status frames.
    depth = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 50
    _helper_deep_status_lock(runner, monkeypatch, root, depth, "x", local_row=local_row)
    result = runner.invoke(cli.cli, ["--quiet", "status"])
    assert (result.exit_code, result.stdout, result.stderr) == (expected_exit, "", "")


def test_console_explanation_keeps_repr_boundary() -> None:
    # CPython 3.13 C repr limit is 10 * sys.getrecursionlimit() (measured base max 9983 at
    # stack depth 31 under pytest, 9998 standalone); margin 10 keeps the boundary close to base.
    depth = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 10
    value: object = 1
    for _ in range(depth):
        value = [value]
    explanation = types.StageExplanation(
        stage_name="p/s",
        will_run=True,
        is_forced=False,
        reason="Params changed",
        code_changes=[],
        param_changes=[
            types.ParamChange(
                key="x", old_value=value, new_value=1, change_type=types.ChangeType.MODIFIED
            )
        ],
        dep_changes=[],
        upstream_stale=[],
    )
    stream = io.StringIO()
    console.Console(stream=stream, color=False).explain_stage(explanation)
    assert f"Old: {'[' * depth}1{']' * depth}" in stream.getvalue()


# =============================================================================
# Each warning of a lock or a listing, once per command
# =============================================================================

# Three stages, each over an input of its own; p/tree writes a directory
_WARNED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def broken(text: str) -> str:
    return text.upper()


@stage
def tree(text: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": text}


@stage
def alone(text: str) -> str:
    return text


with Pipeline("p") as pipeline:
    broken(pipeline.input("broken.txt"))
    tree(pipeline.input("tree.txt"))
    alone(pipeline.input("alone.txt"))
"""


class _Warned(NamedTuple):
    """What ``_helper_warned_project`` broke: each file a decision reads and warns about."""

    broken: pathlib.Path
    """p/broken's lock, which holds YAML that does not parse."""
    listing: pathlib.Path
    """p/tree's committed listing, which does not hash to its record."""
    alone: pathlib.Path
    """p/alone's lock, which holds YAML that does not parse."""


def _helper_warned_outputs(root: pathlib.Path) -> None:
    """The inputs and outputs of ``_WARNED_PIPELINE``, before its locks are committed."""
    (root / "pipeline.py").write_text(_WARNED_PIPELINE)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    for name in ("broken", "tree", "alone"):
        (raw / f"{name}.txt").write_text(name)
    output = root / "data" / "p"
    output.mkdir(parents=True)
    for name in ("broken", "alone"):
        (output / f"{name}.txt").write_text(f"p/{name}")
    (output / "tree").mkdir()
    (output / "tree" / "a.txt").write_text("tree")


def _helper_warned_project(runner: click.testing.CliRunner, root: pathlib.Path) -> _Warned:
    """``_WARNED_PIPELINE`` at ``root``, each stage committed (`pivot commit`, which runs
    nothing) over the output its run writes. Then p/broken's and p/alone's locks hold YAML that
    does not parse and their inputs are edited, so no run-cache row is at their keys; and
    p/tree's output is edited and its committed listing does not hash to its record, with no
    copy in the cache. Each stage is decided ``run``, and each of its decisions reads its lock,
    and p/tree's its listing."""
    _helper_warned_outputs(root)
    committed = runner.invoke(cli.cli, ["commit"])
    assert committed.exit_code == 0, committed.output
    return _helper_warned_damage(root)


def _helper_warned_damage(root: pathlib.Path) -> _Warned:
    """Damage the committed locks and listing of ``_WARNED_PIPELINE`` and edit its inputs
    and tree output, as ``_helper_warned_project`` describes."""
    stages_dir = lock.get_stages_dir(root / ".pivot")
    locks = {stage: lock.StageLock(stage, stages_dir).path for stage in ("p/broken", "p/alone")}
    for stage, text in (("p/broken", "outs: [unclosed\n"), ("p/alone", "deps: {unclosed\n")):
        locks[stage].write_text(text)
        (root / "data" / "raw" / f"{stage.removeprefix('p/')}.txt").write_text("edited")
    tree_lock = lock.StageLock("p/tree", stages_dir)
    files = root / ".pivot" / "cache" / "files"
    lock_data = tree_lock.read(cache_dir=files, foresee=None)
    assert lock_data is not None, "p/tree is committed"
    ((identity, record),) = lock_data["output_hashes"].items()
    assert types.is_dir_hash(record), "p/tree records a directory"
    listed = tree_lock.output_listing_path(identity)
    listed.unlink()
    listed.write_bytes(b"not a listing\n")
    cache.get_cache_path(files, record["hash"]).unlink(missing_ok=True)
    member = root / "data" / "p" / "tree" / "a.txt"
    member.unlink()
    member.write_text("edited")
    return _Warned(locks["p/broken"], listed, locks["p/alone"])


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "cli-status-projects")


def _helper_warned_seed(root: pathlib.Path, home: pathlib.Path) -> None:
    """The committed project of ``_helper_warned_project``, with the same damaged files."""
    _helper_warned_outputs(root)
    helpers.ok(helpers.run_pivot(root, home, "commit"))
    _helper_warned_damage(root)


def _helper_warned_paths(root: pathlib.Path) -> _Warned:
    stages = lock.get_stages_dir(root / ".pivot")
    return _Warned(
        lock.StageLock("p/broken", stages).path,
        stages / "p" / "tree=.listing",
        lock.StageLock("p/alone", stages).path,
    )


def _helper_rewrite(path: pathlib.Path, data: bytes) -> None:
    """Put ``data`` at ``path`` with a modification time a second past the old one, so the file
    reads as changed whatever the file system's time resolution."""
    mtime_ns = path.stat().st_mtime_ns + 1_000_000_000
    path.unlink()
    path.write_bytes(data)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def _helper_naming(lines: Iterable[str], path: pathlib.Path) -> int:
    """How many of ``lines`` name ``path``."""
    return sum(1 for line in lines if str(path) in line)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["status"], id="status"),
        pytest.param(["status", "--json"], id="status-json"),
        pytest.param(["status", "--explain"], id="status-explain"),
        pytest.param(["status", "--explain", "--json"], id="status-explain-json"),
        pytest.param(["repro", "--dry-run"], id="repro-dry-run"),
        pytest.param(["repro", "--dry-run", "--json"], id="repro-dry-run-json"),
        pytest.param(["repro", "--explain"], id="repro-explain"),
        pytest.param(["run", "--dry-run", "p/broken", "p/tree", "p/alone"], id="run-dry-run"),
        pytest.param(["run", "--explain", "p/broken", "p/tree", "p/alone"], id="run-explain"),
        pytest.param(["verify"], id="verify"),
        pytest.param(["repro"], id="repro"),
    ],
)
def test_each_command_names_a_lock_that_does_not_parse_and_a_corrupt_listing_once(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, argv: list[str]
) -> None:
    """The run decides each stage under READ and again under WRITE, and its worker reads the
    stage's lock once more; each prediction takes the run's own decisions. So each reads
    p/broken's lock and p/tree's listing more than once (``_helper_warned_project``), and each
    command names each of them once."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        warned = _helper_warned_project(runner, root)

        result = runner.invoke(cli.cli, argv)

    assert result.exception is None or isinstance(result.exception, SystemExit), result.output
    lines = result.stderr.splitlines()
    assert _helper_naming(lines, warned.broken) == 1, result.stderr
    assert _helper_naming(lines, warned.listing) == 1, result.stderr


def _helper_named_by_decisions(
    pipeline: compose.Pipeline, caplog: pytest.LogCaptureFixture, warned: _Warned
) -> tuple[int, int]:
    """How many warnings one ``stage_decisions`` of ``_helper_warned_project``'s pipeline logs
    that name p/broken's lock, and how many that name p/tree's listing."""
    caplog.clear()
    decided = {row["stage"]: row["outcome"] for row in api.stage_decisions(pipeline)}
    assert decided == {"p/broken": "run", "p/tree": "run", "p/alone": "run"}
    messages = [record.getMessage() for record in caplog.records]
    return _helper_naming(messages, warned.broken), _helper_naming(messages, warned.listing)


def test_a_long_lived_caller_is_told_of_a_lock_or_listing_again_once_it_changes(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A process that predicts again and again (an API caller, as a watch or serve session)
    names p/broken's lock and p/tree's listing at its first ``stage_decisions``, not at a
    second while they are unchanged on disk, and again once each changes."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        warned = _helper_warned_project(runner, root)
        pipeline = discovery.discover_pipeline(root)
        assert isinstance(pipeline, compose.Pipeline), "the project defines a pipeline"
        with caplog.at_level(logging.WARNING, logger="pivot"):
            first = _helper_named_by_decisions(pipeline, caplog, warned)
            unchanged = _helper_named_by_decisions(pipeline, caplog, warned)
            _helper_rewrite(warned.broken, b"params: [still unclosed\n")
            _helper_rewrite(warned.listing, b"still not a listing\n")
            changed = _helper_named_by_decisions(pipeline, caplog, warned)

    assert (first, unchanged, changed) == ((1, 1), (0, 0), (1, 1))


# ``_WARNED_PIPELINE`` with p/alone writing a directory, over which p/each is mapped
_WARNED_MAPPED_PIPELINE = (
    _WARNED_PIPELINE.replace(
        "from pivot import Pipeline, directory, stage",
        "from pivot import Pipeline, directory, loaders, stage",
    )
    .replace(
        "def alone(text: str) -> str:\n    return text\n",
        "def alone(\n    text: str,\n"
        + ") -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:\n"
        + '    return {"y.yaml": {"value": len(text)}}\n\n\n'
        + "@stage\ndef each(entry: dict[str, int]) -> dict[str, int]:\n    return entry\n",
    )
    .replace(
        '    alone(pipeline.input("alone.txt"))\n',
        '    each(pipeline.map(alone(pipeline.input("alone.txt"))))\n',
    )
)


def _helper_alone_maps(root: pathlib.Path, home: pathlib.Path) -> None:
    """p/alone of ``_helper_warned_project``'s project made the producer of mapped stage p/each
    (``_WARNED_MAPPED_PIPELINE``), p/alone committed over a directory holding y alone and p/each
    over it; then p/each@z holds a copy of p/each@y's lock, an instance whose key z p/alone's
    listing lacks."""
    (root / "pipeline.py").write_text(_WARNED_MAPPED_PIPELINE)
    output = root / "data" / "p" / "alone"
    output.mkdir(parents=True)
    (output / "y.yaml").write_text("value: 6\n")
    (root / "data" / "p" / "each@y.yaml").write_text("value: 6\n")
    for stage in ("p/alone", "p/each"):
        helpers.ok(helpers.run_pivot(root, home, "commit", stage))
    stages_dir = lock.get_stages_dir(root / ".pivot")
    shutil.copyfile(
        lock.StageLock("p/each@y", stages_dir).path, lock.StageLock("p/each@z", stages_dir).path
    )


def _helper_warned_mapped_seed(root: pathlib.Path, home: pathlib.Path) -> None:
    """``_helper_warned_seed`` with p/alone producing p/each's source directory."""
    _helper_warned_seed(root, home)
    _helper_alone_maps(root, home)


def _helper_alone_of_its_own(root: pathlib.Path, warned: _Warned) -> pathlib.Path:
    """p/alone as ``_helper_warned_project`` leaves it, a stage of its own whose lock does not
    parse: that lock."""
    del root
    return warned.alone


def _helper_producer_lock_unparsed(root: pathlib.Path, warned: _Warned) -> pathlib.Path:
    """``_helper_alone_maps``, then p/alone's lock holds YAML that does not parse: that lock."""
    del warned
    alone = lock.StageLock("p/alone", lock.get_stages_dir(root / ".pivot"))
    alone.path.write_text("deps: {unclosed\n")
    return alone.path


def _helper_producer_listing_stale(root: pathlib.Path, warned: _Warned) -> pathlib.Path:
    """``_helper_alone_maps``, then p/alone's committed listing does not hash to its record, while
    the cache holds the listing: that committed listing."""
    del warned
    alone = lock.StageLock("p/alone", lock.get_stages_dir(root / ".pivot"))
    lock_data = alone.read(cache_dir=root / ".pivot" / "cache" / "files", foresee=None)
    assert lock_data is not None, "p/alone is committed"
    ((identity, _),) = lock_data["output_hashes"].items()
    listed = alone.output_listing_path(identity)
    listed.unlink()
    listed.write_bytes(b"not a listing\n")
    return listed


def _helper_instance_lock_unparsed(root: pathlib.Path, warned: _Warned) -> pathlib.Path:
    """``_helper_alone_maps``, then p/each@z's lock holds YAML that does not parse: that lock."""
    del warned
    instance = lock.StageLock("p/each@z", lock.get_stages_dir(root / ".pivot")).path
    instance.write_text("deps: {unclosed\n")
    return instance


@pytest.mark.parametrize(
    ("build", "unshown"),
    [
        pytest.param(_helper_warned_seed, _helper_alone_of_its_own, id="a-stage-of-its-own"),
        pytest.param(
            _helper_warned_mapped_seed,
            _helper_producer_lock_unparsed,
            id="a-mapped-stages-producer-lock",
        ),
        pytest.param(
            _helper_warned_mapped_seed,
            _helper_producer_listing_stale,
            id="a-mapped-stages-producer-listing",
        ),
        pytest.param(
            _helper_warned_mapped_seed,
            _helper_instance_lock_unparsed,
            id="a-mapped-stages-instance-lock",
        ),
    ],
)
def test_status_of_a_target_names_no_warning_from_a_stage_it_does_not_show(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    build: Callable[[pathlib.Path, pathlib.Path], None],
    unshown: Callable[[pathlib.Path, _Warned], pathlib.Path],
) -> None:
    """`pivot status p/broken p/tree` walks the run of the targets, from which its rows and its
    orphan and lock-file reports come. p/broken's lock does not parse, p/tree's listing does not
    hash to its record, and no run-cache row is at either stage's key, so the walk decides them
    and reads that lock and that listing. p/alone, outside the targets, is a stage of its own, or
    the producer of mapped stage p/each, which the run does not expand: the lock-file report
    judges p/each's instances by p/alone's lock, which does not parse, or by its listing, which
    does not hash to its record, and reads each instance's lock, p/each@z's of which does not
    parse. `pivot repro p/broken p/tree` reads none of them. The command names p/broken's lock
    and p/tree's listing once each, and none of those files, of stages it does not show."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        projects.isolated_project(build.__name__, build, root)
        warned = _helper_warned_paths(root)
        damaged = unshown(root, warned)

        result = runner.invoke(cli.cli, ["status", "--json", "p/broken", "p/tree"])

    assert result.exit_code == 0, result.output
    stages = json.loads(result.stdout)["stages"]
    assert [(stage["name"], stage["outcome"]) for stage in stages] == [
        ("p/broken", "run"),
        ("p/tree", "run"),
    ]
    lines = result.stderr.splitlines()
    assert _helper_naming(lines, warned.broken) == 1, result.stderr
    assert _helper_naming(lines, warned.listing) == 1, result.stderr
    assert _helper_naming(lines, damaged) == 0, result.stderr


def _helper_status_colour(text: str) -> str:
    """The escape codes that open the label of the one ``Status:`` line of ``text``."""
    (codes,) = re.findall(r"Status: ((?:\x1b\[[0-9;]*m)+)", text)
    return codes


@pytest.mark.parametrize("fault", helpers.RESTORE_FAULTS)
def test_explain_text_colours_a_stage_whose_restore_fails_as_one_that_will_run(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: Callable[[pathlib.Path, pytest.MonkeyPatch], str],
) -> None:
    """In colour, the explanation of p/make, whose restore fails (``helpers.RESTORE_FAULTS``),
    shows its Status label in the colour of a stage that will run, as p/use's, which waits on
    it, and keeps its RESTORE label."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        helpers.edited_producer(runner, root)
        fault(root, monkeypatch)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project defines a pipeline"
        _, walked = status_mod.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False
        )

    texts = dict[str, str]()
    for stage in ("p/make", "p/use"):
        stream = io.StringIO()
        console.Console(stream=stream, color=True).explain_stage(
            status_mod.shown_explanation(walked, stage, None)
        )
        texts[stage] = stream.getvalue()
    assert "RESTORE" in texts["p/make"], texts["p/make"]
    assert _helper_status_colour(texts["p/make"]) == _helper_status_colour(texts["p/use"]), texts


# p/tree writes a directory of two files
_TREE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree(text: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": text, "b.txt": text + "b"}


with Pipeline("p") as pipeline:
    tree(pipeline.input("in.txt", t=str))
"""


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_a_directory_output_edited_in_a_directory_this_user_cannot_write_fails_as_status_says(
    tmp_path: pathlib.Path,
) -> None:
    """p/tree's directory output holds an edited file, in a directory this user cannot write: a
    directory restore stages its replacement beside the output and makes no directory writable,
    so `pivot repro` fails the stage, writing nothing, and `pivot status` says so first, with the
    run's own reason, naming the directory it cannot write in."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_TREE_PIPELINE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    output = root / "data" / "p" / "tree"
    (output / "a.txt").unlink()
    (output / "a.txt").write_text("edited")
    output.parent.chmod(0o555)

    status = helpers.run_pivot(root, home, "status", "--json")
    ran = helpers.run_pivot(root, home, "repro", "--jsonl")

    reason = f"Permission denied: {output.parent}"
    ((row),) = json.loads(status.stdout)["stages"]
    assert (row["status"], row["outcome"], row["reason"]) == ("stale", "restore", reason), row
    assert ran.returncode == 1, ran.stderr
    completed = helpers.completed_stages(ran.stdout)["p/tree"]
    assert (completed["status"], completed["reason"]) == ("failed", reason), completed
    assert (output / "a.txt").read_text() == "edited"


# p/keep writes a file and p/plan a directory, both in data/p, from one input; p/cut is mapped
# over p/plan's directory, and p/keep comes first in the order
_KEPT_RESTORE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def keep(text: str) -> str:
    return text


@stage
def plan(text: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": text, "b.txt": text}


@stage
def cut(entry: str) -> str:
    return entry + "!"


with Pipeline("p") as pipeline:
    text = pipeline.input("input.txt", t=str)
    keep(text)
    cut(pipeline.map(plan(text)))
"""


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_status_of_a_target_reports_from_the_expansion_its_kept_restore_lets_the_run_make(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """data/p is this user's, with its owner write bit clear. p/keep's output there was edited
    by hand, so its restore replaces that entry and makes data/p writable; p/plan, outside
    p/keep's closure and after it in the order, lost its directory output there; p/cut is mapped
    over it, with an old instance p/cut@c whose key p/plan's listing lacks. With one worker,
    `pivot repro` restores p/keep, then p/plan, and expands p/cut to the keys of p/plan's listing.
    `pivot status p/keep` walks p/keep's closure, then the whole pipeline again for its orphan
    and lock-file reports (``cli.status``), keeping p/keep's decision and the bit its restore
    sets (``status._apply``): that walk restores p/plan and expands p/cut as the run does, so the
    lock-file report names the lock of each instance the run's expansion leaves out, which a run
    of p/keep keeps, and no instance is an orphan that run removes."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_KEPT_RESTORE_PIPELINE)
        (root / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")
        _write_input(root, "hello")
        result = runner.invoke(cli.cli, ["repro"])
        assert result.exit_code == 0, result.output
        stages = lock.get_stages_dir(root / ".pivot")
        instances = ("p/cut@a", "p/cut@b", "p/cut@c")
        lock.StageLock("p/cut@c", stages).path.write_bytes(
            lock.StageLock("p/cut@a", stages).path.read_bytes()
        )
        folder = root / "data" / "p"
        (folder / "keep.txt").unlink()
        (folder / "keep.txt").write_text("edited")
        shutil.rmtree(folder / "plan")
        folder.chmod(0o555)

        shown = runner.invoke(cli.cli, ["status", "p/keep", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])

    completed = helpers.completed_stages(ran.stdout)
    outcomes = (completed["p/keep"]["outcome"], completed["p/plan"]["outcome"])
    assert outcomes == ("restore", "restore"), ran.output
    (expanded,) = [
        event for event in helpers.jsonl_events(ran.stdout) if event["type"] == "stages_expanded"
    ]
    left_out = sorted(set(instances).difference(expanded["stages"]))
    assert left_out == ["p/cut@c"], expanded
    assert shown.exit_code == 0, shown.output
    document = json.loads(shown.stdout)
    assert [row["name"] for row in document["stages"] if row["status"] == "orphaned"] == []
    lock_reports = [line for line in document.get("suggestions", []) if "lock" in line]
    assert lock_reports == [map_removal_project.removed_stage_report(len(left_out))], lock_reports


# p/cut is mapped over p/plan's directory; p/build and p/final over p/cut's and p/build's instances
_REFUSED_CHAIN_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str) -> str:
    return entry


@stage
def build(cut: str) -> str:
    return cut + "!"


@stage
def final(build: str) -> str:
    return build + "?"


with Pipeline("p") as pipeline:
    final(build(cut(pipeline.map(plan()))))
"""


def test_status_explain_labels_each_unexpanded_mapped_stage_as_repro_explain_does(
    tmp_path: pathlib.Path,
) -> None:
    """p/plan is current, but its listing is gone from the cache and the committed file holds
    bytes that are no listing, so the run refuses to expand p/cut and blocks p/build and p/final
    behind it: `pivot status --explain` shows each of the three with the Status label and Reason
    that `pivot repro --explain` shows (WILL FAIL with the refusal, WILL BE BLOCKED naming p/cut),
    not as a mapped stage that waits on its producer."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_REFUSED_CHAIN_PIPELINE)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    map_removal_project.drop_cached_listing(root)
    (root / ".pivot" / "stages" / "p" / "plan=.listing").write_bytes(b"not a listing\n")

    shown = helpers.explained_stages(helpers.ok(helpers.run_pivot(root, home, "status", "-e")))
    predicted = helpers.explained_stages(
        helpers.ok(helpers.run_pivot(root, home, "repro", "--keep-going", "--explain"))
    )

    assert shown["p/cut"]["Status"] == "WILL FAIL", shown
    assert shown["p/build"] == {
        "Status": "WILL BE BLOCKED",
        "Reason": "upstream 'p/cut' would fail",
    }
    for template in ("p/cut", "p/build", "p/final"):
        assert shown[template] == predicted[template], (shown, predicted)


# ``test_orphan_removal._COUNTED`` with p/count registered again under the same name with no map,
# reading p/plan's whole directory; p/split reads what p/count@a wrote and writes a directory, over
# which p/part is mapped
_SPLIT_OVER_AN_OLD_INSTANCE_PIPELINE = """\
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
def split(
    held: pathlib.Path,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"y.yaml": {"value": len(held.read_text())}}


@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


with Pipeline("p") as pipeline:
    count(plan(pipeline.input("plan.yaml", t=dict[str, int])))
    part(pipeline.map(split(pipeline.input("held", path="data/p/count@a.yaml", t=pathlib.Path))))
"""


def _helper_split_over_an_old_instance(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """p/plan and p/count committed over key a (`pivot commit`, which runs nothing) with p/count
    mapped (``test_orphan_removal._COUNTED``), so p/count@a keeps its lock and output. Then
    ``_SPLIT_OVER_AN_OLD_INSTANCE_PIPELINE``, with p/split and p/part committed over p/split's
    keys y and z, then p/split over y alone: p/part@z keeps its lock and output, and its key left
    p/split's listing."""
    (root / "pipeline.py").write_text(orphan_removal._COUNTED)
    orphan_removal._plan_files(root, ("a",))
    (root / "data" / "p" / "count@a.yaml").write_text("count: 1\n")
    committed = [runner.invoke(cli.cli, ["commit", target]) for target in ("p/plan", "p/count")]
    (root / "pipeline.py").write_text(_SPLIT_OVER_AN_OLD_INSTANCE_PIPELINE)
    split = root / "data" / "p" / "split"
    split.mkdir()
    for key in ("y", "z"):
        (split / f"{key}.yaml").write_text("value: 1\n")
        (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
    committed.extend(runner.invoke(cli.cli, ["commit", target]) for target in ("p/split", "p/part"))
    (split / "z.yaml").unlink()
    committed.append(runner.invoke(cli.cli, ["commit", "p/split"]))
    assert [result.exit_code for result in committed] == [0] * 5, [r.output for r in committed]


def _helper_reports(stdout: str) -> tuple[list[str], list[str]]:
    """The orphan rows and the lock-file report of `pivot status --json`'s ``stdout``."""
    document = json.loads(stdout)
    return (
        [row["name"] for row in document["stages"] if row["status"] == "orphaned"],
        [line for line in document.get("suggestions", []) if "lock" in line],
    )


def test_status_of_a_mapped_stage_the_whole_plan_leaves_unexpanded_shows_the_targets_expansion(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """p/count is registered again with no map, so the run of every stage removes p/count@a
    before any stage: p/split, which reads its output, cannot run, and p/part stays unexpanded.
    A run of p/part removes no instance of p/count, skips p/split, expands p/part over y and
    removes p/part@z. Both forms of `pivot status p/part` show p/split and p/part@y with the dry
    run's outcomes, from the expansion of the targets' walk. They name p/part@z orphaned, as the
    dry run's removals do, and count p/count@a's files among those of removed stages, which
    plain `pivot status` names orphaned instead. Plain `pivot status` counts p/part@z's files
    among those of removed stages: the run of every stage fails p/split, so it leaves p/split's
    lock listing y alone and never expands p/part."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_split_over_an_old_instance(runner, root)
        old = map_removal_project.instance_files(root, "p/count@a")
        dropped = map_removal_project.instance_files(root, "p/part@z")
        shown = runner.invoke(cli.cli, ["status", "p/part", "--json"])
        text = runner.invoke(cli.cli, ["status", "p/part"])
        predicted = runner.invoke(cli.cli, ["repro", "p/part", "--dry-run", "--json"])
        untargeted = runner.invoke(cli.cli, ["status", "--json"])

    results = (shown, text, predicted, untargeted)
    exits = [(result.exit_code, repr(result.exception)) for result in results]
    assert exits == [(0, "None")] * 4, [r.output for r in results]
    assert old != []
    assert dropped != []
    document = json.loads(shown.stdout)
    dry_run = json.loads(predicted.stdout)
    outcomes = {row["name"]: row["outcome"] for row in document["stages"] if "outcome" in row}
    assert outcomes == {name: stage["outcome"] for name, stage in dry_run["stages"].items()}
    assert outcomes == {"p/split": "skip", "p/part@y": "skip"}
    assert list(dry_run["would_remove"]) == ["p/part@z"]
    assert {
        "targeted": _helper_reports(shown.stdout),
        "untargeted": _helper_reports(untargeted.stdout),
    } == {
        "targeted": (["p/part@z"], [map_removal_project.removed_stage_report(len(old))]),
        "untargeted": (["p/count@a"], [map_removal_project.removed_stage_report(len(dropped))]),
    }
    assert text.stdout.splitlines()[:3] == [
        "Pipeline Status",
        "  2 stages: 2 cached, 0 stale",
        "  1 orphaned instance of mapped stages",
    ]


@pytest.mark.parametrize(
    "written",
    [
        pytest.param({"json.py": ""}, id="the-pool-refuses-to-start"),
        pytest.param({}, id="the-pool-starts-control"),
    ],
)
def test_status_names_the_old_instance_a_run_removes_before_its_pool_refuses_to_start(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, written: dict[str, str]
) -> None:
    """The run of every stage removes p/count@a, an old instance of p/count, before any stage,
    then sends p/count, which has no lock, to a worker, where its pool starts. With `json.py` in
    the project root, which hides a module the workers import, the pool refuses to start there,
    after that removal: `pivot status` names p/count@a orphaned, as where the pool starts.
    p/split, which reads p/count@a's output, cannot run, so in both the run leaves p/split's lock
    listing y alone and p/part@z's lock, which status counts among those of removed stages."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_split_over_an_old_instance(runner, root)
        for name, text in written.items():
            (root / name).write_text(text)
        dropped = map_removal_project.instance_files(root, "p/part@z")
        untargeted = runner.invoke(cli.cli, ["status", "--json"])

    assert untargeted.exit_code == 0, untargeted.output
    assert dropped != []
    assert _helper_reports(untargeted.stdout) == (
        ["p/count@a"],
        [map_removal_project.removed_stage_report(len(dropped))],
    )


# p/wide is mapped over p/plan's directory; p/split reads held, a link into p/wide@a's output, and
# writes a directory, over which p/part is mapped
# Synthetic gate coverage: registry metadata gives plain p/before a dependency on the template
# placeholder data/p/wide.yaml, which no instance writes. Compose would map p/before too.
_SPLIT_OVER_A_WAITING_INSTANCE_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def wide(entry: dict[str, int]) -> dict[str, int]:
    return {"wide": entry["value"]}


@stage
def before(entry: dict[str, int]) -> str:
    return str(entry["wide"])


@stage
def split(
    held: pathlib.Path,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"y.yaml": {"value": len(held.read_text())}}


@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


with Pipeline("p") as pipeline:
    source = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    wide(pipeline.map(source))
    before(source["a.yaml"])
    part(pipeline.map(split(pipeline.input("held", path="data/held.yaml", t=pathlib.Path))))

pipeline.get_stage("p/before")["deps"]["entry"] = pipeline.get_template("p/wide")["info"]["outs"][0]
pipeline.invalidate_dag_cache()
"""


@pytest.mark.parametrize(
    ("kept", "removed"),
    [
        pytest.param(("y",), ["p/part@z"], id="key-z-left-the-listing"),
        pytest.param(("y", "z"), [], id="listing-keeps-z"),
    ],
)
def test_status_of_a_mapped_stage_names_the_orphan_its_run_removes_behind_a_waiting_one(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    kept: tuple[str, ...],
    removed: list[str],
) -> None:
    """p/plan, p/wide (over key a), p/split and p/part (over keys y and z) are committed, then
    p/split over ``kept`` alone; p/plan's input changed since, so p/plan runs and p/wide waits on
    it. data/held, which p/split reads, is a link into p/wide@a's output. Synthetic registry
    metadata gives plain p/before, registered before p/split, a dependency on p/wide's template
    placeholder data/p/wide.yaml. The DAG is typed and acyclic, but no instance writes that
    placeholder: this is gate coverage, not supported executable dependency semantics. The
    whole-plan walk takes p/wide before p/split, so p/split waits on p/wide and p/part stays
    unexpanded. A run of p/part reaches neither p/before nor p/wide: it skips p/split, expands
    p/part over ``kept`` and removes p/part@z where z left the listing. Targeted status names
    exactly those orphans, with no lock-file line; untargeted status still names no orphan.
    """
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_SPLIT_OVER_A_WAITING_INSTANCE_PIPELINE)
        orphan_removal._plan_files(root, ("a",))
        (root / "data" / "p" / "wide@a.yaml").write_text("wide: 1\n")
        (root / "data" / "held.yaml").symlink_to(pathlib.Path("p") / "wide@a.yaml")
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None
        assert pipeline.list_stages() == ["p/plan", "p/before", "p/split"]
        assert pipeline.list_templates() == ["p/wide", "p/part"]
        stage_dag = pipeline.build_dag()
        assert sorted(stage_dag.edges()) == [
            ("p/before", "p/wide"),
            ("p/part", "p/split"),
            ("p/wide", "p/plan"),
        ]
        assert engine_graph.get_execution_order(stage_dag) == [
            "p/plan",
            "p/wide",
            "p/before",
            "p/split",
            "p/part",
        ]
        split = root / "data" / "p" / "split"
        split.mkdir()
        for key in ("y", "z"):
            (split / f"{key}.yaml").write_text("value: 1\n")
            (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
        committed = [
            runner.invoke(cli.cli, ["commit", target])
            for target in ("p/plan", "p/wide", "p/split", "p/part")
        ]
        for key in {"y", "z"}.difference(kept):
            (split / f"{key}.yaml").unlink()
        committed.append(runner.invoke(cli.cli, ["commit", "p/split"]))
        (root / "data" / "raw" / "plan.yaml").write_text("a: 2\n")
        shown = runner.invoke(cli.cli, ["status", "p/part", "--json"])
        predicted = runner.invoke(cli.cli, ["repro", "p/part", "--dry-run", "--json"])
        untargeted = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "p/part", "--jsonl"])
        left = sorted(path.stem.removeprefix("part@") for path in split.parent.glob("part@*.yaml"))

    assert [result.exit_code for result in committed] == [0] * 5, [r.output for r in committed]
    results = (shown, predicted, untargeted, ran)
    assert [r.exit_code for r in results] == [0] * 4, [r.output for r in results]
    assert list(json.loads(predicted.stdout).get("would_remove", {})) == removed
    assert _helper_reports(shown.stdout) == (removed, [])
    assert _helper_reports(untargeted.stdout) == ([], [])
    assert left == list(kept), ran.output


def test_dry_run_shows_a_mapped_stage_the_run_holds_back_behind_a_stage_it_fails_as_blocked(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """p/count is registered again with no map, so the run of every stage removes p/count@a
    before any stage: p/split, which reads its output, cannot run, so the run blocks p/part,
    mapped over p/split's directory, and never expands it. `pivot repro --dry-run` lists p/part
    as a stage the run blocks, waiting on p/split, in its text and its JSON document, and `pivot
    status --explain` labels it so, with the reason `pivot status --json` gives it."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _helper_split_over_an_old_instance(runner, root)
        shown = runner.invoke(cli.cli, ["status", "--json"])
        dry_json = runner.invoke(cli.cli, ["repro", "--dry-run", "--json"])
        dry_text = runner.invoke(cli.cli, ["repro", "--dry-run"])
        explained = runner.invoke(cli.cli, ["status", "--explain"])

    results = (shown, dry_json, dry_text, explained)
    assert [result.exit_code for result in results] == [0] * 4, [r.output for r in results]
    rows = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}
    assert (rows["p/split"]["outcome"], rows["p/part"]["status"]) == ("cannot_run", "not_expanded")
    reason = rows["p/part"]["reason"]
    assert json.loads(dry_json.stdout)["stages"]["p/part"] == {
        "would_run": True,
        "reason": reason,
        "outcome": "waits",
        "run_key": None,
        "waits_on": ["p/split"],
    }
    assert f"  p/part: would be blocked ({reason})" in dry_text.stdout.splitlines(), dry_text.stdout
    assert helpers.explained_stages(explained.stderr)["p/part"] == {
        "Status": "WILL BE BLOCKED",
        "Reason": reason,
    }


@pytest.mark.parametrize("modes", [["hardlink"], ["hardlink", "symlink"]])
def test_status_names_the_link_refusal_the_run_meets_restoring_an_edited_output(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    modes: list[str],
) -> None:
    """p/make's output was edited by hand, so the run restores it from the cache; the cache is on
    a mount where this project cannot register, and the checkout modes hold no copy, so the run
    refuses to link the object and fails p/make: `pivot status` says so first, with the run's
    reason, and the edited output stays."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        helpers.edited_producer(runner, root)
        config_path = root / ".pivot" / "config.yaml"
        config_path.write_text(yaml.safe_dump({"cache": {"checkout_mode": modes}}))
        helpers.register_on_a_read_only_mount(monkeypatch, root / ".pivot" / "cache")

        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])

        assert shown.exit_code == 0, shown.output
        assert ran.exit_code == 1, ran.output
        rows = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}
        completed = helpers.completed_stages(ran.stdout)["p/make"]
        reason = completed["reason"]
        assert isinstance(reason, str), completed
        assert completed["status"] == "failed", completed
        assert "Refusing to link" in reason, completed
        made = rows["p/make"]
        assert (made["status"], made["outcome"], made["reason"]) == ("stale", "restore", reason), (
            made,
            completed,
        )
        assert (root / "data" / "p" / "make.txt").read_text() == "HAND EDITED"


def test_status_names_the_link_refusal_under_the_register_root_of_a_linked_store(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache's `files/` is a link to a store elsewhere, whose parent holds the cache's
    register, on a mount where this project cannot register; no COPY is among the checkout
    modes, and p/make's output is missing under its matching lock. The run's registration
    refuses links into the cache root and into the register root, so its restore refuses to
    link the object, whose real path is in the store, and fails p/make: `pivot status` says so
    first, with the run's reason."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        helpers.edited_producer(runner, root)
        (root / "data" / "p" / "make.txt").unlink()
        store = tmp_path / "store" / "files"
        store.parent.mkdir()
        files = root / ".pivot" / "cache" / "files"
        files.rename(store)
        files.symlink_to(store)
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"cache": {"checkout_mode": ["hardlink"]}})
        )
        helpers.register_on_a_read_only_mount(monkeypatch, root / ".pivot" / "cache")

        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])

        assert shown.exit_code == 0, shown.output
        assert ran.exit_code == 1, ran.output
        completed = helpers.completed_stages(ran.stdout)["p/make"]
        reason = completed["reason"]
        assert isinstance(reason, str), completed
        assert (completed["status"], reason.startswith("Refusing to link")) == ("failed", True)
        made = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}["p/make"]
        assert (made["status"], made["outcome"], made["reason"]) == ("stale", "restore", reason)
        assert not (root / "data" / "p" / "make.txt").exists()


# p/plan writes a directory
_PLAN_DIRECTORY_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


with Pipeline("p") as pipeline:
    plan(pipeline.input("plan.yaml", t=dict[str, int]))
"""


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 object")
def test_status_foresees_a_refused_cache_copied_file_by_file_with_symlink_first(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checkout modes are symlink then copy, and the cache holds p/plan's output as a whole
    tree, one of whose member objects this user cannot read; p/plan's output is missing under
    its matching lock, and the cache is on a mount where this project cannot register. The
    run's registration refuses links into the cache, so its restore links no whole tree there:
    it copies the files one by one, meets the unreadable object and fails p/plan. `pivot status`
    reads the register though COPY is among the modes, and says so first, in the run's words."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_PLAN_DIRECTORY_PIPELINE)
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"cache": {"checkout_mode": ["symlink", "copy"]}})
        )
        output = root / "data" / "p" / "plan"
        for relative, text in (
            ("data/raw/plan.yaml", "a: 1\nb: 2\n"),
            ("data/p/plan/a.yaml", "value: 1\n"),
            ("data/p/plan/b.yaml", "value: 2\n"),
        ):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(text)
        committed = runner.invoke(cli.cli, ["commit"])
        assert committed.exit_code == 0, committed.output
        locked = lock.StageLock("p/plan", lock.get_stages_dir(root / ".pivot")).read(foresee=None)
        assert locked is not None
        (record,) = locked["output_hashes"].values()
        assert "nfiles" in record
        files = root / ".pivot" / "cache" / "files"
        assert cache.tree_path(files, record["hash"]).is_dir(), "the cache holds the whole tree"
        members = cache.cached_listing(files, record, published=None)
        assert members is not None
        unreadable = cache.get_cache_path(files, members["files"][0]["hash"])
        if output.is_symlink():
            output.unlink()
        else:
            shutil.rmtree(output)
        unreadable.chmod(0)
        helpers.register_on_a_read_only_mount(monkeypatch, root / ".pivot" / "cache")

        shown = runner.invoke(cli.cli, ["status", "--json"])
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])

        assert shown.exit_code == 0, shown.output
        assert ran.exit_code == 1, ran.output
        completed = helpers.completed_stages(ran.stdout)["p/plan"]
        reason = completed["reason"]
        assert isinstance(reason, str), completed
        assert completed["status"] == "failed", completed
        assert str(unreadable) in reason, completed
        planned = {row["name"]: row for row in json.loads(shown.stdout)["stages"]}["p/plan"]
        assert (planned["status"], planned["outcome"], planned["reason"]) == (
            "stale",
            "restore",
            reason,
        )
        assert not output.exists()


def _helper_made_elsewhere() -> str:
    return "made elsewhere"


def test_stage_decisions_refuses_a_pipeline_included_from_another_root_as_the_run_does(
    set_project_root: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pipeline included from another root would keep its stage's state in that root's state
    directory. The library run refuses such a pipeline before any stage
    (`executor.run(pipeline=...)`), so `stage_decisions` refuses it with the run's error, naming
    no stage's outcome."""
    other = tmp_path_factory.mktemp("other")
    (other / ".pivot").mkdir()
    with compose.Pipeline("other", root=other) as included:
        compose.stage(_helper_made_elsewhere)()
    pipeline = compose.Pipeline("all", root=set_project_root)
    pipeline.include(included)
    monkeypatch.chdir(set_project_root)

    with pytest.raises(exceptions.PipelineConfigError, match=r"sets root=") as ran:
        executor.run(pipeline=pipeline)
    with pytest.raises(exceptions.PipelineConfigError) as decided:
        api.stage_decisions(pipeline)

    assert str(decided.value) == str(ran.value)


def test_the_start_check_holds_back_a_child_logger_with_its_own_level(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The block `pivot status` asks the run's start in holds back every warning of a `pivot`
    logger, a child logger whose level an embedder set to WARNING included, a read's warning
    through it too, and gives that logger its own level back after it."""
    child = logging.getLogger("pivot.test_cli_status.embedder_child")
    child.setLevel(logging.WARNING)
    try:
        with caplog.at_level(logging.WARNING, logger="pivot"):
            with cli_status._warnings_held_back():
                child.warning("a warning of the start check")
                read_warnings.warn_once(child, tmp_path / "record", 1, "record is stale")
                held = [record.getMessage() for record in caplog.records]
            child.warning("after the check")
            read_warnings.warn_once(child, tmp_path / "record", 1, "record is stale")

        assert held == []
        assert child.level == logging.WARNING
        assert [record.getMessage() for record in caplog.records] == [
            "after the check",
            "record is stale",
        ]
    finally:
        child.setLevel(logging.NOTSET)
