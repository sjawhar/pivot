"""Tests for pivot repro CLI command."""

from __future__ import annotations

import contextlib
import decimal
import errno
import functools
import io
import json
import logging
import os
import pathlib
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import typing
from typing import TYPE_CHECKING, Annotated

import click
import click.testing
import numpy as np
import pandas as pd
import pytest
import rich.live
import watchfiles
import yaml

from conftest import isolated_pivot_dir, send_rpc
from pivot import api, cli, compose, discovery, exceptions, executor, loaders, types
from pivot.cli import _run_common
from pivot.engine import agent_rpc, engine, sinks
from pivot.engine import types as engine_types
from pivot.storage import cache, lock, track
from tests import helpers
from tests.cli import probe_helpers
from tests.integration import serve_test_support

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pytest_mock import MockerFixture


# =============================================================================
# Module-level stage functions (required for pickling)
# =============================================================================


@compose.stage
def stage_a() -> str:
    return "a"


@compose.stage
def stage_b(dep: str) -> str:
    return "b"


@compose.stage
def stage_c(dep: str) -> str:
    return "c"


@compose.stage
def process(input_file: str) -> str:
    return "done"


@compose.stage
def printer() -> str:
    # This will be captured and should appear in output
    sys.stdout.write("Processing data...\n")
    sys.stdout.flush()
    return "done"


@compose.stage
def warner() -> str:
    sys.stderr.write("Warning: something happened\n")
    sys.stderr.flush()
    return "done"


@compose.stage
def quiet() -> str:
    sys.stdout.write("This should not appear\n")
    sys.stdout.flush()
    return "done"


@compose.stage
def frame_metric() -> Annotated[pd.DataFrame, compose.metric]:
    return pd.DataFrame({"value": [1.0]})


@compose.stage
def open_ended_dims() -> pd.DataFrame:
    valid_to = np.array(["9999-12-31", "2024-01-01"], dtype="datetime64[us]")
    return pd.DataFrame({"k": ["a", "b"], "valid_to": valid_to})


@compose.stage
def current_dims(dims: pd.DataFrame) -> list[str]:
    return [str(k) for k in dims.loc[dims["valid_to"] > pd.Timestamp("2025-01-01"), "k"]]


@compose.stage
def matrix() -> pd.DataFrame:
    return pd.DataFrame(np.array([[1.5, 2.5], [3.5, 4.5]]))


@compose.stage
def first_col(m: pd.DataFrame) -> list[float]:
    return [float(value) for value in m[0]]


@compose.stage
def chatty_lossy() -> pd.DataFrame:
    for row in range(60):
        logging.getLogger("etl").warning("skipping malformed row %d", row)
    return pd.DataFrame({"price": [decimal.Decimal("0.1")]})


_EMPTY_PIPELINE = (
    "from pivot.compose import Pipeline\n\nwith Pipeline('test') as pipeline:\n    pass\n"
)

_DEEP_OUTPUT_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def make() -> dict:
    return {"made": True}


with Pipeline("deep") as pipeline:
    make()
"""


def test_repro_skips_an_oversized_output_hash_cache_key(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An output path above LMDB's key limit still produces a successful committed run."""
    root = tmp_path / ("a" * 200) / ("b" * 200) / ("c" * 80)
    root.mkdir(parents=True)
    with isolated_pivot_dir(runner, root):
        pathlib.Path("pipeline.py").write_text(_DEEP_OUTPUT_PIPELINE)

        first = runner.invoke(cli.cli, ["repro"])
        second = runner.invoke(cli.cli, ["repro"])

        assert first.exit_code == 0, first.output
        assert "1 ran" in first.output, first.output
        assert pathlib.Path(".pivot", "stages", "deep", "make.lock").exists()
        assert second.exit_code == 0, second.output
        assert "0 ran, 1 cached" in second.output, second.output


def _output(pipeline: compose.Pipeline, stage_name: str) -> pathlib.Path:
    return pipeline.root / "data" / "test" / f"{stage_name}.txt"


def _register_a(pipeline: compose.Pipeline) -> None:
    with pipeline:
        stage_a()


def _register_a_b_c(pipeline: compose.Pipeline) -> None:
    with pipeline:
        stage_c(stage_b(stage_a()))


def _write_input(pipeline: compose.Pipeline) -> pathlib.Path:
    path = pipeline.root / "data" / "raw" / "input.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("data")
    return path


def _register_process(pipeline: compose.Pipeline) -> None:
    with pipeline:
        process(pipeline.input("input.txt", t=str))


def _run_process_then_track_and_delete_input(pipeline: compose.Pipeline) -> None:
    """Run `process`, write a .pvt for its input, then delete the input (CI scenario)."""
    input_path = _write_input(pipeline)
    _register_process(pipeline)
    results = executor.run(pipeline=pipeline)
    assert results["test/process"]["status"] == "ran", results

    input_hash, _ = cache.hash_file(input_path)
    pvt_data = track.PvtData(path="input.txt", hash=input_hash, size=4)
    track.write_pvt_file(input_path.parent / "input.txt.pvt", pvt_data)

    input_path.unlink()


# =============================================================================
# Basic Command Tests
# =============================================================================


def test_repro_runs_entire_pipeline(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro without arguments runs entire pipeline."""
    _register_a_b_c(mock_discovery)

    result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").read_text() == "a"
    assert _output(mock_discovery, "stage_b").read_text() == "b"
    assert _output(mock_discovery, "stage_c").read_text() == "c"


def test_repro_runs_stage_with_dependencies(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro STAGE runs stage and its dependencies."""
    _register_a_b_c(mock_discovery)

    # Run only stage_b - should also run stage_a
    result = runner.invoke(cli.cli, ["repro", "test/stage_b"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").exists(), "Dependency should have been created"
    assert _output(mock_discovery, "stage_b").exists(), "Target stage should have run"
    assert not _output(mock_discovery, "stage_c").exists(), "Downstream stage should NOT run"


def test_repro_bare_stage_name_runs_stage_with_dependencies(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro resolves a bare stage name to its qualified form (names.resolve_target)."""
    _register_a_b_c(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "stage_b"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").exists()
    assert _output(mock_discovery, "stage_b").exists()
    assert not _output(mock_discovery, "stage_c").exists()


# =============================================================================
# Dry Run Tests
# =============================================================================


def test_repro_dry_run_shows_what_would_run(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --dry-run shows what would run without executing."""
    with mock_discovery:
        stage_b(stage_a())

    result = runner.invoke(cli.cli, ["repro", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "Would run:" in result.output
    assert "test/stage_a" in result.output
    assert "test/stage_b" in result.output
    assert not _output(mock_discovery, "stage_a").exists(), "Should not create files"


def test_repro_dry_run_json_output(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --dry-run --json outputs JSON format."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--dry-run", "--json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert "stages" in data
    assert "test/stage_a" in data["stages"]


def test_repro_dry_run_allow_missing_uses_pvt_hash(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --dry-run --allow-missing uses .pvt hash when dep file is missing."""
    _run_process_then_track_and_delete_input(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--dry-run", "--allow-missing"])

    # Should show "would skip" not "Missing deps"
    assert "Missing deps" not in result.output, f"Got: {result.output}"
    assert "would skip" in result.output.lower(), f"Got: {result.output}"


def test_repro_reports_paths_for_multiple_missing_pipeline_inputs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Plain repro formats every missing input path from its error group."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(
            """
from pivot.compose import Pipeline, stage


@stage
def combine(left: str, extra: str) -> str:
    return left + extra


with Pipeline("demo") as pipeline:
    left = pipeline.input("left.csv", path="missing/left.csv", t=str)
    extra = pipeline.input("extra.csv", path="missing/extra.csv", t=str)
    combine(left, extra)
"""
        )

        result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code != 0
    assert "2 missing dependency error(s):" in result.output
    assert "input 'left.csv' (path missing/left.csv)" in result.output
    assert "input 'extra.csv' (path missing/extra.csv)" in result.output
    assert "Tip: Ensure all dependency files exist or are produced by other stages" in result.output


# Pipeline "demo" stage "x" field "y" and pipeline "demo/x" stage "y" both map to
# data/demo/x/y.jsonl.
_COLLIDING_OUTPUTS_PIPELINE = """
from typing import TypedDict

import pandas as pd

from pivot import Pipeline, stage


class XResult(TypedDict):
    y: pd.DataFrame


@stage
def x(raw: pd.DataFrame) -> XResult:
    out = raw.copy()
    out["who"] = "x field y"
    return {"y": out}


@stage
def y(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out["who"] = "stage y"
    return out


with Pipeline("demo/x") as inner:
    y(inner.input("t.csv"))

with Pipeline("demo") as pipeline:
    x(pipeline.input("t.csv"))

pipeline.include(inner)
"""


def test_repro_refuses_two_outputs_that_map_to_one_path(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Two artifacts resolving to one workspace file fail at load, naming both, before any write."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "t.csv").write_text("a\n1\n")
        pathlib.Path("pipeline.py").write_text(_COLLIDING_OUTPUTS_PIPELINE)

        result = runner.invoke(cli.cli, ["repro"])
        shared_file_written = (cwd / "data" / "demo" / "x" / "y.jsonl").exists()

    assert result.exit_code != 0, result.output
    assert "Output path conflict" in result.output, result.output
    assert "'demo/x:y'" in result.output, result.output
    assert "'demo/x/y'" in result.output, result.output
    assert "data/demo/x/y.jsonl" in result.output, result.output
    assert not shared_file_written, "Neither stage may run once their paths collide"


_ALIASED_INPUT_PIPELINE = """
import pandas as pd

from pivot import Pipeline, stage


@stage
def join(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([left, right])


with Pipeline("demo") as pipeline:
    join(pipeline.input("t.csv"), pipeline.input("alias", path="data/raw/t.csv"))
"""


def test_list_refuses_two_input_names_bound_to_one_path(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Two input names on one file fail at load with a binding conflict, not mid-repro."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "t.csv").write_text("a\n1\n")
        pathlib.Path("pipeline.py").write_text(_ALIASED_INPUT_PIPELINE)

        result = runner.invoke(cli.cli, ["list"])

    assert result.exit_code != 0, result.output
    assert (
        "Input binding conflict: inputs 't.csv' and 'alias' are both bound to 'data/raw/t.csv'"
        in result.output
    ), result.output
    assert "ExceptionGroup" not in result.output, result.output


# Pipeline "raw": stage "s" writes data/raw/s.jsonl, which is also the default binding of
# pipeline.input("s.jsonl"); an explicit path to another stage's output collides the same way.
_INPUT_ON_OUTPUT_PIPELINE = """
import pandas as pd

from pivot import Pipeline, stage


@stage
def s(seed: pd.DataFrame) -> pd.DataFrame:
    return seed


@stage
def t(data: pd.DataFrame) -> pd.DataFrame:
    return data


with Pipeline("raw") as pipeline:
    s(pipeline.input("seed.csv"))
    t(INPUT)
"""


@pytest.mark.parametrize(
    ("input_call", "input_name", "path", "output"),
    [
        pytest.param(
            'pipeline.input("s.jsonl")', "s.jsonl", "data/raw/s.jsonl", "raw/s", id="default-path"
        ),
        pytest.param(
            'pipeline.input("copy", path="data/raw/s.jsonl")',
            "copy",
            "data/raw/s.jsonl",
            "raw/s",
            id="explicit-path",
        ),
        pytest.param(
            'pipeline.input("dir", path="data/raw")',
            "dir",
            "data/raw",
            "raw/s",
            id="input-contains-output",
        ),
    ],
)
def test_list_refuses_an_input_bound_to_an_output_path(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    input_call: str,
    input_name: str,
    path: str,
    output: str,
) -> None:
    """An input on, inside, or around another stage's output fails at load, naming both."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "seed.csv").write_text("a\n1\n")
        pathlib.Path("pipeline.py").write_text(
            _INPUT_ON_OUTPUT_PIPELINE.replace("INPUT", input_call)
        )

        result = runner.invoke(cli.cli, ["list"])

    assert result.exit_code != 0, result.output
    assert "Output path conflict" in result.output, result.output
    assert f"input '{input_name}'" in result.output, result.output
    assert f"'{output}'" in result.output, result.output
    assert path in result.output, result.output


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "@stage\ndef s(previous: dict) -> dict:\n    return previous\n\n\n"
            + 'with Pipeline("demo") as pipeline:\n    s(previous=pipeline.previous())\n',
            "uses p.previous() but the return value is not tagged incremental",
            id="previous-on-untagged-return",
        ),
        pytest.param(
            "from typing import Annotated\n\nfrom pivot import incremental\n\n\n"
            + "@stage\ndef s(a: dict, b: dict) -> Annotated[dict, incremental]:\n"
            + "    return a\n\n\n"
            + 'with Pipeline("demo") as pipeline:\n'
            + "    s(a=pipeline.previous(), b=pipeline.previous())\n",
            "parameters 'a' and 'b' both bind p.previous() to the return value",
            id="previous-bound-twice",
        ),
        pytest.param(
            "@stage\ndef s(raw: pd.DataFrame) -> pd.DataFrame:\n    return raw\n\n\n"
            + "@stage\ndef t(rows: pd.DataFrame) -> pd.DataFrame:\n    return rows\n\n\n"
            + 'with Pipeline("demo") as pipeline:\n    t(s(pipeline.input("t.csv")).rows)\n',
            "Stage 's' has no output 'rows': it has a single output, the return value",
            id="attribute-on-single-output",
        ),
        pytest.param(
            "@stage\ndef s(raw: pd.DataFrame) -> pd.DataFrame:\n    return raw\n\n\n"
            + "@stage\ndef t(rows: pd.DataFrame) -> pd.DataFrame:\n    return rows\n\n\n"
            + 'with Pipeline("demo") as pipeline:\n    t(s(pipeline.input("t.csv"))["rows"])\n',
            "Stage 's' has no output 'rows': it has a single output, the return value",
            id="item-on-single-output",
        ),
    ],
)
def test_list_names_a_single_output_as_the_return_value(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, body: str, expected: str
) -> None:
    """Errors about a stage's single output never show the internal key '_single'."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "t.csv").write_text("a\n1\n")
        pathlib.Path("pipeline.py").write_text(
            "import pandas as pd\n\nfrom pivot import Pipeline, stage\n\n\n" + body
        )

        result = runner.invoke(cli.cli, ["list"])

    assert result.exit_code != 0, result.output
    # Quoted: the temp directory name ("test_list_names_a_single_output...") contains the bare word.
    assert repr(compose.SINGLE_OUTPUT_KEY) not in result.output, result.output
    assert expected in result.output, result.output


_SUB_ROOTED_PIPELINE = """
import pathlib

import pandas as pd

from pivot.compose import Pipeline, stage


@stage
def double(x: pd.DataFrame) -> pd.DataFrame:
    return x * 2


with Pipeline("sub", root=pathlib.Path(__file__).parent) as pipeline:
    double(pipeline.input("x.csv"))
"""


@pytest.mark.parametrize(
    "raw_dir",
    [
        pytest.param("sub/data/raw", id="input-under-the-pipeline-root"),
        pytest.param("data/raw", id="input-under-the-project-root"),
    ],
)
def test_repro_refuses_a_pipeline_rooted_below_the_project(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_dir: str,
) -> None:
    """root= that is not the project root would split locks, StateDB and outputs: refuse it."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / raw_dir).mkdir(parents=True)
        (cwd / raw_dir / "x.csv").write_text("a\n1\n")
        (cwd / "sub").mkdir(exist_ok=True)
        (cwd / "sub" / "pipeline.py").write_text(_SUB_ROOTED_PIPELINE)
        monkeypatch.chdir(cwd / "sub")

        result = runner.invoke(cli.cli, ["repro"])

        assert result.exit_code == 1, result.output
        assert "Pipeline 'sub' sets root=" in result.output, result.output
        assert "always uses the project's .pivot and data/" in result.output, result.output
        assert "remove root=" in result.output, result.output
        assert not list(cwd.rglob("*.lock")), "no stage may run, so no lock is written"
        assert not (cwd / "data" / "sub").exists(), "no output is written"
        assert not (cwd / "sub" / "data" / "sub").exists(), "no output is written"


def test_repro_of_a_pipeline_file_refuses_a_root_below_the_project(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """`pivot repro sub/pipeline.py` loads the file directly; it is refused the same way."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "x.csv").write_text("a\n1\n")
        (cwd / "sub").mkdir()
        (cwd / "sub" / "pipeline.py").write_text(_SUB_ROOTED_PIPELINE)
        (cwd / "pipeline.py").write_text(
            "from pivot.compose import Pipeline\n\nwith Pipeline('top') as pipeline:\n    pass\n"
        )

        result = runner.invoke(cli.cli, ["repro", "sub/pipeline.py"])

        assert result.exit_code == 1, result.output
        assert "Pipeline 'sub' sets root=" in result.output, result.output
        assert not list(cwd.rglob("*.lock")), "no stage may run, so no lock is written"


# A pipeline included from its own root, sub, holding only a mapped stage, whose instances would
# keep their state in sub/.pivot
_INCLUDED_MAPPED_ROOT_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


with Pipeline("top") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))

with Pipeline("sub", root=pathlib.Path(__file__).parent / "sub") as sub:
    cut(sub.map(planned))

pipeline.include(sub)
"""


def _helper_decisions_of_the_discovered_pipeline() -> None:
    """``api.stage_decisions`` of the pipeline discovery finds in the current project."""
    pipeline = discovery.discover_pipeline()
    assert pipeline is not None, "the project defines a pipeline"
    api.stage_decisions(pipeline)


def test_repro_status_and_stage_decisions_refuse_a_mapped_stage_included_from_its_own_root(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A pipeline included from its own root, sub, holding only a mapped stage, would keep each
    instance's lock and StateDB in sub/.pivot, outside the project's state directory. Discovery
    refuses it as it refuses such a plain stage (``discovery._require_project_state``), so
    ``pivot repro``, ``pivot status`` and ``stage_decisions`` of the discovered pipeline all give
    that one error, before any stage, writing no lock and no sub/.pivot."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_INCLUDED_MAPPED_ROOT_PIPELINE)
        plan_input = cwd / "data" / "raw" / "plan.yaml"
        plan_input.parent.mkdir(parents=True)
        plan_input.write_text("a: 1\n")
        (cwd / "sub").mkdir()

        with pytest.raises(exceptions.PipelineConfigError) as decided:
            _helper_decisions_of_the_discovered_pipeline()
        ran = runner.invoke(cli.cli, ["repro"])
        shown = runner.invoke(cli.cli, ["status"])

        refusal = str(decided.value)
        assert "'sub/cut'" in refusal, refusal
        assert f"root={cwd / 'sub'}," in refusal, refusal
        assert (ran.exit_code, shown.exit_code) == (1, 1), ran.output + shown.output
        assert refusal in ran.output, ran.output
        assert refusal in shown.output, shown.output
        assert not list(lock.get_stages_dir(cwd / ".pivot").rglob("*.lock")), "no stage ran"
        assert not (cwd / "sub" / ".pivot").exists()


_SYMLINKED_STATE_PIPELINE = """
from pivot.compose import Pipeline, stage


@stage
def copy(value: str) -> str:
    return value


with Pipeline("symlinked") as pipeline:
    copy(pipeline.input("value.txt", t=str))
"""


def test_repro_and_status_accept_a_symlinked_project_state_dir(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A `.pivot` symlink is a supported project-state layout."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "value.txt").write_text("value")
        (cwd / "pipeline.py").write_text(_SYMLINKED_STATE_PIPELINE)
        state_dir = cwd.parent / f"{cwd.name}-state"
        (cwd / ".pivot").rename(state_dir)
        (cwd / ".pivot").symlink_to(state_dir, target_is_directory=True)

        repro = runner.invoke(cli.cli, ["repro"])
        status = runner.invoke(cli.cli, ["status"])

    assert repro.exit_code == 0, repro.output
    assert status.exit_code == 0, status.output
    assert (cwd / "data" / "symlinked" / "copy.txt").read_text() == "value"


# =============================================================================
# Explain Mode Tests
# =============================================================================


def test_repro_explain_shows_detailed_breakdown(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --explain shows detailed stage explanations."""
    with mock_discovery:
        stage_b(stage_a())

    result = runner.invoke(cli.cli, ["repro", "--explain"])

    assert result.exit_code == 0, result.output
    # Explain mode shows more detailed output than dry-run
    assert "Stage: test/stage_a" in result.output
    assert "Stage: test/stage_b" in result.output
    assert "No previous run" in result.output


def test_repro_explain_allow_missing_uses_pvt_hash(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --explain --allow-missing uses .pvt hash when dep file is missing."""
    _run_process_then_track_and_delete_input(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--explain", "--allow-missing"])

    # Should NOT show error about missing deps
    assert "Missing deps" not in result.output, f"Got: {result.output}"
    assert result.exit_code == 0, f"Expected success, got: {result.output}"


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

_REFUSED_GROW = "  - p/grow: "
"""How a refusal starts the line that gives `p/grow`'s reason."""


def _helper_as_an_older_pivot_wrote_it(lock_path: pathlib.Path) -> None:
    """Rewrite a lock that records only files as an older pivot writes it: the same entries, at
    the top level, under schema 2."""
    document = yaml.safe_load(lock_path.read_text())
    document.update(document.pop("records", {}))
    document["schema_version"] = 2
    lock_path.write_text(yaml.safe_dump(document, sort_keys=False))


def _helper_refused_grow(result: click.testing.Result) -> tuple[int, list[str]]:
    """A command's exit code and each reason its refusal gives for `p/grow`, once."""
    lines = result.output.splitlines()
    reasons = {line.removeprefix(_REFUSED_GROW) for line in lines if line.startswith(_REFUSED_GROW)}
    return result.exit_code, sorted(reasons)


def test_repro_dry_run_and_explain_refuse_a_restart_proof(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An older pivot rewrote the lock of `p/grow`, an incremental stage, with this pivot's
    restart proof still beside it. `pivot repro --dry-run` and `pivot repro --explain` refuse
    before any stage, as `pivot repro` does, with the same reason, and nothing runs."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_GROW_PIPELINE)
        raw = root / "data" / "raw" / "in.txt"
        raw.parent.mkdir(parents=True)
        raw.write_text("a")
        first = runner.invoke(cli.cli, ["repro"])
        assert first.exit_code == 0, first.output
        _helper_as_an_older_pivot_wrote_it(root / ".pivot" / "stages" / "p" / "grow.lock")
        raw.write_text("b")
        output = root / "data" / "p" / "grow.txt"
        before = output.read_text()

        refused = {
            " ".join(argv): _helper_refused_grow(runner.invoke(cli.cli, argv))
            for argv in (["repro", "--dry-run"], ["repro", "--explain"], ["repro"])
        }

        reason = lock.restarted_reason(
            lock.StageLock("p/grow", pathlib.Path(".pivot", "stages")),
            [pathlib.Path(".pivot", "stages", "p", "grow.incremental")],
        )
        assert refused == {
            "repro --dry-run": (1, [reason]),
            "repro --explain": (1, [reason]),
            "repro": (1, [reason]),
        }
        assert output.read_text() == before, "a refused command ran p/grow"


# =============================================================================
# Option Validation Tests
# =============================================================================


def test_repro_allow_missing_requires_dry_run_or_explain(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --allow-missing without --dry-run or --explain is a usage error (exit 2): the option
    applies only to the predictions, so no run reaches the start with it."""
    _write_input(mock_discovery)
    _register_process(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--allow-missing"])

    assert result.exit_code == 2, result.output
    assert "--allow-missing can only be used with --dry-run or --explain" in result.output


_LEAVE_OUT_ALLOW_MISSING = "--allow-missing cannot be used with --all --keep-going"


def _state_dir_on_a_file(root: pathlib.Path) -> None:
    """`core.state_dir` names a regular file: the run refuses before any stage, exit 1."""
    (root / "afile").write_text("a regular file\n")
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: afile\n")


@pytest.mark.parametrize(
    ("args", "error"),
    [
        pytest.param(
            ["--allow-missing"],
            "--allow-missing can only be used with --dry-run or --explain",
            id="allow-missing-in-a-run",
        ),
        pytest.param(
            ["--all", "--keep-going", "--allow-missing", "--dry-run"],
            _LEAVE_OUT_ALLOW_MISSING,
            id="allow-missing-in-leave-out-mode",
        ),
        pytest.param(
            ["--fail-fast", "--keep-going"],
            "--fail-fast and --keep-going are mutually exclusive",
            id="fail-fast-and-keep-going",
        ),
        pytest.param(
            ["--watch", "--push"],
            "--push and --remote-run-cache do not work with --watch, --serve or --tui",
            id="push-in-a-session",
        ),
        pytest.param(
            ["--dry-run", "--push"], "--push cannot be used with --dry-run", id="push-in-a-dry-run"
        ),
    ],
)
def test_repro_usage_error_comes_before_the_state_directory_refusal(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    args: list[str],
    error: str,
) -> None:
    """A usage error (exit 2) comes before each refusal of the run, the refusal of an unusable
    `core.state_dir` (exit 1) included."""
    _register_process(mock_discovery)
    _state_dir_on_a_file(mock_discovery.root)

    result = runner.invoke(cli.cli, ["repro", *args])

    assert result.exit_code == 2, result.output
    assert error in result.output, result.output
    assert "core.state_dir" not in result.output, result.output


@pytest.mark.parametrize("prediction", ["--dry-run", "--explain"])
def test_repro_allow_missing_in_leave_out_mode_comes_before_the_remote_refusal(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner, prediction: str
) -> None:
    """--allow-missing in leave-out mode is a usage error (exit 2) before the run resolves its
    remote, which refuses `--remote-run-cache` where no remote is configured (exit 1)."""
    _register_process(mock_discovery)

    result = runner.invoke(
        cli.cli,
        ["repro", "--all", "--keep-going", "--allow-missing", "--remote-run-cache", prediction],
    )

    assert result.exit_code == 2, result.output
    assert _LEAVE_OUT_ALLOW_MISSING in result.output, result.output


@pytest.mark.parametrize(
    ("args", "error"),
    [
        pytest.param(
            ["repro", "--watch", "--serve", "--json", "--show-output"],
            "--show-output and --jsonl/--json are mutually exclusive",
            id="json-show-output",
        ),
        pytest.param(
            ["repro", "--watch", "--serve", "--json", "--tui"],
            "--tui and --jsonl are mutually exclusive",
            id="json-tui",
        ),
        pytest.param(
            ["repro", "--serve", "--json"],
            "--serve requires --watch mode",
            id="json-without-watch",
        ),
        pytest.param(
            ["repro", "--serve"], "--serve requires --watch mode", id="serve-without-watch"
        ),
    ],
)
def test_watch_serve_refusals(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    args: list[str],
    error: str,
) -> None:
    """A refused use of --serve, alone or with --json, exits non-zero, naming why, before any
    engine runs."""
    _register_a(mock_discovery)
    run = mocker.patch.object(engine.Engine, "run", autospec=True)

    result = runner.invoke(cli.cli, args)

    assert result.exit_code != 0, f"{args} should be refused:\n{result.output}"
    assert error in result.output, result.output
    run.assert_not_called()


# The passwords in the URLs of _WATCH_EVENTS. Each URL is built at run time, so no source line
# holds a URL with user-info. Stdout must not show either password.
_STAGE_SECRET = "SECRET123"
_STAGE_NETLOC = f"key:{_STAGE_SECRET}@bucket"
_RELOAD_SECRET = "PASS456"
_RELOAD_NETLOC = f"user:{_RELOAD_SECRET}@example.com"

# One watch run as the engine reports it: stage_a prints a line and runs, stage_b fails with a URL
# credential in its reason, stage_c is blocked, then an edit of pipeline.py fails to load with a
# URL credential in its error.
_WATCH_EVENTS: tuple[engine_types.OutputEvent, ...] = (
    engine_types.EngineStateChanged(
        type="engine_state_changed", state=engine_types.EngineState.ACTIVE
    ),
    engine_types.StageStarted(type="stage_started", stage="test/stage_a", index=1, total=3),
    engine_types.LogLine(
        type="log_line", stage="test/stage_a", line="hello from stage_a", is_stderr=False
    ),
    engine_types.StageCompleted(
        type="stage_completed",
        stage="test/stage_a",
        status=types.StageStatus.RAN,
        reason="ran",
        duration_ms=10.0,
        index=1,
        total=3,
        input_hash="abc123",
    ),
    engine_types.StageStarted(type="stage_started", stage="test/stage_b", index=2, total=3),
    engine_types.StageCompleted(
        type="stage_completed",
        stage="test/stage_b",
        status=types.StageStatus.FAILED,
        reason=f"cannot reach s3://{_STAGE_NETLOC}/p",
        duration_ms=5.0,
        index=2,
        total=3,
        input_hash=None,
    ),
    engine_types.StageCompleted(
        type="stage_completed",
        stage="test/stage_c",
        status=types.StageStatus.BLOCKED,
        reason="upstream 'test/stage_b' failed",
        duration_ms=0.0,
        index=3,
        total=3,
        input_hash=None,
    ),
    engine_types.EngineStateChanged(
        type="engine_state_changed", state=engine_types.EngineState.IDLE
    ),
    engine_types.PipelineReloaded(
        type="pipeline_reloaded",
        stages=["test/stage_a", "test/stage_b", "test/stage_c"],
        stages_added=[],
        stages_removed=[],
        stages_modified=[],
        error=f"SyntaxError at https://{_RELOAD_NETLOC}/pipeline.py",
    ),
)

# The stages of _WATCH_EVENTS
_WATCH_STAGES = ("test/stage_a", "test/stage_b", "test/stage_c")

# The sinks that write a run's stage lines to stdout
_OUTPUT_SINK_TYPES = (_run_common.JsonlSink, sinks.LiveConsoleSink, sinks.StaticConsoleSink)


async def _helper_run_watch_events(eng: engine.Engine, *, exit_on_completion: bool = True) -> None:
    """Stands in for ``Engine.run``: each sink of ``eng`` handles every event of
    ``_WATCH_EVENTS`` in order, each sink its own copy, then the session stops."""
    for event in _WATCH_EVENTS:
        for sink in eng.sinks:
            await sink.handle(event.copy())


def _helper_output_sinks(eng: engine.Engine) -> list[type[object]]:
    """The type of each sink of ``eng`` that writes stage lines to stdout."""
    return [type(sink) for sink in eng.sinks if isinstance(sink, _OUTPUT_SINK_TYPES)]


@pytest.mark.parametrize(
    ("prefix_args", "watch_args", "is_terminal", "output_sinks", "shown", "hidden"),
    [
        pytest.param(
            (),
            ("--json",),
            False,
            [_run_common.JsonlSink],
            (*_WATCH_STAGES, "s3://***@bucket/p", "https://***@example.com/pipeline.py"),
            (),
            id="json-pipe",
        ),
        pytest.param(
            (),
            ("--json",),
            True,
            [_run_common.JsonlSink],
            (*_WATCH_STAGES, "s3://***@bucket/p", "https://***@example.com/pipeline.py"),
            (),
            id="json-terminal",
        ),
        pytest.param(
            ("--quiet",),
            ("--json",),
            False,
            [_run_common.JsonlSink],
            (*_WATCH_STAGES, "s3://***@bucket/p", "https://***@example.com/pipeline.py"),
            (),
            id="json-quiet-pipe",
        ),
        pytest.param(
            ("--quiet",),
            ("--json",),
            True,
            [_run_common.JsonlSink],
            (*_WATCH_STAGES, "s3://***@bucket/p", "https://***@example.com/pipeline.py"),
            (),
            id="json-quiet-terminal",
        ),
        pytest.param(
            (),
            (),
            False,
            [sinks.StaticConsoleSink],
            _WATCH_STAGES,
            ("hello from stage_a",),
            id="text-pipe",
        ),
        pytest.param(
            (),
            (),
            True,
            [sinks.LiveConsoleSink],
            _WATCH_STAGES,
            ("hello from stage_a",),
            id="text-terminal",
        ),
        pytest.param(
            ("--quiet",),
            (),
            False,
            [],
            (),
            (*_WATCH_STAGES, "hello from stage_a"),
            id="text-quiet-pipe",
        ),
        pytest.param(
            ("--quiet",),
            (),
            True,
            [],
            (),
            (*_WATCH_STAGES, "hello from stage_a"),
            id="text-quiet-terminal",
        ),
        pytest.param(
            (),
            ("--show-output",),
            False,
            [sinks.StaticConsoleSink],
            (*_WATCH_STAGES, "hello from stage_a"),
            (),
            id="text-show-output-pipe",
        ),
    ],
)
def test_watch_output_is_the_same_with_and_without_serve(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    mocker: MockerFixture,
    prefix_args: tuple[str, ...],
    watch_args: tuple[str, ...],
    is_terminal: bool,
    output_sinks: list[type[object]],
    shown: tuple[str, ...],
    hidden: tuple[str, ...],
) -> None:
    """`repro --watch --serve` writes on stdout what `repro --watch` writes for the same run, in
    every output mode: with --json through the JSONL sink alone, under --quiet too and with no live
    display on a terminal, naming each stage and showing each URL with its user-info hidden;
    without it static or live console lines that name each stage, a stage's output only with
    --show-output, and no stage line under --quiet. In no mode does stdout show a URL's password.
    The serve session keeps its RPC source and its result sink."""
    _register_a_b_c(mock_discovery)
    mocker.patch(
        "rich.console.Console.is_terminal",
        new_callable=mocker.PropertyMock,
        return_value=is_terminal,
    )
    # Live's refresh thread redraws on a timer, so a slow run could draw one more frame
    mocker.patch.object(
        rich.live.Live,
        "__init__",
        functools.partialmethod(rich.live.Live.__init__, auto_refresh=False),
    )
    run = mocker.patch.object(
        engine.Engine, "run", autospec=True, side_effect=_helper_run_watch_events
    )

    watch_result = runner.invoke(cli.cli, [*prefix_args, "repro", "--watch", *watch_args])
    serve_result = runner.invoke(
        cli.cli, [*prefix_args, "repro", "--watch", "--serve", *watch_args]
    )

    assert watch_result.exit_code == 0, watch_result.output
    assert serve_result.exit_code == 0, serve_result.output
    assert serve_result.stdout == watch_result.stdout, (
        "--serve should not change what watch writes on stdout.\n"
        + f"watch:\n{watch_result.stdout}\nserve:\n{serve_result.stdout}"
    )
    for text in (*hidden, _STAGE_SECRET, _RELOAD_SECRET):
        assert text not in serve_result.stdout, (
            f"stdout should not show {text!r}:\n{serve_result.stdout}"
        )
    for text in shown:
        assert text in serve_result.stdout, f"stdout should show {text!r}:\n{serve_result.stdout}"

    assert run.call_count == 2, "each command should run one engine"
    watch_engine, serve_engine = (recorded.args[0] for recorded in run.call_args_list)
    assert _helper_output_sinks(watch_engine) == output_sinks, watch_engine.sinks
    assert _helper_output_sinks(serve_engine) == output_sinks, serve_engine.sinks
    serve_sinks = [type(sink) for sink in serve_engine.sinks]
    assert sinks.ResultCollectorSink in serve_sinks, "serve should still collect stage results"
    assert agent_rpc.AgentRpcSource in [type(source) for source in serve_engine.sources], (
        "serve should still answer RPC on its socket"
    )


def test_repro_serve_with_watch_uses_headless_mode(tmp_path: pathlib.Path) -> None:
    """repro --serve --watch starts an RPC-accessible headless daemon."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".pivot").mkdir()
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "input.txt").write_text("data")
    (tmp_path / "pipeline.py").write_text("""\
from __future__ import annotations

import pathlib

from pivot.compose import Pipeline, stage


@stage
def process(input_file: str) -> str:
    return input_file


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    process(pipeline.input("input.txt"))
""")

    socket_path = tmp_path / ".pivot" / "agent.sock"
    stdout_path = tmp_path / "serve.stdout"
    stderr_path = tmp_path / "serve.stderr"
    env = os.environ.copy()
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")

    # The child logs every RPC disconnect. Files avoid a PIPE filling and blocking it.
    with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--serve"],
            cwd=tmp_path,
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
        )

    try:
        response: dict[str, object] | None = None
        for _ in range(100):
            if socket_path.exists():
                try:
                    candidate = send_rpc(socket_path, "status")
                    if "result" in candidate:
                        response = candidate
                        break
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
            time.sleep(0.1)

        assert response is not None, (
            "Agent socket did not become RPC-ready within 10s.\n"
            + f"stdout: {stdout_path.read_text(errors='replace')}\n"
            + f"stderr: {stderr_path.read_text(errors='replace')}"
        )
        assert "result" in response
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_repro_serve_runs_stale_stages_at_startup(tmp_path: pathlib.Path) -> None:
    """repro --watch --serve runs stale stages once at startup without --force."""
    # Logs live outside the watched project so writing them triggers no watch events.
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".pivot").mkdir()
    raw_dir = project / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "input.txt").write_text("data")
    (project / "pipeline.py").write_text("""\
from __future__ import annotations

import pathlib

from pivot.compose import Pipeline, stage


@stage
def process(input_file: str) -> str:
    return input_file


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    process(pipeline.input("input.txt"))
""")

    output_path = project / "data" / "test" / "process.txt"
    stdout_path = tmp_path / "serve.stdout"
    stderr_path = tmp_path / "serve.stderr"
    env = os.environ.copy()
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")

    with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--serve"],
            cwd=project,
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
        )

    try:
        for _ in range(150):
            if output_path.exists():
                break
            time.sleep(0.1)

        assert output_path.exists(), (
            "Serve mode did not run the stale stage within 15s.\n"
            + f"stdout: {stdout_path.read_text(errors='replace')}\n"
            + f"stderr: {stderr_path.read_text(errors='replace')}"
        )
        assert output_path.read_text() == "data"
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _helper_wait_for(predicate: Callable[[], bool], what: str, logs: list[pathlib.Path]) -> None:
    for _ in range(300):
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError(
        f"{what} within 30s.\n" + "\n".join(path.read_text(errors="replace") for path in logs)
    )


def test_repro_serve_no_commit_rpc_run_writes_no_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An RPC run in `repro --watch --serve --no-commit` takes the session's --no-commit: a
    forced RPC run of the stage after the startup run writes no lock file either."""
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".pivot").mkdir()
    raw_dir = project / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "input.txt").write_text("data")
    (project / "pipeline.py").write_text("""\
from __future__ import annotations

import pathlib

from pivot.compose import Pipeline, stage


@stage
def process(input_file: str) -> str:
    return input_file


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    process(pipeline.input("input.txt"))
""")

    # A client connects by the socket's path relative to the project root: tmp_path can make the
    # absolute path longer than a socket address holds
    monkeypatch.chdir(project)
    socket_path = pathlib.Path(".pivot", "agent.sock")
    output_path = project / "data" / "test" / "process.txt"
    stages_dir = project / ".pivot" / "stages"
    logs = [tmp_path / "serve.stdout", tmp_path / "serve.stderr"]
    env = os.environ.copy()
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")

    with logs[0].open("wb") as stdout_file, logs[1].open("wb") as stderr_file:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--serve", "--no-commit"],
            cwd=project,
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
        )

    try:
        _helper_wait_for(output_path.exists, "The startup run wrote no output", logs)
        _helper_wait_for(
            lambda: serve_test_support.serve_state(socket_path) == "idle",
            "Serve did not go idle",
            logs,
        )
        assert not stages_dir.exists() or not list(stages_dir.rglob("*.lock")), (
            "the no-commit startup run should write no lock"
        )
        startup_output = output_path.stat()

        response = send_rpc(socket_path, "run", {"force": True})
        assert response.get("result") == "accepted", response

        def rewritten() -> bool:
            # The run replaces the output, so it can be missing for a moment
            try:
                current = output_path.stat()
            except FileNotFoundError:
                return False
            return (current.st_ino, current.st_mtime_ns) != (
                startup_output.st_ino,
                startup_output.st_mtime_ns,
            )

        _helper_wait_for(rewritten, "The RPC run did not rewrite the output", logs)
        _helper_wait_for(
            lambda: serve_test_support.serve_state(socket_path) == "idle",
            "The RPC run did not end",
            logs,
        )
        locks = sorted(stages_dir.rglob("*.lock")) if stages_dir.exists() else []
        assert locks == [], f"the RPC run in a --no-commit session wrote locks: {locks}"
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _helper_one_stage_project(tmp_path: pathlib.Path) -> pathlib.Path:
    """A project whose stage test/process copies data/raw/input.txt to data/test/process.txt."""
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".pivot").mkdir()
    raw_dir = project / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "input.txt").write_text("data")
    (project / "pipeline.py").write_text("""\
from __future__ import annotations

import pathlib

from pivot.compose import Pipeline, stage


@stage
def process(input_file: str) -> str:
    return input_file


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    process(pipeline.input("input.txt"))
""")
    return project


def _helper_locks(project: pathlib.Path) -> list[pathlib.Path]:
    stages_dir = project / ".pivot" / "stages"
    return sorted(stages_dir.rglob("*.lock")) if stages_dir.exists() else []


def test_repro_watch_no_commit_session_writes_no_lock(tmp_path: pathlib.Path) -> None:
    """`repro --watch --no-commit` (no server) gives the session's --no-commit to its engine:
    neither the startup run nor the run an input edit starts writes a lock file."""
    project = _helper_one_stage_project(tmp_path)
    log = tmp_path / "watch.log"

    def runs_done() -> int:
        return log.read_text(errors="replace").count("test/process done")

    with _helper_watch_session(tmp_path, project, log, global_flags=[], mode_flags=["--no-commit"]):
        _helper_wait_for(lambda: runs_done() == 1, "The startup run did not finish", [log])
        assert _helper_locks(project) == [], "the no-commit startup run should write no lock"

        helpers.publish_file(project / "data" / "raw" / "input.txt", "edited", staging=tmp_path)
        _helper_wait_for(lambda: runs_done() == 2, "The input edit started no run", [log])
        locks = _helper_locks(project)
        assert locks == [], f"the watch-triggered run in a --no-commit session wrote locks: {locks}"


def test_repro_watch_tui_no_commit_session_writes_no_lock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`repro --watch --tui --no-commit` gives the session's --no-commit to its engine: neither
    the startup run nor a forced RPC run of every stage, which the TUI's Force All key sends,
    writes a lock file."""
    project = _helper_one_stage_project(tmp_path)
    # A client connects by the socket's path relative to the project root: tmp_path can make the
    # absolute path longer than a socket address holds
    monkeypatch.chdir(project)
    socket_path = pathlib.Path(".pivot", "agent.sock")
    output_path = project / "data" / "test" / "process.txt"
    logs = [tmp_path / "tui.stdout", tmp_path / "tui.stderr"]
    env = os.environ.copy()
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")
    env["TERM"] = "xterm-256color"

    with logs[0].open("wb") as stdout_file, logs[1].open("wb") as stderr_file:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--tui", "--no-commit"],
            cwd=project,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
        )

    try:
        _helper_wait_for(output_path.exists, "The startup run wrote no output", logs)
        _helper_wait_for(
            lambda: serve_test_support.serve_state(socket_path) == "idle",
            "The TUI session did not go idle",
            logs,
        )
        assert _helper_locks(project) == [], "the no-commit startup run should write no lock"
        startup_output = output_path.stat()

        response = send_rpc(socket_path, "run", {"force": True})
        assert response.get("result") == "accepted", response

        def rewritten() -> bool:
            # The run replaces the output, so it can be missing for a moment
            try:
                current = output_path.stat()
            except FileNotFoundError:
                return False
            return (current.st_ino, current.st_mtime_ns) != (
                startup_output.st_ino,
                startup_output.st_mtime_ns,
            )

        _helper_wait_for(rewritten, "The RPC run did not rewrite the output", logs)
        _helper_wait_for(
            lambda: serve_test_support.serve_state(socket_path) == "idle",
            "The RPC run did not end",
            logs,
        )
        locks = _helper_locks(project)
        assert locks == [], f"the RPC run in a --tui --no-commit session wrote locks: {locks}"
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _helper_rewrite_until(path: pathlib.Path, seen: threading.Event, stop: threading.Event) -> None:
    """Rewrite ``path`` every 50 ms until ``seen`` is set; after 10 s give up and set ``stop``."""
    for count in range(200):
        if seen.wait(0.05):
            return
        path.write_text(f"note {count}\n")
    stop.set()


def _helper_first_watch_batch(directory: pathlib.Path) -> set[tuple[watchfiles.Change, str]] | None:
    """The first batch real watchfiles yields for ``directory`` while a thread keeps rewriting
    ``notes.txt`` in it; None when none came within 10 s."""
    seen = threading.Event()
    stop = threading.Event()
    batches = watchfiles.watch(directory, debounce=50, step=10, stop_event=stop)
    writer = threading.Thread(
        target=_helper_rewrite_until, args=(directory / "notes.txt", seen, stop)
    )
    writer.start()
    try:
        return next(batches, None)
    finally:
        seen.set()
        writer.join()
        batches.close()


def _helper_assert_watchfiles_logging(
    tmp_path: pathlib.Path,
    stderr: io.StringIO,
    pivot_info_printed: str,
    pivot_debug_printed: str,
) -> None:
    printed = stderr.getvalue()
    batch = _helper_first_watch_batch(tmp_path)
    assert batch is not None, "watchfiles yielded no batch within 10s"
    assert {path for _change, path in batch} == {str(tmp_path / "notes.txt")}
    assert stderr.getvalue() == printed, (
        f"a watch batch printed {stderr.getvalue().removeprefix(printed)!r}"
    )

    # A warning still prints, with its outside text escaped.
    logging.getLogger("watchfiles.main").warning("stopping watch of %s", "dir\x1b[2J")
    assert stderr.getvalue() == printed + "stopping watch of dir\\x1b[2J\n", (
        "a watchfiles warning goes through the CLI's handler, which escapes control characters"
    )

    printed = stderr.getvalue()
    logging.getLogger("pivot.engine.engine").info(
        "Data changed: %d file(s) affect %d stage(s)", 1, 1
    )
    assert stderr.getvalue() == printed + pivot_info_printed

    printed = stderr.getvalue()
    logging.getLogger("pivot.engine.engine").debug("Watch batch: %d file(s)", 1)
    assert stderr.getvalue() == printed + pivot_debug_printed


@pytest.mark.parametrize(
    ("flags", "pivot_info_printed", "pivot_debug_printed"),
    [
        pytest.param([], "Data changed: 1 file(s) affect 1 stage(s)\n", "", id="default"),
        pytest.param(
            ["--verbose"],
            "Data changed: 1 file(s) affect 1 stage(s)\n",
            "Watch batch: 1 file(s)\n",
            id="verbose",
        ),
        pytest.param(["--quiet"], "", "", id="quiet"),
    ],
)
def test_setup_logging_shows_watchfiles_warnings_only(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    pivot_info_printed: str,
    pivot_debug_printed: str,
) -> None:
    """During an active CLI invocation, each verbosity prints watchfiles warnings only:

    - an edit of a file no stage reads prints no line (no watchfiles `1 change detected` or
      `N changes detected`);
    - a watchfiles warning prints through the CLI's handler, its control characters escaped as
      in Pivot's own lines.

    The group's real CLI callback configures logging before the test command runs.
    """
    stderr = io.StringIO()
    # The CLI's handler writes to whatever sys.stderr is when a record is emitted
    monkeypatch.setattr(sys, "stderr", stderr)
    group = probe_helpers.ProbeGroup(
        name="pivot", callback=cli.cli.callback, params=list(cli.cli.params)
    )
    group.add_command(
        click.Command(
            "check-logging",
            callback=functools.partial(
                _helper_assert_watchfiles_logging,
                tmp_path,
                stderr,
                pivot_info_printed,
                pivot_debug_printed,
            ),
        )
    )
    with helpers.restored_cli_logging():
        group.main(args=[*flags, "check-logging"], prog_name="pivot", standalone_mode=False)


# Matches both forms of watchfiles' line for each batch: `1 change detected`, `N changes detected`
_WATCHFILES_CHANGE_LINE = re.compile(r"\d+ changes? detected")


@contextlib.contextmanager
def _helper_watch_session(
    tmp_path: pathlib.Path,
    project: pathlib.Path,
    log: pathlib.Path,
    *,
    global_flags: list[str],
    mode_flags: list[str],
) -> Iterator[subprocess.Popen[bytes]]:
    """`pivot <global_flags> repro --watch <mode_flags> --debounce 100` in ``project`` for the
    block, with its stdout and stderr both written to ``log``, as `> watch.log 2>&1` writes
    them; the session is stopped when the block ends."""
    env = os.environ.copy()
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")
    with log.open("wb") as log_file:
        proc = subprocess.Popen(
            [helpers.PIVOT, *global_flags, "repro", "--watch", *mode_flags, "--debounce", "100"],
            cwd=project,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    try:
        yield proc
    finally:
        _helper_stop_watch(proc)


def _helper_wait_for_quiet_log(
    proc: subprocess.Popen[bytes], log: pathlib.Path, after: str
) -> None:
    """Wait up to 30s for ``log`` to keep one size for 1s; fail at once, with the log, if watch
    exits."""
    size = log.stat().st_size
    unchanged_polls = 0
    for _ in range(300):
        assert proc.poll() is None, (
            f"watch exited with rc {proc.returncode}:\n{log.read_text(errors='replace')}"
        )
        time.sleep(0.1)
        current = log.stat().st_size
        unchanged_polls = unchanged_polls + 1 if current == size else 0
        size = current
        if unchanged_polls == 10:
            return
    last_lines = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
    raise AssertionError(f"{log.name} kept growing after {after}; its last 20 lines:\n{last_lines}")


def _helper_wait_for_startup_run(
    proc: subprocess.Popen[bytes],
    project: pathlib.Path,
    log: pathlib.Path,
    reported: Callable[[str], bool],
) -> None:
    """Wait for the startup run to commit its stage's lock (a serve session commits too) and for
    ``reported`` to find the run's report in ``log``'s text, then for ``log`` to stop growing.

    The lock alone does not end the run's output: with its output in a file, the console prints
    a run's report only when the engine goes idle, which can come well after the lock."""
    _wait_for_watch(
        proc,
        log,
        lambda: bool(_helper_locks(project)) and reported(log.read_text(errors="replace")),
    )
    _helper_wait_for_quiet_log(proc, log, "the startup run")


def _helper_assert_idle(proc: subprocess.Popen[bytes], log: pathlib.Path) -> None:
    """The watch session, still running, writes nothing to ``log`` for 3s."""
    size = log.stat().st_size
    time.sleep(3)
    written = log.read_bytes()
    assert len(written) == size, (
        f"{log.name} grew in a 3s idle window by:\n{written[size:].decode(errors='replace')}"
    )
    assert proc.poll() is None, (
        f"watch exited with rc {proc.returncode}:\n{written.decode(errors='replace')}"
    )


def _helper_text_or_none(path: pathlib.Path) -> str | None:
    """``path``'s text, or None while it is missing: a rerun removes an output before it writes
    the new one."""
    try:
        return path.read_text()
    except FileNotFoundError:
        return None


def _helper_console_reported(log_text: str) -> bool:
    """The console's report of the startup run, its stage's `done` line, is in ``log_text``."""
    return "test/process done" in log_text


def _helper_jsonl_reported(log_text: str) -> bool:
    """``log_text`` holds the `idle` engine state event that ends the startup run, after
    test/process's `stage_complete` event. stderr's plain log lines share the file, so only the
    whole lines that start with `{` and decode are events."""
    completed = _helper_completed("test/process")
    seen_completion = False
    # The last piece is "" after a newline, or a line still being written
    for line in log_text.split("\n")[:-1]:
        if not line.startswith("{"):
            continue
        try:
            event: dict[str, typing.Any] = json.loads(line)
        except json.JSONDecodeError:
            continue
        if completed(event):
            seen_completion = True
        elif seen_completion and _helper_idle(event):
            return True
    return False


def _helper_reported_by_no_sink(_log_text: str) -> bool:
    """With `--quiet` no sink reports a run: the lock alone marks the startup run's end."""
    return True


@pytest.mark.parametrize(
    ("global_flags", "mode_flags", "startup_reported"),
    [
        pytest.param([], [], _helper_console_reported, id="default"),
        pytest.param(["--verbose"], [], _helper_console_reported, id="verbose"),
        pytest.param(["--quiet"], [], _helper_reported_by_no_sink, id="quiet"),
        pytest.param([], ["--json"], _helper_jsonl_reported, id="json"),
        # With its output in a file, serve's console prints the same report
        pytest.param([], ["--serve"], _helper_console_reported, id="serve"),
    ],
)
def test_watch_does_not_loop_on_its_own_log_in_the_project(
    tmp_path: pathlib.Path,
    global_flags: list[str],
    mode_flags: list[str],
    startup_reported: Callable[[str], bool],
) -> None:
    """`pivot repro --watch > watch.log 2>&1` with the log in the project root goes idle once its
    startup run ends, and the log holds no watchfiles `1 change detected` or `N changes detected`
    line."""
    project = _helper_one_stage_project(tmp_path)
    log = project / "watch.log"

    with _helper_watch_session(
        tmp_path, project, log, global_flags=global_flags, mode_flags=mode_flags
    ) as proc:
        _helper_wait_for_startup_run(proc, project, log, startup_reported)
        _helper_assert_idle(proc, log)
        log_text = log.read_text(errors="replace")
        assert _WATCHFILES_CHANGE_LINE.search(log_text) is None, log_text


def test_watch_with_its_log_outside_the_project_stays_idle(tmp_path: pathlib.Path) -> None:
    """With its log outside the project, a watch session goes idle once its startup run ends."""
    project = _helper_one_stage_project(tmp_path)
    log = tmp_path / "watch.log"

    with _helper_watch_session(tmp_path, project, log, global_flags=[], mode_flags=[]) as proc:
        _helper_wait_for_startup_run(proc, project, log, _helper_console_reported)
        _helper_assert_idle(proc, log)


def test_watch_with_its_log_in_the_project_runs_an_edited_stage_once(
    tmp_path: pathlib.Path,
) -> None:
    """With its log in the project root, an edit of a stage's input logs one `Data changed`
    line and runs the stage once, and the session goes idle again."""
    project = _helper_one_stage_project(tmp_path)
    log = project / "watch.log"
    output = project / "data" / "test" / "process.txt"

    def edit_ran() -> bool:
        return (
            _helper_text_or_none(output) == "edited"
            and log.read_text(errors="replace").count("test/process done") >= 2
        )

    with _helper_watch_session(tmp_path, project, log, global_flags=[], mode_flags=[]) as proc:
        _helper_wait_for_startup_run(proc, project, log, _helper_console_reported)

        helpers.publish_file(project / "data" / "raw" / "input.txt", "edited", staging=tmp_path)
        _wait_for_watch(proc, log, edit_ran)
        _helper_wait_for_quiet_log(proc, log, "the edited stage's run")
        _helper_assert_idle(proc, log)

        log_text = log.read_text(errors="replace")
        assert log_text.count("Data changed: 1 file(s) affect 1 stage(s)") == 1, log_text
        assert log_text.count("test/process done") == 2, log_text
        assert _WATCHFILES_CHANGE_LINE.search(log_text) is None, log_text


# Stage test/scan reads the directory data/raw/notes/
_WATCH_DIRECTORY_INPUT_PIPELINE = """\
import pathlib

from pivot.compose import Pipeline, stage


@stage
def scan(notes: pathlib.Path) -> str:
    return ",".join(sorted(path.name for path in notes.iterdir()))


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    scan(pipeline.input("notes", t=pathlib.Path))
"""


def test_watch_with_its_log_in_an_input_directory_reruns_its_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A log inside a stage's input directory is one of that stage's inputs: with no edit by
    anyone else, a line the session writes to it runs the stage again."""
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".pivot").mkdir()
    notes = project / "data" / "raw" / "notes"
    notes.mkdir(parents=True)
    (notes / "a.txt").write_text("a")
    (project / "pipeline.py").write_text(_WATCH_DIRECTORY_INPUT_PIPELINE)
    log = notes / "watch.log"

    with _helper_watch_session(tmp_path, project, log, global_flags=[], mode_flags=[]) as proc:
        # The startup run, then at least one run the log's own lines started; the session
        # stops as the block ends
        _wait_for_watch(
            proc, log, lambda: log.read_text(errors="replace").count("test/scan done") >= 2
        )


def test_repro_debounce_requires_watch(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --debounce without --watch errors."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--debounce", "500"])

    assert result.exit_code != 0
    assert "--debounce" in result.output
    assert "--watch" in result.output


def test_repro_tui_log_cannot_use_with_json(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --tui-log cannot be used with --json."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--tui-log", "test.log", "--json"])

    assert result.exit_code != 0
    assert "--tui-log" in result.output
    assert "--jsonl" in result.output


def test_repro_tui_log_cannot_use_with_dry_run(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --tui-log cannot be used with --dry-run."""
    _register_a(mock_discovery)

    # Note: --tui is required for --tui-log, so we include it to test the --dry-run validation
    result = runner.invoke(cli.cli, ["repro", "--tui", "--tui-log", "test.log", "--dry-run"])

    assert result.exit_code != 0
    assert "--tui-log" in result.output
    assert "--dry-run" in result.output


def test_repro_unknown_stage_errors(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro with unknown stage name errors with helpful message."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "nonexistent_stage"])

    assert result.exit_code != 0
    assert "nonexistent_stage" in result.output


def test_repro_pipeline_file_target_registers_stages(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    """repro with pipeline.py path registers and resolves stage targets."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        subdir = cwd / "sub"
        subdir.mkdir()
        pipeline_path = subdir / "pipeline.py"
        pipeline_path.write_text("""\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def stage_a() -> str:
    return "a"


with Pipeline("sub") as pipeline:
    stage_a()
""")

        result = runner.invoke(cli.cli, ["repro", "--dry-run", str(pipeline_path)])

        assert result.exit_code == 0, f"repro failed: {result.output}"
        assert "Would run:" in result.output, "Dry-run output should include plan summary"
        assert "sub/stage_a" in result.output, "Pipeline file stage should be resolved"


# =============================================================================
# File Path Resolution Tests
# =============================================================================


def test_repro_with_output_file_path(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro with output file path runs correct stage and dependencies."""
    with mock_discovery:
        stage_b(stage_a())

    # Run repro with stage_b's output file path
    result = runner.invoke(cli.cli, ["repro", "data/test/stage_b.txt"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").exists(), "Dependency stage_a should have run"
    assert _output(mock_discovery, "stage_b").exists(), "Target stage_b should have run"


def test_repro_unknown_file_path_errors(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro with unknown file path shows helpful error mentioning output paths."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "nonexistent.csv"])

    assert result.exit_code != 0, "Should error on unknown file path"
    assert "nonexistent.csv" in result.output, "Error should mention the unknown target"
    assert "output file paths" in result.output or "Targets can be" in result.output, (
        "Error should mention that targets can be file paths"
    )


# =============================================================================
# Force Mode Tests
# =============================================================================


def test_repro_force_reruns_cached_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --force re-runs stages even if cached."""
    _register_a(mock_discovery)

    # First run
    result = runner.invoke(cli.cli, ["repro"])
    assert result.exit_code == 0, result.output

    # Second run without force - should skip
    result = runner.invoke(cli.cli, ["repro", "--dry-run"])
    assert "would skip" in result.output.lower()

    # Run with force - should run
    result = runner.invoke(cli.cli, ["repro", "--dry-run", "--force"])
    assert "would run" in result.output.lower()


# =============================================================================
# Keep-Going Mode Tests
# =============================================================================


def test_repro_keep_going_option_accepted(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --keep-going option is accepted."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--keep-going"])

    assert result.exit_code == 0, result.output
    assert _output(mock_discovery, "stage_a").exists()


# =============================================================================
# No Single-Stage Option Tests
# =============================================================================


def test_repro_does_not_have_single_stage_option(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro does not have --single-stage option."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--single-stage"])

    # Should error because option doesn't exist
    assert result.exit_code != 0
    assert "no such option" in result.output.lower()


# =============================================================================
# Empty Pipeline Tests
# =============================================================================


def test_repro_empty_pipeline_shows_message(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """repro with no stages refuses before anything runs, and its dry run refuses the same
    way."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        ran = runner.invoke(cli.cli, ["repro"])
        predicted = runner.invoke(cli.cli, ["repro", "--dry-run"])

    assert ran.exit_code == 1, ran.output
    assert "Error:" in ran.stderr, ran.output
    assert (predicted.exit_code, predicted.stderr) == (ran.exit_code, ran.stderr)


# =============================================================================
# JSON Output Tests
# =============================================================================


def test_repro_json_output_streams_jsonl(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --json streams JSONL output."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--json"])

    assert result.exit_code == 0, result.output
    # Check that output is valid JSONL (multiple JSON lines)
    lines = [ln for ln in result.output.strip().split("\n") if ln]
    assert len(lines) > 0
    for line in lines:
        json.loads(line)  # Should not raise


def test_repro_jsonl_flag_accepted(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--jsonl flag works and streams JSONL output."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--jsonl"])

    assert result.exit_code == 0, result.output
    lines = [ln for ln in result.output.strip().split("\n") if ln]
    assert len(lines) > 0
    for line in lines:
        json.loads(line)  # Should not raise


def test_repro_help_shows_jsonl(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    """repro help shows --jsonl flag with JSONL description."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(cli.cli, ["repro", "--help"])

    assert result.exit_code == 0
    assert "--jsonl" in result.output
    assert "JSONL" in result.output


# =============================================================================
# Cache Options Tests
# =============================================================================


def test_repro_no_commit_option_accepted(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """repro --no-commit option is accepted."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["repro", "--no-commit"])

    assert result.exit_code == 0, result.output


# =============================================================================
# Show Output Flag Tests
# =============================================================================


def test_repro_show_output_mutually_exclusive_with_tui(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--show-output and --tui are mutually exclusive."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["repro", "--show-output", "--tui"])

        assert result.exit_code != 0
        assert "--show-output and --tui are mutually exclusive" in result.output


def test_repro_show_output_mutually_exclusive_with_json(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--show-output and --json are mutually exclusive."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["repro", "--show-output", "--json"])

        assert result.exit_code != 0
        assert "--show-output and --jsonl/--json are mutually exclusive" in result.output


def test_repro_show_output_mutually_exclusive_with_quiet(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """--show-output and --quiet are mutually exclusive."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(_EMPTY_PIPELINE)

        result = runner.invoke(cli.cli, ["--quiet", "repro", "--show-output"])

        assert result.exit_code != 0
        assert "--show-output and --quiet are mutually exclusive" in result.output


def test_repro_show_output_streams_stage_logs(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--show-output streams stage stdout to terminal."""
    with mock_discovery:
        printer()

    result = runner.invoke(cli.cli, ["repro", "--show-output"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    # Should contain the log line with stage prefix
    assert "printer" in result.output
    assert "Processing data..." in result.output


def test_repro_show_output_streams_stderr_in_red(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--show-output streams stderr with red formatting."""
    with mock_discovery:
        warner()

    result = runner.invoke(cli.cli, ["repro", "--show-output"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    # Should contain stderr line
    assert "warner" in result.output
    assert "Warning: something happened" in result.output


def test_repro_without_show_output_hides_logs(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """Default behavior (no --show-output) doesn't show stage logs."""
    with mock_discovery:
        quiet()

    result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    # Should NOT contain the log line (only stage completion message)
    assert "This should not appear" not in result.output
    # But should show completion
    assert "quiet" in result.output


def test_repro_shows_lossy_output_warning_without_show_output(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """A plain `pivot repro` prints a stage's warning in its report and still exits 0."""
    with mock_discovery:
        frame_metric()

    result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 0, result.output
    # The console wraps long lines; compare the words.
    text = " ".join(result.output.split())
    warning = (
        "WARNING: Stage 'test/frame_metric' wrote its YAML output in a form Pivot cannot "
        + "read back: YAML output must contain plain data; got DataFrame at root."
    )
    assert warning in text, result.output
    assert text.index("✓ test/frame_metric done") < text.index(warning), "prints under its stage"
    assert "Summary: 1 ran, 0 cached, 0 blocked, 0 failed" in text


def test_repro_quiet_suppresses_lossy_output_warning(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    with mock_discovery:
        frame_metric()

    result = runner.invoke(cli.cli, ["--quiet", "repro"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "", "Quiet mode should suppress the warning"


def test_repro_never_writes_an_out_of_range_date_as_a_different_date(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """A 9999-12-31 sentinel in a datetime64[us] column must not reach the next stage as 1816."""
    with mock_discovery:
        current_dims(open_ended_dims())

    result = runner.invoke(cli.cli, ["repro"])

    text = " ".join(result.output.split())
    assert "WARNING: Stage 'test/open_ended_dims' wrote its DataFrameJSONL output" in text, (
        result.output
    )
    assert "column 'valid_to'" in text
    written = (mock_discovery.root / "data" / "test" / "open_ended_dims.jsonl").read_text()
    assert "1816" not in written
    assert written == pd.DataFrame(
        {
            "k": ["a", "b"],
            "valid_to": np.array(["9999-12-31", "2024-01-01"], dtype="datetime64[us]"),
        }
    ).to_json(lines=True, orient="records")


def test_repro_keeps_integer_column_labels_for_the_next_stage(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """A frame built from a numpy array has labels 0, 1; the next stage indexes m[0]."""
    with mock_discovery:
        first_col(matrix())

    result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 0, result.output
    written = (mock_discovery.root / "data" / "test" / "first_col.yaml").read_text()
    assert written == "- 1.5\n- 3.5\n"


def test_repro_reports_lossy_output_after_many_stage_warnings(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """The stage's own warnings are capped with a count; Pivot's own warning always shows."""
    with mock_discovery:
        chatty_lossy()

    result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    assert "WARNING: skipping malformed row 49" in text
    assert "WARNING: skipping malformed row 50" not in text
    assert (
        "WARNING: Stage 'test/chatty_lossy' wrote its DataFrameJSONL output in a form Pivot "
        + "cannot read back: DataFrameJSONL cannot write column 'price'"
    ) in text, result.output
    assert "… 10 more warnings (run with --show-output)" in text


def _same_named_pipeline(side: str) -> str:
    return (
        "import pandas as pd\n\nfrom pivot import Pipeline, stage\n\n\n"
        + "@stage\ndef make(x: pd.DataFrame) -> dict:\n"
        + f'    return {{"from": "{side}"}}\n\n\n'
        + f"@stage\ndef use_{side}(m: dict) -> dict:\n"
        + '    return {"saw": m["from"]}\n\n\n'
        + 'with Pipeline("rep") as pipeline:\n'
        + f'    use_{side}(make(pipeline.input("x.csv")))\n'
    )


def test_list_all_refuses_two_pipeline_files_with_one_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Two pipeline.py files declaring Pipeline("rep") would share stages, locks and outputs."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "x.csv").write_text("a\n1\n")
        for side in ("left", "right"):
            (cwd / side).mkdir()
            (cwd / side / "pipeline.py").write_text(_same_named_pipeline(side))

        result = runner.invoke(cli.cli, ["list", "--all"])

    assert result.exit_code != 0, result.output
    assert "Pipeline name 'rep'" in result.output, result.output
    assert "left/pipeline.py" in result.output, result.output
    assert "right/pipeline.py" in result.output, result.output


def test_list_refuses_include_of_a_different_stage_under_a_registered_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """include() keeps one stage reached twice, but not two functions under one name."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "x.csv").write_text("a\n1\n")
        for side in ("left", "right"):
            (cwd / side).mkdir()
            (cwd / side / "pipeline.py").write_text(_same_named_pipeline(side))
        pathlib.Path("pipeline.py").write_text(
            "from pivot import Pipeline\n"
            + "from left.pipeline import pipeline as left\n"
            + "from right.pipeline import pipeline as right\n\n"
            + 'pipeline = Pipeline("all")\n'
            + "pipeline.include(left)\n"
            + "pipeline.include(left)\n"
            + "pipeline.include(right)\n"
        )

        result = runner.invoke(cli.cli, ["list"])

    assert result.exit_code != 0, result.output
    assert "Stage 'rep/make' is defined twice" in result.output, result.output
    assert "left/pipeline.py" in result.output, result.output
    assert "right/pipeline.py" in result.output, result.output


_SHARED_STAGES = (
    "import pandas as pd\n\nfrom pivot import StageParams, stage\n\n\n"
    + 'class TagParams(StageParams):\n    tag: str = "none"\n\n\n'
    + "@stage\ndef make(x: pd.DataFrame, params: TagParams) -> dict:\n"
    + '    return {"a": int(x["a"].iloc[0]), "tag": params.tag}\n'
)


def _shared_stage_pipeline(side: str, input_name: str) -> str:
    return (
        "from pivot import Pipeline, stage\n"
        + "from shared.stages import TagParams, make\n\n\n"
        + f"@stage\ndef use_{side}(m: dict) -> dict:\n"
        + '    return {"saw": m}\n\n\n'
        + 'with Pipeline("rep") as pipeline:\n'
        + f'    m = make(pipeline.input("{input_name}"), params=TagParams(tag="{side}"))\n'
        + f"    use_{side}(m)\n"
    )


@pytest.mark.parametrize(
    ("right_input", "expected"),
    [
        ("y.csv", ["with different inputs (x=x.csv vs x=y.csv)"]),
        ("x.csv", ["with different params", "tag='left'", "tag='right'"]),
    ],
    ids=["inputs-differ", "only-params-differ"],
)
def test_list_refuses_two_same_named_pipelines_calling_one_shared_stage(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, right_input: str, expected: list[str]
) -> None:
    """One shared function called with other inputs or params is two stages, not one."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "x.csv").write_text("a\n1\n")
        (cwd / "data" / "raw" / "y.csv").write_text("a\n2\n")
        (cwd / "shared").mkdir()
        (cwd / "shared" / "stages.py").write_text(_SHARED_STAGES)
        for side, input_name in (("left", "x.csv"), ("right", right_input)):
            (cwd / side).mkdir()
            (cwd / side / "pipeline.py").write_text(_shared_stage_pipeline(side, input_name))
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline\n"
            + "from left.pipeline import pipeline as left\n"
            + "from right.pipeline import pipeline as right\n\n"
            + 'with Pipeline("all") as pipeline:\n'
            + "    pipeline.include(left)\n"
            + "    pipeline.include(right)\n"
        )

        result = runner.invoke(cli.cli, ["list"])

    assert result.exit_code != 0, result.output
    assert "Stage 'rep/make' is defined twice" in result.output, result.output
    for fragment in expected:
        assert fragment in result.output, result.output
    assert "shared/stages.py" in result.output, result.output
    assert "rename one of the pipelines" in result.output, result.output


def test_list_refuses_two_same_named_pipelines_reading_one_input_differently(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The caller picks an input's format: one shared stage parsing x.csv two ways is two."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "x.csv").write_text("a;b\n1;2\n")
        (cwd / "shared").mkdir()
        (cwd / "shared" / "stages.py").write_text(
            "import pandas as pd\n\nfrom pivot import stage\n\n\n"
            + '@stage\ndef make(x: pd.DataFrame) -> dict:\n    return {"cols": list(x.columns)}\n'
        )
        for side, fmt in (("left", ""), ("right", ', format=loaders.CSV(sep=";")')):
            (cwd / side).mkdir()
            (cwd / side / "pipeline.py").write_text(
                "from pivot import Pipeline, loaders, stage\nfrom shared.stages import make\n\n\n"
                + f"@stage\ndef use_{side}(m: dict) -> dict:\n    return m\n\n\n"
                + 'with Pipeline("rep") as pipeline:\n'
                + f'    use_{side}(make(pipeline.input("x.csv"{fmt})))\n'
            )
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline\n"
            + "from left.pipeline import pipeline as left\n"
            + "from right.pipeline import pipeline as right\n\n"
            + 'with Pipeline("all") as pipeline:\n'
            + "    pipeline.include(left)\n"
            + "    pipeline.include(right)\n"
        )

        result = runner.invoke(cli.cli, ["list"])

    assert result.exit_code != 0, result.output
    assert (
        "Stage 'rep/make' is defined twice with different input formats "
        + "(x=CSV(index_col=None, sep=',', dtype=None) vs x=CSV(index_col=None, sep=';', "
        + "dtype=None)), both calling make in shared/stages.py"
    ) in result.output, result.output


def test_repro_included_stage_whose_loader_holds_a_plain_object_runs_then_stays_cached(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """include() deep-copies `OptsYAML(opts=Opts())`; a default-repr object has no address key."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "rows.yaml").write_text("a: 1\n")
        (cwd / "prep").mkdir()
        (cwd / "prep" / "pipeline.py").write_text(
            "import dataclasses\n\nfrom pivot import Pipeline, loaders, stage\n\n\n"
            + "class Opts:\n    def __init__(self) -> None:\n        self.depth = 2\n\n\n"
            + "@dataclasses.dataclass(frozen=True)\nclass OptsYAML(loaders.YAML):\n"
            + "    opts: object = None\n\n\n"
            + '@stage\ndef keep(rows: dict) -> dict:\n    return {"n": len(rows)}\n\n\n'
            + 'with Pipeline("prep") as pipeline:\n'
            + '    kept = keep(pipeline.input("rows.yaml", format=OptsYAML(opts=Opts())))\n'
        )
        (cwd / "report").mkdir()
        (cwd / "report" / "pipeline.py").write_text(
            "from pivot import Pipeline, stage\nfrom prep.pipeline import kept\n\n\n"
            + "@stage\ndef count(k: dict) -> dict:\n    return k\n\n\n"
            + 'with Pipeline("report") as pipeline:\n    count(kept)\n'
        )
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline\n"
            + "from prep.pipeline import pipeline as prep\n"
            + "from report.pipeline import pipeline as report\n\n"
            + 'with Pipeline("all") as pipeline:\n'
            + "    pipeline.include(prep)\n"
            + "    pipeline.include(report)\n"
        )

        first = runner.invoke(cli.cli, ["repro"])
        second = runner.invoke(cli.cli, ["repro"])

    assert first.exit_code == 0, first.output
    assert "2 ran" in first.output, first.output
    assert second.exit_code == 0, second.output
    assert "0 ran, 2 cached" in second.output, second.output


def test_repro_pipeline_file_target_whose_loader_holds_a_user_function_runs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """The discovered pipeline imported prep, so naming it loads no second
    `JSON(empty_factory=make_empty)`: still one stage."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "rows.json").write_text('{"a": 1}\n')
        (cwd / "prep").mkdir()
        (cwd / "prep" / "pipeline.py").write_text(
            "from pivot import Pipeline, loaders, stage\n\n\n"
            + "def make_empty() -> dict:\n    return {}\n\n\n"
            + '@stage\ndef keep(rows: dict) -> dict:\n    return {"n": len(rows)}\n\n\n'
            + 'with Pipeline("prep") as pipeline:\n'
            + '    keep(pipeline.input("rows.json", format=loaders.JSON(empty_factory=make_empty)))\n'
        )
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline\nfrom prep.pipeline import pipeline as prep\n\n"
            + 'with Pipeline("all") as pipeline:\n    pipeline.include(prep)\n'
        )

        result = runner.invoke(cli.cli, ["repro", "prep/pipeline.py"])

    assert result.exit_code == 0, result.output
    assert "1 ran" in result.output, result.output


def _scale_pipeline(name: str) -> str:
    return (
        "import pandas as pd\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
        + "class ScaleParams(StageParams):\n    factor: int = 10\n\n\n"
        + "@stage\ndef scale(numbers: pd.DataFrame, params: ScaleParams) -> pd.DataFrame:\n"
        + "    return numbers * params.factor\n\n\n"
        + f'with Pipeline("{name}") as pipeline:\n'
        + '    scale(pipeline.input("numbers.csv"), params=ScaleParams())\n'
    )


@pytest.mark.parametrize("run_from", ["root", "sub"])
def test_repro_pipeline_file_target_already_discovered_runs(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    run_from: str,
) -> None:
    """`pivot repro pipeline.py` names the discovered file: its pipeline is the discovered one."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
        (cwd / "pipeline.py").write_text(_scale_pipeline("root"))
        (cwd / "sub").mkdir()
        (cwd / "sub" / "pipeline.py").write_text(_scale_pipeline("sub"))
        if run_from == "sub":
            monkeypatch.chdir(cwd / "sub")

        result = runner.invoke(cli.cli, ["repro", "pipeline.py"])

        assert result.exit_code == 0, result.output
        assert "1 ran" in result.output, result.output
        assert (cwd / "data" / run_from / "scale.jsonl").exists()


# pickle sends an lru_cache function by reference and checks that its module still holds it
_MEMO = "import functools\n\n\n@functools.lru_cache\ndef triple(n: int) -> int:\n    return n * 3\n"

_MEMO_SUB_PIPELINE = (
    "import memo\nfrom pivot import Pipeline, stage\n\n\n"
    + '@stage\ndef part() -> dict:\n    return {"part": memo.triple(1)}\n\n\n'
    + 'with Pipeline("sub") as pipeline:\n    part()\n'
)

_MEMO_ROOT_PIPELINE = (
    "import memo\nfrom pivot import Pipeline, stage\nfrom sub.pipeline import pipeline as sub\n\n\n"
    + '@stage\ndef total() -> dict:\n    return {"total": memo.triple(2)}\n\n\n'
    + 'with Pipeline("root") as pipeline:\n    total()\n    pipeline.include(sub)\n'
)


def _write_memo_project(root: pathlib.Path) -> None:
    (root / "memo.py").write_text(_MEMO)
    (root / "sub").mkdir()
    (root / "sub" / "pipeline.py").write_text(_MEMO_SUB_PIPELINE)
    (root / "pipeline.py").write_text(_MEMO_ROOT_PIPELINE)


def _outputs_and_locks(root: pathlib.Path) -> dict[str, bytes]:
    """Every file a run wrote under data/ and .pivot/stages/, by its path from root."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for top in ("data", ".pivot/stages")
        for path in sorted((root / top).rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("target", "plain_from", "outputs"),
    [
        pytest.param("pipeline.py", ".", ["data/root/total.yaml", "data/sub/part.yaml"], id="root"),
        pytest.param("sub/pipeline.py", "sub", ["data/sub/part.yaml"], id="subdir"),
    ],
)
def test_repro_pipeline_file_target_writes_what_repro_in_its_directory_writes(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    plain_from: str,
    outputs: list[str],
) -> None:
    """`pivot repro <dir>/pipeline.py` runs the stages `pivot repro` in <dir> runs, and writes
    the same outputs and locks, though each stage calls a function pickled by reference."""
    with isolated_pivot_dir(runner, tmp_path) as plain:
        _write_memo_project(plain)
        monkeypatch.chdir(plain / plain_from)
        expected = runner.invoke(cli.cli, ["repro"])
    with isolated_pivot_dir(runner, tmp_path) as targeted:
        _write_memo_project(targeted)
        result = runner.invoke(cli.cli, ["repro", target])

    assert expected.exit_code == 0, expected.output
    assert result.exit_code == 0, result.output
    written = _outputs_and_locks(targeted)
    assert [path for path in written if path.startswith("data/")] == outputs
    assert written == _outputs_and_locks(plain)


def test_repro_two_pipeline_file_targets_without_a_discovered_pipeline_run(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Each target loads into the session the one before it left, so every pipeline keeps the
    modules its stages were built from."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "memo.py").write_text(_MEMO)
        for name, number in (("a", 1), ("b", 2)):
            (cwd / name).mkdir()
            (cwd / name / "pipeline.py").write_text(
                "import memo\nfrom pivot import Pipeline, stage\n\n\n"
                + f'@stage\ndef only() -> dict:\n    return {{"n": memo.triple({number})}}\n\n\n'
                + f'with Pipeline("{name}") as pipeline:\n    only()\n'
            )

        result = runner.invoke(cli.cli, ["repro", "a/pipeline.py", "b/pipeline.py"])

        assert result.exit_code == 0, result.output
        assert "2 ran" in result.output, result.output
        assert (cwd / "data" / "a" / "only.yaml").exists()
        assert (cwd / "data" / "b" / "only.yaml").exists()


def test_repro_refuses_a_pipeline_file_target_outside_the_project(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A file under another root cannot share the project's import session, so its stages and
    the project's cannot run together: refuse it before the run, naming both."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "pipeline.py").write_text(
        "from pivot import Pipeline, stage\n\n\n"
        + '@stage\ndef only() -> dict:\n    return {"n": 1}\n\n\n'
        + 'with Pipeline("outside") as pipeline:\n    only()\n'
    )
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "memo.py").write_text(_MEMO)
        (cwd / "pipeline.py").write_text(
            "import memo\nfrom pivot import Pipeline, stage\n\n\n"
            + '@stage\ndef total() -> dict:\n    return {"total": memo.triple(2)}\n\n\n'
            + 'with Pipeline("root") as pipeline:\n    total()\n'
        )

        result = runner.invoke(cli.cli, ["repro", "../outside/pipeline.py", "root/total"])

        assert result.exit_code == 1, result.output
        assert "is outside the project" in result.output, result.output
        assert "pipeline 'root'" in result.output, result.output
        assert not list(cwd.rglob("*.lock")), "no stage may run, so no lock is written"
        assert not (cwd / "data").exists(), "no output is written"


def test_repro_pipeline_file_target_that_fails_to_import_reports_the_error(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A named pipeline.py that raises while it imports is reported with its error, not as a
    target nothing knows."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline, stage\n\n\n"
            + '@stage\ndef total() -> dict:\n    return {"total": 2}\n\n\n'
            + 'with Pipeline("root") as pipeline:\n    total()\n'
        )
        (cwd / "sub").mkdir()
        (cwd / "sub" / "pipeline.py").write_text("raise RuntimeError('broken pipeline')\n")

        result = runner.invoke(cli.cli, ["repro", "sub/pipeline.py"])

        assert result.exit_code == 1, result.output
        assert "broken pipeline" in result.output, result.output
        assert "Unknown target" not in result.output, result.output


def test_repro_pipeline_file_target_outside_the_project_named_alone_runs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Named alone, a file outside the project runs its own stages, and no stage of the
    discovered pipeline."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "pipeline.py").write_text(
        "from pivot import Pipeline, stage\n\n\n"
        + '@stage\ndef only() -> dict:\n    return {"n": 1}\n\n\n'
        + 'with Pipeline("outside") as pipeline:\n    only()\n'
    )
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline, stage\n\n\n"
            + '@stage\ndef total() -> dict:\n    return {"total": 2}\n\n\n'
            + 'with Pipeline("root") as pipeline:\n    total()\n'
        )

        result = runner.invoke(cli.cli, ["repro", "../outside/pipeline.py"])

        assert result.exit_code == 0, result.output
        assert "1 ran" in result.output, result.output
        assert "outside/only" in result.output, result.output
        assert not (cwd / "data" / "root").exists(), "no stage of the discovered pipeline runs"


def _prep_pipeline(params_fields: str = "") -> str:
    return (
        "import pandas as pd\n\nfrom pivot import Pipeline, StageParams, stage\n\n\n"
        + "class DropLowParams(StageParams):\n    min_score: float = 0.5\n"
        + params_fields
        + "\n\n@stage\ndef drop_low(raw: pd.DataFrame, params: DropLowParams) -> pd.DataFrame:\n"
        + '    return raw[raw["score"] >= params.min_score]\n\n\n'
        + 'with Pipeline("prep") as pipeline:\n'
        + '    kept = drop_low(pipeline.input("scores.csv"), params=DropLowParams())\n'
    )


_PREP_PIPELINE = _prep_pipeline()

_REPORT_PIPELINE = (
    "from typing import Annotated\n\nimport pandas as pd\n\n"
    + "from pivot import Pipeline, metric, stage\nfrom prep.pipeline import kept\n\n\n"
    + "@stage\ndef count(rows: pd.DataFrame) -> Annotated[dict, metric]:\n"
    + '    return {"rows": len(rows)}\n\n\n'
    + 'with Pipeline("report") as pipeline:\n'
    + "    count(kept)\n"
)


def _write_prep_report_project(cwd: pathlib.Path, prep: str = _PREP_PIPELINE) -> None:
    """docs/guides/multi-pipeline.md: prep/, report/ and a root pipeline including both."""
    (cwd / "data" / "raw").mkdir(parents=True)
    (cwd / "data" / "raw" / "scores.csv").write_text("name,score\na,0.2\nb,0.7\nc,0.9\n")
    for name, text in (("prep", prep), ("report", _REPORT_PIPELINE)):
        (cwd / name).mkdir()
        (cwd / name / "pipeline.py").write_text(text)
    (cwd / "pipeline.py").write_text(
        "from pivot import Pipeline\n"
        + "from prep.pipeline import pipeline as prep\n"
        + "from report.pipeline import pipeline as report\n\n"
        + 'with Pipeline("all") as pipeline:\n'
        + "    pipeline.include(prep)\n"
        + "    pipeline.include(report)\n"
    )


@pytest.mark.parametrize(
    ("target", "summary"),
    [("prep/pipeline.py", "1 ran"), ("report/pipeline.py", "2 ran")],
    ids=["prep", "report"],
)
def test_repro_included_pipeline_file_target_runs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, target: str, summary: str
) -> None:
    """A target file the root pipeline already includes gives the pipeline it included."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        _write_prep_report_project(cwd)

        result = runner.invoke(cli.cli, ["repro", target])

    assert result.exit_code == 0, result.output
    assert summary in result.output, result.output


@pytest.mark.parametrize("hash_seed", [0, 1, 2, 3])
def test_params_holding_sets_and_nan_stay_one_stage_in_every_process(
    tmp_path: pathlib.Path, hash_seed: int
) -> None:
    """`pivot repro prep/pipeline.py` includes prep's pipeline in the one that already holds a
    deep copy of its stage. The copy may hold the set in another order (its NaN is the same
    object), and in every process the two are one stage."""
    home = tmp_path / "home"
    _write_prep_report_project(
        tmp_path,
        _prep_pipeline(
            "    ids: set[int] = {0, 3, 11}\n"
            + '    tags: frozenset[str] = frozenset({"alpha", "beta", "gamma", "delta", "eps"})\n'
            + '    ceiling: float = float("nan")\n'
        ),
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".pivot").mkdir()

    seed = {"PYTHONHASHSEED": str(hash_seed)}
    listed = helpers.run_pivot(tmp_path, home, "list", extra_env=seed)
    ran = helpers.run_pivot(tmp_path, home, "repro", "prep/pipeline.py", extra_env=seed)

    assert listed.returncode == 0, listed.stdout + listed.stderr
    assert "prep/drop_low" in listed.stdout, listed.stdout
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "1 ran" in ran.stdout + ran.stderr, ran.stdout + ran.stderr


def test_list_all_skips_a_file_that_re_exports_another_files_pipeline(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A root pipeline.py exporting prep's pipeline object declares no second pipeline."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "scores.csv").write_text("name,score\na,0.2\n")
        (cwd / "prep").mkdir()
        (cwd / "prep" / "pipeline.py").write_text(_PREP_PIPELINE)
        (cwd / "pipeline.py").write_text("from prep.pipeline import pipeline\n")

        result = runner.invoke(cli.cli, ["--verbose", "list", "--all", "--json"])

    assert result.exit_code == 0, result.output
    assert [s["name"] for s in json.loads(result.stdout)["stages"]] == ["prep/drop_low"]
    assert (
        "--all: prep/pipeline.py exports the same pipeline object 'prep' as pipeline.py; skipping"
    ) in result.stderr, result.stderr


def test_repro_diamond_of_includes_runs_the_shared_stage_once(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A includes B and C; both include D and consume its handle. D's stage is one stage."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "x.csv").write_text("a\n1\n")
        (cwd / "d").mkdir()
        (cwd / "d" / "pipeline.py").write_text(
            "import pandas as pd\n\nfrom pivot import Pipeline, stage\n\n\n"
            + '@stage\ndef make(x: pd.DataFrame) -> dict:\n    return {"a": 1}\n\n\n'
            + 'with Pipeline("d") as pipeline:\n    made = make(pipeline.input("x.csv"))\n'
        )
        for side in ("b", "c"):
            (cwd / side).mkdir()
            (cwd / side / "pipeline.py").write_text(
                "from pivot import Pipeline, stage\n"
                + "from d.pipeline import made\nfrom d.pipeline import pipeline as d\n\n\n"
                + f"@stage\ndef use_{side}(m: dict) -> dict:\n    return m\n\n\n"
                + f'with Pipeline("{side}") as pipeline:\n'
                + f"    pipeline.include(d)\n    use_{side}(made)\n"
            )
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline\n"
            + "from b.pipeline import pipeline as b\nfrom c.pipeline import pipeline as c\n\n"
            + 'with Pipeline("a") as pipeline:\n'
            + "    pipeline.include(b)\n    pipeline.include(c)\n"
        )

        result = runner.invoke(cli.cli, ["repro"])

    assert result.exit_code == 0, result.output
    assert "3 ran" in result.output, result.output


def test_list_keeps_one_pipeline_included_three_times(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Twice inside the construction block and once after it: still one stage."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "raw" / "scores.csv").write_text("name,score\na,0.2\n")
        (cwd / "prep").mkdir()
        (cwd / "prep" / "pipeline.py").write_text(_PREP_PIPELINE)
        (cwd / "pipeline.py").write_text(
            "from pivot import Pipeline\nfrom prep.pipeline import pipeline as prep\n\n"
            + 'with Pipeline("all") as pipeline:\n'
            + "    pipeline.include(prep)\n    pipeline.include(prep)\n"
            + "pipeline.include(prep)\n"
        )

        result = runner.invoke(cli.cli, ["list", "--json"])

    assert result.exit_code == 0, result.output
    assert [s["name"] for s in json.loads(result.stdout)["stages"]] == ["prep/drop_low"]


_WATCH_SCALE_PIPELINE = """\
import pandas as pd

from pivot import Pipeline, StageParams, stage


class ScaleParams(StageParams):
    factor: int = 10


@stage
def scale(numbers: pd.DataFrame, params: ScaleParams) -> pd.DataFrame:
    return numbers * params.factor


with Pipeline("smoke") as pipeline:
    scale(pipeline.input("numbers.csv"), params=ScaleParams())
"""


def _wait_for_watch(
    proc: subprocess.Popen[bytes], log_path: pathlib.Path, done: Callable[[], bool]
) -> None:
    """Wait up to 60s for ``done``; fail at once, with the log, if watch exits."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if done():
            return
        assert proc.poll() is None, (
            f"watch exited with rc {proc.returncode}:\n{log_path.read_text(errors='replace')}"
        )
        time.sleep(0.1)
    raise AssertionError(f"timed out:\n{log_path.read_text(errors='replace')}")


def test_repro_watch_waits_for_a_fixed_params_yaml_then_reruns(tmp_path: pathlib.Path) -> None:
    """A params.yaml error during watch is an invalid pipeline: watch stays up until it is fixed."""
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".pivot").mkdir()
    (project / "data" / "raw").mkdir(parents=True)
    (project / "data" / "raw" / "numbers.csv").write_text("n\n1\n2\n")
    (project / "pipeline.py").write_text(_WATCH_SCALE_PIPELINE)
    params_yaml = project / "params.yaml"
    params_yaml.write_text("smoke/scale:\n  factor: 2\n")
    output = project / "data" / "smoke" / "scale.jsonl"
    log_path = tmp_path / "watch.log"
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")

    def scaled() -> list[int] | None:
        # A rerun removes the output before it writes the new one, so the output can vanish
        # while it is read. A missing output is not yet written.
        try:
            frame = loaders.DataFrameJSONL().load(output)
        except FileNotFoundError:
            return None
        return [int(n) for n in frame["n"].tolist()]

    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--debounce", "100"],
            cwd=project,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        _wait_for_watch(proc, log_path, lambda: scaled() == [2, 4])

        helpers.publish_file(params_yaml, "smoke/scael:\n  factor: 3\n", staging=tmp_path)
        _wait_for_watch(
            proc,
            log_path,
            lambda: "Pipeline invalid - waiting for fix" in log_path.read_text(errors="replace"),
        )
        log_text = log_path.read_text(errors="replace")
        assert (
            "params.yaml key 'smoke/scael' names no stage in pipeline 'smoke'; "
            + "did you mean 'smoke/scale'?"
        ) in log_text, log_text
        time.sleep(1)
        assert proc.poll() is None, log_path.read_text(errors="replace")
        assert scaled() == [2, 4], "nothing runs while params.yaml is invalid"

        helpers.publish_file(params_yaml, "smoke/scale:\n  factor: 5\n", staging=tmp_path)
        _wait_for_watch(proc, log_path, lambda: scaled() == [5, 10])
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


_WATCH_CPU_PIPELINE = """\
import pandas as pd

from pivot import Pipeline, stage


@stage(resources={"cpu": 2})
def solo(numbers: pd.DataFrame) -> pd.DataFrame:
    return numbers * 2


@stage
def other(numbers: pd.DataFrame) -> pd.DataFrame:
    return numbers * 3


with Pipeline("w") as pipeline:
    solo(pipeline.input("solo.csv"))
    other(pipeline.input("other.csv"))
"""


def test_repro_watch_runs_a_lone_cpu_stage_and_survives_a_capacity_error(
    tmp_path: pathlib.Path,
) -> None:
    """A watch run of one `cpu: 2` stage fits the worker count; an over-capacity request is an
    invalid pipeline, not the end of the watch."""
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".pivot").mkdir()
    (project / "data" / "raw").mkdir(parents=True)
    (project / "data" / "raw" / "solo.csv").write_text("n\n1\n")
    (project / "data" / "raw" / "other.csv").write_text("n\n1\n")
    (project / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 2\n")
    pipeline_py = project / "pipeline.py"
    pipeline_py.write_text(_WATCH_CPU_PIPELINE)
    output = project / "data" / "w" / "solo.jsonl"
    log_path = tmp_path / "watch.log"
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")

    def doubled() -> list[int] | None:
        # A rerun removes the output before it writes the new one, so the output can vanish
        # while it is read. A missing output is not yet written.
        try:
            frame = loaders.DataFrameJSONL().load(output)
        except FileNotFoundError:
            return None
        return [int(value) for value in frame["n"].tolist()]

    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--debounce", "100"],
            cwd=project,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        _wait_for_watch(proc, log_path, lambda: doubled() == [2])

        # Only `solo` is scheduled now: one stage, but the cpu capacity is still 2 workers.
        helpers.publish_file(project / "data" / "raw" / "solo.csv", "n\n5\n", staging=tmp_path)
        _wait_for_watch(proc, log_path, lambda: doubled() == [10])

        helpers.publish_file(
            pipeline_py, _WATCH_CPU_PIPELINE.replace('"cpu": 2', '"gpu": 2'), staging=tmp_path
        )
        _wait_for_watch(
            proc,
            log_path,
            lambda: "Pipeline invalid - waiting for fix" in log_path.read_text(errors="replace"),
        )
        assert "requests 2 units of resource 'gpu', but its capacity is 1" in log_path.read_text(
            errors="replace"
        )
        time.sleep(1)
        assert proc.poll() is None, log_path.read_text(errors="replace")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_repro_watch_ctrl_c_exits_while_a_reload_import_hangs(tmp_path: pathlib.Path) -> None:
    """Ctrl-C stops plain watch while an edited pipeline.py's import is still blocked.

    The import blocks on a FIFO that the test opens for writing only after watch exits, so the
    import cannot finish before the exit: watch exits while it is blocked or not at all. The
    30 s limit stops a hang. It is not a speed requirement."""
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    (project / ".pivot").mkdir()
    (project / "data" / "raw").mkdir(parents=True)
    (project / "data" / "raw" / "input.txt").write_text("data")
    source = """\
from __future__ import annotations

import pathlib

from pivot.compose import Pipeline, stage


@stage
def process(input_file: str) -> str:
    return input_file


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    process(pipeline.input("input.txt"))
"""
    pipeline_py = project / "pipeline.py"
    pipeline_py.write_text(source)
    output_path = project / "data" / "test" / "process.txt"
    # Outside the project, so neither the markers nor the logs are watch events
    importing = tmp_path / "importing"
    release = tmp_path / "release"
    os.mkfifo(release)
    stdout_path = tmp_path / "watch.stdout"
    stderr_path = tmp_path / "watch.stderr"
    env = os.environ.copy()
    env["PIVOT_CACHE_DIR"] = str(tmp_path / "cache")

    with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch"],
            cwd=project,
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
        )

    def _logs() -> str:
        return (
            f"stdout: {stdout_path.read_text(errors='replace')}\n"
            + f"stderr: {stderr_path.read_text(errors='replace')}"
        )

    try:
        for _ in range(300):
            if output_path.exists():
                break
            time.sleep(0.1)
        assert output_path.exists(), f"the startup run did not finish within 30s\n{_logs()}"

        helpers.publish_file(
            pipeline_py,
            source
            + f"\npathlib.Path({str(importing)!r}).write_text('importing')\n"
            + f"pathlib.Path({str(release)!r}).read_text()\n",
            staging=tmp_path,
        )
        for _ in range(300):
            if importing.exists():
                break
            time.sleep(0.1)
        assert importing.exists(), f"the reload did not import the edit within 30s\n{_logs()}"

        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pytest.fail(f"watch did not exit on Ctrl-C during the blocked import\n{_logs()}")
        assert proc.returncode == 0, _logs()
        assert "Watch mode stopped." in stdout_path.read_text(), _logs()
    finally:
        # Unblock the import only now: an exit before this point happened while it was blocked.
        try:
            writer = os.open(release, os.O_WRONLY | os.O_NONBLOCK)
        except OSError:  # ENXIO: no reader, so no import is still waiting
            pass
        else:
            os.close(writer)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        release.unlink()


def test_repro_watch_tui_quit_exits_while_a_reload_import_hangs(tmp_path: pathlib.Path) -> None:
    project = _helper_one_stage_project(tmp_path)
    pipeline_py = project / "pipeline.py"
    source = pipeline_py.read_text()
    importing = tmp_path / "importing"
    release = tmp_path / "release"
    os.mkfifo(release)
    logs = [tmp_path / "watch.stdout", tmp_path / "watch.stderr"]
    env = helpers.cli_env(tmp_path / "home", TERM="xterm-256color")
    with logs[0].open("wb") as stdout_file, logs[1].open("wb") as stderr_file:
        proc = subprocess.Popen(
            [helpers.PIVOT, "repro", "--watch", "--tui", "--debounce", "50"],
            cwd=project,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
        )
    try:
        _helper_wait_for(
            (project / "data" / "test" / "process.txt").exists,
            "The startup run did not finish",
            logs,
        )
        helpers.publish_file(
            pipeline_py,
            source
            + f"\npathlib.Path({str(importing)!r}).write_text('importing')\n"
            + f"pathlib.Path({str(release)!r}).read_text()\n",
            staging=tmp_path,
        )
        _helper_wait_for(importing.exists, "The reload did not enter its blocked import", logs)
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pytest.fail(
                "watch TUI did not exit while the reload import was still blocked:\n"
                + "\n".join(path.read_text(errors="replace") for path in logs)
            )
        output = "\n".join(path.read_text(errors="replace") for path in logs)
        assert proc.returncode == 0, output
        assert "Watch mode stopped." in output, output
        assert (project / "data" / "test" / "process.txt").read_text() == "data"
    finally:
        # Even a failing run is reaped before a writer can unblock the import.
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        try:
            writer = os.open(release, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
        else:
            os.close(writer)
        release.unlink()


def _watch_missing_input_pipeline(*, missing: bool) -> str:
    late = (
        """\

@stage
def late(text: str) -> str:
    return text + "-late"
"""
        if missing
        else ""
    )
    wire_late = '    late(pipeline.input("missing.txt", t=str))\n' if missing else ""
    return f"""\
from pivot import Pipeline, stage


@stage
def keep(text: str) -> str:
    return text + "-keep"
{late}
with Pipeline("reload") as pipeline:
    keep(pipeline.input("input.txt", t=str))
{wire_late}"""


def _start_watch_jsonl(
    project: pathlib.Path,
    *targets: str,
    debounce_ms: int = 50,
    extra_flags: tuple[str, ...] = (),
) -> tuple[subprocess.Popen[str], queue.Queue[str]]:
    process = subprocess.Popen(
        [
            helpers.PIVOT,
            "repro",
            "--watch",
            "--jsonl",
            "--debounce",
            str(debounce_ms),
            *extra_flags,
            *targets,
        ],
        cwd=project,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    messages = queue.Queue[str]()

    def read(stream: typing.TextIO) -> None:
        for line in stream:
            messages.put(line)

    assert process.stdout is not None and process.stderr is not None
    threading.Thread(target=read, args=(process.stdout,), daemon=True).start()
    threading.Thread(target=read, args=(process.stderr,), daemon=True).start()
    return process, messages


def _wait_for_watch_event(
    process: subprocess.Popen[str],
    messages: queue.Queue[str],
    predicate: Callable[[dict[str, typing.Any]], bool],
) -> dict[str, typing.Any]:
    deadline = time.monotonic() + 30
    seen = list[str]()
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"watch exited {process.returncode}: {''.join(seen)}")
        try:
            line = messages.get(timeout=0.1)
        except queue.Empty:
            continue
        seen.append(line)
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        typed_event = typing.cast("dict[str, typing.Any]", event)
        if predicate(typed_event):
            return typed_event
    pytest.fail(f"timed out waiting for event: {''.join(seen)}")


@pytest.mark.parametrize(
    ("extra_flags", "expected_status"),
    [
        pytest.param(("--force",), "ran", id="forced"),
        pytest.param((), "cached", id="unforced"),
    ],
)
def test_repro_watch_force_reruns_a_cached_stage_at_startup(
    tmp_path: pathlib.Path, extra_flags: tuple[str, ...], expected_status: str
) -> None:
    project = _helper_one_stage_project(tmp_path)
    cached = helpers.run_pivot(project, tmp_path / "home", "repro")
    assert cached.returncode == 0, cached.stdout + cached.stderr
    output = project / "data" / "test" / "process.txt"
    original_bytes = output.read_bytes()
    original_mtime = output.stat().st_mtime_ns
    assert original_bytes == b"data"
    process, messages = _start_watch_jsonl(project, extra_flags=extra_flags)
    try:
        event = _wait_for_watch_event(process, messages, _helper_completed("test/process"))
        assert event["status"] == expected_status, event
        _wait_for_watch_event(process, messages, _helper_idle)
        assert output.read_bytes() == original_bytes, (event, original_mtime)
    finally:
        _helper_stop_watch(process)


def test_repro_watch_reload_with_missing_input_stays_alive_and_recovers(
    tmp_path: pathlib.Path,
) -> None:
    """A real watch CLI keeps running until a newly added stage's input appears."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".git").mkdir()
    (project / ".pivot").mkdir()
    (project / "data/raw").mkdir(parents=True)
    (project / "data/raw/input.txt").write_text("x\n")
    pipeline_path = project / "pipeline.py"
    pipeline_path.write_text(_watch_missing_input_pipeline(missing=False))
    process, messages = _start_watch_jsonl(project)
    try:
        _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "stage_complete"
            and event.get("stage") == "reload/keep",
        )
        helpers.publish_file(
            pipeline_path, _watch_missing_input_pipeline(missing=True), staging=tmp_path
        )
        invalid = _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded"
            and event.get("error") is not None,
        )
        assert process.poll() is None, invalid

        helpers.publish_file(project / "data/raw/missing.txt", "m\n", staging=tmp_path)
        recovered = _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded" and event.get("error") is None,
        )
        assert recovered["error"] is None
        late = _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "stage_complete"
            and event.get("stage") == "reload/late",
        )
        assert late["status"] == "ran"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


_WATCH_TARGET_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def only() -> str:
    return "{text}"


with Pipeline("extra") as pipeline:
    only()
"""


def test_repro_watch_keeps_a_pipeline_file_target_across_a_reload(
    tmp_path: pathlib.Path,
) -> None:
    """A watch session given `extra/pipeline.py` runs that file's stages after a reload too,
    and no stage the command did not target."""
    project = tmp_path / "project"
    (project / "extra").mkdir(parents=True)
    (project / ".git").mkdir()
    (project / ".pivot").mkdir()
    (project / "pipeline.py").write_text(
        "from pivot import Pipeline, stage\n\n\n"
        + '@stage\ndef total() -> str:\n    return "root"\n\n\n'
        + 'with Pipeline("root") as pipeline:\n    total()\n'
    )
    target = project / "extra" / "pipeline.py"
    target.write_text(_WATCH_TARGET_PIPELINE.format(text="first"))
    process, messages = _start_watch_jsonl(project, "extra/pipeline.py")
    try:

        def done(event: dict[str, typing.Any]) -> bool:
            return event.get("type") == "stage_complete" and event.get("stage") == "extra/only"

        _wait_for_watch_event(process, messages, done)
        helpers.publish_file(target, _WATCH_TARGET_PIPELINE.format(text="second"), staging=tmp_path)
        _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded" and event.get("error") is None,
        )
        _wait_for_watch_event(process, messages, done)
        _wait_for_watch_event(process, messages, _helper_idle)

        assert (project / "data" / "extra" / "only.txt").read_text() == "second"
        assert not (project / "data" / "root").exists(), "the run was given one target"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


_WATCH_STAGE_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def part() -> str:
    return "{text}"


@stage
def other() -> str:
    return "other"


with Pipeline("sub") as pipeline:
    part()
    other()
"""


def test_repro_watch_keeps_a_stage_target_across_a_reload(tmp_path: pathlib.Path) -> None:
    """A watch session given `sub/part` re-runs that stage after a reload, and not the stage
    beside it the command did not target."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".git").mkdir()
    (project / ".pivot").mkdir()
    pipeline_path = project / "pipeline.py"
    pipeline_path.write_text(_WATCH_STAGE_PIPELINE.format(text="first"))
    process, messages = _start_watch_jsonl(project, "sub/part")
    try:

        def done(event: dict[str, typing.Any]) -> bool:
            return event.get("type") == "stage_complete" and event.get("stage") == "sub/part"

        _wait_for_watch_event(process, messages, done)
        helpers.publish_file(
            pipeline_path, _WATCH_STAGE_PIPELINE.format(text="second"), staging=tmp_path
        )
        _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded" and event.get("error") is None,
        )
        _wait_for_watch_event(process, messages, done)
        _wait_for_watch_event(process, messages, _helper_idle)

        assert (project / "data" / "sub" / "part.txt").read_text() == "second"
        assert not (project / "data" / "sub" / "other.txt").exists(), "other was not a target"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _helper_idle(event: dict[str, typing.Any]) -> bool:
    return event.get("type") == "engine_state_changed" and event.get("state") == "idle"


_WATCH_MAPPED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {{"a.txt": "a", "b.txt": "b"}}


@stage
def cut(entry: str) -> str:
    return entry * {times}


with Pipeline("demo") as pipeline:
    cut(pipeline.map(plan()))
"""


def test_repro_watch_keeps_an_instance_target_across_a_reload(tmp_path: pathlib.Path) -> None:
    """A watch session given one instance of a mapped stage re-runs that instance after a
    reload, and not the instance beside it."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".git").mkdir()
    (project / ".pivot").mkdir()
    pipeline_path = project / "pipeline.py"
    pipeline_path.write_text(_WATCH_MAPPED_PIPELINE.format(times=2))
    process, messages = _start_watch_jsonl(project, "demo/cut@a")
    try:

        def done(event: dict[str, typing.Any]) -> bool:
            return event.get("type") == "stage_complete" and event.get("stage") == "demo/cut@a"

        _wait_for_watch_event(process, messages, done)
        helpers.publish_file(
            pipeline_path, _WATCH_MAPPED_PIPELINE.format(times=3), staging=tmp_path
        )
        _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded" and event.get("error") is None,
        )
        _wait_for_watch_event(process, messages, done)
        _wait_for_watch_event(process, messages, _helper_idle)

        assert (project / "data" / "demo" / "cut@a.txt").read_text() == "aaa"
        assert not (project / "data" / "demo" / "cut@b.txt").exists(), "cut@b was not a target"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def test_repro_watch_reports_a_pipeline_file_target_that_exits(tmp_path: pathlib.Path) -> None:
    """A named pipeline.py that calls sys.exit() on a reload leaves the session running, with
    the pipeline reported invalid; fixing the file runs it again."""
    project = tmp_path / "project"
    (project / "extra").mkdir(parents=True)
    (project / ".git").mkdir()
    (project / ".pivot").mkdir()
    (project / "pipeline.py").write_text(
        "from pivot import Pipeline\n\nwith Pipeline('root') as pipeline:\n    pass\n"
    )
    target = project / "extra" / "pipeline.py"
    target.write_text(_WATCH_TARGET_PIPELINE.format(text="first"))
    process, messages = _start_watch_jsonl(project, "extra/pipeline.py")
    try:

        def done(event: dict[str, typing.Any]) -> bool:
            return event.get("type") == "stage_complete" and event.get("stage") == "extra/only"

        _wait_for_watch_event(process, messages, done)
        helpers.publish_file(target, "import sys\n\nsys.exit(3)\n", staging=tmp_path)
        invalid = _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded"
            and event.get("error") is not None,
        )
        assert "sys.exit(3)" in invalid["error"], invalid
        assert process.poll() is None, "the session keeps running"

        helpers.publish_file(target, _WATCH_TARGET_PIPELINE.format(text="fixed"), staging=tmp_path)
        _wait_for_watch_event(process, messages, done)
        _wait_for_watch_event(process, messages, _helper_idle)

        assert (project / "data" / "extra" / "only.txt").read_text() == "fixed"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


_WATCH_TWO_STAGES_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def part(text: str) -> str:
    return text + "-part{suffix}"


@stage
def other({other_params}) -> str:
    return {other_body}


with Pipeline("reload") as pipeline:
    part(pipeline.input("a.txt", t=str))
    other({other_inputs})
"""


def _helper_two_stage_pipeline(*, suffix: str = "", side: bool = False) -> str:
    """``part`` reads a.txt; ``other`` reads b.txt, and side.txt too when ``side``."""
    if side:
        return _WATCH_TWO_STAGES_PIPELINE.format(
            suffix=suffix,
            other_params="text: str, side: str",
            other_body='text + side + "-other"',
            other_inputs='pipeline.input("b.txt", t=str), pipeline.input("side.txt", t=str)',
        )
    return _WATCH_TWO_STAGES_PIPELINE.format(
        suffix=suffix,
        other_params="text: str",
        other_body='text + "-other"',
        other_inputs='pipeline.input("b.txt", t=str)',
    )


def _helper_two_stage_project(tmp_path: pathlib.Path, *, side: bool) -> pathlib.Path:
    project = tmp_path / "project"
    for sub in (".git", ".pivot", "data/raw"):
        (project / sub).mkdir(parents=True)
    (project / "data" / "raw" / "a.txt").write_text("a")
    (project / "data" / "raw" / "b.txt").write_text("b")
    if side:
        (project / "data" / "raw" / "side.txt").write_text("s")
    (project / "pipeline.py").write_text(_helper_two_stage_pipeline(side=side))
    return project


def _helper_stop_watch(process: subprocess.Popen[typing.Any]) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _helper_completed(stage: str) -> Callable[[dict[str, typing.Any]], bool]:
    def completed(event: dict[str, typing.Any]) -> bool:
        return event.get("type") == "stage_complete" and event.get("stage") == stage

    return completed


def test_repro_watch_with_a_target_runs_a_stopped_stage_after_the_fixing_reload(
    tmp_path: pathlib.Path,
) -> None:
    """In a session given `reload/part`, a data change runs `reload/other`, which a missing
    input stops. The edit of pipeline.py that fixes it reloads, and `reload/other` runs: the
    targeted re-run does not cover that stopped run."""
    project = _helper_two_stage_project(tmp_path, side=True)
    process, messages = _start_watch_jsonl(project, "reload/part")
    try:
        _wait_for_watch_event(process, messages, _helper_completed("reload/part"))
        _wait_for_watch_event(process, messages, _helper_idle)
        (project / "data" / "raw" / "side.txt").unlink()
        helpers.publish_file(project / "data" / "raw" / "b.txt", "b2", staging=tmp_path)
        _wait_for_watch_event(
            process,
            messages,
            lambda event: event.get("type") == "pipeline_reloaded"
            and event.get("error") is not None,
        )
        helpers.publish_file(
            project / "pipeline.py", _helper_two_stage_pipeline(), staging=tmp_path
        )
        _wait_for_watch_event(process, messages, _helper_completed("reload/other"))
        _wait_for_watch_event(process, messages, _helper_idle)

        assert (project / "data" / "reload" / "other.txt").read_text() == "b2-other"
    finally:
        _helper_stop_watch(process)


def test_repro_watch_with_a_target_runs_the_stages_a_batch_s_data_change_affects(
    tmp_path: pathlib.Path,
) -> None:
    """In a session given `reload/part`, one batch edits `part`'s code and rewrites b.txt. The
    targeted re-run runs `part`, and the data change runs `other`, as b.txt alone would."""
    project = _helper_two_stage_project(tmp_path, side=False)
    process, messages = _start_watch_jsonl(project, "reload/part", debounce_ms=300)
    try:
        _wait_for_watch_event(process, messages, _helper_completed("reload/part"))
        _wait_for_watch_event(process, messages, _helper_idle)
        helpers.publish_file(
            project / "pipeline.py", _helper_two_stage_pipeline(suffix="-v2"), staging=tmp_path
        )
        helpers.publish_file(project / "data" / "raw" / "b.txt", "b2", staging=tmp_path)
        _wait_for_watch_event(process, messages, _helper_completed("reload/other"))
        _wait_for_watch_event(process, messages, _helper_idle)

        assert (project / "data" / "reload" / "other.txt").read_text() == "b2-other"
        assert (project / "data" / "reload" / "part.txt").read_text() == "a-part-v2"
    finally:
        _helper_stop_watch(process)
