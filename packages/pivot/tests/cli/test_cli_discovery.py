from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import pytest

from conftest import isolated_pivot_dir
from pivot import cli
from tests import deep_input_support

if TYPE_CHECKING:
    import pathlib

    import click.testing

_GOOD_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def kept() -> str:
    return "ok"


with Pipeline("good") as pipeline:
    kept()
"""

_DEEP_ANNOTATION_PIPELINE = """\
from __future__ import annotations

from pivot import Pipeline, stage

Hint = str
for _ in range(1100):
    Hint = list[Hint]


@stage
def bad() -> Hint:
    return "x"


with Pipeline("broken") as pipeline:
    bad()
"""

_DEEP_PARAMS_PIPELINE = """\
from typing import Any

from pivot import Pipeline, StageParams, stage


class DeepParams(StageParams):
    data: Any = None


@stage
def bad(params: DeepParams) -> str:
    return "x"


value: Any = 1
for _ in range(487):
    value = [value]

with Pipeline("broken") as pipeline:
    bad(params=DeepParams(data=value))
"""

_DEEP_INCLUDE_PIPELINE = """\
from typing import Any

from pivot import Pipeline, StageParams, stage


class DeepParams(StageParams):
    data: Any = None


@stage
def bad(params: DeepParams) -> str:
    return "x"


value: Any = 1
for _ in range(487):
    value = [value]

with Pipeline("child") as child:
    bad(params=DeepParams(data=value))

pipeline = Pipeline("parent")
pipeline.include(child)
"""


def _helper_project_files(root: pathlib.Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
        and not {".git", "__pycache__", "cache", "state.lmdb"} & set(path.relative_to(root).parts)
    }


def _helper_git_status(root: pathlib.Path) -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def _helper_init_git(root: pathlib.Path) -> None:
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


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            _DEEP_ANNOTATION_PIPELINE,
            "Stage 'broken/bad': type annotations are nested too deep",
            id="annotation",
        ),
        pytest.param(
            _DEEP_INCLUDE_PIPELINE,
            "Pipeline 'parent' cannot include stage 'child/bad' from 'child': "
            + "metadata is nested too deep",
            id="include",
        ),
    ],
)
def test_single_pipeline_list_json_keeps_failed_to_load_prefix(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    source: str,
    expected: str,
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        pipeline_file = cwd / "pipeline.py"
        pipeline_file.write_text(source)
        _helper_init_git(cwd)
        before = _helper_project_files(cwd)
        status = _helper_git_status(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "list", "--json"])
        deep_input_support.assert_cli_refusal(result, f"Failed to load {pipeline_file}: {expected}")
        assert _helper_project_files(cwd) == before
        assert _helper_git_status(cwd) == status


def test_all_nonstrict_skips_deep_compose_pipeline_and_keeps_valid(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "good").mkdir()
        (cwd / "good" / "pipeline.py").write_text(_GOOD_PIPELINE)
        (cwd / "broken").mkdir()
        broken_file = cwd / "broken" / "pipeline.py"
        broken_file.write_text(_DEEP_ANNOTATION_PIPELINE)
        _helper_init_git(cwd)
        before = _helper_project_files(cwd)
        status = _helper_git_status(cwd)
        result = runner.invoke(cli.cli, ["list", "--all", "--json"])
        assert result.exit_code == 1, result.output
        assert [stage["name"] for stage in json.loads(result.stdout)["stages"]] == ["good/kept"]
        deep_input_support.assert_no_generic_report(result.stderr)
        assert (
            f"--all: failed to load pipeline from {broken_file}, skipping "
            + "(Stage 'broken/bad': type annotations are nested too deep)"
        ) in result.stderr, result.stderr
        assert _helper_project_files(cwd) == before
        assert _helper_git_status(cwd) == status


def test_all_nonstrict_skips_deep_included_pipeline_and_keeps_valid(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "good").mkdir()
        (cwd / "good" / "pipeline.py").write_text(_GOOD_PIPELINE)
        (cwd / "broken").mkdir()
        broken_file = cwd / "broken" / "pipeline.py"
        broken_file.write_text(_DEEP_PARAMS_PIPELINE)
        _helper_init_git(cwd)
        before = _helper_project_files(cwd)
        status = _helper_git_status(cwd)
        result = runner.invoke(cli.cli, ["list", "--all", "--json"])
        assert result.exit_code == 1, result.output
        assert [stage["name"] for stage in json.loads(result.stdout)["stages"]] == ["good/kept"]
        deep_input_support.assert_no_generic_report(result.stderr)
        assert (
            f"--all: failed to load pipeline from {broken_file}, skipping "
            + "(Pipeline 'all' cannot include stage 'broken/bad' from 'broken': "
            + "metadata is nested too deep)"
        ) in result.stderr, result.stderr
        assert _helper_project_files(cwd) == before
        assert _helper_git_status(cwd) == status
