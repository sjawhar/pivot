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

_DEEP_OUTPUT_PIPELINE = """\
from __future__ import annotations

from typing import TypedDict

from pivot import Pipeline, stage

Hint = str
for i in range(1100):
    Hint = TypedDict(f"T{i}", {"x": Hint})


@stage
def s() -> Hint:
    return "x"


with Pipeline("p") as pipeline:
    s()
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
            _DEEP_OUTPUT_PIPELINE,
            "Stage 'p/s': output type annotation is nested too deep",
            id="output-walk",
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


def test_all_strict_refuses_deep_compose_pipeline(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "good").mkdir()
        (cwd / "good" / "pipeline.py").write_text(_GOOD_PIPELINE)
        (cwd / "broken").mkdir()
        broken_file = cwd / "broken" / "pipeline.py"
        broken_file.write_text(_DEEP_OUTPUT_PIPELINE)
        (cwd / "data").mkdir()
        (cwd / "data" / "other.txt").write_text("other")
        _helper_init_git(cwd)
        before = _helper_project_files(cwd)
        status = _helper_git_status(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "track", "data/other.txt"])
        deep_input_support.assert_cli_refusal(
            result,
            f"Failed to load pipeline from {broken_file}: "
            + "Stage 'p/s': output type annotation is nested too deep",
        )
        assert not (cwd / "data" / "other.txt.pvt").exists()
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
        broken_file.write_text(_DEEP_INCLUDE_PIPELINE)
        _helper_init_git(cwd)
        before = _helper_project_files(cwd)
        status = _helper_git_status(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "list", "--all", "--json"])
        assert result.exit_code == 1, result.output
        assert json.loads(result.stdout) == {
            "stages": [
                {
                    "name": "good/kept",
                    "deps": [],
                    "outs": ["good/kept"],
                    "resources": {},
                    "variant": None,
                }
            ],
            "templates": [],
        }
        assert result.stderr == (
            f"--all: failed to load pipeline from {broken_file}, skipping "
            + "(Pipeline 'parent' cannot include stage 'child/bad' from 'child': "
            + "metadata is nested too deep)\n"
        )
        deep_input_support.assert_no_generic_report(result.output)
        assert _helper_project_files(cwd) == before
        assert _helper_git_status(cwd) == status


def test_all_refuses_pipeline_too_deep_to_combine(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Combining the pipelines of `--all` has no per-pipeline fallback: a pipeline too deep to
    include refuses the command, as any other include conflict does."""
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "good").mkdir()
        (cwd / "good" / "pipeline.py").write_text(_GOOD_PIPELINE)
        (cwd / "broken").mkdir()
        (cwd / "broken" / "pipeline.py").write_text(_DEEP_PARAMS_PIPELINE)
        _helper_init_git(cwd)
        before = _helper_project_files(cwd)
        status = _helper_git_status(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "list", "--all", "--json"])
        deep_input_support.assert_cli_refusal(
            result,
            "Pipeline 'all' cannot include stage 'broken/bad' from 'broken': "
            + "metadata is nested too deep",
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_status(cwd) == status


_BINDING_PIPELINE = """\
import pathlib
from typing import Annotated
from pivot import Pipeline, loaders, stage

with Pipeline("NAME") as pipeline:
    raw = pipeline.input("raw", path="data/raw/FILE.txt")

    @stage
    def s_NAME(src: Annotated[pathlib.Path, loaders.PathOnly()]) -> Annotated[str, loaders.Text()]:
        return src.read_text()

    s_NAME(src=raw)
"""


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--quiet", "list", "--all"], id="list-all-nonstrict"),
        pytest.param(["--quiet", "repro", "--all", "--dry-run"], id="repro-all-dry-run-nonstrict"),
        pytest.param(["--quiet", "track", "data/other.txt"], id="track-strict"),
    ],
)
def test_all_discovery_keeps_include_conflict_refusal(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, argv: list[str]
) -> None:
    """Combining pipelines refuses conflicts before producing a partial list or plan, in both
    strict and non-strict discovery."""
    conflict = (
        "Input binding conflict: input 'raw' is bound to 'data/raw/x1.txt' and "
        + "'data/raw/x2.txt' in different pipelines."
    )
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "data" / "raw").mkdir(parents=True)
        (cwd / "data" / "other.txt").write_text("other")
        for name, data_file in (("a", "x1"), ("b", "x2")):
            (cwd / "data" / "raw" / f"{data_file}.txt").write_text(name)
            (cwd / name).mkdir()
            (cwd / name / "pipeline.py").write_text(
                _BINDING_PIPELINE.replace("NAME", name).replace("FILE", data_file)
            )
        result = runner.invoke(cli.cli, argv)
        assert result.exit_code == 1, result.output
        assert result.stdout == "", result.stdout
        assert result.stderr == f"Error: {conflict}\n", result.stderr
        assert not (cwd / "data" / "other.txt.pvt").exists()
