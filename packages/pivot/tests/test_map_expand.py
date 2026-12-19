"""How a template (``Pipeline.map``) becomes one stage per key.

The key of a file is its path inside the directory without its extension. Each instance is an
ordinary stage named ``<template>@<key>``: its mapped dependency reads that key's file, its
outputs are its own, and it joins the registry under the same name and output-path checks as
every other stage. Expansions last until ``reset_expansions``, so no expansion is saved.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Annotated, Any, TypedDict, cast

import pytest

from conftest import isolated_pivot_dir
from pivot import (
    cli,
    compose,
    discovery,
    exceptions,
    expansion,
    loaders,
    registry,
    stage_def,
    types,
)
from pivot.storage import lock as lock_mod
from pivot.storage import ownership, store
from pivot.storage import workspace as workspace_mod
from tests import deep_input_support, helpers
from tests import recursion_gc_support as recursion_support

if TYPE_CHECKING:
    import pathlib

    import click.testing


@compose.stage
def _helper_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@compose.stage
def _helper_cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


@compose.stage
def _helper_build(cut: dict[str, int]) -> dict[str, int]:
    return cut


class _HelperFields(TypedDict):
    _helper_y: dict[str, int]


@compose.stage
def _helper_fields(entry: dict[str, int]) -> _HelperFields:
    return {"_helper_y": entry}


@compose.stage
def _helper_y() -> dict[str, int]:
    return {"value": 0}


class _HelperCutParams(stage_def.StageParams):
    factor: int = 1


@compose.stage
def _helper_cut_params(entry: dict[str, int], params: _HelperCutParams) -> dict[str, int]:
    return {"value": entry["value"] * params.factor}


def _plan_input(pipeline: compose.Pipeline) -> dict[str, int]:
    return pipeline.input("plan.yaml", t=dict[str, int])


def _chain(tmp_path: pathlib.Path) -> compose.Pipeline:
    with compose.Pipeline("p", root=tmp_path) as pipeline:
        plan = _helper_plan(_plan_input(pipeline))
        cut = _helper_cut(pipeline.map(plan))
        _helper_build(cut)
    return pipeline


_PAIRS = [("a", "a.yaml"), ("b", "b.yaml")]


# =============================================================================
# Keys
# =============================================================================


def test_instance_keys_drop_the_extension_and_sort() -> None:
    assert registry.map_instance_keys(["c.yaml", "a.yaml", "b.tar.gz"]) == [
        ("a", "a.yaml"),
        ("b.tar", "b.tar.gz"),
        ("c", "c.yaml"),
    ]


@pytest.mark.parametrize(
    "file_key",
    [
        pytest.param("a b.yaml", id="space"),
        pytest.param("sub/a.yaml", id="nested"),
        pytest.param("a@b.yaml", id="at"),
    ],
)
def test_a_file_whose_key_cannot_name_a_stage_is_refused(file_key: str) -> None:
    with pytest.raises(exceptions.PipelineConfigError) as excinfo:
        registry.map_instance_keys([file_key])

    message = str(excinfo.value)
    assert repr(file_key) in message, message
    assert "letters, digits" in message, message


def test_two_files_with_one_key_are_refused_naming_both() -> None:
    with pytest.raises(exceptions.PipelineConfigError) as excinfo:
        registry.map_instance_keys(["a.yaml", "a.json"])

    message = str(excinfo.value)
    assert "'a.json'" in message, message
    assert "'a.yaml'" in message, message


# =============================================================================
# Expansion
# =============================================================================


def test_expansion_adds_one_stage_per_key_reading_its_own_file(tmp_path: pathlib.Path) -> None:
    pipeline = _chain(tmp_path)

    added = pipeline.expand_template("p/_helper_cut", _PAIRS)

    assert added == ["p/_helper_cut@a", "p/_helper_cut@b"]
    assert pipeline.list_stages() == ["p/_helper_plan", "p/_helper_cut@a", "p/_helper_cut@b"]
    info = pipeline.get_stage("p/_helper_cut@a")
    dep = info["deps"]["entry"]
    assert dep.identity == types.ArtifactIdentity("p/_helper_plan", "a.yaml")
    assert dep.directory == types.ArtifactIdentity("p/_helper_plan", None)
    assert [out.identity for out in info["outs"]] == [
        types.ArtifactIdentity("p/_helper_cut@a", None)
    ]
    assert info["variant"] == "a"
    assert pipeline.list_templates() == ["p/_helper_cut", "p/_helper_build"]


def test_a_chained_instance_reads_its_upstream_instance_of_the_same_key(
    tmp_path: pathlib.Path,
) -> None:
    pipeline = _chain(tmp_path)
    pipeline.expand_template("p/_helper_cut", _PAIRS)

    pipeline.expand_template("p/_helper_build", _PAIRS)

    dep = pipeline.get_stage("p/_helper_build@b")["deps"]["cut"]
    assert dep.identity == types.ArtifactIdentity("p/_helper_cut@b", None)
    assert ("p/_helper_build@b", "p/_helper_cut@b") in pipeline.build_dag().edges()


def test_instances_of_lists_a_templates_expansion(tmp_path: pathlib.Path) -> None:
    pipeline = _chain(tmp_path)
    pipeline.expand_template("p/_helper_cut", _PAIRS)

    assert pipeline.instances_of("p/_helper_cut") == ["p/_helper_cut@a", "p/_helper_cut@b"]
    assert pipeline.instances_of("p/_helper_build") == []


def test_reset_expansions_removes_every_instance_and_frees_its_paths(
    tmp_path: pathlib.Path,
) -> None:
    pipeline = _chain(tmp_path)
    pipeline.expand_template("p/_helper_cut", _PAIRS)

    pipeline.reset_expansions()

    assert pipeline.list_stages() == ["p/_helper_plan"]
    assert pipeline.expand_template("p/_helper_cut", [("a", "a.yaml")]) == ["p/_helper_cut@a"]


def test_an_instance_named_like_a_registered_stage_is_refused_and_nothing_is_added(
    tmp_path: pathlib.Path,
) -> None:
    """The load refuses a stage named as an instance would be (``test_map_compose``), so the
    name an expansion finds taken is an instance's: expanding keys a template already added is
    refused whole."""
    pipeline = _chain(tmp_path)
    pipeline.expand_template("p/_helper_cut", [("b", "b.yaml")])

    with pytest.raises(exceptions.ValidationError, match="'p/_helper_cut@b' already registered"):
        pipeline.expand_template("p/_helper_cut", _PAIRS)

    assert pipeline.list_stages() == ["p/_helper_plan", "p/_helper_cut@b"]


def test_an_instance_output_path_taken_by_a_static_stage_is_refused_and_nothing_is_added(
    tmp_path: pathlib.Path,
) -> None:
    """Instance ``p/_helper_fields@b``'s field ``_helper_y`` and pipeline
    ``p/_helper_fields@b``'s stage ``_helper_y`` both write
    ``data/p/_helper_fields@b/_helper_y.yaml``."""
    with compose.Pipeline("p", root=tmp_path) as mapped:
        plan = _helper_plan(_plan_input(mapped))
        _helper_fields(mapped.map(plan))
    with compose.Pipeline("p/_helper_fields@b", root=tmp_path) as static:
        _helper_y()
    combined = compose.Pipeline("all", root=tmp_path)
    combined.include(mapped)
    combined.include(static)

    with pytest.raises(exceptions.OutputPathConflictError, match="both write"):
        combined.expand_template("p/_helper_fields", _PAIRS)

    assert "p/_helper_fields@a" not in combined.list_stages(), "the expansion was undone whole"
    assert combined.expand_template("p/_helper_fields", [("a", "a.yaml")]) == ["p/_helper_fields@a"]


def test_an_instance_name_too_long_for_a_lock_is_refused(tmp_path: pathlib.Path) -> None:
    pipeline = _chain(tmp_path)
    key = "k" * 200

    with pytest.raises(exceptions.PipelineConfigError, match="too long"):
        pipeline.expand_template("p/_helper_cut", [(key, f"{key}.yaml")])

    assert pipeline.list_stages() == ["p/_helper_plan"]


def test_each_instance_owns_a_copy_of_the_templates_params(tmp_path: pathlib.Path) -> None:
    with compose.Pipeline("p", root=tmp_path) as pipeline:
        plan = _helper_plan(_plan_input(pipeline))
        _helper_cut_params(pipeline.map(plan), params=_HelperCutParams(factor=2))

    pipeline.expand_template("p/_helper_cut_params", _PAIRS)

    declared = pipeline.get_template("p/_helper_cut_params")["info"]["params"]
    first = pipeline.get_stage("p/_helper_cut_params@a")["params"]
    second = pipeline.get_stage("p/_helper_cut_params@b")["params"]
    assert first == declared, "an instance's params equal the template's"
    assert first is not declared, "no instance shares the template's params object"
    assert first is not second, "no two instances share one params object"


class _HelperDeepMapParams(stage_def.StageParams):
    data: Any = None


@compose.stage
def _helper_cut_deep_params(entry: dict[str, int], params: _HelperDeepMapParams) -> dict[str, int]:
    return {"value": entry["value"] + (1 if params.data is not None else 0)}


_MAPPED_DEEP_PIPELINE = """\
from typing import Annotated, Any

from pivot import Pipeline, StageParams, directory, stage
from pivot.decorators import no_fingerprint


class DeepParams(StageParams):
    data: Any = None


@no_fingerprint()
@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@no_fingerprint()
@stage
def cut(entry: str, params: DeepParams) -> str:
    return entry


value: Any = 1
for _ in range(DEPTH):
    value = [value]

with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()), params=DeepParams(data=value))
"""


def _helper_project_files(root: pathlib.Path) -> dict[str, bytes]:
    """Every project file but runtime state: the cache, `state.lmdb` and the empty flock files
    the engine's artifact locks create under `.pivot/locks/`."""
    skipped = {".git", "__pycache__", "cache", "state.lmdb"}
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
        and not skipped & set(path.relative_to(root).parts)
        and not path.relative_to(root).is_relative_to(".pivot/locks")
    }


def _helper_git_status(root: pathlib.Path) -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def _helper_seed_current_plan(cwd: pathlib.Path) -> None:
    """Make p/plan current in-process with real output files, cache objects, listing and lock."""
    loaded = discovery.discover_pipeline(project_root=cwd)
    assert loaded is not None
    manifest = loaded.ensure_fingerprint("p/plan")
    info = loaded.get_stage("p/plan")
    out_ref = info["outs"][0]
    out_dir = cwd / "data" / "p" / "plan"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "a.txt").write_text("a")
    (out_dir / "b.txt").write_text("b")
    cache_dir = cwd / ".pivot" / "cache" / "files"
    workspace = store.WorkspaceStore(
        project_root=cwd, pipeline_name="p", input_bindings={}, cache_dir=cache_dir
    )
    out_hash = helpers.commit_output(workspace, out_ref, out_dir)
    stage_lock = lock_mod.StageLock("p/plan", cwd / ".pivot" / "stages")
    stage_lock.write(
        types.LockData(
            code_manifest=manifest,
            params={},
            dep_hashes={},
            output_hashes={out_ref.identity: out_hash},
        ),
        outs=info["outs"],
        cache_dir=cache_dir,
    )
    subprocess.run(["git", "init", "-q"], cwd=cwd, check=True, capture_output=True)
    (cwd / ".gitignore").write_text("__pycache__/\n.pivot/cache/\n.pivot/state.lmdb/\n")
    subprocess.run(["git", "add", "."], cwd=cwd, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "seed",
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_mapped_stage_deep_params_refuses_expansion_by_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    expected = (
        "cannot expand over the files of 'p/plan': "
        + "Mapped stage 'p/cut' parameters are nested too deep to copy"
    )
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_MAPPED_DEEP_PIPELINE.replace("DEPTH", "488"))
        _helper_seed_current_plan(cwd)
        before = _helper_project_files(cwd)
        git_before = _helper_git_status(cwd)

        loaded = discovery.discover_pipeline(project_root=cwd)
        assert loaded is not None
        template = loaded.get_template("p/cut")
        checks = expansion.InstanceChecks(
            wanted={},
            missing_tracked=ownership.MissingTracked(paths=[], checkout_attempted=False),
            allow_uncached_incremental=False,
            force=False,
        )
        planned = expansion.plan_instances(
            template,
            [("a", "a.txt"), ("b", "b.txt")],
            checks,
            view=workspace_mod.DISK,
            foresee=None,
        )
        assert planned == expected
        assert loaded.list_stages() == ["p/plan"]

        listed = runner.invoke(cli.cli, ["--quiet", "list", "--json"])
        assert listed.exit_code == 0, listed.output
        deep_input_support.assert_no_generic_report(listed.output)
        list_payload = json.loads(listed.stdout)
        assert [stage["name"] for stage in list_payload["stages"]] == ["p/plan"]
        assert [tpl["name"] for tpl in list_payload["templates"]] == ["p/cut"]
        assert list_payload["templates"][0]["reason"] == expected
        assert listed.stderr == ""

        st = runner.invoke(cli.cli, ["status"])
        assert st.exit_code == 0, st.output
        deep_input_support.assert_no_generic_report(st.output)
        assert expected in st.output, st.output
        assert "p/cut@a" not in st.output

        dry = runner.invoke(cli.cli, ["repro", "--dry-run"])
        assert dry.exit_code == 0, dry.output
        deep_input_support.assert_no_generic_report(dry.output)
        assert expected in dry.output, dry.output
        assert "p/cut@a" not in dry.output

        assert _helper_project_files(cwd) == before
        assert _helper_git_status(cwd) == git_before


def test_mapped_stage_deep_params_repro_refuses_expansion_by_name(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    expected = (
        "cannot expand over the files of 'p/plan': "
        + "Mapped stage 'p/cut' parameters are nested too deep to copy"
    )
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(_MAPPED_DEEP_PIPELINE.replace("DEPTH", "488"))
        _helper_seed_current_plan(cwd)
        before = _helper_project_files(cwd)
        result = runner.invoke(cli.cli, ["--quiet", "repro"])
        assert result.exit_code == 1, result.output
        deep_input_support.assert_no_generic_report(result.output)
        assert expected in result.output, result.output
        assert "p/cut@a" not in result.output
        assert _helper_project_files(cwd) == before


def test_mapped_stage_preserves_cyclic_deepcopy_memo(tmp_path: pathlib.Path) -> None:
    cycle = list[Any]()
    cycle.append(cycle)
    with compose.Pipeline("p", root=tmp_path) as pipeline:
        plan = _helper_plan(_plan_input(pipeline))
        _helper_cut_deep_params(pipeline.map(plan), params=_HelperDeepMapParams(data=cycle))
    pipeline.expand_template("p/_helper_cut_deep_params", _PAIRS)
    first = pipeline.get_stage("p/_helper_cut_deep_params@a")["params"]
    assert isinstance(first, _HelperDeepMapParams)
    assert first.data is not cycle
    assert first.data[0] is first.data


def test_mapped_stage_stack_safe_params_keeps_expansion(tmp_path: pathlib.Path) -> None:
    depth = (sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40) // 2 - 10
    value: Any = 1
    for _ in range(depth):
        value = [value]
    with compose.Pipeline("p", root=tmp_path) as pipeline:
        plan = _helper_plan(_plan_input(pipeline))
        _helper_cut_deep_params(pipeline.map(plan), params=_HelperDeepMapParams(data=value))
    expanded = pipeline.expand_template("p/_helper_cut_deep_params", _PAIRS)
    assert expanded == [
        "p/_helper_cut_deep_params@a",
        "p/_helper_cut_deep_params@b",
    ]
    for instance_name in expanded:
        copied = pipeline.get_stage(instance_name)["params"]
        assert isinstance(copied, _HelperDeepMapParams)
        assert copied.data is not value
        current: object = copied.data
        for _ in range(depth):
            assert type(current) is list
            items = cast("list[object]", current)
            assert len(items) == 1
            current = items[0]
        assert current == 1


@pytest.mark.parametrize("error_type", [exceptions.ConfigError, exceptions.PipelineConfigError])
def test_mapped_stage_keeps_named_parameter_copy_errors(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    error_type: type[exceptions.PivotError],
) -> None:
    source = _MAPPED_DEEP_PIPELINE.replace(
        "from pivot import Pipeline,", "from pivot import exceptions, Pipeline,"
    ).replace(
        "value: Any = 1\nfor _ in range(DEPTH):\n    value = [value]",
        "class RefusingCopy:\n"
        + "    def __deepcopy__(self, memo):\n"
        + f"        raise exceptions.{error_type.__name__}('parameter copy refused')\n\n"
        + "value = RefusingCopy()",
    )
    with isolated_pivot_dir(runner, tmp_path) as cwd:
        (cwd / "pipeline.py").write_text(source)
        _helper_seed_current_plan(cwd)
        before = _helper_project_files(cwd)
        git_before = _helper_git_status(cwd)
        loaded = discovery.discover_pipeline(project_root=cwd)
        assert loaded is not None
        checks = expansion.InstanceChecks(
            wanted={},
            missing_tracked=ownership.MissingTracked(paths=[], checkout_attempted=False),
            allow_uncached_incremental=False,
            force=False,
        )
        with pytest.raises(error_type, match="^parameter copy refused$"):
            expansion.plan_instances(
                loaded.get_template("p/cut"), _PAIRS, checks, view=workspace_mod.DISK, foresee=None
            )

        result = runner.invoke(cli.cli, ["--quiet", "list", "--json"])
        assert result.exit_code == 0, result.output
        assert result.stderr == ""
        payload = json.loads(result.stdout)
        assert payload["templates"][0]["reason"] == (
            "cannot expand over the files of 'p/plan': parameter copy refused"
        )
        assert _helper_project_files(cwd) == before
        assert _helper_git_status(cwd) == git_before
