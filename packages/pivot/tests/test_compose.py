# pyright: reportMissingImports=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportAttributeAccessIssue=false, reportMissingTypeArgument=false, reportAny=false, reportExplicitAny=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportUnusedParameter=false, reportUnusedCallResult=false
from __future__ import annotations

import inspect
import pathlib
import queue
import subprocess
import sys
import tempfile
import typing
from typing import TYPE_CHECKING, Annotated, NotRequired, Required, TypedDict

import numpy
import pandas as pd
import pytest
import yaml

from pivot import exceptions, fingerprint, loaders, stage_code, stage_def, types
from pivot.compose import (
    SINGLE_OUTPUT_KEY,
    ArtifactHandle,
    CollectionKind,
    Pipeline,
    _analyze_return_type,
    _format_extension,
    _handle_to_artifact_ref,
    _infer_format,
    _infer_format_from_extension,
    _InputNode,
    _MetricTag,
    _OutputSpec,
    _StageNode,
    directory,
    metric,
    plot,
    stage,
)
from pivot.config import io as config_io
from pivot.executor import core as executor_core
from pivot.executor import worker
from pivot.executor.worker import _reconstruct_list_kwargs
from pivot.registry import RegistryStageInfo, compute_fingerprint
from pivot.storage import cache, listing, lock, workspace
from pivot.storage import store as store_mod
from tests import deep_input_support, helpers
from tests import recursion_gc_support as recursion_support

if TYPE_CHECKING:
    import multiprocessing as mp

    from pivot.types import OutputMessage

if typing.TYPE_CHECKING:
    from collections.abc import Callable


def test_infer_format_dataframe() -> None:
    fmt = _infer_format(pd.DataFrame)
    assert isinstance(fmt, loaders.DataFrameJSONL)


def test_infer_format_dict() -> None:
    fmt = _infer_format(dict)
    assert isinstance(fmt, loaders.YAML)


def test_infer_format_str() -> None:
    fmt = _infer_format(str)
    assert isinstance(fmt, loaders.Text)


def test_inferring_a_format_imports_no_table_library() -> None:
    """Format inference reads only the modules already imported, so defining a stage that
    returns a dict does not import pandas; a DataFrame stage defined once pandas is imported, in
    the same process (a second pipeline file that imports it), still infers JSONL."""
    probe = (
        "import sys\n"
        "from pivot import compose, loaders\n"
        "assert isinstance(compose._infer_format(dict), loaders.YAML)\n"
        "assert 'pandas' not in sys.modules, 'inferring a dict format imported pandas'\n"
        "import pandas\n"
        "print(type(compose._infer_format(pandas.DataFrame)).__name__)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "DataFrameJSONL"


def test_format_extension_known_formats() -> None:
    assert _format_extension(loaders.DataFrameJSONL()) == "jsonl"
    assert _format_extension(loaders.CSV()) == "csv"
    assert _format_extension(loaders.YAML()) == "yaml"
    assert _format_extension(loaders.JSON()) == "json"
    assert _format_extension(loaders.Text()) == "txt"
    assert _format_extension(loaders.Pickle()) == "pkl"
    assert _format_extension(loaders.MatplotlibFigure()) == "png"


def test_format_extension_fallback() -> None:
    assert _format_extension(loaders.PathOnly()) == "dat"
    assert _format_extension(loaders.JSONL()) == "dat", (
        "docs/concepts/loaders.md documents .dat; pivot diff reads the format from the loader"
    )


def test_artifact_handle_suboutput() -> None:
    def stage_func() -> None:
        return None

    pipeline = Pipeline("test", root=pathlib.Path("/tmp"))
    output_specs = [
        _OutputSpec(
            key="filtered_runs",
            python_type=list,
            format=typing.cast("loaders.Writer[object]", loaders.JSONL()),
        ),
        _OutputSpec(key="raw_runs", python_type=dict, format=loaders.JSON()),
    ]
    stage_node = _StageNode(
        original_func=stage_func,
        name="train",
        params=None,
        input_handles={},
        output_specs=output_specs,
        call_index=0,
    )
    handle = ArtifactHandle(
        pipeline=pipeline,
        source=stage_node,
        output_key=None,
        python_type=dict,
    )

    sub_handle = handle.filtered_runs
    assert sub_handle._output_key == "filtered_runs"
    assert sub_handle._python_type is list


def test_artifact_handle_missing_output_raises() -> None:
    def stage_func() -> None:
        return None

    pipeline = Pipeline("test", root=pathlib.Path("/tmp"))
    output_specs = [
        _OutputSpec(
            key="filtered_runs",
            python_type=list,
            format=typing.cast("loaders.Writer[object]", loaders.JSONL()),
        ),
    ]
    stage_node = _StageNode(
        original_func=stage_func,
        name="train",
        params=None,
        input_handles={},
        output_specs=output_specs,
        call_index=0,
    )
    handle = ArtifactHandle(
        pipeline=pipeline,
        source=stage_node,
        output_key=None,
        python_type=dict,
    )

    with pytest.raises(AttributeError):
        _ = handle.unknown_output


def test_artifact_handle_input_no_suboutputs() -> None:
    pipeline = Pipeline("test", root=pathlib.Path("/tmp"))
    input_node = _InputNode(
        name="source",
        python_type=str,
        path="data/input.txt",
        format=loaders.Text(),
    )
    handle = ArtifactHandle(
        pipeline=pipeline,
        source=input_node,
        output_key=None,
        python_type=str,
    )

    with pytest.raises(AttributeError):
        _ = handle.anything


def test_handle_output_lookup_keeps_each_dunders_exception(tmp_path: pathlib.Path) -> None:
    """Attribute access raises AttributeError and item access KeyError, naming the outputs."""
    with Pipeline("lookup", root=tmp_path) as pipeline:
        built = _helper_build_tagged()
        source = pipeline.input("raw.txt", t=str)

    with pytest.raises(AttributeError, match=r"has no output 'missing'\. Available: \["):
        _ = built.missing
    with pytest.raises(KeyError, match=r"has no output 'missing'\. Available: \["):
        _ = built["missing"]  # pyright: ignore[reportGeneralTypeIssues] - the error under test
    with pytest.raises(AttributeError, match="has no sub-outputs"):
        _ = source.missing
    with pytest.raises(KeyError, match="has no sub-outputs"):
        _ = source["missing"]  # pyright: ignore[reportArgumentType] - the error under test


# --- @stage decorator ---


def test_stage_direct_execution() -> None:
    @stage
    def add_one(x: int) -> int:
        return x + 1

    assert add_one(5) == 6


def test_stage_preserves_metadata() -> None:
    @stage
    def my_func(x: pd.DataFrame) -> pd.DataFrame:
        return x

    assert my_func.__name__ == "my_func"
    assert inspect.unwrap(my_func) is not my_func, "the wrapper wraps the original function"
    assert inspect.unwrap(my_func).__name__ == "my_func"


# --- Return type analysis ---


def _helper_single_output() -> pd.DataFrame: ...
def _helper_annotated_csv() -> Annotated[pd.DataFrame, loaders.CSV()]: ...
def _helper_metric_tag() -> Annotated[dict, metric]: ...
def _helper_plot_tag() -> Annotated[pd.DataFrame, plot]: ...


class _HelperMultiOutput(TypedDict):
    data: pd.DataFrame
    weights: Annotated[dict, metric]


def _helper_multi_output() -> _HelperMultiOutput: ...


class _HelperSingleFieldTypedDict(TypedDict):
    result: pd.DataFrame


@stage
def _helper_single_field_typeddict() -> _HelperSingleFieldTypedDict:
    return {"result": pd.DataFrame()}


class _HelperSingleMetricTypedDict(TypedDict):
    accuracy: Annotated[dict, metric]


class _HelperReservedKeyTypedDict(TypedDict):
    _single: str


class _HelperRequiredNotRequired(TypedDict, total=False):
    data: Required[pd.DataFrame]
    config: NotRequired[Annotated[dict, loaders.YAML()]]


def _helper_required_not_required() -> _HelperRequiredNotRequired: ...


@stage
def _helper_produce(params: stage_def.StageParams) -> pd.DataFrame:
    return pd.DataFrame()


@stage
def _helper_consume(data: pd.DataFrame) -> dict:
    return {}


@stage
def _helper_repeat(params: stage_def.StageParams) -> dict:
    return {}


@stage
def _helper_consume_dict(data: dict) -> dict:
    return data


@stage
def _helper_base_a(params: stage_def.StageParams) -> pd.DataFrame:
    return pd.DataFrame()


@stage
def _helper_base_b(data: pd.DataFrame) -> dict:
    return {"rows": len(data)}


@stage
def _helper_base_c_unrelated(params: stage_def.StageParams) -> dict:
    return {"ok": True}


@stage
def _helper_build_stage_a(
    params: stage_def.StageParams,
    raw: dict,
) -> pd.DataFrame:
    return pd.DataFrame()


@stage
def _helper_build_stage_b(
    data: pd.DataFrame,
) -> dict:
    return {"rows": len(data)}


class _HelperOptionalParams(stage_def.StageParams):
    x: int = 1


@stage
def _helper_optional_params_stage(
    data: pd.DataFrame,
    params: _HelperOptionalParams | None = None,
) -> pd.DataFrame:
    return data


@stage
def _helper_typing_optional_params_stage(
    data: pd.DataFrame,
    params: typing.Optional[_HelperOptionalParams] = None,  # noqa: UP045 # pyright: ignore[reportDeprecated] - intentionally testing typing.Union path
) -> pd.DataFrame:
    return data


def test_analyze_return_type_single() -> None:
    specs = _analyze_return_type(_helper_single_output, "p/s")
    assert len(specs) == 1
    assert specs[0].python_type is pd.DataFrame
    assert isinstance(specs[0].format, loaders.DataFrameJSONL)
    assert specs[0].tag is None


def test_analyze_return_type_annotated_override() -> None:
    specs = _analyze_return_type(_helper_annotated_csv, "p/s")
    assert len(specs) == 1
    assert isinstance(specs[0].format, loaders.CSV)


def test_analyze_return_type_metric_tag() -> None:
    specs = _analyze_return_type(_helper_metric_tag, "p/s")
    assert len(specs) == 1
    assert isinstance(specs[0].tag, _MetricTag)


def test_analyze_return_type_plot_tag() -> None:
    specs = _analyze_return_type(_helper_plot_tag, "p/s")
    assert len(specs) == 1
    assert specs[0].tag is plot


def test_analyze_return_type_typeddict() -> None:
    specs = _analyze_return_type(_helper_multi_output, "p/s")
    assert len(specs) == 2
    assert specs[0].key == "data"
    assert specs[0].python_type is pd.DataFrame
    assert specs[0].tag is None
    assert specs[1].key == "weights"
    assert isinstance(specs[1].tag, _MetricTag)


def test_analyze_return_type_single_field_typeddict_with_metric() -> None:
    def _helper() -> _HelperSingleMetricTypedDict: ...

    specs = _analyze_return_type(_helper, "p/s")
    assert len(specs) == 1
    assert specs[0].key == "accuracy"
    assert isinstance(specs[0].tag, _MetricTag)


def test_analyze_return_type_rejects_reserved_key() -> None:
    def _helper() -> _HelperReservedKeyTypedDict: ...

    with pytest.raises(ValueError, match=f"{SINGLE_OUTPUT_KEY!r} is reserved"):
        _analyze_return_type(_helper, "p/s")


# --- Extension-based format inference ---


@pytest.mark.parametrize(
    ("path", "expected_type"),
    [
        pytest.param("data/foo.yaml", loaders.YAML, id="yaml"),
        pytest.param("data/foo.yml", loaders.YAML, id="yml"),
        pytest.param("data/foo.csv", loaders.CSV, id="csv"),
        pytest.param("data/foo.jsonl", loaders.DataFrameJSONL, id="jsonl"),
        pytest.param("data/foo.json", loaders.JSON, id="json"),
        pytest.param("sql/foo.sql", loaders.Text, id="sql"),
        pytest.param("sql/foo.jinja", loaders.Text, id="jinja"),
        pytest.param("data/foo.txt", loaders.Text, id="txt"),
        pytest.param("data/foo.pkl", loaders.Pickle, id="pkl"),
        pytest.param("data/foo.unknown", loaders.PathOnly, id="unknown"),
    ],
)
def test_infer_format_from_extension(path: str, expected_type: type) -> None:
    result = _infer_format_from_extension(path)
    assert isinstance(result, expected_type)


# --- Bug 1: p.input() t= parameter format inference ---


def test_input_t_pathlib_path_uses_pathonly_regardless_of_extension() -> None:
    """t=pathlib.Path should use PathOnly, not extension-inferred CSV."""
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        pipeline.input("data.csv", t=pathlib.Path, path="data/external/data.csv")

    node = pipeline._inputs["data.csv"]
    assert isinstance(node.format, loaders.PathOnly), (
        f"Expected PathOnly for t=pathlib.Path, got {type(node.format).__name__}"
    )


def test_input_t_str_uses_text_regardless_of_extension() -> None:
    """t=str should use Text, not extension-inferred CSV."""
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        pipeline.input("query.csv", t=str, path="data/external/query.csv")

    node = pipeline._inputs["query.csv"]
    assert isinstance(node.format, loaders.Text), (
        f"Expected Text for t=str, got {type(node.format).__name__}"
    )


def test_input_t_dataframe_still_uses_extension_inference() -> None:
    """t=pd.DataFrame should NOT override extension inference (CSV stays CSV)."""
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        pipeline.input("data.csv", t=pd.DataFrame, path="data/external/data.csv")

    node = pipeline._inputs["data.csv"]
    assert isinstance(node.format, loaders.CSV), (
        f"Expected CSV from extension for t=DataFrame, got {type(node.format).__name__}"
    )


def test_input_explicit_format_takes_priority_over_t() -> None:
    """Explicit format= parameter should override both t and extension."""
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        pipeline.input(
            "data.csv",
            t=pathlib.Path,
            path="data/external/data.csv",
            format=loaders.CSV(),
        )

    node = pipeline._inputs["data.csv"]
    assert isinstance(node.format, loaders.CSV), (
        f"Expected CSV from explicit format, got {type(node.format).__name__}"
    )


def test_input_no_t_uses_extension_inference() -> None:
    """Without t parameter, extension inference should work as before."""
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        pipeline.input("data.csv", path="data/raw/data.csv")

    node = pipeline._inputs["data.csv"]
    assert isinstance(node.format, loaders.CSV)


def test_input_redeclaration_with_different_path_raises(tmp_path: pathlib.Path) -> None:
    with (
        pytest.raises(exceptions.PipelineConfigError, match="data.*first.csv.*second.csv"),
        Pipeline("test", root=tmp_path) as pipeline,
    ):
        pipeline.input("data", path="data/first.csv", t=str)
        pipeline.input("data", path="data/second.csv", t=str)


def test_input_redeclaration_with_different_format_raises(tmp_path: pathlib.Path) -> None:
    with (
        pytest.raises(exceptions.PipelineConfigError, match="data.*format"),
        Pipeline("test", root=tmp_path) as pipeline,
    ):
        pipeline.input("data", path="data/input.csv", format=loaders.CSV())
        pipeline.input("data", path="data/input.csv", format=loaders.Text())


def test_identical_input_redeclaration_returns_existing_node(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        original = pipeline.input("data", path="data/input.csv", format=loaders.CSV())
        repeated = pipeline.input("data", path="data/input.csv", format=loaders.CSV())

    assert original._source is repeated._source


def test_two_input_names_bound_to_one_path_raise(tmp_path: pathlib.Path) -> None:
    """Two input names cannot share a path: the store would map both identities to one file."""
    with (
        pytest.raises(
            exceptions.PipelineConfigError,
            match=r"Input binding conflict: inputs 't\.csv' and 'alias' are both bound to "
            + r"'data/raw/t\.csv'",
        ),
        Pipeline("test", root=tmp_path) as pipeline,
    ):
        pipeline.input("t.csv")
        pipeline.input("alias", path="data/raw/t.csv")


def test_two_input_names_bound_to_one_normalized_path_raise(tmp_path: pathlib.Path) -> None:
    """Spelling the same path differently does not make it a second file."""
    with (
        pytest.raises(exceptions.PipelineConfigError, match="'t.csv' and 'alias'"),
        Pipeline("test", root=tmp_path) as pipeline,
    ):
        pipeline.input("t.csv")
        pipeline.input("alias", path="data/./raw//t.csv")


def test_included_input_name_bound_to_a_local_input_path_raises(tmp_path: pathlib.Path) -> None:
    """An included pipeline's input may not share a path with a differently named local input."""
    child = Pipeline("child", root=tmp_path)
    with child:
        _helper_consume_text(child.input("shared", path="data/input.txt", t=str))

    with (
        pytest.raises(exceptions.PipelineConfigError, match="'local' and 'shared'"),
        Pipeline("parent", root=tmp_path) as parent,
    ):
        parent.input("local", path="data/input.txt", t=str)
        parent.include(child)


def test_input_redeclaration_after_reentering_pipeline_raises(tmp_path: pathlib.Path) -> None:
    pipeline = Pipeline("test", root=tmp_path)
    with pipeline:
        pipeline.input("data", path="data/first.csv", t=str)

    with (
        pytest.raises(exceptions.PipelineConfigError, match="data.*first.csv.*second.csv"),
        pipeline,
    ):
        pipeline.input("data", path="data/second.csv", t=str)


@stage
def _helper_consume_text(data: str) -> str:
    return data


def test_include_binding_allows_same_path_explicit_format_takeover(tmp_path: pathlib.Path) -> None:
    child = Pipeline("child", root=tmp_path)
    with child:
        child.input("data", path="data/input.txt", t=str)

    with Pipeline("parent", root=tmp_path) as parent:
        parent.include(child)
        data = parent.input("data", path="data/input.txt", t=str)
        _helper_consume_text(data)

    assert isinstance(parent._inputs["data"].format, loaders.Text)
    assert isinstance(
        parent.get_stage("parent/_helper_consume_text")["deps"]["data"].format, loaders.Text
    )


def test_include_binding_rejects_explicit_different_path(tmp_path: pathlib.Path) -> None:
    child = Pipeline("child", root=tmp_path)
    with child:
        child.input("data", path="data/child.txt", t=str)

    with (
        pytest.raises(exceptions.PipelineConfigError, match="data.*child.txt.*parent.txt"),
        Pipeline("parent", root=tmp_path) as parent,
    ):
        parent.include(child)
        parent.input("data", path="data/parent.txt", t=str)


def test_explicit_pathonly_then_text_redeclaration_still_raises(tmp_path: pathlib.Path) -> None:
    with (
        pytest.raises(exceptions.PipelineConfigError, match="data.*format"),
        Pipeline("test", root=tmp_path) as pipeline,
    ):
        pipeline.input("data", path="data/input.txt", format=loaders.PathOnly())
        pipeline.input("data", path="data/input.txt", format=loaders.Text())


def test_pipeline_context_basic() -> None:
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        data = _helper_produce(params=stage_def.StageParams())
        _helper_consume(data)

    assert len(pipeline._stages) == 2
    assert pipeline._stages[0].name == "_helper_produce"
    assert pipeline._stages[1].name == "_helper_consume"
    assert "data" in pipeline._stages[1].input_handles


def test_pipeline_disambiguation() -> None:
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        _helper_repeat(params=stage_def.StageParams())
        _helper_repeat(params=stage_def.StageParams())
        _helper_repeat(params=stage_def.StageParams())

    assert pipeline._stages[0].name == "_helper_repeat"
    assert pipeline._stages[1].name == "_helper_repeat@1"
    assert pipeline._stages[2].name == "_helper_repeat@2"


def test_pipeline_input() -> None:
    with Pipeline("test", root=pathlib.Path("/tmp")) as pipeline:
        raw = pipeline.input("raw_data", path="data/raw/input.yaml", t=dict)
        _helper_consume_dict(raw)

    assert "raw_data" in pipeline._inputs
    assert "data" in pipeline._stages[0].input_handles


def test_pipeline_build_bridge(tmp_path: pathlib.Path) -> None:
    with Pipeline("compose_build", root=tmp_path) as pipeline:
        raw = pipeline.input("raw", path="data/raw.yaml", t=dict)
        data = _helper_build_stage_a(params=stage_def.StageParams(), raw=raw)
        _helper_build_stage_b(data)

    legacy = pipeline

    assert legacy.list_stages() == [
        "compose_build/_helper_build_stage_a",
        "compose_build/_helper_build_stage_b",
    ]

    stage_a = legacy.get_stage("compose_build/_helper_build_stage_a")
    stage_b = legacy.get_stage("compose_build/_helper_build_stage_b")

    assert stage_a["func"] is inspect.unwrap(_helper_build_stage_a)
    assert not hasattr(stage_a["func"], "__wrapped__"), "stage info holds the original function"
    assert stage_a["name"] == "compose_build/_helper_build_stage_a"
    assert stage_a["deps"]["raw"].identity == types.ArtifactIdentity(producer="raw", key=None)
    assert isinstance(stage_a["deps"]["raw"].format, loaders.YAML)
    assert stage_a["deps"]["raw"].tag is types.ArtifactTag.INPUT
    assert stage_a["params"] is not None
    assert isinstance(stage_a["params"], stage_def.StageParams)
    assert stage_a["params_arg_name"] == "params"
    assert stage_a["resources"] == {}
    assert stage_a["variant"] is None
    assert stage_a["signature"] == inspect.signature(inspect.unwrap(_helper_build_stage_a))
    assert stage_a["state_dir"] == tmp_path / ".pivot"

    assert len(stage_a["outs"]) == 1
    assert isinstance(stage_a["outs"][0], types.ArtifactRef)
    assert stage_a["outs"][0].identity == types.ArtifactIdentity(
        producer="compose_build/_helper_build_stage_a", key=None
    )
    assert stage_a["outs"][0].tag is types.ArtifactTag.DATA
    assert isinstance(stage_a["outs"][0].format, loaders.DataFrameJSONL)

    assert stage_b["deps"]["data"].identity == types.ArtifactIdentity(
        producer="compose_build/_helper_build_stage_a", key=None
    )
    assert stage_b["deps"]["data"].tag is types.ArtifactTag.DATA
    assert isinstance(stage_b["outs"][0].format, loaders.YAML)
    assert stage_b["outs"][0].tag is types.ArtifactTag.DATA


def test_pipeline_uses_the_configured_project_state_dir(tmp_path: pathlib.Path) -> None:
    """A stage's state directory follows core.state_dir instead of the marker location."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".pivot" / "config.yaml").write_text("core:\n  state_dir: alternate-state\n")
    config_io.clear_config_cache()

    with Pipeline("compose_build", root=tmp_path) as pipeline:
        _helper_build_stage_a(params=stage_def.StageParams(), raw=pipeline.input("raw", t=dict))

    info = pipeline.get_stage("compose_build/_helper_build_stage_a")
    assert info["state_dir"] == tmp_path / "alternate-state"


def test_pipeline_build_single_field_typeddict_preserves_key(tmp_path: pathlib.Path) -> None:
    """Single-field TypedDict outputs must preserve their field name as the identity key."""
    with Pipeline("test_single_td", root=tmp_path) as pipeline:
        _helper_single_field_typeddict()

    legacy = pipeline
    stage_info = legacy.get_stage("test_single_td/_helper_single_field_typeddict")

    assert len(stage_info["outs"]) == 1
    out = stage_info["outs"][0]
    assert out.identity.key == "result", (
        f"Single-field TypedDict key should be 'result', not {out.identity.key!r}"
    )


def test_pipeline_build_single_field_typeddict_dep_key(tmp_path: pathlib.Path) -> None:
    """Dep references to single-field TypedDict outputs must use the field key."""
    with Pipeline("test_single_td_dep", root=tmp_path) as pipeline:
        data = _helper_single_field_typeddict()
        _helper_build_stage_b(data)  # pyright: ignore[reportArgumentType] - compose records deps, not real calls

    legacy = pipeline
    consumer = legacy.get_stage("test_single_td_dep/_helper_build_stage_b")

    dep = consumer["deps"]["data"]
    assert dep.identity.key == "result", (
        f"Dep to single-field TypedDict should use key 'result', not {dep.identity.key!r}"
    )


def test_external_input_produces_bindings(tmp_path: pathlib.Path) -> None:
    project_root = tmp_path
    (project_root / "data" / "external").mkdir(parents=True)
    (project_root / "data" / "external" / "ext_data.jsonl").write_text("[]")

    with Pipeline("test", root=project_root) as pipeline:
        ext = pipeline.input("ext_data.jsonl", t=list, external=True)

        @stage
        def consume(data: list = ext) -> list:
            return data

    legacy = pipeline
    bindings = legacy.input_bindings

    assert "ext_data.jsonl" in bindings
    assert bindings["ext_data.jsonl"] == "data/external/ext_data.jsonl"


class _HelperTaggedOutputs(TypedDict):
    data: pd.DataFrame
    metrics: Annotated[dict, metric]
    chart: Annotated[pd.DataFrame, plot, loaders.CSV()]


@stage
def _helper_build_tagged() -> _HelperTaggedOutputs:
    return {
        "data": pd.DataFrame(),
        "metrics": {"rows": 1},
        "chart": pd.DataFrame(),
    }


def test_pipeline_build_artifact_refs_and_tags(tmp_path: pathlib.Path) -> None:
    with Pipeline("compose_tagged", root=tmp_path) as pipeline:
        _helper_build_tagged()

    legacy = pipeline
    stage_info = legacy.get_stage("compose_tagged/_helper_build_tagged")

    outs = stage_info["outs"]
    assert all(isinstance(out, types.ArtifactRef) for out in outs)

    tags = {out.identity.key: out.tag for out in outs}
    assert tags["data"] is types.ArtifactTag.DATA
    assert tags["metrics"] is types.ArtifactTag.METRIC
    assert tags["chart"] is types.ArtifactTag.PLOT


@stage
def _helper_read_tagged(metrics: dict, chart: pd.DataFrame) -> dict:
    return {"rows": metrics["rows"], "chart_rows": len(chart)}


def test_consumer_dep_carries_the_producer_out_tag(tmp_path: pathlib.Path) -> None:
    """One output carries one tag, whether read as the producer's out or a consumer's dep."""
    with Pipeline("compose_tagged", root=tmp_path) as pipeline:
        built = _helper_build_tagged()
        _helper_read_tagged(built.metrics, built["chart"])

    outs = pipeline.get_stage("compose_tagged/_helper_build_tagged")["outs"]
    deps = pipeline.get_stage("compose_tagged/_helper_read_tagged")["deps"]
    out_tags = {out.identity.key: out.tag for out in outs}

    assert deps["metrics"].tag is out_tags["metrics"] is types.ArtifactTag.METRIC
    assert deps["chart"].tag is out_tags["chart"] is types.ArtifactTag.PLOT


class _HelperUnreadableOutputs(TypedDict):
    chart: Annotated[pd.DataFrame, plot]
    figures: Annotated[dict[str, pd.DataFrame], directory, loaders.MatplotlibFigure()]


@stage
def _helper_build_unreadable() -> _HelperUnreadableOutputs:
    return {"chart": pd.DataFrame(), "figures": {}}


@stage
def _helper_read_any(data: object) -> dict:
    return {}


@stage
def _helper_read_path(data: pathlib.Path) -> dict:
    return {}


@pytest.mark.parametrize(
    "consumer",
    [pytest.param(_helper_read_any, id="object"), pytest.param(_helper_read_path, id="path")],
)
@pytest.mark.parametrize(
    "key", [pytest.param("chart", id="plot"), pytest.param("figures", id="directory")]
)
def test_consumer_of_a_write_only_output_is_refused_at_build(
    tmp_path: pathlib.Path, key: str, consumer: Callable[..., object]
) -> None:
    """A loader without load() cannot hand its output to a stage, so building refuses it.

    A consumer typed ``pathlib.Path`` is no exception: it reads with the producer's loader.
    """
    with pytest.raises(TypeError) as exc_info, Pipeline("unreadable", root=tmp_path):
        built = _helper_build_unreadable()
        consumer(built[key])

    message = str(exc_info.value)
    assert f"Stage 'unreadable/{inspect.unwrap(consumer).__name__}'" in message, message
    assert f"output '{key}' of stage 'unreadable/_helper_build_unreadable'" in message, message
    assert "MatplotlibFigure" in message, message
    assert "cannot read" in message, message


def test_validate_artifact_identity_rejects_path_separators() -> None:
    # Slashes are allowed as namespace separators
    types.validate_artifact_identity(
        types.ArtifactIdentity(producer="blueprints/benchmark.yaml", key=None)
    )
    types.validate_artifact_identity(types.ArtifactIdentity(producer="data/raw/input", key=None))
    types.validate_artifact_identity(types.ArtifactIdentity(producer="ok", key="a/b/c"))

    # But backslashes are rejected
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="bad\\name", key=None))
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="ok", key="bad\\part"))

    # Null bytes are rejected
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="bad\0name", key=None))
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="ok", key="bad\0part"))

    # Path traversal segments (. or ..) are rejected
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="..", key=None))
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="a/../b", key=None))
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="a/./b", key=None))
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="ok", key="a/../b"))
    with pytest.raises(ValueError):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="ok", key="a/./b"))
    # Absolute identity components could discard the managed output prefix.
    with pytest.raises(ValueError, match="producer cannot be absolute"):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="/tmp/out", key=None))
    with pytest.raises(ValueError, match="key cannot be absolute"):
        types.validate_artifact_identity(types.ArtifactIdentity(producer="ok", key="/tmp/out"))


# --- Pipeline variant context manager ---


def test_pipeline_variant_basic(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_variant", root=tmp_path) as pipeline, pipeline.variant("gpt4"):
        _helper_produce(params=stage_def.StageParams())

    assert len(pipeline._stages) == 1
    assert pipeline._stages[0].name == "_helper_produce@gpt4"
    assert pipeline._stages[0].variant == "gpt4"


def test_pipeline_variant_nested(tmp_path: pathlib.Path) -> None:
    with (
        Pipeline("test_nested", root=tmp_path) as pipeline,
        pipeline.variant("base"),
        pipeline.variant("gpt4"),
    ):
        _helper_produce(params=stage_def.StageParams())

    assert len(pipeline._stages) == 1
    assert pipeline._stages[0].name == "_helper_produce@base@gpt4"
    assert pipeline._stages[0].variant == "base@gpt4"


def test_pipeline_variant_multiple_stages(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_multi", root=tmp_path) as pipeline, pipeline.variant("v1"):
        result = _helper_produce(params=stage_def.StageParams())
        _helper_consume_dict(data=result)  # pyright: ignore[reportArgumentType] - compose records handles

    assert len(pipeline._stages) == 2
    assert pipeline._stages[0].name == "_helper_produce@v1"
    assert pipeline._stages[1].name == "_helper_consume_dict@v1"
    assert pipeline._stages[0].variant == "v1"
    assert pipeline._stages[1].variant == "v1"


def test_pipeline_variant_artifact_identity(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_artifact_id", root=tmp_path) as pipeline, pipeline.variant("gpt4"):
        data = _helper_produce(params=stage_def.StageParams())
        _helper_consume(data)

    legacy = pipeline

    stage_a = legacy.get_stage("test_artifact_id/_helper_produce@gpt4")
    stage_b = legacy.get_stage("test_artifact_id/_helper_consume@gpt4")

    assert stage_a["variant"] == "gpt4"
    assert stage_b["variant"] == "gpt4"
    assert stage_a["outs"][0].identity.producer == "test_artifact_id/_helper_produce@gpt4"
    assert stage_b["deps"]["data"].identity.producer == "test_artifact_id/_helper_produce@gpt4"


def test_pipeline_variant_with_repeated_calls(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_repeat_variant", root=tmp_path) as pipeline, pipeline.variant("v1"):
        _helper_repeat(params=stage_def.StageParams())
        _helper_repeat(params=stage_def.StageParams())

    assert pipeline._stages[0].name == "_helper_repeat@v1"
    assert pipeline._stages[1].name == "_helper_repeat@1@v1"
    assert pipeline._stages[0].variant == "v1"
    assert pipeline._stages[1].variant == "v1"


def test_pipeline_variant_mixed_with_non_variant(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_mixed", root=tmp_path) as pipeline:
        result = _helper_produce(params=stage_def.StageParams())
        with pipeline.variant("v1"):
            _helper_consume_dict(data=result)  # pyright: ignore[reportArgumentType] - compose records handles
        _helper_repeat(params=stage_def.StageParams())

    assert pipeline._stages[0].name == "_helper_produce"
    assert pipeline._stages[1].name == "_helper_consume_dict@v1"
    assert pipeline._stages[2].name == "_helper_repeat"
    assert pipeline._stages[0].variant is None
    assert pipeline._stages[1].variant == "v1"
    assert pipeline._stages[2].variant is None


def test_pipeline_variant_separate_counts_per_variant(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_separate", root=tmp_path) as pipeline:
        with pipeline.variant("current"):
            _helper_repeat(params=stage_def.StageParams())
        with pipeline.variant("legacy"):
            _helper_repeat(params=stage_def.StageParams())

    assert pipeline._stages[0].name == "_helper_repeat@current"
    assert pipeline._stages[1].name == "_helper_repeat@legacy"
    assert pipeline._stages[0].variant == "current"
    assert pipeline._stages[1].variant == "legacy"


def test_pipeline_variant_counts_still_increment_within_same_variant(
    tmp_path: pathlib.Path,
) -> None:
    with Pipeline("test_within", root=tmp_path) as pipeline:
        with pipeline.variant("v1"):
            _helper_repeat(params=stage_def.StageParams())
            _helper_repeat(params=stage_def.StageParams())
        with pipeline.variant("v2"):
            _helper_repeat(params=stage_def.StageParams())

    assert pipeline._stages[0].name == "_helper_repeat@v1"
    assert pipeline._stages[1].name == "_helper_repeat@1@v1"
    assert pipeline._stages[2].name == "_helper_repeat@v2"


@pytest.mark.parametrize(
    "variant_name",
    [
        pytest.param("big one", id="space"),
        pytest.param("a/../b", id="traversal"),
        pytest.param("", id="empty"),
        pytest.param("x" * 201, id="too_long"),
        pytest.param("a/b", id="slash"),
        pytest.param("a@b", id="at"),
    ],
)
def test_pipeline_variant_rejects_name_lock_files_cannot_hold(
    tmp_path: pathlib.Path, variant_name: str
) -> None:
    """A variant name that cannot be part of a lock file name fails where it is declared."""
    pipeline = Pipeline("v", root=tmp_path)
    with pytest.raises(ValueError, match="variant name") as exc_info, pipeline:  # noqa: SIM117
        with pipeline.variant(variant_name):
            _helper_produce(params=stage_def.StageParams())

    assert repr(variant_name) in str(exc_info.value), "Error should name the bad variant"


def test_pipeline_rejects_stage_name_lock_files_cannot_hold(tmp_path: pathlib.Path) -> None:
    """A qualified stage name the lock would reject fails at definition, not at repro."""
    bad_stage = f"p/_helper_produce@{'v' * 190}"
    pipeline = Pipeline("p", root=tmp_path)
    with pytest.raises(ValueError, match="stage name") as exc_info, pipeline:  # noqa: SIM117
        with pipeline.variant("v" * 190):
            _helper_produce(params=stage_def.StageParams())

    assert repr(bad_stage) in str(exc_info.value), "Error should name the bad stage"


@pytest.mark.parametrize(
    "pipeline_name",
    [
        pytest.param("my pipeline", id="space"),
        pytest.param("", id="empty"),
        pytest.param("   ", id="spaces"),
        pytest.param("/etc", id="absolute"),
        pytest.param("a//b", id="empty_segment"),
        pytest.param(".", id="dot"),
    ],
)
def test_pipeline_rejects_name_lock_files_cannot_hold(
    tmp_path: pathlib.Path, pipeline_name: str
) -> None:
    """A pipeline name that would place lock files outside .pivot/stages fails on construction."""
    with pytest.raises(ValueError, match="pipeline name") as exc_info:
        Pipeline(pipeline_name, root=tmp_path)

    assert repr(pipeline_name) in str(exc_info.value), "Error should name the bad pipeline"


def test_pipeline_variant_accepts_lock_compatible_names(tmp_path: pathlib.Path) -> None:
    with Pipeline("v", root=tmp_path) as pipeline, pipeline.variant("0.5-swe_bench"):
        _helper_produce(params=stage_def.StageParams())

    assert pipeline.list_stages() == ["v/_helper_produce@0.5-swe_bench"]


# --- Bug 2: Optional[StageParams] params detection ---


def test_build_rejects_stage_params_in_pipe_union(tmp_path: pathlib.Path) -> None:
    with pytest.raises(TypeError, match="StageParams must not be in a union"):  # noqa: SIM117
        with Pipeline("test", root=tmp_path) as pipeline:
            raw = pipeline.input("raw", path="data/raw.csv", t=pd.DataFrame)
            _helper_optional_params_stage(data=raw, params=_HelperOptionalParams(x=2))


def test_build_rejects_stage_params_in_typing_optional(tmp_path: pathlib.Path) -> None:
    with pytest.raises(TypeError, match="StageParams must not be in a union"):  # noqa: SIM117
        with Pipeline("test", root=tmp_path) as pipeline:
            raw = pipeline.input("raw", path="data/raw.csv", t=pd.DataFrame)
            _helper_typing_optional_params_stage(data=raw, params=_HelperOptionalParams(x=3))


class _HelperParamsA(stage_def.StageParams):
    value_a: int = 1


class _HelperParamsB(stage_def.StageParams):
    value_b: str = "x"


class _HelperParamsBChild(_HelperParamsB):
    extra: int = 2


@stage
def _helper_wants_params_b(params: _HelperParamsB) -> dict:
    return {"b": params.value_b}


def test_record_stage_rejects_params_of_wrong_type(tmp_path: pathlib.Path) -> None:
    """A StageParams instance unrelated to the stage's params annotation fails at definition."""
    with (
        pytest.raises(exceptions.ParamsError, match="_HelperParamsA.*_HelperParamsB"),
        Pipeline("test", root=tmp_path),
    ):
        _helper_wants_params_b(params=_HelperParamsA())  # pyright: ignore[reportArgumentType] - the error under test


def test_record_stage_accepts_params_subclass(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        _helper_wants_params_b(params=_HelperParamsBChild())

    assert isinstance(
        pipeline.get_stage("test/_helper_wants_params_b")["params"], _HelperParamsBChild
    )


# --- Bug 3: list[ArtifactHandle] support ---


@stage
def _helper_consume_list(
    main_data: pd.DataFrame,
    extra_data: list[pd.DataFrame],
) -> pd.DataFrame:
    return main_data


@stage
def _helper_consume_list_from_stages(
    data_files: list[pd.DataFrame],
) -> dict:
    return {"count": len(data_files)}


def test_record_stage_detects_list_artifact_handles(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=inp, extra_data=[inp, inp])

    node = pipeline._stages[0]
    assert "main_data" in node.input_handles
    assert "extra_data" in node.list_input_handles
    assert len(node.list_input_handles["extra_data"]) == 2
    assert node.collection_params["extra_data"] == CollectionKind.LIST


def test_record_stage_detects_tuple_artifact_handles(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=inp, extra_data=(inp, inp))  # pyright: ignore[reportArgumentType] - compose records handles

    node = pipeline._stages[0]
    assert "extra_data" in node.list_input_handles
    assert node.collection_params["extra_data"] == CollectionKind.TUPLE


def test_record_stage_detects_empty_list(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=inp, extra_data=[])

    node = pipeline._stages[0]
    assert "extra_data" in node.list_input_handles
    assert len(node.list_input_handles["extra_data"]) == 0
    assert node.collection_params["extra_data"] == CollectionKind.LIST


def test_build_expands_list_deps(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_list", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=inp, extra_data=[inp, inp, inp])

    legacy = pipeline
    stage_info = legacy.get_stage("test_list/_helper_consume_list")

    assert "main_data" in stage_info["deps"]
    assert "extra_data[0]" in stage_info["deps"]
    assert "extra_data[1]" in stage_info["deps"]
    assert "extra_data[2]" in stage_info["deps"]
    assert "extra_data" not in stage_info["deps"]

    for key in ["extra_data[0]", "extra_data[1]", "extra_data[2]"]:
        ref = stage_info["deps"][key]
        assert ref.identity.producer == "data.csv"


def test_build_list_deps_from_multiple_stages(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_multi_list", root=tmp_path) as pipeline:
        a = _helper_produce(params=stage_def.StageParams())
        b = _helper_produce(params=stage_def.StageParams())
        _helper_consume_list_from_stages(data_files=[a, b])

    legacy = pipeline
    consumer = legacy.get_stage("test_multi_list/_helper_consume_list_from_stages")

    assert "data_files[0]" in consumer["deps"]
    assert "data_files[1]" in consumer["deps"]
    assert consumer["deps"]["data_files[0]"].identity.producer == "test_multi_list/_helper_produce"
    assert (
        consumer["deps"]["data_files[1]"].identity.producer == "test_multi_list/_helper_produce@1"
    )


def test_build_list_deps_dag_has_correct_edges(tmp_path: pathlib.Path) -> None:
    with Pipeline("test_dag_list", root=tmp_path) as pipeline:
        a = _helper_produce(params=stage_def.StageParams())
        b = _helper_produce(params=stage_def.StageParams())
        _helper_consume_list_from_stages(data_files=[a, b])

    legacy = pipeline

    from pivot.engine import graph

    legacy.list_stages()
    bipartite = graph.build_graph(legacy._registry._stages)
    upstream = graph.get_upstream_stages(
        bipartite, "test_dag_list/_helper_consume_list_from_stages"
    )
    assert sorted(upstream) == [
        "test_dag_list/_helper_produce",
        "test_dag_list/_helper_produce@1",
    ]


# --- _reconstruct_list_kwargs ---


def test_reconstruct_list_kwargs_basic() -> None:
    kwargs = {
        "params": "some_params",
        "data_files[0]": "loaded_0",
        "data_files[1]": "loaded_1",
        "data_files[2]": "loaded_2",
    }
    result = _reconstruct_list_kwargs(kwargs, {"data_files": "list"})
    assert result == {
        "params": "some_params",
        "data_files": ["loaded_0", "loaded_1", "loaded_2"],
    }


def test_reconstruct_list_kwargs_preserves_order() -> None:
    kwargs = {
        "data_files[2]": "val_2",
        "data_files[0]": "val_0",
        "data_files[1]": "val_1",
    }
    result = _reconstruct_list_kwargs(kwargs, {"data_files": "list"})
    assert result["data_files"] == ["val_0", "val_1", "val_2"]


def test_reconstruct_list_kwargs_noop_without_lists() -> None:
    kwargs = {"x": 1, "y": 2}
    result = _reconstruct_list_kwargs(kwargs, {})
    assert result == {"x": 1, "y": 2}


def test_reconstruct_list_kwargs_multiple_lists() -> None:
    kwargs = {
        "a[0]": "a0",
        "a[1]": "a1",
        "b[0]": "b0",
        "plain": "val",
    }
    result = _reconstruct_list_kwargs(kwargs, {"a": "list", "b": "list"})
    assert result == {"a": ["a0", "a1"], "b": ["b0"], "plain": "val"}


def test_reconstruct_list_kwargs_tuple() -> None:
    kwargs = {"data[0]": "a", "data[1]": "b"}
    result = _reconstruct_list_kwargs(kwargs, {"data": "tuple"})
    assert result["data"] == ("a", "b")
    assert isinstance(result["data"], tuple)


def test_reconstruct_list_kwargs_empty_list() -> None:
    result = _reconstruct_list_kwargs({}, {"data_files": "list"})
    assert result == {"data_files": []}


def test_reconstruct_list_kwargs_empty_tuple() -> None:
    result = _reconstruct_list_kwargs({}, {"data_files": "tuple"})
    assert result == {"data_files": ()}
    assert isinstance(result["data_files"], tuple)


def test_build_collection_params_populated(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=inp, extra_data=[inp, inp])

    legacy = pipeline
    stage_info = legacy.get_stage("test/_helper_consume_list")
    assert stage_info["collection_params"] == {"extra_data": "list"}


def test_build_empty_list_no_deps_but_collection_params(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=inp, extra_data=[])

    legacy = pipeline
    stage_info = legacy.get_stage("test/_helper_consume_list")

    assert "extra_data[0]" not in stage_info["deps"]
    assert stage_info["collection_params"] == {"extra_data": "list"}


def test_build_single_element_list(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=inp, extra_data=[inp])

    legacy = pipeline
    stage_info = legacy.get_stage("test/_helper_consume_list")
    assert "extra_data[0]" in stage_info["deps"]
    assert "extra_data[1]" not in stage_info["deps"]


def test_reconstruct_list_kwargs_single_element() -> None:
    kwargs = {"data[0]": "val"}
    result = _reconstruct_list_kwargs(kwargs, {"data": "list"})
    assert result == {"data": ["val"]}


# --- Multi-output dep resolution through build() ---


@stage
def _helper_consume_multi_output_dep(data: pd.DataFrame) -> pd.DataFrame:
    return data


def test_build_multi_output_dep_key(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        tagged = _helper_build_tagged()
        _helper_consume_multi_output_dep(data=tagged.data)

    legacy = pipeline
    consumer = legacy.get_stage("test/_helper_consume_multi_output_dep")
    ref = consumer["deps"]["data"]
    assert ref.identity.producer == "test/_helper_build_tagged"
    assert ref.identity.key == "data"


def test_build_multi_output_sub_handles_in_list(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        tagged = _helper_build_tagged()
        _helper_consume_list_from_stages(data_files=[tagged.data, tagged.data])

    legacy = pipeline
    consumer = legacy.get_stage("test/_helper_consume_list_from_stages")
    ref_0 = consumer["deps"]["data_files[0]"]
    assert ref_0.identity.producer == "test/_helper_build_tagged"
    assert ref_0.identity.key == "data"


def test_build_rejects_unsubscripted_multi_output_handle(tmp_path: pathlib.Path) -> None:
    with pytest.raises(TypeError, match="without selecting an output"):  # noqa: SIM117
        with Pipeline("test", root=tmp_path):
            tagged = _helper_build_tagged()
            _helper_consume_multi_output_dep(data=tagged)  # pyright: ignore[reportArgumentType] - intentional


# --- collection_params empty for non-list stages ---


def test_build_collection_params_empty_for_non_list_stage(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        a = _helper_produce(params=stage_def.StageParams())
        _helper_consume(data=a)

    legacy = pipeline
    assert legacy.get_stage("test/_helper_consume")["collection_params"] == {}


# --- Unrecognized argument detection ---


@stage
def _helper_with_plain_arg(data: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    return data


def test_record_stage_rejects_explicit_unsupported_arg(tmp_path: pathlib.Path) -> None:
    with (
        pytest.raises(exceptions.StageDefinitionError, match="unsupported type"),
        Pipeline("test", root=tmp_path) as pipeline,
    ):
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_with_plain_arg(data=inp, verbose=True)


@stage
def _helper_join_varargs(*parts: str) -> str:
    return "".join(parts)


@stage
def _helper_echo_positional_only(value: str, /) -> str:
    return value


@stage
def _helper_collect_kwargs(**extra: str) -> str:
    return "".join(extra.values())


def test_record_stage_rejects_signatures_workers_cannot_call_with_kwargs(
    tmp_path: pathlib.Path,
) -> None:
    """Workers call a stage as func(**kwargs), so varargs-only signatures are refused early."""
    with (
        pytest.raises(exceptions.StageDefinitionError) as exc_info,
        Pipeline("test", root=tmp_path) as pipeline,
    ):
        first = pipeline.input("first.txt", t=str)
        second = pipeline.input("second.txt", t=str)
        _helper_join_varargs(first, second)
        _helper_echo_positional_only(first)
        _helper_collect_kwargs()

    message = str(exc_info.value)
    assert "test/_helper_join_varargs" in message
    assert "parameter 'parts' uses *args; use a list[...] parameter instead of *args" in message
    assert "test/_helper_echo_positional_only" in message
    assert "parameter 'value' is positional-only; remove the /" in message
    assert "test/_helper_collect_kwargs" in message
    assert "parameter 'extra' uses **kwargs; use named parameters instead" in message


def test_record_stage_ignores_default_unsupported_arg(tmp_path: pathlib.Path) -> None:
    with Pipeline("test", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_with_plain_arg(data=inp)

    pipeline.list_stages()


# --- Output format fingerprint detection ---


def test_loader_fingerprint_yaml_vs_csv_differ() -> None:
    """get_loader_fingerprint must produce different results for YAML vs CSV."""
    yaml_fp = fingerprint.get_loader_fingerprint(loaders.YAML())
    csv_fp = fingerprint.get_loader_fingerprint(loaders.CSV())
    assert yaml_fp != csv_fp, "YAML and CSV loaders should have different fingerprints"


def test_loader_fingerprint_csv_config_change_detected() -> None:
    """Changing CSV config (index_col) should change the fingerprint."""
    csv_default = fingerprint.get_loader_fingerprint(loaders.CSV())
    csv_custom = fingerprint.get_loader_fingerprint(loaders.CSV(index_col=[0, 1]))
    assert csv_default != csv_custom, "CSV() and CSV(index_col=[0, 1]) should differ"


def test_analyze_return_type_metric_with_explicit_csv() -> None:
    """Metric + explicit CSV loader should use CSV, not default YAML."""
    specs = _analyze_return_type(_helper_metric_with_csv, "p/s")
    assert len(specs) == 1
    assert isinstance(specs[0].tag, _MetricTag), "Should be tagged as metric"
    assert isinstance(specs[0].format, loaders.CSV), "Should use explicit CSV, not default YAML"


def test_analyze_return_type_metric_default_yaml() -> None:
    """Metric without explicit loader should default to YAML."""
    specs = _analyze_return_type(_helper_metric_default_yaml, "p/s")
    assert len(specs) == 1
    assert isinstance(specs[0].tag, _MetricTag)
    assert isinstance(specs[0].format, loaders.YAML), "Metric default should be YAML"


def _helper_metric_with_csv() -> Annotated[pd.DataFrame, metric, loaders.CSV(index_col=[0, 1])]:
    return pd.DataFrame()


def _helper_metric_default_yaml() -> Annotated[pd.DataFrame, metric]:
    return pd.DataFrame()


def _make_stage_info(
    func: typing.Any,
    name: str = "s",
    deps: dict[str, types.ArtifactRef] | None = None,
    outs: list[types.ArtifactRef] | None = None,
    *,
    no_fingerprint: bool = False,
) -> RegistryStageInfo:
    return RegistryStageInfo(
        func=func,
        name=name,
        deps=deps or {},
        outs=outs or [],
        incremental_inputs={},
        params=None,
        resources={},
        variant=None,
        signature=inspect.signature(func),
        fingerprint=None,
        params_arg_name=None,
        state_dir=None,
        collection_params={},
        no_fingerprint=no_fingerprint,
        code_deps=[],
        input_paths={},
        unsafe_fingerprint=False,
    )


def _make_out(
    key: str,
    fmt: loaders.Writer[typing.Any] | loaders.Loader[typing.Any, typing.Any],
    producer: str = "s",
    tag: types.ArtifactTag = types.ArtifactTag.DATA,
) -> types.ArtifactRef:
    return types.ArtifactRef(
        identity=types.ArtifactIdentity(producer=producer, key=key),
        format=fmt,
        python_type=pd.DataFrame,
        tag=tag,
    )


def _make_dep(
    key: str,
    fmt: loaders.Reader[typing.Any] | loaders.Loader[typing.Any, typing.Any],
    producer: str = "upstream",
) -> types.ArtifactRef:
    return types.ArtifactRef(
        identity=types.ArtifactIdentity(producer=producer, key=key),
        format=fmt,
        python_type=pd.DataFrame,
        tag=types.ArtifactTag.DATA,
    )


def _dummy_stage() -> dict:
    return {}


@pytest.mark.parametrize(
    ("before_outs", "after_outs"),
    [
        pytest.param(
            [
                _make_out("a", loaders.CSV(index_col=[0, 1])),
                _make_out("b", loaders.CSV(index_col=0)),
            ],
            [_make_out("a", loaders.CSV(index_col=0)), _make_out("b", loaders.CSV(index_col=0))],
            id="same-class-different-config",
        ),
        pytest.param(
            [
                _make_out("savings", loaders.YAML(), tag=types.ArtifactTag.METRIC),
                _make_out("savings_nb", loaders.CSV(index_col=0), tag=types.ArtifactTag.METRIC),
            ],
            [
                _make_out("savings", loaders.CSV(index_col=[0, 1]), tag=types.ArtifactTag.METRIC),
                _make_out("savings_nb", loaders.CSV(index_col=0), tag=types.ArtifactTag.METRIC),
            ],
            id="yaml-to-csv-with-existing-csv",
        ),
    ],
)
def test_output_loader_change_detected(
    before_outs: list[types.ArtifactRef],
    after_outs: list[types.ArtifactRef],
) -> None:
    """Changing an output's loader config/class must change the stage fingerprint.

    Regression for key collision: without per-output namespacing, dict.update()
    merges loader keys by class name only, so two CSV outputs with different
    configs clobber each other's config hash.
    """
    fp_before = compute_fingerprint("s", _make_stage_info(_dummy_stage, outs=before_outs)).manifest
    fp_after = compute_fingerprint("s", _make_stage_info(_dummy_stage, outs=after_outs)).manifest
    assert fp_before != fp_after


@pytest.mark.parametrize(
    "after_tag",
    [
        types.ArtifactTag.DIRECTORY,
        types.ArtifactTag.METRIC,
        types.ArtifactTag.PLOT,
        types.ArtifactTag.INCREMENTAL,
    ],
)
def test_output_tag_change_changes_the_fingerprint(after_tag: types.ArtifactTag) -> None:
    """A tag moves an output (``data/s.yaml`` to ``data/s``, ``metrics/``, ``plots/``) or changes
    how it is written, and a type alias can change it without touching the stage's source.
    """
    before = _make_out("a", loaders.YAML())
    after = _make_out("a", loaders.YAML(), tag=after_tag)

    fp_before = compute_fingerprint("s", _make_stage_info(_dummy_stage, outs=[before])).manifest
    fp_after = compute_fingerprint("s", _make_stage_info(_dummy_stage, outs=[after])).manifest

    assert fp_before != fp_after


_NO_FINGERPRINT_OUTPUT_STAGE = """\
from pivot.decorators import no_fingerprint


@no_fingerprint()
def nofp_stage() -> dict:
    return {}
"""


def test_no_fingerprint_output_loader_collision(set_project_root: pathlib.Path) -> None:
    """@no_fingerprint() file-hash path must also prevent loader config collisions."""
    nofp_stage = helpers.project_module(
        set_project_root, _NO_FINGERPRINT_OUTPUT_STAGE, "nofp_stages"
    ).nofp_stage

    fp_before = compute_fingerprint(
        "s",
        _make_stage_info(
            nofp_stage,
            outs=[
                _make_out("a", loaders.CSV(index_col=[0, 1])),
                _make_out("b", loaders.CSV(index_col=0)),
            ],
            no_fingerprint=True,
        ),
    ).manifest
    fp_after = compute_fingerprint(
        "s",
        _make_stage_info(
            nofp_stage,
            outs=[
                _make_out("a", loaders.CSV(index_col=0)),
                _make_out("b", loaders.CSV(index_col=0)),
            ],
            no_fingerprint=True,
        ),
    ).manifest
    assert "file:nofp_stages.py" in fp_before, f"Expected the file-hash branch, got: {fp_before}"
    assert fp_before != fp_after


def test_dep_loader_config_collision() -> None:
    """Two deps with same loader class but different configs must both be fingerprinted."""
    fp_before = compute_fingerprint(
        "s",
        _make_stage_info(
            _dummy_stage,
            deps={
                "train": _make_dep("train", loaders.CSV(index_col=[0, 1])),
                "test": _make_dep("test", loaders.CSV(index_col=0)),
            },
        ),
    ).manifest
    fp_after = compute_fingerprint(
        "s",
        _make_stage_info(
            _dummy_stage,
            deps={
                "train": _make_dep("train", loaders.CSV(index_col=0)),
                "test": _make_dep("test", loaders.CSV(index_col=0)),
            },
        ),
    ).manifest
    assert fp_before != fp_after


# --- Cross-pipeline handle validation ---


def test_cross_pipeline_handle_accepted(tmp_path: pathlib.Path) -> None:
    p1 = Pipeline("pipe1", root=tmp_path)
    with p1:
        handle = p1.input("data", path="data/raw/data.csv", t=pd.DataFrame)

    p2 = Pipeline("pipe2", root=tmp_path)
    with p2:
        _helper_consume(data=handle)

    assert len(p2._stages) == 1
    assert "data" in p2._stages[0].input_handles
    assert p2._stages[0].input_handles["data"]._pipeline is p1


def test_engine_methods_raise_during_construction(tmp_path: pathlib.Path) -> None:
    p = Pipeline("test", root=tmp_path)
    with p, pytest.raises(RuntimeError, match="still under construction"):
        p.list_stages()


# --- Required/NotRequired unwrapping ---


def test_typeddict_required_fields_unwrapped() -> None:
    """Required/NotRequired wrappers don't break output parsing."""
    specs = _analyze_return_type(_helper_required_not_required, "p/s")
    assert len(specs) == 2
    keys = {s.key for s in specs}
    assert keys == {"data", "config"}
    data_spec = next(s for s in specs if s.key == "data")
    assert data_spec.python_type is pd.DataFrame
    config_spec = next(s for s in specs if s.key == "config")
    assert config_spec.python_type is dict
    assert isinstance(config_spec.format, loaders.YAML)


# --- @no_fingerprint decorator stacking ---


# --- Stage name prefixing ---


def test_build_prefixes_stage_names_with_pipeline_name(tmp_path: pathlib.Path) -> None:
    with Pipeline("my_pipeline", root=tmp_path) as pipeline:
        _helper_produce(params=stage_def.StageParams())

    legacy = pipeline
    assert "my_pipeline/_helper_produce" in legacy.list_stages()
    assert "_helper_produce" not in legacy.list_stages()


def test_build_does_not_mutate_stage_node_names(tmp_path: pathlib.Path) -> None:
    with Pipeline("my_pipeline", root=tmp_path) as pipeline:
        _helper_produce(params=stage_def.StageParams())

    assert pipeline._stages[0].name == "_helper_produce"
    pipeline.list_stages()
    assert pipeline._stages[0].name == "_helper_produce"


def test_build_prefixes_output_identity_producer(tmp_path: pathlib.Path) -> None:
    with Pipeline("my_pipeline", root=tmp_path) as pipeline:
        _helper_produce(params=stage_def.StageParams())

    legacy = pipeline
    info = legacy.get_stage("my_pipeline/_helper_produce")
    for out in info["outs"]:
        assert out.identity.producer == "my_pipeline/_helper_produce"


def test_handle_to_artifact_ref_qualifies_producer_name(tmp_path: pathlib.Path) -> None:
    p1 = Pipeline("base", root=tmp_path)
    with p1:
        result = typing.cast(
            "ArtifactHandle",
            typing.cast("object", _helper_produce(params=stage_def.StageParams())),
        )

    ref = _handle_to_artifact_ref(result, "horizon/consumer")
    assert ref.identity.producer == "base/_helper_produce"


def test_build_prefixes_dep_identity_producer(tmp_path: pathlib.Path) -> None:
    with Pipeline("my_pipeline", root=tmp_path) as pipeline:
        result = _helper_produce(params=stage_def.StageParams())
        _helper_consume(data=result)

    legacy = pipeline
    consumer = legacy.get_stage("my_pipeline/_helper_consume")
    dep = consumer["deps"]["data"]
    assert dep.identity.producer == "my_pipeline/_helper_produce"


def test_cross_pipeline_dep_identity_qualified(tmp_path: pathlib.Path) -> None:
    p1 = Pipeline("base", root=tmp_path)
    with p1:
        result = _helper_produce(params=stage_def.StageParams())

    p2 = Pipeline("horizon", root=tmp_path)
    with p2:
        _helper_consume(data=result)

    legacy = p2
    consumer = legacy.get_stage("horizon/_helper_consume")
    dep = consumer["deps"]["data"]
    assert dep.identity.producer == "base/_helper_produce"


def test_build_does_not_prefix_input_identity(tmp_path: pathlib.Path) -> None:
    with Pipeline("my_pipeline", root=tmp_path) as pipeline:
        inp = pipeline.input("data.csv", path="data/raw/data.csv", t=pd.DataFrame)
        _helper_consume(data=inp)

    legacy = pipeline
    consumer = legacy.get_stage("my_pipeline/_helper_consume")
    dep = consumer["deps"]["data"]
    assert dep.identity.producer == "data.csv"  # NOT "my_pipeline/data.csv"


def test_cross_pipeline_input_identity_not_qualified(tmp_path: pathlib.Path) -> None:
    p1 = Pipeline("base", root=tmp_path)
    with p1:
        data = p1.input("scores", path="data/raw/scores.csv", t=pd.DataFrame)

    p2 = Pipeline("horizon", root=tmp_path)
    with p2:
        _helper_consume(data=data)

    legacy = p2
    consumer = legacy.get_stage("horizon/_helper_consume")
    dep = consumer["deps"]["data"]
    assert dep.identity.producer == "scores"


# --- @no_fingerprint decorator stacking ---

# A `@no_fingerprint` stage hashes the file that defines it, which must be a file of the
# project (`code_files.code_files`), so these stages are written into the temporary project.
_NO_FINGERPRINT_STAGES = """\
from typing import Annotated

from pivot import loaders
from pivot.compose import stage
from pivot.decorators import no_fingerprint


@no_fingerprint(code_deps=["helper.py"])
@stage
def code_deps_above_stage() -> str:
    return "output"


@stage
@no_fingerprint(code_deps=["helper.py"])
def code_deps_below_stage() -> str:
    return "output"


def shared_impl() -> str:
    return "output"


def shared_impl_late() -> str:
    return "output"


plain_alias = stage(shared_impl)
special_alias = no_fingerprint(code_deps=["helper.py"])(stage(shared_impl))
# Plain alias created AFTER the marked one: functools.wraps copies whatever the function holds.
special_alias_late = no_fingerprint(code_deps=["helper.py"])(stage(shared_impl_late))
plain_alias_late = stage(shared_impl_late)


@no_fingerprint()
@stage
def marked_outside_stage() -> Annotated[str, loaders.Text()]:
    return "hello"
"""


@pytest.mark.parametrize(
    "stage_name",
    [
        pytest.param("code_deps_above_stage", id="no_fingerprint-above-stage"),
        pytest.param("code_deps_below_stage", id="no_fingerprint-below-stage"),
    ],
)
def test_no_fingerprint_code_deps_survive_decorator_order(
    stage_name: str, set_project_root: pathlib.Path
) -> None:
    """code_deps must be fingerprinted whichever side of @stage @no_fingerprint sits on."""
    helper = set_project_root / "helper.py"
    helper.write_text("value = 1\n")
    stages = helpers.project_module(set_project_root, _NO_FINGERPRINT_STAGES)
    stage_func = getattr(stages, stage_name)
    with Pipeline("test", root=set_project_root) as before:
        stage_func()
    fp_before = before.ensure_fingerprint(f"test/{stage_name}")

    helper.write_text("value = 2\n")
    with Pipeline("test", root=set_project_root) as after:
        stage_func()
    fp_after = after.ensure_fingerprint(f"test/{stage_name}")

    assert "file:helper.py" in fp_before, f"code_deps file must be fingerprinted, got: {fp_before}"
    assert fp_before != fp_after, "Editing a code_deps file must change the stage fingerprint"


@pytest.mark.parametrize(
    ("plain_name", "special_name"),
    [
        pytest.param("plain_alias", "special_alias", id="plain-created-first"),
        pytest.param("plain_alias_late", "special_alias_late", id="plain-created-last"),
    ],
)
def test_no_fingerprint_does_not_leak_to_other_stage_of_same_function(
    set_project_root: pathlib.Path,
    plain_name: str,
    special_name: str,
) -> None:
    """Marking one @stage wrapper no_fingerprint leaves other wrappers of the function alone."""
    (set_project_root / "helper.py").write_text("value = 1\n")
    stages = helpers.project_module(set_project_root, _NO_FINGERPRINT_STAGES)
    plain_alias = getattr(stages, plain_name)
    special_alias = getattr(stages, special_name)
    with Pipeline("test", root=set_project_root) as plain:
        plain_alias()
    with Pipeline("test", root=set_project_root) as special:
        special_alias()
    stage_name = f"test/{plain_alias.__name__}"

    plain_fp = plain.ensure_fingerprint(stage_name)
    special_fp = special.ensure_fingerprint(stage_name)

    assert plain.get_stage(stage_name)["no_fingerprint"] is False, (
        "The plain alias must keep AST fingerprinting"
    )
    assert not any(k.startswith("file:") for k in plain_fp), f"Unexpected file hashing: {plain_fp}"
    assert "file:helper.py" in special_fp, f"code_deps must apply to the marked alias: {special_fp}"


def test_no_fingerprint_outside_stage_decorator(set_project_root: pathlib.Path) -> None:
    """@no_fingerprint() applied outside @stage must be detected through compose → registry."""
    stages = helpers.project_module(set_project_root, _NO_FINGERPRINT_STAGES)

    p = Pipeline("test", root=set_project_root)
    with p:
        stages.marked_outside_stage()
    built = p

    fp = built.ensure_fingerprint("test/marked_outside_stage")
    assert any(k.startswith("file:") for k in fp), (
        f"Expected file-hash fingerprint when @no_fingerprint is applied, got keys: {list(fp.keys())}"
    )


# --- Cross-pipeline closure collection ---


def test_build_includes_only_foreign_closure(tmp_path: pathlib.Path) -> None:
    """build() includes transitive foreign deps but excludes unrelated foreign stages."""
    base = Pipeline("base", root=tmp_path)
    with base:
        a = _helper_base_a(params=stage_def.StageParams())
        b = _helper_base_b(a)
        _helper_base_c_unrelated(params=stage_def.StageParams())

    consumer = Pipeline("consumer", root=tmp_path)
    with consumer:
        _helper_consume_dict(b)

    legacy = consumer
    names = set(legacy.list_stages())
    assert "consumer/_helper_consume_dict" in names
    assert "base/_helper_base_b" in names
    assert "base/_helper_base_a" in names
    assert "base/_helper_base_c_unrelated" not in names


# --- Cross-pipeline input-binding merge ---


@stage
def _helper_join_direct_foreign_inputs(left: str, right: str) -> str:
    return f"{left}:{right}"


def test_direct_foreign_input_binding_conflict_raises(tmp_path: pathlib.Path) -> None:
    first = Pipeline("first", root=tmp_path)
    with first:
        left = first.input("shared.txt", path="first.txt", t=str)
    second = Pipeline("second", root=tmp_path)
    with second:
        right = second.input("shared.txt", path="second.txt", t=str)

    with (
        pytest.raises(ValueError, match=r"Input binding conflict.*shared\.txt"),
        Pipeline("consumer", root=tmp_path),
    ):
        _helper_join_direct_foreign_inputs(left, right)


def test_direct_foreign_input_binding_is_exposed_to_watch_paths(tmp_path: pathlib.Path) -> None:
    shared = Pipeline("shared", root=tmp_path)
    with shared:
        source = shared.input("shared.txt", path="actual.txt", t=str)
    with Pipeline("consumer", root=tmp_path) as consumer:
        _helper_join_direct_foreign_inputs(source, source)

    assert consumer.input_bindings["shared.txt"] == "actual.txt"


def test_cross_pipeline_input_bindings_propagated(tmp_path: pathlib.Path) -> None:
    p1 = Pipeline("base", root=tmp_path)
    with p1:
        data = p1.input("external_data", path="data/external/scores.csv", t=pd.DataFrame)
        result = _helper_consume(data=data)
    p2 = Pipeline("horizon", root=tmp_path)
    with p2:
        _helper_consume_dict(result)
    legacy = p2
    legacy.list_stages()
    assert "external_data" in legacy.input_bindings
    assert legacy.input_bindings["external_data"] == "data/external/scores.csv"


def test_cross_pipeline_input_binding_same_path_ok(tmp_path: pathlib.Path) -> None:
    p1 = Pipeline("base", root=tmp_path)
    with p1:
        data1 = p1.input("raw", path="data/raw/shared.csv", t=pd.DataFrame)
        result = _helper_consume(data=data1)
    p2 = Pipeline("consumer", root=tmp_path)
    with p2:
        _ = p2.input("raw", path="data/raw/shared.csv", t=pd.DataFrame)
        _helper_consume_dict(result)
    legacy = p2
    legacy.list_stages()
    assert legacy.input_bindings["raw"] == "data/raw/shared.csv"


def test_cross_pipeline_input_binding_conflict_raises(tmp_path: pathlib.Path) -> None:
    p1 = Pipeline("base", root=tmp_path)
    with p1:
        data1 = p1.input("raw", path="data/raw/base.csv", t=pd.DataFrame)
        result = _helper_consume(data=data1)
    with pytest.raises(ValueError, match="Input binding conflict.*raw"):  # noqa: SIM117
        with Pipeline("consumer", root=tmp_path) as p2:
            _ = p2.input("raw", path="data/raw/consumer.csv", t=pd.DataFrame)
            _helper_consume_dict(result)


def test_include_inside_construction_survives_materialization(tmp_path: pathlib.Path) -> None:
    """include() inside a Pipeline block keeps the child's snapshot after the registry rebuild."""
    child = Pipeline("child", root=tmp_path)
    with child:
        _helper_produce(params=stage_def.StageParams())

    with Pipeline("parent", root=tmp_path) as parent:
        parent.include(child)
        _helper_repeat(params=stage_def.StageParams())

    assert set(parent.list_stages()) == {"child/_helper_produce", "parent/_helper_repeat"}


def test_include_after_construction_survives_later_materialization(tmp_path: pathlib.Path) -> None:
    """include() after a block has the same snapshot behavior if the pipeline is re-entered."""
    child = Pipeline("child", root=tmp_path)
    with child:
        _helper_produce(params=stage_def.StageParams())

    parent = Pipeline("parent", root=tmp_path)
    parent.include(child)
    with parent:
        _helper_repeat(params=stage_def.StageParams())

    assert set(parent.list_stages()) == {"child/_helper_produce", "parent/_helper_repeat"}


# --- Edge-case tests for cross-pipeline composition ---


def test_cross_pipeline_transitive_three_pipelines(tmp_path: pathlib.Path) -> None:
    """A→B→C transitive cross-pipeline dependencies resolve correctly."""
    p_a = Pipeline("a", root=tmp_path)
    with p_a:
        a_out = _helper_produce(params=stage_def.StageParams())

    p_b = Pipeline("b", root=tmp_path)
    with p_b:
        b_out = _helper_consume(data=a_out)

    p_c = Pipeline("c", root=tmp_path)
    with p_c:
        _helper_consume_dict(b_out)

    legacy = p_c
    stage_names = legacy.list_stages()
    assert "a/_helper_produce" in stage_names
    assert "b/_helper_consume" in stage_names
    assert "c/_helper_consume_dict" in stage_names


def test_cross_pipeline_list_handles(tmp_path: pathlib.Path) -> None:
    """list[ArtifactHandle] from foreign pipelines are included and resolved."""
    p1 = Pipeline("base", root=tmp_path)
    with p1:
        a = _helper_produce(params=stage_def.StageParams())

    p2 = Pipeline("consumer", root=tmp_path)
    with p2:
        local_input = p2.input("local", path="data/raw/local.csv", t=pd.DataFrame)
        _helper_consume_list(main_data=local_input, extra_data=[a, a])

    legacy = p2
    assert "base/_helper_produce" in legacy.list_stages()
    assert "consumer/_helper_consume_list" in legacy.list_stages()

    consumer_info = legacy.get_stage("consumer/_helper_consume_list")
    assert consumer_info["deps"]["extra_data[0]"].identity.producer == "base/_helper_produce"


def test_cross_pipeline_foreign_stage_uses_own_state_dir(tmp_path: pathlib.Path) -> None:
    """Foreign stages keep their own pipeline's state_dir, not the consumer's."""
    base_root = tmp_path / "base"
    base_root.mkdir()
    horizon_root = tmp_path / "horizon"
    horizon_root.mkdir()

    p1 = Pipeline("base", root=base_root)
    with p1:
        result = _helper_produce(params=stage_def.StageParams())

    p2 = Pipeline("horizon", root=horizon_root)
    with p2:
        _helper_consume(data=result)

    legacy = p2
    base_stage = legacy.get_stage("base/_helper_produce")
    horizon_stage = legacy.get_stage("horizon/_helper_consume")
    assert base_stage["state_dir"] == base_root / ".pivot"
    assert horizon_stage["state_dir"] == horizon_root / ".pivot"


def test_pipeline_level_cycle_is_valid_chain(tmp_path: pathlib.Path) -> None:
    """A->B->A at pipeline level is a linear stage chain, not a cycle."""
    p_a = Pipeline("alpha", root=tmp_path)
    p_b = Pipeline("beta", root=tmp_path)

    with p_a:
        a_out = _helper_produce(params=stage_def.StageParams())

    with p_b:
        b_out = _helper_consume(data=a_out)

    with p_a:
        _helper_consume_dict(b_out)

    legacy = p_a
    stage_names = legacy.list_stages()
    assert "alpha/_helper_produce" in stage_names
    assert "beta/_helper_consume" in stage_names
    assert "alpha/_helper_consume_dict" in stage_names


def test_cross_pipeline_all_discovery_deduplicates(tmp_path: pathlib.Path) -> None:
    """Simulates --all discovery: cross-pipeline closure + independent builds don't collide."""
    p_difficulty = Pipeline("difficulty", root=tmp_path)
    with p_difficulty:
        patched = _helper_produce(params=stage_def.StageParams())

    p_base = Pipeline("base", root=tmp_path)
    with p_base:
        _helper_consume(data=patched)

    base_legacy = p_base
    difficulty_legacy = p_difficulty

    assert "difficulty/_helper_produce" in base_legacy.list_stages()
    assert "difficulty/_helper_produce" in difficulty_legacy.list_stages()

    combined = Pipeline("all", root=tmp_path)
    combined.include(base_legacy)
    combined.include(difficulty_legacy)

    assert "difficulty/_helper_produce" in combined.list_stages()
    assert "base/_helper_consume" in combined.list_stages()
    assert len([s for s in combined.list_stages() if s == "difficulty/_helper_produce"]) == 1


def _helper_other_produce(params: stage_def.StageParams) -> pd.DataFrame:
    return pd.DataFrame({"other": [1]})


def test_include_refuses_included_stage_that_collides_with_own_stage(
    tmp_path: pathlib.Path,
) -> None:
    """An included stage with a pipeline's own stage name, but another function, is refused."""
    other = Pipeline("same", root=tmp_path)
    other._registry.add_existing(
        _make_stage_info(_helper_other_produce, name="same/_helper_produce")
    )

    with (
        pytest.raises(
            exceptions.PipelineConfigError, match="'same/_helper_produce' is defined twice"
        ),
        Pipeline("same", root=tmp_path) as pipeline,
    ):
        pipeline.include(other)
        _helper_produce(params=stage_def.StageParams())


# --- Stages returning pathlib.Path (PathOnly outputs) ---


@stage
def _helper_path_write_file(params: stage_def.StageParams) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp()) / "report.bin"
    out.write_bytes(b"report-bytes")
    return out


@stage
def _helper_path_write_dir(params: stage_def.StageParams) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp()) / "bundle"
    (out / "sub").mkdir(parents=True)
    (out / "a.txt").write_text("alpha")
    (out / "sub" / "b.txt").write_text("beta")
    return out


@stage
def _helper_path_read_back(report: pathlib.Path, bundle: pathlib.Path) -> dict:
    return {
        "report": report.read_bytes().decode(),
        "bundle": sorted(
            p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()
        ),
    }


@stage
def _helper_path_return_missing(params: stage_def.StageParams) -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp()) / "never_written.bin"


@stage
def _helper_path_return_workspace_file(params: stage_def.StageParams) -> pathlib.Path:
    out = pathlib.Path("data") / "raw" / "handwritten.bin"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"inside workspace")
    return out


def _helper_execute_compose_stage(
    pipeline: Pipeline,
    stage_name: str,
    tmp_path: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
) -> types.StageResult:
    cache_dir = tmp_path / ".pivot" / "cache"
    store_spec = store_mod.StoreSpec(
        cache_dir=str(cache_dir / "files"),
        project_root=str(tmp_path),
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
        checkout_modes=[cache.CheckoutMode.COPY],
    )
    registered = pipeline.get_stage(stage_name)
    stage_info = executor_core.prepare_worker_info(
        registered,
        stage_code.stage_code(pipeline, registered, tmp_path, foresee=None),
        overrides={},
        run_id="test_run",
        force=False,
        no_commit=False,
        project_root=tmp_path,
        default_state_dir=tmp_path / ".pivot",
        store_spec=store_spec,
    )
    return worker.execute_stage(stage_name, stage_info, cache_dir, output_queue)


def test_stage_returning_path_takes_ownership_of_file_and_directory(
    worker_env: pathlib.Path, tmp_path: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """A stage annotated -> pathlib.Path hands pivot a file or directory it wrote elsewhere."""
    with Pipeline("pathret", root=tmp_path) as pipeline:
        report = _helper_path_write_file(params=stage_def.StageParams())
        bundle = _helper_path_write_dir(params=stage_def.StageParams())
        _helper_path_read_back(report=report, bundle=bundle)

    file_result = _helper_execute_compose_stage(
        pipeline, "pathret/_helper_path_write_file", tmp_path, output_queue
    )
    assert file_result["status"] == types.StageStatus.RAN, file_result["reason"]
    report_path = tmp_path / "data" / "pathret" / "_helper_path_write_file.dat"
    assert report_path.read_bytes() == b"report-bytes", "Returned file should land at engine path"

    dir_result = _helper_execute_compose_stage(
        pipeline, "pathret/_helper_path_write_dir", tmp_path, output_queue
    )
    assert dir_result["status"] == types.StageStatus.RAN, dir_result["reason"]
    bundle_path = tmp_path / "data" / "pathret" / "_helper_path_write_dir.dat"
    assert bundle_path.is_dir(), "Returned directory should land at engine path"
    assert (bundle_path / "a.txt").read_text() == "alpha"
    assert (bundle_path / "sub" / "b.txt").read_text() == "beta"

    stage_lock = lock.StageLock(
        "pathret/_helper_path_write_dir", lock.get_stages_dir(tmp_path / ".pivot")
    )
    dir_lock = stage_lock.read(foresee=None)
    assert dir_lock is not None, "Directory-returning stage should write a lock file"
    dir_identity, dir_hash = next(iter(dir_lock["output_hashes"].items()))
    assert types.is_dir_hash(dir_hash), "Directory output should be recorded as a listing record"
    members = listing.read(
        stage_lock.output_listing_path(dir_identity),
        dir_hash,
        None,
        view=workspace.DISK,
        published=None,
    )
    assert sorted(entry["relpath"] for entry in members["files"]) == ["a.txt", "sub/b.txt"]

    read_result = _helper_execute_compose_stage(
        pipeline, "pathret/_helper_path_read_back", tmp_path, output_queue
    )
    assert read_result["status"] == types.StageStatus.RAN, read_result["reason"]
    read_back = loaders.YAML[dict]().load(
        tmp_path / "data" / "pathret" / "_helper_path_read_back.yaml"
    )
    assert read_back == {"report": "report-bytes", "bundle": ["a.txt", "sub/b.txt"]}


def test_stage_returning_missing_path_fails_with_clear_error(
    worker_env: pathlib.Path, tmp_path: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    with Pipeline("pathret", root=tmp_path) as pipeline:
        _helper_path_return_missing(params=stage_def.StageParams())

    result = _helper_execute_compose_stage(
        pipeline, "pathret/_helper_path_return_missing", tmp_path, output_queue
    )

    assert result["status"] == types.StageStatus.FAILED
    assert "never_written.bin" in result["reason"], "Error should name the returned path"
    assert "does not exist" in result["reason"]


def test_stage_returning_path_inside_workspace_is_rejected(
    worker_env: pathlib.Path, tmp_path: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """Moving a workspace file would delete a file pivot does not own (e.g. a raw input)."""
    with Pipeline("pathret", root=tmp_path) as pipeline:
        _helper_path_return_workspace_file(params=stage_def.StageParams())

    result = _helper_execute_compose_stage(
        pipeline, "pathret/_helper_path_return_workspace_file", tmp_path, output_queue
    )

    assert result["status"] == types.StageStatus.FAILED
    assert "inside the project" in result["reason"], result["reason"]
    assert (tmp_path / "data" / "raw" / "handwritten.bin").read_bytes() == b"inside workspace", (
        "Rejected workspace file must be left untouched"
    )


# --- YAML metrics must be safe-readable by downstream stages ---


@stage
def _helper_metric_numpy_scalar(params: stage_def.StageParams) -> Annotated[dict, metric]:
    return {"mean": numpy.float64(0.5)}


@stage
def _helper_consume_metric_scalar(stats: dict) -> dict:
    return {"mean": stats["mean"]}


def test_metric_numpy_scalar_is_safe_for_downstream_stage(
    worker_env: pathlib.Path, tmp_path: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    with Pipeline("metricsafe", root=tmp_path) as pipeline:
        stats = _helper_metric_numpy_scalar(params=stage_def.StageParams())
        _helper_consume_metric_scalar(stats=stats)

    producer_result = _helper_execute_compose_stage(
        pipeline, "metricsafe/_helper_metric_numpy_scalar", tmp_path, output_queue
    )
    assert producer_result["status"] == types.StageStatus.RAN, producer_result["reason"]

    consumer_result = _helper_execute_compose_stage(
        pipeline, "metricsafe/_helper_consume_metric_scalar", tmp_path, output_queue
    )
    assert consumer_result["status"] == types.StageStatus.RAN, consumer_result["reason"]

    metric_data = loaders.YAML[dict[str, float]]().load(
        tmp_path / "metrics" / "metricsafe" / "_helper_metric_numpy_scalar.yaml"
    )
    assert metric_data == {"mean": 0.5}


@stage
def _helper_metric_dataframe(params: stage_def.StageParams) -> Annotated[pd.DataFrame, metric]:
    return pd.DataFrame({"value": [1.0]})


def _helper_stage_logs(output_queue: mp.Queue[OutputMessage]) -> list[str]:
    lines = list[str]()
    while True:
        try:
            message = output_queue.get(timeout=0.5)
        except queue.Empty:
            return lines
        if message is not None and message["kind"] == types.OutputMessageKind.LOG:
            lines.append(message["line"])


def test_metric_dataframe_warns_with_stage_and_output_and_keeps_old_yaml(
    worker_env: pathlib.Path, tmp_path: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    with Pipeline("metricsafe", root=tmp_path) as pipeline:
        _helper_metric_dataframe(params=stage_def.StageParams())

    result = _helper_execute_compose_stage(
        pipeline, "metricsafe/_helper_metric_dataframe", tmp_path, output_queue
    )

    assert result["status"] == types.StageStatus.RAN, result["reason"]
    warnings = [line for line in _helper_stage_logs(output_queue) if line.startswith("WARNING:")]
    assert len(warnings) == 1, warnings
    assert "Stage 'metricsafe/_helper_metric_dataframe' wrote its YAML output" in warnings[0]
    assert "got DataFrame at root" in warnings[0]
    assert "None" not in warnings[0], "a single output has no key to name"
    written = tmp_path / "metrics" / "metricsafe" / "_helper_metric_dataframe.yaml"
    assert written.read_text() == yaml.dump(
        pd.DataFrame({"value": [1.0]}), default_flow_style=False
    )


@stage
def _helper_metric_longdouble(params: stage_def.StageParams) -> Annotated[dict, metric]:
    return {"mean": numpy.longdouble("1.0000000000000000009")}


def test_metric_longdouble_warns_with_stage_and_type(
    worker_env: pathlib.Path, tmp_path: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    with Pipeline("metricsafe", root=tmp_path) as pipeline:
        _helper_metric_longdouble(params=stage_def.StageParams())

    result = _helper_execute_compose_stage(
        pipeline, "metricsafe/_helper_metric_longdouble", tmp_path, output_queue
    )

    assert result["status"] == types.StageStatus.RAN, result["reason"]
    warnings = [line for line in _helper_stage_logs(output_queue) if line.startswith("WARNING:")]
    assert len(warnings) == 1, warnings
    assert "metricsafe/_helper_metric_longdouble" in warnings[0]
    assert "longdouble" in warnings[0]


class _HelperFrameAndCounts(TypedDict):
    frame: pd.DataFrame
    counts: dict


@stage
def _helper_lossy_keyed_outputs(params: stage_def.StageParams) -> _HelperFrameAndCounts:
    return _HelperFrameAndCounts(
        frame=pd.DataFrame({"cell": [{1, 2}]}), counts={"when": numpy.timedelta64(5, "ns")}
    )


def test_lossy_keyed_outputs_warn_naming_each_output(
    worker_env: pathlib.Path, tmp_path: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    with Pipeline("lossy", root=tmp_path) as pipeline:
        _helper_lossy_keyed_outputs(params=stage_def.StageParams())

    result = _helper_execute_compose_stage(
        pipeline, "lossy/_helper_lossy_keyed_outputs", tmp_path, output_queue
    )

    assert result["status"] == types.StageStatus.RAN, result["reason"]
    warnings = sorted(
        line for line in _helper_stage_logs(output_queue) if line.startswith("WARNING:")
    )
    assert len(warnings) == 2, warnings
    assert "Stage 'lossy/_helper_lossy_keyed_outputs' wrote output 'counts'" in warnings[0]
    assert "timedelta64" in warnings[0]
    assert "Stage 'lossy/_helper_lossy_keyed_outputs' wrote output 'frame'" in warnings[1]
    assert "column 'cell'" in warnings[1]


def _helper_deep_compose_source(kind: str, depth: int) -> str:
    prelude = (
        "from __future__ import annotations\n"
        "from typing import Any, Annotated, TypedDict\n"
        "from pivot import Pipeline, StageParams, stage, directory\n"
        "from pivot import loaders\n"
        "class P(StageParams):\n    data: Any = None\n"
    )
    if kind == "parameter":
        return prelude + (
            "Hint = P\n"
            "@stage\ndef s(params: Hint) -> str:\n    return 'x'\n"
            "with Pipeline('p') as pipeline:\n    s(params=P())\n"
            f"    for _ in range({depth}):\n        Hint = list[Hint]\n"
        )
    if kind in {"return", "typeddict"}:
        nested = "list[Hint]" if kind == "return" else "TypedDict(f'T{i}', {'x': Hint})"
        return prelude + (
            "Hint = str\n"
            f"for i in range({depth}):\n    Hint = {nested}\n"
            "@stage\ndef s() -> Hint:\n    return 'x'\n"
            "with Pipeline('p') as pipeline:\n    s()\n"
        )
    mapped = "pipeline.map(plan())" if kind == "template" else ""
    entry = "entry: str, " if kind == "template" else ""
    return prelude + (
        "@stage\ndef plan() -> Annotated[dict[str, str], directory, loaders.Text()]:\n"
        "    return {'a.txt': 'a'}\n"
        f"@stage\ndef s({entry}params: P) -> str:\n    return 'x'\n"
        "value = 1\n"
        f"for _ in range({depth}):\n    value = [value]\n"
        "with Pipeline('child') as pipeline:\n"
        f"    s({mapped + ', ' if mapped else ''}params=P(data=value))\n"
    )


def test_deep_parameter_annotation_refuses_stage_by_name(tmp_path: pathlib.Path) -> None:
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        helpers.project_module(
            tmp_path, _helper_deep_compose_source("parameter", 1100), "deep_param_compose"
        )
    assert str(caught.value) == "Stage 'p/s': type annotations are nested too deep"
    deep_input_support.assert_no_generic_report(str(caught.value))


def test_deep_return_annotation_refuses_stage_by_name(tmp_path: pathlib.Path) -> None:
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        helpers.project_module(
            tmp_path, _helper_deep_compose_source("return", 1100), "deep_return_compose"
        )
    assert str(caught.value) == "Stage 'p/s': type annotations are nested too deep"
    deep_input_support.assert_no_generic_report(str(caught.value))


def test_deep_typeddict_output_refuses_stage_by_name(tmp_path: pathlib.Path) -> None:
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        helpers.project_module(
            tmp_path, _helper_deep_compose_source("typeddict", 1100), "deep_td_compose"
        )
    assert str(caught.value) == "Stage 'p/s': output type annotation is nested too deep"
    deep_input_support.assert_no_generic_report(str(caught.value))


@pytest.mark.parametrize(
    ("kind", "key", "loader_type"),
    [
        pytest.param("parameter", None, loaders.Text, id="parameter"),
        pytest.param("return", None, loaders.YAML, id="return"),
        pytest.param("typeddict", "x", loaders.Text, id="typeddict"),
    ],
)
def test_compose_stack_safe_annotations_keep_outputs(
    tmp_path: pathlib.Path,
    kind: str,
    key: str | None,
    loader_type: type[loaders.Text] | type[loaders.YAML[object]],
) -> None:
    # Leave 40 frames for module import and output analysis at the base's stack boundary.
    available = sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40
    depth = available if kind == "typeddict" else available // 2
    module = helpers.project_module(
        tmp_path, _helper_deep_compose_source(kind, depth), f"safe_compose_{kind}"
    )
    assert module.pipeline.list_stages() == ["p/s"]
    (output,) = module.pipeline.get_stage("p/s")["outs"]
    assert output.identity == types.ArtifactIdentity(producer="p/s", key=key)
    assert isinstance(output.format, loader_type)
    list_depth = depth if kind == "return" else 0
    inferred_type: object = output.python_type
    for _ in range(list_depth):
        assert typing.get_origin(inferred_type) is list
        (inferred_type,) = typing.get_args(inferred_type)
    assert inferred_type is str


@pytest.mark.parametrize("constructing", [False, True], ids=["after-block", "in-block"])
def test_include_deep_stage_params_refuses_naming_pipelines_and_stage(
    tmp_path: pathlib.Path,
    constructing: bool,
) -> None:
    child = helpers.project_module(
        tmp_path, _helper_deep_compose_source("stage", 487), f"deep_inc_stage_{constructing}"
    ).pipeline
    parent = Pipeline("parent", root=tmp_path)
    with pytest.raises(exceptions.PipelineConfigError) as caught:
        if constructing:
            with parent:
                parent.include(child)
        else:
            parent.include(child)
    assert str(caught.value) == (
        "Pipeline 'parent' cannot include stage 'child/s' from 'child': "
        + "metadata is nested too deep"
    )
    deep_input_support.assert_no_generic_report(str(caught.value))
    assert parent.list_stages() == []
    assert parent.list_templates() == []
    assert parent.input_bindings == {}
    assert parent.loaded_pipelines == frozenset({"parent"})


@pytest.mark.parametrize("constructing", [False, True], ids=["after-block", "in-block"])
def test_include_deep_template_params_refuses_naming_pipelines_and_template(
    tmp_path: pathlib.Path,
    constructing: bool,
) -> None:
    child = helpers.project_module(
        tmp_path, _helper_deep_compose_source("template", 486), f"deep_inc_tpl_{constructing}"
    ).pipeline
    parent = Pipeline("parent", root=tmp_path)
    with pytest.raises(exceptions.PipelineConfigError) as caught:
        if constructing:
            with parent:
                parent.include(child)
        else:
            parent.include(child)
    assert str(caught.value) == (
        "Pipeline 'parent' cannot include template 'child/s' from 'child': "
        + "metadata is nested too deep"
    )
    deep_input_support.assert_no_generic_report(str(caught.value))
    assert parent.list_stages() == []
    assert parent.list_templates() == []
    assert parent.input_bindings == {}
    assert parent.loaded_pipelines == frozenset({"parent"})


@pytest.mark.parametrize("kind", ["stage", "template"])
def test_include_stack_safe_metadata_keeps_independent_copy(
    tmp_path: pathlib.Path,
    kind: str,
) -> None:
    depth = (sys.getrecursionlimit() - recursion_support._helper_stack_depth() - 40) // 2 - 10
    child = helpers.project_module(
        tmp_path, _helper_deep_compose_source(kind, depth), f"safe_inc_{kind}"
    ).pipeline
    parent = Pipeline("parent", root=tmp_path)
    parent.include(child)
    original = (
        child.get_template("child/s")["info"] if kind == "template" else child.get_stage("child/s")
    )["params"]
    copied = (
        parent.get_template("child/s")["info"]
        if kind == "template"
        else parent.get_stage("child/s")
    )["params"]
    assert copied is not None
    assert copied is not original
    value = copied.data
    for _ in range(depth):
        value = value[0]
    assert value == 1


def test_include_preserves_cyclic_deepcopy_memo(tmp_path: pathlib.Path) -> None:
    source = (
        "from typing import Any\n"
        "from pivot import Pipeline, StageParams, stage\n"
        "class P(StageParams):\n    data: Any = None\n"
        "@stage\ndef s(params: P) -> str:\n    return 'x'\n"
        "cycle: list[Any] = []\n"
        "cycle.append(cycle)\n"
        "with Pipeline('child') as pipeline:\n    s(params=P(data=cycle))\n"
    )
    child = helpers.project_module(tmp_path, source, "cyclic_inc").pipeline
    parent = Pipeline("parent", root=tmp_path)
    parent.include(child)
    copied = parent.get_stage("child/s")["params"]
    assert copied is not None
    assert copied.data[0] is copied.data
