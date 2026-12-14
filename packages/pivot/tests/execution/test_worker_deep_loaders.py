from __future__ import annotations

import json
import pickle
import sys
from typing import TYPE_CHECKING, Any, cast, override

import pandas
import pytest
import yaml

from pivot import exceptions, loaders, types
from pivot.executor import worker
from pivot.storage import lock, store
from pivot.types import StageStatus
from tests import deep_input_support, helpers, recursion_gc_support

if TYPE_CHECKING:
    import multiprocessing as mp
    import pathlib


_HEADER = (
    '{"__pivot_dataframe_metadata__":{"version":1,'
    '"columns":[{"name":"value","dtype":"object"}],"temporal_columns":{}}}\n'
)


def _helper_nested(depth: int, leaf: object = 1) -> Any:
    value: Any = leaf
    for _ in range(depth):
        value = [value]
    return value


def _helper_loader(kind: str) -> Any:
    match kind:
        case "yaml" | "yaml-lossy":
            return loaders.YAML[Any]()
        case "json":
            return loaders.JSON[Any]()
        case "jsonl":
            return loaders.JSONL()
        case "dataframe" | "headerless" | "dataframe-nan":
            return loaders.DataFrameJSONL()
        case "pickle":
            return loaders.Pickle[Any]()
        case _:
            raise AssertionError(kind)


def _helper_extension(kind: str) -> str:
    return {"yaml": "yaml", "yaml-lossy": "yaml", "json": "json", "pickle": "pkl"}.get(
        kind, "jsonl"
    )


def _helper_input_text(kind: str, depth: int, *, leaf: int = 1, first_row: int | None = 0) -> str:
    value = "[" * depth + str(leaf) + "]" * depth
    match kind:
        case "yaml" | "json":
            return value + "\n"
        case "jsonl":
            return '{"value":' + value + "}\n"
        case "dataframe":
            return _HEADER + '{"value":' + value + "}\n"
        case "headerless":
            row0 = 0 if first_row is None else first_row
            return f'{{"value":{row0}}}\n{{"value":{value}}}\n'
        case _:
            raise AssertionError(kind)


def _helper_produce(kind: str, depth: int) -> Any:
    value = _helper_nested(depth, float("nan") if kind == "dataframe-nan" else 1)
    match kind:
        case "yaml-lossy":
            return {(1, 2): value}
        case "jsonl":
            return [{"value": value}]
        case "dataframe" | "dataframe-nan":
            return pandas.DataFrame({"value": [value]})
        case _:
            return value


def _helper_value_depth(value: Any) -> tuple[int, object]:
    depth = 0
    while isinstance(value, list):
        items = cast("list[Any]", value)
        assert len(items) == 1
        value = items[0]
        depth += 1
    return depth, value


def _helper_consume(data: Any) -> str:
    if isinstance(data, pandas.DataFrame):
        data = data.iloc[-1, 0]
    elif isinstance(data, list) and isinstance(data[0], dict):
        data = data[0]["value"]
    depth, leaf = _helper_value_depth(data)
    assert leaf == 1
    return str(depth)


def _helper_consume_directory(data: dict[str, Any]) -> str:
    summary = list[dict[str, object]]()
    for rel_key, item in data.items():
        first_cell: int | None = None
        nested_value = item
        if isinstance(item, pandas.DataFrame):
            assert list(item.columns) == ["value"]
            if len(item) == 2:
                raw_first = item.iloc[0, 0]
                assert type(raw_first) is int
                first_cell = raw_first
                nested_value = item.iloc[1, 0]
            else:
                assert len(item) == 1
                nested_value = item.iloc[0, 0]
        elif isinstance(item, list):
            items = cast("list[Any]", item)
            if isinstance(items[0], dict):
                assert len(items) == 1
                nested_value = items[0]["value"]
        depth, leaf = _helper_value_depth(nested_value)
        summary.append({"key": rel_key, "depth": depth, "leaf": leaf, "first_cell": first_cell})
    return json.dumps(summary)


def _helper_dep_accepted_depths(stack: int) -> dict[str, int]:
    # Measured at base (recursionlimit=1000): directory/file YAML dmax=490 at stack=2 (margin 40
    # frames -> 11 YAML levels below dmax); C JSON decode dmax=9998 (json) / 9997 (jsonl/dataframe)
    # at stack=2 and 9983 / 9982 under pytest stack=32 (margin stack + 20 stays within ~35 of
    # CPython's 10,000 limit across pytest/cov/xdist stacks); headerless ujson dmax=1022,
    # dfail=1023 (margin 2).
    return {
        "yaml": (sys.getrecursionlimit() - stack - 40) // 2,
        "json": 10000 - stack - 20,
        "jsonl": 10000 - stack - 20,
        "dataframe": 10000 - stack - 20,
        "headerless": 1020,
    }


def _helper_save_stage(data: str) -> Any:
    kind, depth = data.split(":")
    return _helper_produce(kind, int(depth))


def _helper_saved_depth(kind: str, path: pathlib.Path) -> tuple[int, object]:
    match kind:
        case "yaml":
            value = yaml.safe_load(path.read_text())
        case "yaml-lossy":
            value = yaml.unsafe_load(path.read_text())[(1, 2)]
        case "json":
            value = json.loads(path.read_text())
        case "jsonl":
            value = json.loads(path.read_text())["value"]
        case "dataframe" | "dataframe-nan":
            value = json.loads(path.read_text().splitlines()[1])["value"]
        case "pickle":
            value = pickle.loads(path.read_bytes())
        case _:
            raise AssertionError(kind)
    return _helper_value_depth(value)


def _helper_run_dep(
    root: pathlib.Path,
    cache_dir: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
) -> types.StageResult:
    ref = helpers.artifact_ref("raw", tag=types.ArtifactTag.INPUT, loader=_helper_loader(kind))
    info = helpers.worker_stage_info(
        _helper_consume,
        root,
        cache_dir,
        deps={"data": ref},
        bindings={"raw": f"data/raw/raw.{_helper_extension(kind)}"},
        no_commit=False,
    )
    return worker.execute_stage(helpers.WORKER_STAGE, info, cache_dir, output_queue)


def _helper_assert_unwritten(root: pathlib.Path, output_path: pathlib.Path) -> None:
    assert not output_path.exists()
    assert list((root / "data").rglob(".pivot-staged*")) == []
    assert list((root / "data").rglob("*.jsonl.tmp")) == []
    assert not lock.StageLock(
        helpers.WORKER_STAGE, lock.get_stages_dir(root / ".pivot")
    ).path.exists()


@pytest.mark.parametrize(
    ("kind", "depth"),
    [("yaml", 490), ("json", 15000), ("jsonl", 15000), ("dataframe", 15000), ("headerless", 1030)],
)
def test_deep_dep_fails_stage_without_traceback(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
    depth: int,
) -> None:
    raw = tmp_path / "data/raw" / f"raw.{_helper_extension(kind)}"
    raw.parent.mkdir(parents=True)
    raw.write_text(_helper_input_text(kind, depth))
    before = raw.read_bytes()

    result = _helper_run_dep(tmp_path, worker_env, output_queue, kind)

    expected = f"{type(_helper_loader(kind)).__name__} file {raw} is nested too deep to load"
    assert result["status"] == StageStatus.FAILED
    assert result["reason"] == expected
    deep_input_support.assert_no_generic_report(result["reason"])
    assert "display_reason" not in result
    assert raw.read_bytes() == before
    _helper_assert_unwritten(tmp_path, helpers.worker_output_path(tmp_path))


@pytest.mark.parametrize("kind", ["yaml", "json", "jsonl", "dataframe", "headerless"])
def test_stack_safe_dep_keeps_loaded_value(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
) -> None:
    stack = recursion_gc_support._helper_stack_depth()
    depths = _helper_dep_accepted_depths(stack)
    raw = tmp_path / "data/raw" / f"raw.{_helper_extension(kind)}"
    raw.parent.mkdir(parents=True)
    raw.write_text(_helper_input_text(kind, depths[kind]))
    before = raw.read_bytes()

    result = _helper_run_dep(tmp_path, worker_env, output_queue, kind)
    assert result["status"] == StageStatus.RAN, result["reason"]
    assert helpers.worker_output_path(tmp_path).read_text() == str(depths[kind])
    assert raw.read_bytes() == before
    assert "lock_written" in result and result["lock_written"] is True


@pytest.mark.parametrize(
    ("kind", "content", "exception_name"),
    [
        ("yaml", "[unclosed", "yaml.parser.ParserError"),
        ("json", "{broken", "JSONDecodeError"),
        ("headerless", '{"value":0}\n{broken\n', "ValueError"),
    ],
)
def test_malformed_dep_keeps_its_traceback(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
    content: str,
    exception_name: str,
) -> None:
    raw = tmp_path / "data/raw" / f"raw.{_helper_extension(kind)}"
    raw.parent.mkdir(parents=True)
    raw.write_text(content)

    result = _helper_run_dep(tmp_path, worker_env, output_queue, kind)

    assert result["status"] == StageStatus.FAILED
    assert result["reason"].startswith("Traceback (most recent call last):\n")
    assert exception_name in result["reason"]
    assert "nested too deep" not in result["reason"]
    assert "display_reason" not in result
    assert raw.read_text() == content
    _helper_assert_unwritten(tmp_path, helpers.worker_output_path(tmp_path))


@pytest.mark.parametrize(
    ("kind", "depth"),
    [
        ("yaml", 350),
        ("yaml-lossy", 350),
        ("json", 1000),
        ("jsonl", 10005),
        ("dataframe", 10005),
        ("dataframe-nan", 1000),
        ("pickle", 5005),
    ],
)
def test_deep_stage_outputs_fail_without_partial_output_or_traceback(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
    depth: int,
) -> None:
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, loader=_helper_loader(kind))
    output_path = tmp_path / store.relative_output_path(ref)
    (tmp_path / "raw.txt").write_text(f"{kind}:{depth}")
    info = helpers.worker_stage_info(
        _helper_save_stage, tmp_path, worker_env, outs=[ref], no_commit=False
    )

    result = worker.execute_stage(helpers.WORKER_STAGE, info, worker_env, output_queue)

    expected = (
        f"Stage '{helpers.WORKER_STAGE}' cannot write its {type(ref.format).__name__} output "
        f"({output_path}): output is nested too deep to save"
    )
    assert result["status"] == StageStatus.FAILED
    assert result["reason"] == expected
    deep_input_support.assert_no_generic_report(result["reason"])
    assert "display_reason" not in result
    _helper_assert_unwritten(tmp_path, output_path)


@pytest.mark.parametrize(
    "kind", ["yaml", "yaml-lossy", "json", "jsonl", "dataframe", "dataframe-nan", "pickle"]
)
def test_stack_safe_output_keeps_saved_value(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
) -> None:
    stack = recursion_gc_support._helper_stack_depth()
    spare = sys.getrecursionlimit() - stack
    # Measured under pytest (stack=32, recursionlimit=1000): C encode dmax=9979 (jsonl,
    # dfail=9980), 9983 (dataframe, dfail=9984), 4991 (pickle, dfail=4992).
    depths = {
        "yaml": (spare - 40) // 3,
        "yaml-lossy": (spare - 40) // 3,
        "json": spare - 60,
        "jsonl": 10000 - stack - 20,
        "dataframe": 10000 - stack - 20,
        "dataframe-nan": spare - 60,
        "pickle": (10000 - stack - 20) // 2,
    }
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, loader=_helper_loader(kind))
    (tmp_path / "raw.txt").write_text(f"{kind}:{depths[kind]}")
    info = helpers.worker_stage_info(
        _helper_save_stage, tmp_path, worker_env, outs=[ref], no_commit=False
    )

    result = worker.execute_stage(helpers.WORKER_STAGE, info, worker_env, output_queue)

    assert result["status"] == StageStatus.RAN, result["reason"]
    output_path = tmp_path / store.relative_output_path(ref)
    assert output_path.is_file()
    assert "lock_written" in result and result["lock_written"] is True
    assert list(output_path.parent.glob(".pivot-staged*")) == []
    expected_leaf = None if kind == "dataframe-nan" else 1
    assert _helper_saved_depth(kind, output_path) == (depths[kind], expected_leaf)


@pytest.mark.parametrize("kind", ["jsonl", "dataframe", "pickle"])
def test_direct_c_encoder_boundary_keeps_saved_value(tmp_path: pathlib.Path, kind: str) -> None:
    stack = recursion_gc_support._helper_stack_depth()
    # Measured under pytest (stack=32): direct dmax=9979 (jsonl), 9983 (dataframe), 4991 (pickle);
    # subtract stack + 20 (halved for pickle's 2 C frames per list level).
    depth = (10000 - stack - 20) // 2 if kind == "pickle" else 10000 - stack - 20
    path = tmp_path / f"out.{_helper_extension(kind)}"
    _helper_loader(kind).save(_helper_produce(kind, depth), path)
    assert path.is_file()
    assert path.stat().st_size > depth
    assert _helper_saved_depth(kind, path) == (depth, 1)


def test_direct_headerless_boundary_keeps_loaded_value(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "raw.jsonl"
    # Measured at base: pandas ujson decodes headerless JSONL up to depth 1022 (dfail=1023);
    # direct boundary control uses margin 0.
    path.write_text(_helper_input_text("headerless", 1022))
    before = path.read_bytes()
    value = loaders.DataFrameJSONL().load(path)
    assert list(value.columns) == ["value"]
    assert len(value) == 2
    first_cell = value.iloc[0, 0]
    assert type(first_cell) is int and first_cell == 0
    assert _helper_value_depth(value.iloc[1, 0]) == (1022, 1)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("kind", "depth", "loader", "extension"),
    [
        pytest.param("yaml", 490, loaders.YAML[Any](), "yaml", id="yaml"),
        pytest.param("headerless", 1030, loaders.DataFrameJSONL(), "jsonl", id="pandas-jsonl"),
    ],
)
def test_deep_directory_dep_fails_stage_without_traceback(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
    depth: int,
    loader: Any,
    extension: str,
) -> None:
    member = tmp_path / "data" / "upstream" / f"nested.{extension}"
    member.parent.mkdir(parents=True)
    member.write_text(_helper_input_text(kind, depth))
    before = member.read_bytes()
    ref = helpers.artifact_ref("upstream", tag=types.ArtifactTag.DIRECTORY, loader=loader)
    info = helpers.worker_stage_info(
        _helper_consume,
        tmp_path,
        worker_env,
        deps={"data": ref},
        bindings={},
        no_commit=False,
    )

    result = worker.execute_stage(helpers.WORKER_STAGE, info, worker_env, output_queue)

    assert result["status"] == StageStatus.FAILED
    assert result["reason"] == f"{type(loader).__name__} file {member} is nested too deep to load"
    deep_input_support.assert_no_generic_report(result["reason"])
    assert "display_reason" not in result
    assert member.read_bytes() == before
    _helper_assert_unwritten(tmp_path, helpers.worker_output_path(tmp_path))


@pytest.mark.parametrize(
    ("kind", "first_rows"),
    [
        pytest.param("yaml", (None, None), id="yaml"),
        pytest.param("json", (None, None), id="json"),
        pytest.param("jsonl", (None, None), id="jsonl"),
        pytest.param("dataframe", (None, None), id="dataframe"),
        pytest.param("headerless", (10, 20), id="headerless"),
    ],
)
def test_stack_safe_directory_dep_keeps_loaded_members(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    kind: str,
    first_rows: tuple[int | None, int | None],
) -> None:
    stack = recursion_gc_support._helper_stack_depth()
    depth = _helper_dep_accepted_depths(stack)[kind]
    ext = _helper_extension(kind)
    upstream = tmp_path / "data" / "upstream"
    first = upstream / f"a.{ext}"
    second = upstream / "nested" / f"b.{ext}"
    second.parent.mkdir(parents=True)
    first.write_text(_helper_input_text(kind, depth, leaf=1, first_row=first_rows[0]))
    second.write_text(_helper_input_text(kind, depth, leaf=2, first_row=first_rows[1]))
    before = {first: first.read_bytes(), second: second.read_bytes()}
    ref = helpers.artifact_ref(
        "upstream", tag=types.ArtifactTag.DIRECTORY, loader=_helper_loader(kind)
    )
    info = helpers.worker_stage_info(
        _helper_consume_directory,
        tmp_path,
        worker_env,
        deps={"data": ref},
        bindings={},
        no_commit=False,
    )

    result = worker.execute_stage(helpers.WORKER_STAGE, info, worker_env, output_queue)

    assert result["status"] == StageStatus.RAN, result["reason"]
    assert json.loads(helpers.worker_output_path(tmp_path).read_text()) == [
        {"key": f"a.{ext}", "depth": depth, "leaf": 1, "first_cell": first_rows[0]},
        {"key": f"nested/b.{ext}", "depth": depth, "leaf": 2, "first_cell": first_rows[1]},
    ]
    for path, expected_bytes in before.items():
        assert path.read_bytes() == expected_bytes
    assert "lock_written" in result and result["lock_written"] is True
    assert list((tmp_path / "data").rglob(".pivot-staged*")) == []


def _helper_unsupported_kind_jsonl(path: pathlib.Path) -> None:
    """A shallow DataFrameJSONL file whose rejected temporal kind quotes pandas' depth message."""
    header = {
        "__pivot_dataframe_metadata__": {
            "version": 1,
            "columns": [{"name": "x", "dtype": "object"}],
            "temporal_columns": {"x": {"kind": "Reached object decoding depth limit"}},
        }
    }
    path.write_text(json.dumps(header) + '\n{"x":"2026-01-01"}\n')


@pytest.mark.parametrize("directory", [False, True], ids=["file", "directory"])
def test_shallow_dep_quoting_depth_message_keeps_its_value_error(
    tmp_path: pathlib.Path, directory: bool
) -> None:
    root = tmp_path / "raw"
    root.mkdir()
    path = root / "raw.jsonl"
    _helper_unsupported_kind_jsonl(path)
    ref = helpers.artifact_ref(
        "raw",
        tag=types.ArtifactTag.DIRECTORY if directory else types.ArtifactTag.INPUT,
        loader=loaders.DataFrameJSONL(),
    )
    with pytest.raises(
        ValueError,
        match="Unsupported DataFrameJSONL temporal metadata kind: 'Reached object decoding depth limit'",
    ):
        worker._load_dep_from_path(ref, root if directory else path)


class _HelperPandasThreeLoader(loaders.Text):
    """A loader that fails as pandas 3's ujson does on input nested too deep."""

    @override
    def load(self, path: pathlib.Path) -> str:
        raise ValueError("Reached object decoding depth limit at position 1027")


def test_pandas_three_depth_error_refuses_naming_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "raw.txt"
    path.write_text("x")
    ref = helpers.artifact_ref(
        "raw", tag=types.ArtifactTag.INPUT, loader=_HelperPandasThreeLoader()
    )
    with pytest.raises(exceptions.LoaderError) as caught:
        worker._load_dep_from_path(ref, path)
    assert str(caught.value) == f"_HelperPandasThreeLoader file {path} is nested too deep to load"
