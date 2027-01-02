from __future__ import annotations

import ast
import asyncio
import contextlib
import copy
import functools
import importlib.util
import io
import json
import os
import subprocess
import sys
import threading
import types
import typing
from typing import TYPE_CHECKING, Any, TypedDict, cast

import anyio
import dulwich.objects
import dulwich.refs
import dulwich.repo
import loky.process_executor
import pydantic
import pytest
import ruamel.yaml.error
import ruamel.yaml.nodes
import yaml
import yaml.parser

from pivot import (
    compose,
    config_files,
    discovery,
    display,
    exceptions,
    fingerprint,
    git,
    import_artifact,
    installed_distributions,
    loaded_source,
    loaders,
    lock_record,
    parameters,
    registry,
    run_history,
    stage_def,
    yaml_config,
)
from pivot import types as pivot_types
from pivot.cli import console as cli_console
from pivot.cli import status as cli_status
from pivot.config import io as config_io
from pivot.config import models
from pivot.engine import rpc_wire
from pivot.engine import types as engine_types
from pivot.executor import core, worker
from pivot.remote import run_cache
from pivot.show import common as show_common
from pivot.show import data, metrics
from pivot.show import params as show_params
from pivot.storage import cache, disk, gc, lock, naming, restore, state, track
from pivot.types import (
    ChangeType,
    DataDiffResult,
    DataFileFormat,
    LockData,
    OutputFormat,
    ParamChange,
    RowChange,
    StageExplanation,
    StorageLockData,
)
from tests import deep_input_support
from tests import recursion_gc_support as support
from tests.cli import test_config_mapping_keys as mapping_keys
from tests.integration import serve_test_support

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Generator

    from pytest_mock import MockerFixture

    from tests.recursion_gc_support import _Call, _ErrorCase, _Outcome, _PrepareError


class Place(TypedDict):
    name: str
    prepare: Callable[[pathlib.Path], _Call]
    prepare_error: _PrepareError
    fingerprint_case: bool
    prearm: bool
    gate: types.CodeType | None
    checks: tuple[Callable[[_Outcome, pathlib.Path], None], ...]


def _helper_tuple(depth: int) -> tuple[object, ...]:
    value: tuple[object, ...] = (1,)
    for _ in range(depth):
        value = (value,)
    return value


def _helper_ast_tuple(depth: int) -> ast.expr:
    value: ast.expr = ast.Constant(value=1)
    for _ in range(depth):
        value = ast.Tuple(elts=[value], ctx=ast.Load())
    return value


def _helper_key(path: pathlib.Path) -> Any:
    parsed = config_files.parse_yaml(mapping_keys._row1(1000), path, as_dict=True)
    return next(iter(parsed["k1000"]))


def _helper_check_p06b(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, True, ""), "Boundary literal must evaluate and match successfully"


def _helper_prepare_p01(path: pathlib.Path) -> _Call:
    return functools.partial(models.CacheConfig, checkout_mode=[_helper_key(path)])


def _helper_prepare_p02(path: pathlib.Path) -> _Call:
    text = "".join("  " * i + "k:\n" for i in range(450)) + "  " * 450 + "1\n"
    return functools.partial(config_files.parse_yaml, text, path, as_dict=True)


def _helper_refusing(path: pathlib.Path, key: object) -> object:
    with config_files.refusing_too_deep(path, 1001):
        return display.config_scalar_for_display(key)


def _helper_prepare_p03(path: pathlib.Path) -> _Call:
    return functools.partial(_helper_refusing, path, _helper_key(path))


def _helper_prepare_p04(_path: pathlib.Path) -> _Call:
    return functools.partial(fingerprint._literal_value, _helper_ast_tuple(1050))


def _helper_prepare_p05(_path: pathlib.Path) -> _Call:
    return functools.partial(
        fingerprint._equals_literal_set, {_helper_tuple(1050)}, {_helper_tuple(1050)}
    )


def _helper_prepare_p06a(_path: pathlib.Path) -> _Call:
    return functools.partial(loaded_source._default_matches, (1,), _helper_ast_tuple(1050))


def _helper_default_literal() -> bool:
    # One Python frame per tuple for both walkers. Keep literal_eval below its boundary while
    # leaving fewer than ten spare frames in _matches_literal, including under pytest-cov.
    depth = sys.getrecursionlimit() - support._helper_stack_depth() - 5
    return loaded_source._default_matches(_helper_tuple(depth - 1), _helper_ast_tuple(depth))


def _helper_prepare_p06b(_path: pathlib.Path) -> _Call:
    return _helper_default_literal


def _helper_prepare_p07(path: pathlib.Path) -> _Call:
    parsed = config_files.parse_yaml(mapping_keys._row1(1000), path, as_dict=True)
    return functools.partial(config_io._written_text, path, parsed, "")


def _helper_construct(node: ruamel.yaml.nodes.Node) -> object:
    yaml = config_files._config_yaml()
    # The local YAML stub omits the runtime constructor property.
    return cast("Any", yaml).constructor.construct_document(node)


def _helper_prepare_p08(_path: pathlib.Path) -> _Call:
    # The local ruamel stub omits StringMark.
    mark = cast("Any", ruamel.yaml.error).StringMark("deep.yaml", 0, 0, 0, "", 0)
    node: ruamel.yaml.nodes.Node = ruamel.yaml.nodes.ScalarNode(
        "tag:yaml.org,2002:int", "1", start_mark=mark, end_mark=mark
    )
    for _ in range(300):
        key = ruamel.yaml.nodes.ScalarNode(
            "tag:yaml.org,2002:str", "k", start_mark=mark, end_mark=mark
        )
        node = ruamel.yaml.nodes.MappingNode(
            "tag:yaml.org,2002:map", [(key, node)], start_mark=mark, end_mark=mark
        )
    return functools.partial(_helper_construct, node)


def _helper_prepare_p09(path: pathlib.Path) -> _Call:
    return functools.partial(
        config_io.merged_config,
        config_io.ConfigFile(path.with_name("global.yaml"), {}),
        config_io.ConfigFile(path, {"remotes": {_helper_key(path): "s3://b/x"}}),
    )


def _helper_prepare_p10(path: pathlib.Path) -> _Call:
    return functools.partial(
        config_io._invalid_entries, "remotes", {_helper_key(path): "s3://b/x"}, path.parent
    )


def _helper_prepare_p11(path: pathlib.Path) -> _Call:
    return functools.partial(models.validate_config_value, "resources", {_helper_key(path): 1})


def _helper_annotation_target() -> None:
    return


def _helper_resolved_hints(annotation: object) -> object:
    # A fresh function prevents Row 1 from populating the per-function cache for Row 2.
    function = types.FunctionType(_helper_annotation_target.__code__, globals())
    function.__annotations__ = {"x": annotation, "return": int}
    return fingerprint._resolved_type_hints(function)


def _helper_prepare_p12(_path: pathlib.Path) -> _Call:
    annotation: Any = typing.ForwardRef("int")
    # The test deliberately exercises the recursive evaluator of typing.List, not list.
    legacy_list = cast("Any", typing).List
    for _ in range(550):
        annotation = legacy_list[annotation]
    return functools.partial(_helper_resolved_hints, annotation)


def _helper_boom(depth: int) -> object:
    held = [depth]
    if depth:
        return _helper_boom(depth - 1)
    return held


def _helper_prepare_p13(_path: pathlib.Path) -> _Call:
    function = types.FunctionType(_helper_annotation_target.__code__, globals())
    function.__annotations__ = {"x": "_helper_boom(1200)", "return": int}
    return functools.partial(fingerprint._resolve_annotations_individually, function)


class _DeepParams(stage_def.StageParams):
    data: dict[str, Any] = pydantic.Field(default_factory=dict)


def _helper_prepare_p14(_path: pathlib.Path) -> _Call:
    nested = dict[str, Any]()
    for _ in range(1100):
        nested = {"x": nested}
    return functools.partial(
        parameters.apply_overrides, _DeepParams(), "s", {"s": {"data": nested}}
    )


async def _helper_rpc(socket_path: pathlib.Path, line: bytes) -> object:
    async with (
        serve_test_support.serving(socket_path) as engine_queue,
        await serve_test_support.Connection.open(socket_path) as connection,
    ):
        await connection.send_bytes(line + b"\n")
        await connection.send({"jsonrpc": "2.0", "method": "cancel", "id": 9})
        replies = await connection.replies_before_probe()
        requests = serve_test_support.received_requests(engine_queue)
    return replies, requests


def _helper_prepare_c01(path: pathlib.Path) -> _Call:
    call = functools.partial(_helper_rpc, path.with_suffix(".sock"), b"[" * 15000 + b"]" * 15000)
    return functools.partial(anyio.run, call)


def _helper_check_c01(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        [
            {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}, "id": None},
            {"jsonrpc": "2.0", "result": "accepted", "id": 9},
        ],
        ["cancel_requested"],
    )
    assert outcome == (None, expected, ""), (
        "Deep JSON must refuse, then accept cancel on the same socket"
    )


def _helper_prepare_c02(_path: pathlib.Path) -> _Call:
    return functools.partial(installed_distributions.classify, b"[" * 15000 + b"]" * 15000)


def _helper_check_c02(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = installed_distributions.Classification(
        installed_distributions.InstallForm.UNCLASSIFIED,
        "its direct_url.json is nested too deeply to parse "
        + "(maximum recursion depth exceeded while decoding a JSON array from a unicode string)",
    )
    assert outcome == (None, expected, ""), "Deep direct_url.json must keep its complete refusal"


def _helper_prepare_c03(_path: pathlib.Path) -> _Call:
    return functools.partial(run_cache.parse_row, b"[" * 15000 + b"]" * 15000)


def _helper_check_c03(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = run_cache.RowMiss(
        "unreadable",
        "the row cannot be read: maximum recursion depth exceeded "
        + "while decoding a JSON array from a unicode string",
    )
    assert outcome == (None, expected, ""), (
        "Deep cache JSON must keep its complete unreadable detail"
    )


def _helper_prepare_c04(path: pathlib.Path) -> _Call:
    path = path.with_suffix(".json")
    path.write_text("[" * 15000 + "]" * 15000)
    return functools.partial(data.load_dataframe, path, DataFileFormat.JSON)


def _helper_check_c04(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome[0] is ValueError, (
        "Deep JSON must reach pandas' ValueError fallback, not return a frame"
    )
    assert outcome[2] == "Reached object decoding depth limit", (
        "The baseline fallback message changed"
    )


def _helper_check_exact(expected: _Outcome, outcome: _Outcome) -> None:
    assert outcome == expected, "Non-recursion error changed its existing refusal or fallback"


def _helper_error(call: _Call, expected: _Outcome) -> _ErrorCase:
    return call, functools.partial(_helper_check_exact, expected)


def _helper_check_error_p01(outcome: _Outcome) -> None:
    assert outcome[0] is pydantic.ValidationError, "Invalid checkout mode must raise an enum error"
    assert outcome[1] is None
    assert outcome[2].splitlines()[:3] == [
        "1 validation error for CacheConfig",
        "checkout_mode.0",
        "  Input should be 'hardlink', 'symlink' or 'copy' "
        + "[type=enum, input_value='bogus', input_type=str]",
    ], "The enum refusal must not become the too-deep refusal"


def _helper_error_p01(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    modes = cast("list[Any]", ["bogus"])
    return functools.partial(models.CacheConfig, checkout_mode=modes), _helper_check_error_p01


def _helper_error_p02(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(config_files.parse_yaml, "*missing", path, as_dict=True),
        (
            exceptions.ConfigError,
            None,
            f"Invalid YAML in {path}: found undefined alias 'missing'\n"
            + '  in "<file>", line 1, column 1',
        ),
    )


def _helper_refusing_error(path: pathlib.Path) -> None:
    with config_files.refusing_too_deep(path, 1001):
        raise ValueError("boom")


def _helper_error_p03(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_refusing_error, path), (ValueError, None, "boom")
    )


def _helper_error_p04(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(fingerprint._literal_value, ast.Name(id="x")),
        (None, fingerprint._NOT_A_LITERAL, ""),
    )


def _helper_error_p05(_path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    mocker.patch.object(
        fingerprint, "equals_literal", autospec=True, side_effect=RuntimeError("boom")
    )
    return _helper_error(
        functools.partial(fingerprint._equals_literal_set, {1}, {1}),
        (RuntimeError, None, "boom"),
    )


def _helper_error_p06a(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(loaded_source._default_matches, (1,), ast.Name(id="x")),
        (None, True, ""),
    )


def _helper_error_p06b(_path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    mocker.patch.object(
        loaded_source, "_matches_literal", autospec=True, side_effect=RuntimeError("boom")
    )
    return _helper_error(
        functools.partial(loaded_source._default_matches, 1, ast.Constant(value=1)),
        (RuntimeError, None, "boom"),
    )


def _helper_error_p07(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(config_io._written_text, path, {"a": object()}, ""),
        (
            exceptions.ConfigError,
            None,
            f"Cannot write {path} without changing what it means; the file is unchanged",
        ),
    )


def _helper_error_p08(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    # An int constructor requires a scalar, so this raises ConstructorError inside the walk.
    mark = cast("Any", ruamel.yaml.error).StringMark("invalid.yaml", 0, 0, 0, "", 0)
    node = ruamel.yaml.nodes.SequenceNode(
        "tag:yaml.org,2002:int", [], start_mark=mark, end_mark=mark
    )
    return _helper_error(
        functools.partial(_helper_construct, node),
        (config_files._BuildError, None, "cannot build the value at line 1"),
    )


def _helper_error_p09(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            config_io.merged_config,
            config_io.ConfigFile(path.with_name("global.yaml"), {}),
            config_io.ConfigFile(path, {"core": {"max_workers": 0}}),
        ),
        (
            exceptions.ConfigValidationError,
            None,
            f"Invalid config core.max_workers in {path}: 0; max_workers cannot be 0",
        ),
    )


def _helper_error_p10(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    expected = config_io._Refusal(
        ("remotes", "bad"),
        "not-a-url",
        "Remote 'bad': Invalid remote URL: ***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
    )
    return _helper_error(
        functools.partial(config_io._invalid_entries, "remotes", {"bad": "not-a-url"}, path.parent),
        (None, [expected], ""),
    )


def _helper_error_p11(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(models.validate_config_value, "core.max_workers", 0),
        (exceptions.ConfigValidationError, None, "'core.max_workers': max_workers cannot be 0"),
    )


def _helper_error_p12(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_resolved_hints, "UndefinedName"), (None, {"return": int}, "")
    )


def _helper_error_p13(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    function = types.FunctionType(_helper_annotation_target.__code__, globals())
    function.__annotations__ = {"x": "1 / 0", "return": int}
    return _helper_error(
        functools.partial(fingerprint._resolve_annotations_individually, function),
        (None, {"return": int}, ""),
    )


def _helper_error_p14(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            parameters.apply_overrides, _DeepParams(), "s", {"s": {"data": {"x": threading.Lock()}}}
        ),
        (TypeError, None, "cannot pickle '_thread.lock' object"),
    )


def _helper_error_c01(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    call = functools.partial(_helper_rpc, path.with_suffix(".sock"), b"{not json")
    return functools.partial(anyio.run, call), functools.partial(_helper_check_c01, _path=path)


def _helper_error_c02(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    expected = installed_distributions.Classification(
        installed_distributions.InstallForm.UNCLASSIFIED,
        "its direct_url.json is not JSON "
        + "(Expecting property name enclosed in double quotes: line 1 column 2 (char 1))",
    )
    return _helper_error(
        functools.partial(installed_distributions.classify, b"{bad"), (None, expected, "")
    )


def _helper_error_c03(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    expected = run_cache.RowMiss(
        "unreadable",
        "the row cannot be read: "
        + "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
    )
    return _helper_error(functools.partial(run_cache.parse_row, b"{bad"), (None, expected, ""))


def _helper_error_c04(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    path = path.with_suffix(".json")
    path.write_text("{bad")
    return _helper_error(
        functools.partial(data.load_dataframe, path, DataFileFormat.JSON),
        (ValueError, None, "Expected object or value"),
    )


def _helper_place(
    name: str,
    prepare: Callable[[pathlib.Path], _Call],
    prepare_error: _PrepareError,
    *,
    fingerprint_case: bool = False,
    prearm: bool = False,
    gate: types.CodeType | None = None,
    check: Callable[[_Outcome, pathlib.Path], None] | None = None,
) -> Place:
    checks = () if check is None else (check,)
    return Place(
        name=name,
        prepare=prepare,
        prepare_error=prepare_error,
        fingerprint_case=fingerprint_case,
        prearm=prearm,
        gate=gate,
        checks=checks,
    )


def _helper_deep_list(depth: int, leaf: object = 1) -> Any:
    value: Any = leaf
    for _ in range(depth):
        value = [value]
    return value


def _helper_remote_lock_repo(root: pathlib.Path, content: bytes) -> pathlib.Path:
    """A git repository whose HEAD holds ``content`` as stage ``bad``'s lock file."""
    lock_path = root / ".pivot" / "stages" / "bad.lock"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_bytes(content)
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "lock"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    return root


def _helper_read_remote_lock(repo: pathlib.Path) -> object:
    return asyncio.run(
        import_artifact.read_remote_lock_file(str(repo), "bad", "HEAD", None, ".pivot/stages")
    )


def _helper_prepare_w16(path: pathlib.Path) -> _Call:
    raw = b"[" * 550 + b"1" + b"]" * 550
    repo = _helper_remote_lock_repo(path.with_suffix(".w16"), raw)
    return functools.partial(_helper_read_remote_lock, repo)


def _helper_check_w16(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, None, ""), f"Deep remote lock must return None, got {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w16(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    repo = _helper_remote_lock_repo(path.with_suffix(".w16-error"), b"[unclosed")
    return _helper_error(functools.partial(_helper_read_remote_lock, repo), (None, None, ""))


def _helper_dep_ref(
    loader: Any, *, tag: pivot_types.ArtifactTag = pivot_types.ArtifactTag.INPUT
) -> pivot_types.ArtifactRef:
    return pivot_types.ArtifactRef(
        identity=pivot_types.ArtifactIdentity(producer="raw", key=None),
        format=loader,
        python_type=object,
        tag=tag,
    )


def _helper_out_ref(loader: Any) -> pivot_types.ArtifactRef:
    return pivot_types.ArtifactRef(
        identity=pivot_types.ArtifactIdentity(producer="p/s", key=None),
        format=loader,
        python_type=object,
        tag=pivot_types.ArtifactTag.DATA,
    )


def _helper_check_load_dep(loader: str, suffix: str, outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        exceptions.LoaderError,
        None,
        f"{loader} file {path.with_suffix(suffix)} is nested too deep to load",
    )
    assert outcome == expected, f"Deep dependency must keep its loading refusal: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_write_staged(
    loader: str, suffix: str, outcome: _Outcome, path: pathlib.Path
) -> None:
    expected = (
        exceptions.LoaderError,
        None,
        f"Stage 'p/s' cannot write its {loader} output ({path.with_suffix(suffix)}): "
        + "output is nested too deep to save",
    )
    assert outcome == expected, f"Deep output must keep its writing refusal: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_prepare_w25_yaml(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".yaml")
    target.write_text("[" * 550 + "1" + "]" * 550 + "\n")
    return functools.partial(
        worker._load_dep_from_path, _helper_dep_ref(loaders.YAML[Any]()), target
    )


def _helper_check_error_type(expected_type: type[BaseException], outcome: _Outcome) -> None:
    assert outcome[0] is expected_type, f"Expected {expected_type.__name__}, got {outcome!r}"


def _helper_error_w25_yaml(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".bad.yaml")
    target.write_text("[unclosed\n")
    return (
        functools.partial(worker._load_dep_from_path, _helper_dep_ref(loaders.YAML[Any]()), target),
        functools.partial(_helper_check_error_type, yaml.parser.ParserError),
    )


def _helper_prepare_w25_directory(path: pathlib.Path) -> _Call:
    directory = path.with_suffix(".directory")
    directory.mkdir()
    member = directory / "member.yaml"
    member.write_text("[" * 550 + "1" + "]" * 550 + "\n")
    ref = _helper_dep_ref(loaders.YAML[Any](), tag=pivot_types.ArtifactTag.DIRECTORY)
    return functools.partial(worker._load_dep_from_path, ref, directory)


def _helper_check_w25_directory(outcome: _Outcome, path: pathlib.Path) -> None:
    member = path.with_suffix(".directory") / "member.yaml"
    expected = (
        exceptions.LoaderError,
        None,
        f"YAML file {member} is nested too deep to load",
    )
    assert outcome == expected, f"Deep directory member refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w25_directory(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    directory = path.with_suffix(".bad.directory")
    directory.mkdir()
    member = directory / "member.yaml"
    member.write_text("[unclosed\n")
    ref = _helper_dep_ref(loaders.YAML[Any](), tag=pivot_types.ArtifactTag.DIRECTORY)
    return (
        functools.partial(worker._load_dep_from_path, ref, directory),
        functools.partial(_helper_check_error_type, yaml.parser.ParserError),
    )


def _helper_prepare_w25_json(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".json")
    target.write_text("[" * 15000 + "1" + "]" * 15000 + "\n")
    return functools.partial(
        worker._load_dep_from_path, _helper_dep_ref(loaders.JSON[Any]()), target
    )


def _helper_error_w25_json(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".bad.json")
    target.write_text("{broken\n")
    return (
        functools.partial(worker._load_dep_from_path, _helper_dep_ref(loaders.JSON[Any]()), target),
        functools.partial(_helper_check_error_type, json.JSONDecodeError),
    )


def _helper_prepare_w25_headerless(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".jsonl")
    target.write_text('{"value":0}\n{"value":' + "[" * 1030 + "1" + "]" * 1030 + "}\n")
    return functools.partial(
        worker._load_dep_from_path, _helper_dep_ref(loaders.DataFrameJSONL()), target
    )


def _helper_error_w25_headerless(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".bad.jsonl")
    target.write_text('{"value":0}\n{broken\n')
    return (
        functools.partial(
            worker._load_dep_from_path, _helper_dep_ref(loaders.DataFrameJSONL()), target
        ),
        functools.partial(_helper_check_error_type, ValueError),
    )


def _helper_prepare_w26_yaml(path: pathlib.Path) -> _Call:
    staged = path.with_name(f".pivot-staged.{path.stem}.yaml")
    output = path.with_suffix(".yaml")
    return functools.partial(
        worker._write_staged,
        _helper_out_ref(loaders.YAML[Any]()),
        _helper_deep_list(400),
        staged,
        output,
    )


def _helper_write_staged_yaml_error(path: pathlib.Path) -> None:
    staged = path.with_name(f".pivot-staged.{path.stem}.bad.yaml")
    output = path.with_suffix(".bad.yaml")
    worker._write_staged(_helper_out_ref(loaders.YAML[Any]()), (x for x in ()), staged, output)


def _helper_error_w26_yaml(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return (
        functools.partial(_helper_write_staged_yaml_error, path),
        functools.partial(_helper_check_error_type, TypeError),
    )


def _helper_prepare_w26_jsonl(path: pathlib.Path) -> _Call:
    staged = path.with_name(f".pivot-staged.{path.stem}.dat")
    output = path.with_suffix(".dat")
    return functools.partial(
        worker._write_staged,
        _helper_out_ref(loaders.JSONL()),
        [{"value": _helper_deep_list(10005)}],
        staged,
        output,
    )


def _helper_error_w26_jsonl(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    staged = path.with_name(f".pivot-staged.{path.stem}.bad.dat")
    output = path.with_suffix(".bad.dat")
    return (
        functools.partial(
            worker._write_staged,
            _helper_out_ref(loaders.JSONL()),
            [{"value": object()}],
            staged,
            output,
        ),
        functools.partial(_helper_check_error_type, TypeError),
    )


def _helper_prepare_w26_pickle(path: pathlib.Path) -> _Call:
    staged = path.with_name(f".pivot-staged.{path.stem}.pkl")
    output = path.with_suffix(".pkl")
    return functools.partial(
        worker._write_staged,
        _helper_out_ref(loaders.Pickle[Any]()),
        _helper_deep_list(5005),
        staged,
        output,
    )


def _helper_write_staged_pickle_error(path: pathlib.Path) -> None:
    staged = path.with_name(f".pivot-staged.{path.stem}.bad.pkl")
    output = path.with_suffix(".bad.pkl")
    worker._write_staged(_helper_out_ref(loaders.Pickle[Any]()), (x for x in ()), staged, output)


def _helper_error_w26_pickle(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return (
        functools.partial(_helper_write_staged_pickle_error, path),
        functools.partial(_helper_check_error_type, TypeError),
    )


def _helper_storage_yaml(depth: int) -> str:
    return "".join("  " * level + "x:\n" for level in range(depth)) + "  " * depth + "0\n"


def _helper_storage_lock_yaml(depth: int) -> str:
    """A valid lock whose params nest block mappings ``depth`` levels deep, the root included."""
    params = "".join("  " * level + "x:\n" for level in range(1, depth)) + "  " * depth + "0\n"
    return (
        f"schema_version: {lock.SCHEMA_VERSION}\n"
        + "code_manifest: {}\ndeps: []\nouts: []\nparams:\n"
        + params
    )


def _helper_storage_lock_params(depth: int) -> object:
    """The params ``_helper_storage_lock_yaml(depth)`` holds."""
    params: object = 0
    for _ in range(depth - 1):
        params = {"x": params}
    return params


def _helper_storage_anchors(depth: int) -> str:
    lines = ["params:\n  x: &a0 [0]\n"]
    lines.extend(f"  x: &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    return "".join(lines)


@contextlib.contextmanager
def _helper_storage_directory(root: pathlib.Path, depth: int) -> Generator[pathlib.Path]:
    root.mkdir()
    checkpoints = [os.open(root, os.O_RDONLY | os.O_DIRECTORY)]
    rel_from_checkpoint = list[str]()
    try:
        for index in range(depth):
            rel_from_checkpoint.append("a")
            rel = "/".join(rel_from_checkpoint)
            os.mkdir(rel, dir_fd=checkpoints[-1])
            if (index + 1) % 50 == 0:
                checkpoints.append(
                    os.open(rel, os.O_RDONLY | os.O_DIRECTORY, dir_fd=checkpoints[-1])
                )
                rel_from_checkpoint.clear()
        leaf_rel = "/".join([*rel_from_checkpoint, "leaf.txt"])
        leaf_fd = os.open(
            leaf_rel, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644, dir_fd=checkpoints[-1]
        )
        try:
            os.write(leaf_fd, b"keep")
        finally:
            os.close(leaf_fd)
        yield root.joinpath(*("a",) * depth, "leaf.txt")
    finally:
        leaf_rel = "/".join([*rel_from_checkpoint, "leaf.txt"])
        with contextlib.suppress(FileNotFoundError):
            os.unlink(leaf_rel, dir_fd=checkpoints[-1])
        while checkpoints:
            while rel_from_checkpoint:
                with contextlib.suppress(FileNotFoundError):
                    os.rmdir("/".join(rel_from_checkpoint), dir_fd=checkpoints[-1])
                rel_from_checkpoint.pop()
            os.close(checkpoints.pop())
            if checkpoints:
                rel_from_checkpoint = ["a"] * 50
        with contextlib.suppress(FileNotFoundError):
            root.rmdir()


def _helper_storage_git_tree(root: pathlib.Path, depth: int) -> str:
    with dulwich.repo.Repo(str(root)) as repo:
        blob = dulwich.objects.Blob.from_string(b"keep")
        repo.object_store.add_object(blob)
        tree = dulwich.objects.Tree()
        tree.add(b"leaf.txt", 0o100644, blob.id)
        repo.object_store.add_object(tree)
        for _ in range(depth):
            parent = dulwich.objects.Tree()
            parent.add(b"a", 0o040000, tree.id)
            repo.object_store.add_object(parent)
            tree = parent
        commit = dulwich.objects.Commit()
        commit.tree = tree.id
        commit.author = commit.committer = b"Test <test@example.com>"
        commit.author_time = commit.commit_time = 0
        commit.author_timezone = commit.commit_timezone = 0
        commit.message = b"deep tree"
        repo.object_store.add_object(commit)
        repo.refs[dulwich.refs.Ref(b"HEAD")] = commit.id
    return "a/" * depth + "leaf.txt"


def _helper_storage_snapshot(root: pathlib.Path) -> dict[str, bytes]:
    result = dict[str, bytes]()
    for directory, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in {"__pycache__", "cache", "state.lmdb"}]
        for name in files:
            path = root / directory / name
            relative = path.relative_to(root)
            if (
                relative.parts[0] == ".pivot"
                and relative.parts[1] != "stages"
                and name != "config.yaml"
            ):
                continue
            result[str(relative)] = path.read_bytes()
    object_root = root / ".pivot" / "cache" / naming.OBJECTS_DIR
    for path in object_root.glob("*/*"):
        if cache.is_valid_hash(path.parent.name + path.name):
            result[str(path.relative_to(root))] = path.read_bytes()
    return result


_safeloader_lock = threading.Lock()


_safeloader_depth = 0


_saved_yaml_loader: object = None


_saved_track_loader: object = None


@contextlib.contextmanager
def _helper_safeloader() -> Generator[None]:
    global _safeloader_depth, _saved_yaml_loader, _saved_track_loader
    with _safeloader_lock:
        if _safeloader_depth == 0:
            _saved_yaml_loader = yaml_config.Loader
            _saved_track_loader = track._Loader
            yaml_config.Loader = yaml.SafeLoader
            track._Loader = yaml.SafeLoader
        _safeloader_depth += 1
    try:
        yield
    finally:
        with _safeloader_lock:
            _safeloader_depth -= 1
            if _safeloader_depth == 0:
                yaml_config.Loader = cast("Any", _saved_yaml_loader)
                track._Loader = cast("Any", _saved_track_loader)


def _helper_with_safeloader(call: _Call) -> object:
    with _helper_safeloader():
        return call()


def _helper_run_w17(root: pathlib.Path) -> None:
    with _helper_storage_directory(root, 1200):
        cache.walk_artifact_members(str(root), "", None, [], [], [], view=disk.DISK, published=None)


def _helper_prepare_w17(path: pathlib.Path) -> _Call:
    return functools.partial(_helper_run_w17, path.with_suffix(".w17"))


def _helper_check_file_not_found(outcome: _Outcome) -> None:
    assert outcome[0] is FileNotFoundError, "Missing directory must keep FileNotFoundError"


def _helper_error_w17(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    missing = str(path.with_suffix(".missing"))
    return (
        functools.partial(
            cache.walk_artifact_members,
            missing,
            "",
            None,
            [],
            [],
            [],
            view=disk.DISK,
            published=None,
        ),
        _helper_check_file_not_found,
    )


def _helper_run_w18(root: pathlib.Path) -> tuple[list[str], list[str]]:
    with _helper_storage_directory(root, 1200):
        return cache._scan_entries(root)


def _helper_prepare_w18(path: pathlib.Path) -> _Call:
    return functools.partial(_helper_run_w18, path.with_suffix(".w18"))


def _helper_error_w18(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return (
        functools.partial(cache._scan_entries, path.with_suffix(".missing")),
        _helper_check_file_not_found,
    )


def _helper_run_w19(repo_dir: pathlib.Path, rel_path: str) -> dict[str, bytes]:
    with dulwich.repo.Repo(str(repo_dir)) as repo:
        commit = repo[repo.head()]
        assert isinstance(commit, dulwich.objects.Commit)
        return git._read_blobs(repo, commit, None, [rel_path])


def _helper_prepare_w19(path: pathlib.Path) -> _Call:
    repo_dir = path.with_suffix(".w19")
    repo_dir.mkdir(exist_ok=True)
    dulwich.repo.Repo.init(str(repo_dir)).close()
    rel_path = _helper_storage_git_tree(repo_dir, 1200)
    return functools.partial(_helper_run_w19, repo_dir, rel_path)


def _helper_git_getitem_boom(
    original: Callable[[dulwich.repo.Repo, Any], object],
    target_sha: object,
    repo: dulwich.repo.Repo,
    key: object,
) -> object:
    if key == target_sha:
        raise OSError("bad pack")
    return original(repo, cast("Any", key))


def _helper_error_w19(path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    repo_dir = path.with_suffix(".w19err")
    repo_dir.mkdir(exist_ok=True)
    dulwich.repo.Repo.init(str(repo_dir)).close()
    rel_path = _helper_storage_git_tree(repo_dir, 2)
    with dulwich.repo.Repo(str(repo_dir)) as repo:
        commit = repo[repo.head()]
        assert isinstance(commit, dulwich.objects.Commit)
        root_tree = repo[commit.tree]
        assert isinstance(root_tree, dulwich.objects.Tree)
        _, target_sha = root_tree[b"a"]
    original = dulwich.repo.Repo.__getitem__
    side_effect = functools.partial(_helper_git_getitem_boom, original, target_sha)
    mocker.patch.object(dulwich.repo.Repo, "__getitem__", autospec=True, side_effect=side_effect)
    return _helper_error(
        functools.partial(_helper_run_w19, repo_dir, rel_path), (OSError, None, "bad pack")
    )


def _helper_prepare_w21(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w21.json")
    target.write_bytes(b"[" * 15000 + b"]" * 15000)
    return functools.partial(naming.entry_from_file, target)


def _helper_error_w21(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w21err.json")
    target.write_text("{bad")
    return _helper_error(functools.partial(naming.entry_from_file, target), (None, None, ""))


def _helper_prepare_w22(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w22.json")
    target.write_bytes(b"[" * 15000 + b"]" * 15000)
    return functools.partial(gc._project_from_entry, target)


def _helper_check_json_decode_error(outcome: _Outcome) -> None:
    assert outcome[0] is json.JSONDecodeError, "Invalid JSON must keep JSONDecodeError"


def _helper_error_w22(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w22err.json")
    target.write_text("{bad")
    return functools.partial(gc._project_from_entry, target), _helper_check_json_decode_error


def _helper_write_runcache_row(state_dir: pathlib.Path, payload: bytes) -> None:
    state_dir.mkdir(exist_ok=True)
    with state.StateDB(state_dir) as db, db._write_transaction() as transaction:
        transaction.put(state._RUNCACHE_PREFIX + b"p/s:h", payload)


def _helper_prepare_w23(path: pathlib.Path) -> _Call:
    state_dir = path.with_suffix(".w23")
    _helper_write_runcache_row(state_dir, b"[" * 15000 + b"]" * 15000)
    return functools.partial(gc._run_cache_keys, state_dir, gc._Listings(state_dir / "objects"))


def _helper_check_uninterpretable(outcome: _Outcome) -> None:
    assert outcome[0] is gc._UninterpretableRecordError, (
        "Malformed record must stay uninterpretable"
    )


def _helper_error_w23(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    state_dir = path.with_suffix(".w23err")
    _helper_write_runcache_row(state_dir, b"{bad")
    return (
        functools.partial(gc._run_cache_keys, state_dir, gc._Listings(state_dir / "objects")),
        _helper_check_uninterpretable,
    )


def _helper_prepare_w24(_path: pathlib.Path) -> _Call:
    return functools.partial(run_history.deserialize_run_cache_entry, b"[" * 15000 + b"]" * 15000)


def _helper_error_w24(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return (
        functools.partial(run_history.deserialize_run_cache_entry, b"{bad"),
        _helper_check_json_decode_error,
    )


def _helper_prepare_w28a(path: pathlib.Path) -> _Call:
    stages = path.with_suffix(".w28a")
    stage_lock = lock.StageLock("p/s", stages)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text(_helper_storage_yaml(550))
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(
            stage_lock._load, warn=True, notices=True, view=disk.DISK, published=None
        ),
    )


def _helper_error_w28a(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    stages = path.with_suffix(".w28aerr")
    stage_lock = lock.StageLock("p/s", stages)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text(": [\n")
    return _helper_error(
        functools.partial(
            _helper_with_safeloader,
            functools.partial(
                stage_lock._load, warn=True, notices=True, view=disk.DISK, published=None
            ),
        ),
        (None, None, ""),
    )


def _helper_run_w28b(lock_path: pathlib.Path) -> object:
    info = lock_path.stat()
    identity = (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns)
    with _helper_safeloader():
        name = lock_path.name.removesuffix(".lock")
        return lock._LockFile(lock_path.parent, name, identity, disk.DISK, None).committed()


def _helper_prepare_w28b(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w28b.lock")
    target.write_text(_helper_storage_yaml(550))
    return functools.partial(_helper_run_w28b, target)


def _helper_error_w28b(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w28berr.lock")
    target.write_text(": [\n")
    return _helper_error(functools.partial(_helper_run_w28b, target), (None, None, ""))


def _helper_prepare_w28c(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w28c.lock")
    target.write_text(_helper_storage_yaml(550))
    return functools.partial(
        _helper_with_safeloader, functools.partial(run_cache._unreadable_lock, target)
    )


def _helper_check_yaml_detail(outcome: _Outcome) -> None:
    assert outcome[0] is None and isinstance(outcome[1], str)
    assert "does not parse as YAML:" in outcome[1]


def _helper_error_w28c(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w28cerr.lock")
    target.write_text(": [\n")
    return (
        functools.partial(
            _helper_with_safeloader, functools.partial(run_cache._unreadable_lock, target)
        ),
        _helper_check_yaml_detail,
    )


def _helper_storage_lock_data(param_value: object) -> StorageLockData:
    return StorageLockData(
        schema_version=lock.SCHEMA_VERSION,
        code_manifest={"self:s": "h"},
        params={"x": param_value},
        deps=[],
        outs=[],
    )


def _helper_prepare_w29(path: pathlib.Path) -> _Call:
    stages = path.with_suffix(".w29")
    stage_lock = lock.StageLock("p/s", stages)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    nested: object = 0
    for _ in range(350):
        nested = [nested]
    data_obj = _helper_storage_lock_data(nested)
    return functools.partial(stage_lock._write_instance_of, stage_lock.path, data_obj, "p/tpl")


def _helper_error_w29(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    stages = path.with_suffix(".w29err")
    stage_lock = lock.StageLock("p/s", stages)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    data_obj = _helper_storage_lock_data(object())
    return _helper_error(
        functools.partial(stage_lock._write_instance_of, stage_lock.path, data_obj, "p/tpl"),
        (None, None, ""),
    )


def _helper_prepare_w30a(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w30a.pvt")
    target.write_text(_helper_storage_yaml(550))
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(track._load_pvt, target, disk.DISK, None),
    )


def _helper_error_w30a(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w30aerr.pvt")
    target.write_text(": [\n")
    return _helper_error(
        functools.partial(
            _helper_with_safeloader,
            functools.partial(track._load_pvt, target, disk.DISK, None),
        ),
        (None, None, ""),
    )


def _helper_prepare_w30b(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w30b.pvt")
    target.write_text(_helper_storage_yaml(550))
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(
            track.refuse_unreadable_pvt_files,
            [(target, "YAML is nested too deep")],
            {},
            path.parent,
            view=disk.DISK,
            published=cache.Published(path.parent),
        ),
    )


def _helper_check_validation_error(outcome: _Outcome) -> None:
    assert outcome[0] is exceptions.ValidationError, "Unreadable .pvt must raise ValidationError"


def _helper_error_w30b(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w30berr.pvt")
    target.write_text(": [\n")
    return (
        functools.partial(
            _helper_with_safeloader,
            functools.partial(
                track.refuse_unreadable_pvt_files,
                [(target, "invalid or unreadable tracking data")],
                {},
                path.parent,
                view=disk.DISK,
                published=cache.Published(path.parent),
            ),
        ),
        _helper_check_validation_error,
    )


def _helper_prepare_w31a(_path: pathlib.Path) -> _Call:
    content = _helper_storage_yaml(550).encode()
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(
            restore._parse_lock_data_from_bytes,
            content,
            rel_path=".pivot/stages/p/s.lock",
            rev="HEAD",
            commit="c0ffee",
        ),
    )


def _helper_error_w31a(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            _helper_with_safeloader,
            functools.partial(
                restore._parse_lock_data_from_bytes,
                b": [\n",
                rel_path=".pivot/stages/p/s.lock",
                rev="HEAD",
                commit="c0ffee",
            ),
        ),
        (None, None, ""),
    )


def _helper_prepare_w31b(_path: pathlib.Path) -> _Call:
    content = _helper_storage_yaml(550).encode()
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(restore._parse_pvt_data_from_bytes, content),
    )


def _helper_error_w31b(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            _helper_with_safeloader,
            functools.partial(restore._parse_pvt_data_from_bytes, b": [\n"),
        ),
        (None, None, ""),
    )


def _helper_prepare_w32a(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w32a.lock")
    target.write_text(_helper_storage_yaml(550))
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(gc._lock_keys, target, gc._Listings(path.parent)),
    )


def _helper_error_w32a(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w32aerr.lock")
    target.write_text(": [\n")
    return (
        functools.partial(
            _helper_with_safeloader,
            functools.partial(gc._lock_keys, target, gc._Listings(path.parent)),
        ),
        _helper_check_uninterpretable,
    )


def _helper_not_stage_member(_path: pathlib.Path, _data: track.PvtData | None) -> bool:
    return False


def _helper_prepare_w32b(path: pathlib.Path) -> _Call:
    target = path.with_suffix(".w32b.pvt")
    target.write_text(_helper_storage_yaml(550))
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(gc._pvt_keys, target, path.parent, _helper_not_stage_member),
    )


def _helper_error_w32b(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    target = path.with_suffix(".w32berr.pvt")
    target.write_text(": [\n")
    return (
        functools.partial(
            _helper_with_safeloader,
            functools.partial(gc._pvt_keys, target, path.parent, _helper_not_stage_member),
        ),
        _helper_check_uninterpretable,
    )


def _helper_prepare_w33(path: pathlib.Path) -> _Call:
    state_dir = path.with_suffix(".w33")
    stage_lock = lock.StageLock("p/s", lock.get_stages_dir(state_dir))
    stage_lock.write(LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={}))
    stage_lock.path.write_text(
        stage_lock.path.read_text().replace("params: {}\n", _helper_storage_anchors(10005))
    )
    return functools.partial(run_cache.stage_row, "p/s", [], [], state_dir, state_dir / "cache")


def _helper_error_w33(path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    state_dir = path.with_suffix(".w33err")
    stage_lock = lock.StageLock("p/s", lock.get_stages_dir(state_dir))
    stage_lock.write(LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={}))
    mocker.patch.object(
        run_history, "stage_run_key", autospec=True, side_effect=TypeError("bad param")
    )
    return _helper_error(
        functools.partial(run_cache.stage_row, "p/s", [], [], state_dir, state_dir / "cache"),
        (TypeError, None, "bad param"),
    )


class _HelperBoomEq:
    @typing.override
    def __ne__(self, _other: object) -> bool:
        raise RuntimeError("boom-eq")


class _HelperBoomStr:
    @typing.override
    def __str__(self) -> str:
        raise RuntimeError("boom-str")


def _helper_explanation(value: object) -> StageExplanation:
    return StageExplanation(
        stage_name="p/s",
        will_run=True,
        is_forced=False,
        reason="Params changed",
        code_changes=[],
        param_changes=[
            ParamChange(
                key="a_deep",
                old_value=value,
                new_value=None,
                change_type=ChangeType.REMOVED,
            )
        ],
        dep_changes=[],
        upstream_stale=[],
    )


def _helper_diff_result(value: object) -> DataDiffResult:
    return DataDiffResult(
        path="data/p/deep.json",
        change_type=ChangeType.MODIFIED,
        old_rows=1,
        new_rows=1,
        old_cols=["val"],
        new_cols=["val"],
        schema_changes=[],
        row_changes=[
            RowChange(
                key=0,
                change_type=ChangeType.MODIFIED,
                old_values={"val": value},
                new_values={"val": 1},
            )
        ],
        reorder_only=False,
        truncated=False,
        summary_only=False,
    )


def _helper_prepare_w09_wire_text(_path: pathlib.Path) -> _Call:
    return functools.partial(rpc_wire.wire_text, _helper_deep_list(1000))


def _helper_error_w09_wire_text(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(rpc_wire.wire_text, object()),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_prepare_w09_held_events(_path: pathlib.Path) -> _Call:
    event = engine_types.StageStarted(
        type="stage_started",
        seq=1,
        stage="p/s",
        index=1,
        total=1,
        run_id="run",
        explanation=_helper_explanation(_helper_deep_list(1000)),
    )
    return functools.partial(rpc_wire.held_events, [(1, event)], rpc_wire.MAX_REPLY_SIZE)


def _helper_error_w09_held_events(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    bad_event = cast("Any", {"type": "stage_started", "bad": object()})
    return _helper_error(
        functools.partial(rpc_wire.held_events, [(1, bad_event)], rpc_wire.MAX_REPLY_SIZE),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_prepare_w10_display_to_json(_path: pathlib.Path) -> _Call:
    return functools.partial(display.to_json, _helper_deep_list(1000), source="Metric file m.yaml")


def _helper_error_w10_display_to_json(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(display.to_json, object(), source="Metric file m.yaml"),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_prepare_w10b_status_explain_json(_path: pathlib.Path) -> _Call:
    return functools.partial(
        cli_status._output_explain_json,
        [_helper_explanation(_helper_deep_list(1000))],
        [],
        [],
        [],
        None,
        None,
        [],
        True,
        False,
        False,
    )


def _helper_error_w10b_status_explain_json(
    _path: pathlib.Path, _mocker: MockerFixture
) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            cli_status._output_explain_json,
            [_helper_explanation(object())],
            [],
            [],
            [],
            None,
            None,
            [],
            True,
            False,
            False,
        ),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_same_param(recorded: object) -> bool:
    return not lock_record.param_changes({"x": recorded}, {"x": 1})


def _helper_prepare_w10c_lock_record_params(_path: pathlib.Path) -> _Call:
    return functools.partial(_helper_same_param, _helper_deep_list(10005))


def _helper_error_w10c_lock_record_params(
    _path: pathlib.Path, _mocker: MockerFixture
) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_same_param, object()),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_metric_yaml(depth: int) -> str:
    lines = ["_a0: &a0 {x: 1}\n"]
    lines.extend(f"_a{i}: &a{i} {{x: *a{i - 1}}}\n" for i in range(1, depth))
    lines.append(f"top: *a{depth - 1}\n")
    return "".join(lines)


def _helper_prepare_w11_metrics_parse_file(path: pathlib.Path) -> _Call:
    metric_path = path.with_suffix(".yaml")
    metric_path.write_text(_helper_metric_yaml(1000))
    return functools.partial(metrics.parse_metric_file, metric_path)


def _helper_error_w11_metrics_parse_file(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    metric_path = path.with_suffix(".json")
    metric_path.write_text("{")
    return _helper_error(
        functools.partial(metrics.parse_metric_file, metric_path),
        (
            metrics.MetricsError,
            None,
            f"Failed to parse {metric_path}: Expecting property name enclosed in double quotes: "
            + "line 1 column 2 (char 1)",
        ),
    )


def _helper_prepare_w11_metrics_parse_content(_path: pathlib.Path) -> _Call:
    return functools.partial(metrics.parse_metric_content, _helper_metric_yaml(1000), "m.yaml")


def _helper_error_w11_metrics_parse_content(
    _path: pathlib.Path, _mocker: MockerFixture
) -> _ErrorCase:
    return _helper_error(
        functools.partial(metrics.parse_metric_content, "{", "m.json"),
        (
            metrics.MetricsError,
            None,
            "Failed to parse m.json: Expecting property name enclosed in double quotes: "
            + "line 1 column 2 (char 1)",
        ),
    )


def _helper_prepare_w11_metrics_diff(_path: pathlib.Path) -> _Call:
    return functools.partial(
        metrics.diff_metrics,
        {"m.yaml": {"top": _helper_deep_list(10005, 1)}},
        {"m.yaml": {"top": _helper_deep_list(10005, 2)}},
    )


def _helper_error_w11_metrics_diff(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            metrics.diff_metrics,
            {"m.yaml": {"top": cast("Any", _HelperBoomEq())}},
            {"m.yaml": {"top": 1}},
        ),
        (RuntimeError, None, "boom-eq"),
    )


def _helper_prepare_w11_metrics_format(_path: pathlib.Path) -> _Call:
    return functools.partial(
        metrics.format_metrics_table,
        {"m.yaml": {"top": _helper_deep_list(1000)}},
        OutputFormat.JSON,
        5,
    )


def _helper_error_w11_metrics_format(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            metrics.format_metrics_table,
            {"m.yaml": {"top": cast("Any", object())}},
            OutputFormat.JSON,
            5,
        ),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_prepare_w11_metrics_format_diff(_path: pathlib.Path) -> _Call:
    diff = metrics.MetricDiff(
        path="m.yaml",
        key="top",
        old=None,
        new=_helper_deep_list(15000),
        change_type=ChangeType.ADDED,
    )
    return functools.partial(metrics.format_diff_table, [diff], OutputFormat.JSON, 5)


def _helper_check_w11_format_diff(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (metrics.MetricsError, None, "Metric file m.yaml is nested too deep to format")
    assert outcome == expected, f"Deep metric diff formatting refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w11_metrics_format_diff(
    _path: pathlib.Path, _mocker: MockerFixture
) -> _ErrorCase:
    diff = metrics.MetricDiff(
        path="m.yaml",
        key="top",
        old=None,
        new=cast("Any", object()),
        change_type=ChangeType.ADDED,
    )
    return _helper_error(
        functools.partial(metrics.format_diff_table, [diff], OutputFormat.JSON, 5),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_prepare_w12_data_read_jsonl(path: pathlib.Path) -> _Call:
    jsonl_path = path.with_suffix(".jsonl")
    jsonl_path.write_text('{"val":' + "[" * 15000 + "1" + "]" * 15000 + "}\n")
    return functools.partial(data.load_dataframe, jsonl_path, DataFileFormat.JSONL)


def _helper_error_w12_data_read_jsonl(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    jsonl_path = path.with_suffix(".jsonl")
    jsonl_path.write_text("{\n")
    return _helper_error(
        functools.partial(data.load_dataframe, jsonl_path, DataFileFormat.JSONL),
        (
            ValueError,
            None,
            f"Invalid JSON at {jsonl_path}:1: Expecting property name enclosed in double quotes: "
            + "line 2 column 1 (char 2)",
        ),
    )


def _helper_prepare_w12_data_diff_files(path: pathlib.Path) -> _Call:
    old = path.with_name(path.stem + "-old.json")
    new = path.with_name(path.stem + "-new.json")
    old.write_text('[{"id":1,"val":' + "[" * 500 + "1" + "]" * 500 + "}]")
    new.write_text('[{"id":1,"val":' + "[" * 500 + "2" + "]" * 500 + "}]")
    return functools.partial(
        data.diff_data_files,
        old,
        new,
        "data/p/make_data.json",
        data_format=DataFileFormat.JSON,
        change_type=ChangeType.MODIFIED,
    )


def _helper_error_w12_data_diff_files(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    old = path.with_name(path.stem + "-dup-old.json")
    new = path.with_name(path.stem + "-dup-new.json")
    old.write_text('[{"id":1,"val":1},{"id":1,"val":2}]')
    new.write_text('[{"id":1,"val":3}]')
    return _helper_error(
        functools.partial(
            data.diff_data_files,
            old,
            new,
            "data/p/make_data.json",
            data_format=DataFileFormat.JSON,
            change_type=ChangeType.MODIFIED,
            key_columns=["id"],
        ),
        (
            data.DataError,
            None,
            "Duplicate key [1] in old file at rows 0 and 1. "
            + "Key columns must be unique for key-based diff.",
        ),
    )


def _helper_prepare_w12_data_format_diff_table(_path: pathlib.Path) -> _Call:
    return functools.partial(
        data.format_diff_table,
        [_helper_diff_result(_helper_deep_list(1000))],
        OutputFormat.JSON,
    )


def _helper_error_w12_data_format_diff_table(
    _path: pathlib.Path, _mocker: MockerFixture
) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            data.format_diff_table,
            [_helper_diff_result(object())],
            OutputFormat.JSON,
        ),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


def _helper_prepare_w12b_parse_lock_contents(_path: pathlib.Path) -> _Call:
    content = ("".join("  " * i + "x:\n" for i in range(550)) + "  " * 550 + "1\n").encode()
    return functools.partial(
        _helper_with_safeloader,
        functools.partial(
            show_common._parse_lock_contents,
            ["p/s"],
            {".pivot/stages/p/s.lock": content},
            ".pivot/stages",
            "0" * 40,
        ),
    )


def _helper_error_w12b_parse_lock_contents(
    _path: pathlib.Path, _mocker: MockerFixture
) -> _ErrorCase:
    return _helper_error(
        functools.partial(
            _helper_with_safeloader,
            functools.partial(
                show_common._parse_lock_contents,
                ["p/s"],
                {".pivot/stages/p/s.lock": b"{"},
                ".pivot/stages",
                "0" * 40,
            ),
        ),
        (None, {"p/s": None}, ""),
    )


def _helper_run_console_explain(explanation: StageExplanation) -> None:
    cli_console.Console(stream=io.StringIO(), color=False).explain_stage(explanation)


def _helper_prepare_w34_console_print_changes(_path: pathlib.Path) -> _Call:
    return functools.partial(
        _helper_run_console_explain, _helper_explanation(_helper_deep_list(10005))
    )


def _helper_error_w34_console_print_changes(
    _path: pathlib.Path, _mocker: MockerFixture
) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_run_console_explain, _helper_explanation(_HelperBoomStr())),
        (RuntimeError, None, "boom-str"),
    )


class _HelperW06Validator:
    def __get_pydantic_core_schema__(
        self, _source: object, handler: pydantic.GetCoreSchemaHandler
    ) -> Any:
        return handler(int)


def _helper_prepare_w06(_path: pathlib.Path) -> _Call:
    make_alias: Any = typing.TypeAliasType
    make_annotated: Any = typing.Annotated
    annotation: Any = pydantic.SecretStr
    for index in range(1100):
        annotation = make_alias(f"W06Alias{index}", annotation)
    field_type: Any = make_annotated[annotation, _HelperW06Validator()]
    model = pydantic.create_model("W06Params", data=(field_type, 1))
    try:
        model.model_validate({"data": "bad-secret"})
    except pydantic.ValidationError as exc:
        return functools.partial(parameters.describe_validation_error, model, exc, stage_name="p/s")
    raise AssertionError("Validation must fail")


def _helper_error_w06(_path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    model = pydantic.create_model("W06Simple", data=(int, 1))
    try:
        model.model_validate({"data": "bad"})
    except pydantic.ValidationError as exc:
        mocker.patch.object(
            parameters, "_holds_secret", autospec=True, side_effect=RuntimeError("boom")
        )
        return _helper_error(
            functools.partial(parameters.describe_validation_error, model, exc, stage_name="p/s"),
            (RuntimeError, None, "boom"),
        )
    raise AssertionError("Validation must fail")


class _HelperBrokenRepr:
    @typing.override
    def __repr__(self) -> str:
        raise RuntimeError("boom")


def _helper_describe_invalid_value(value: object) -> _Call:
    model = pydantic.create_model("W06ValueParams", data=(int, 1))
    try:
        model.model_validate({"data": value})
    except pydantic.ValidationError as exc:
        return functools.partial(parameters.describe_validation_error, model, exc, stage_name="p/s")
    raise AssertionError("Validation must fail")


def _helper_prepare_w06_value(_path: pathlib.Path) -> _Call:
    return _helper_describe_invalid_value(_helper_deep_list(15000))


def _helper_error_w06_value(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        _helper_describe_invalid_value(_HelperBrokenRepr()), (RuntimeError, None, "boom")
    )


def _helper_prepare_w13_compare(_path: pathlib.Path) -> _Call:
    deep = _helper_deep_list(1100)
    return functools.partial(show_params.diff_params, {"p/s": {"data": deep}}, {"p/s": {"data": 1}})


def _helper_error_w13_compare(_path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    mocker.patch.object(
        show_params, "_values_equal", autospec=True, side_effect=RuntimeError("boom")
    )
    return _helper_error(
        functools.partial(show_params.diff_params, {"p/s": {"data": 1}}, {"p/s": {"data": 2}}),
        (RuntimeError, None, "boom"),
    )


def _helper_prepare_w13_format(_path: pathlib.Path) -> _Call:
    deep = _helper_deep_list(1100)
    return functools.partial(
        show_params.format_params_table, {"p/s": {"data": deep}}, OutputFormat.JSON
    )


def _helper_error_w13_format(_path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    mocker.patch.object(
        show_params, "_apply_precision", autospec=True, side_effect=RuntimeError("boom")
    )
    return _helper_error(
        functools.partial(show_params.format_params_table, {"p/s": {"data": 1}}, OutputFormat.JSON),
        (RuntimeError, None, "boom"),
    )


def _helper_prepare_w14_hints(_path: pathlib.Path) -> _Call:
    hint: Any = int
    for _ in range(1100):
        hint = list[hint]
    ns = {"Hint": hint}
    func = types.FunctionType(_helper_annotation_target.__code__, ns)
    func.__annotations__ = {"return": "Hint"}
    return functools.partial(compose._analyze_return_type, func, "p/s")


def _helper_error_w14_hints(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    func = types.FunctionType(_helper_annotation_target.__code__, {})
    func.__annotations__ = {"return": "MissingTypeName"}
    return _helper_error(
        functools.partial(compose._analyze_return_type, func, "p/s"),
        (NameError, None, "name 'MissingTypeName' is not defined"),
    )


def _helper_prepare_w14_output(_path: pathlib.Path) -> _Call:
    make_td: Any = TypedDict
    hint: Any = str
    for index in range(1100):
        hint = make_td(f"W14Td{index}", {"x": hint})
    func = types.FunctionType(_helper_annotation_target.__code__, {})
    func.__annotations__ = {"return": hint}
    return functools.partial(compose._analyze_return_type, func, "p/s")


def _helper_error_w14_output(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    make_td: Any = TypedDict
    reserved = make_td("W14Reserved", {compose.SINGLE_OUTPUT_KEY: str})
    func = types.FunctionType(_helper_annotation_target.__code__, {})
    func.__annotations__ = {"return": reserved}
    return _helper_error(
        functools.partial(compose._analyze_return_type, func, "p/s"),
        (
            ValueError,
            None,
            f"TypedDict field name {compose.SINGLE_OUTPUT_KEY!r} is reserved by Pivot. "
            + "Rename the field in W14Reserved.",
        ),
    )


def _helper_copy_included(value: object) -> object:
    with compose._refusing_deep_include("parent", "stage", "child/s", "child"):
        return copy.deepcopy(value)


def _helper_prepare_w15(_path: pathlib.Path) -> _Call:
    return functools.partial(_helper_copy_included, _helper_deep_list(520))


def _helper_error_w15(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_copy_included, threading.Lock()),
        (TypeError, None, "cannot pickle '_thread.lock' object"),
    )


class _HelperW15bParams(stage_def.StageParams):
    data: Any = None


def _helper_w15b_template(path: pathlib.Path, value: Any) -> registry.MapTemplate:
    info = registry.RegistryStageInfo(
        func=_helper_annotation_target,
        name="p/cut",
        deps={},
        outs=[],
        incremental_inputs={},
        params=_HelperW15bParams(data=value),
        resources={},
        variant=None,
        signature=None,
        fingerprint=None,
        params_arg_name=None,
        state_dir=path.parent,
        collection_params={},
        no_fingerprint=True,
        code_deps=[],
        input_paths={},
        unsafe_fingerprint=False,
    )
    return registry.MapTemplate(
        info=info,
        source=pivot_types.ArtifactIdentity("p/plan", None),
        mapped_deps={},
    )


def _helper_prepare_w15b(path: pathlib.Path) -> _Call:
    template = _helper_w15b_template(path, _helper_deep_list(520))
    return functools.partial(registry.instantiate, template, "a", "a.txt")


def _helper_error_w15b(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    template = _helper_w15b_template(path, threading.Lock())
    return _helper_error(
        functools.partial(registry.instantiate, template, "a", "a.txt"),
        (TypeError, None, "cannot pickle '_thread.lock' object"),
    )


class _HelperBadSecretStr:
    @typing.override
    def __str__(self) -> str:
        raise RuntimeError("boom")


class _HelperW36Params(pydantic.BaseModel):
    data: pydantic.Secret[Any]


def _helper_prepare_w36(_path: pathlib.Path) -> _Call:
    params = _HelperW36Params(data=pydantic.Secret(_helper_deep_list(10005)))
    return functools.partial(parameters.encode_params, params, stage_name="p/s")


def _helper_check_w36(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PipelineConfigError,
        None,
        "Secret parameter for stage 'p/s' is nested too deep to hash",
    )
    assert outcome == expected, f"Deep secret hashing refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w36(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    params = _HelperW36Params(data=pydantic.Secret(_HelperBadSecretStr()))
    return _helper_error(
        functools.partial(parameters.encode_params, params, stage_name="p/s"),
        (RuntimeError, None, "boom"),
    )


def _helper_load_params_yaml(path: pathlib.Path) -> object:
    with compose.Pipeline("p", root=path.parent) as pipeline:
        pass
    return parameters.load_params_yaml(pipeline, path, foresee=None)


def _helper_prepare_w27(path: pathlib.Path) -> _Call:
    yaml_path = path.with_name("params_w27.yaml")
    yaml_path.write_text("".join("  " * index + "x:\n" for index in range(550)))
    return functools.partial(
        _helper_with_safeloader, functools.partial(_helper_load_params_yaml, yaml_path)
    )


def _helper_check_error_w27(yaml_path: pathlib.Path, outcome: _Outcome) -> None:
    assert outcome[0] is exceptions.ParamsError
    assert outcome[2].startswith(f"Failed to parse {yaml_path}: ")
    assert "nested too deep" not in outcome[2]


def _helper_error_w27(path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    yaml_path = path.with_name("bad_w27.yaml")
    yaml_path.write_text(": [unclosed\n")
    return (
        functools.partial(
            _helper_with_safeloader, functools.partial(_helper_load_params_yaml, yaml_path)
        ),
        functools.partial(_helper_check_error_w27, yaml_path),
    )


def _helper_deep_list_hint(depth: int) -> Any:
    hint: Any = int
    for _ in range(depth):
        hint = list[hint]
    return hint


def _helper_w02_call(annotation: object) -> object:
    function = types.FunctionType(_helper_annotation_target.__code__, globals())
    function.__annotations__ = {"x": annotation, "return": int}
    return fingerprint._complete_hint_parts(function)


def _helper_prepare_w02(_path: pathlib.Path) -> _Call:
    return functools.partial(_helper_w02_call, _helper_deep_list_hint(1100))


def _helper_check_w02(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        fingerprint._DeepInputRefusal,
        None,
        "Type hint on '_helper_annotation_target' is nested too deep to fingerprint",
    )
    assert outcome == expected, f"Deep hint refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w02(_path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    mocker.patch.object(typing, "get_origin", side_effect=RuntimeError("w02 boom"))
    return _helper_error(
        functools.partial(_helper_w02_call, list[int]),
        (RuntimeError, None, "w02 boom"),
    )


def _helper_model_chain(depth: int) -> type[pydantic.BaseModel]:
    model: type[pydantic.BaseModel] = pydantic.create_model("W03Level0", value=(int, ...))
    for index in range(1, depth):
        model = pydantic.create_model(f"W03Level{index}", value=(model, ...))
    return model


def _helper_cyclic_model() -> type[pydantic.BaseModel]:
    cycle = list[object]()
    cycle.append(cycle)
    extra = cast("dict[str, Any]", {"loop": cycle})
    return pydantic.create_model("W03Cycle", value=(int, pydantic.Field(json_schema_extra=extra)))


def _helper_schema_parts(model: type[pydantic.BaseModel]) -> object:
    return fingerprint._schema_hash(cast("Any", model))


def _helper_prepare_w03(_path: pathlib.Path) -> _Call:
    return functools.partial(_helper_schema_parts, _helper_model_chain(100))


def _helper_check_w03(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        fingerprint._DeepInputRefusal,
        None,
        "Schema of 'W03Level99' is nested too deep to fingerprint",
    )
    assert outcome == expected, f"Deep schema refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w03(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_schema_parts, _helper_cyclic_model()),
        (ValueError, None, "Circular reference detected (id repeated)"),
    )


class _HelperW03SerializedSchema(pydantic.BaseModel):
    value: int

    @classmethod
    @typing.override
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"extra": _helper_deep_list(15000)}


class _HelperW03InvalidSchema(_HelperW03SerializedSchema):
    @classmethod
    @typing.override
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"extra": object()}


def _helper_prepare_w03_serialized(_path: pathlib.Path) -> _Call:
    return functools.partial(_helper_schema_parts, _HelperW03SerializedSchema)


def _helper_check_w03_serialized(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        fingerprint._DeepInputRefusal,
        None,
        "Schema of '_HelperW03SerializedSchema' is nested too deep to fingerprint",
    )
    assert outcome == expected, f"Deep schema payload refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w03_serialized(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_schema_parts, _HelperW03InvalidSchema),
        (TypeError, None, "Object of type object is not JSON serializable"),
    )


class _W04DeepModel(pydantic.BaseModel):
    value: int


_W04DeepModel.model_fields["value"].annotation = _helper_deep_list_hint(1100)


class _W04SimpleModel(pydantic.BaseModel):
    value: list[int]


def _helper_prepare_w04(_path: pathlib.Path) -> _Call:
    return functools.partial(fingerprint._complete_field_classes, _W04DeepModel)


def _helper_check_w04(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        fingerprint._DeepInputRefusal,
        None,
        "Field annotations on '_W04DeepModel' are nested too deep to fingerprint",
    )
    assert outcome == expected, f"Deep field-annotation refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w04(_path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    mocker.patch.object(typing, "get_origin", side_effect=RuntimeError("w04 boom"))
    return _helper_error(
        functools.partial(fingerprint._complete_field_classes, _W04SimpleModel),
        (RuntimeError, None, "w04 boom"),
    )


def _helper_load_w05_target(path: pathlib.Path, terms: int) -> Callable[..., Any]:
    source_path = path.with_suffix(".py")
    expr = " + ".join(["value"] * terms)
    source_path.write_text(f"def target() -> int:\n    value = 1\n    return {expr}\n")
    mod_name = f"w05_{source_path.stem}"
    loader = discovery._ProjectSourceLoader(mod_name, str(source_path))
    spec = importlib.util.spec_from_file_location(mod_name, source_path, loader=loader)
    assert spec is not None and spec.loader is not None, f"Could not load {source_path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast("Callable[..., Any]", vars(module)["target"])


def _helper_prepare_w05(path: pathlib.Path) -> _Call:
    return functools.partial(
        fingerprint._compute_function_hash, _helper_load_w05_target(path, 1100)
    )


def _helper_check_w05(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        fingerprint._DeepInputRefusal,
        None,
        "Source of 'target' is nested too deep to fingerprint",
    )
    assert outcome == expected, f"Deep source refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w05(path: pathlib.Path, mocker: MockerFixture) -> _ErrorCase:
    target = _helper_load_w05_target(path, 2)
    mocker.patch.object(ast, "dump", side_effect=RuntimeError("w05 boom"))
    return _helper_error(
        functools.partial(fingerprint._compute_function_hash, target),
        (RuntimeError, None, "w05 boom"),
    )


def _helper_prepare_w35a(_path: pathlib.Path) -> _Call:
    raw = b'{"x":' + b"[" * 15000 + b"0" + b"]" * 15000 + b"}"
    return functools.partial(fingerprint._manifest_row, raw)


def _helper_check_w35a(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, None, ""), f"Deep sm: row must decode to None: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w35a(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(functools.partial(fingerprint._manifest_row, b"{bad"), (None, None, ""))


def _helper_prepare_w35b(_path: pathlib.Path) -> _Call:
    raw = b"[" * 15000 + b"0" + b"]" * 15000
    return functools.partial(fingerprint._manifest_references_paths, raw, {"helpers.py"})


def _helper_check_w35b(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, False, ""), f"Deep sm: scan must return False: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w35b(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(fingerprint._manifest_references_paths, b"{bad", {"helpers.py"}),
        (None, False, ""),
    )


def _helper_send_stage_task(value: object) -> None:
    item = loky.process_executor._CallItem(0, core.StageCall(), ("p/s", value, None, None), {})
    core.Pickler(io.BytesIO()).dump(item)


def _helper_prepare_w37(_path: pathlib.Path) -> _Call:
    return functools.partial(_helper_send_stage_task, _helper_deep_list(10005, "private-leaf"))


def _helper_check_w37(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.UnsendableValueError,
        None,
        "Pivot cannot send a value the stage carries to the worker: it is nested too deep to pickle",
    )
    assert outcome == expected, f"Deep stage task must keep its sending refusal: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_error_w37(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    return _helper_error(
        functools.partial(_helper_send_stage_task, threading.Lock()),
        (TypeError, None, "cannot pickle '_thread.lock' object"),
    )


def _helper_check_w06(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PipelineConfigError,
        None,
        "Stage 'p/s': parameter 'data' has an annotation nested too deep",
    )
    assert outcome == expected, f"Deep secret annotation refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w06_value(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PipelineConfigError,
        None,
        "Stage 'p/s': parameter 'data' has a value nested too deep",
    )
    assert outcome == expected, f"Deep invalid value refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w09_wire_text(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (rpc_wire.WireNestingError, None, "RPC reply is nested too deep to encode")
    assert outcome == expected, f"Deep RPC reply refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w09_held_events(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        rpc_wire.WireNestingError,
        None,
        "RPC 'events_since' reply is nested too deep to encode",
    )
    assert outcome == expected, f"Deep held-events refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w10(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PivotError,
        None,
        "Metric file m.yaml is nested too deep to encode as JSON",
    )
    assert outcome == expected, f"Deep metric encoding refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w10b(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PivotError,
        None,
        "Parameter 'a_deep' of stage 'p/s' is nested too deep to encode as JSON",
    )
    assert outcome == expected, f"Deep explanation encoding refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w10c(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, False, ""), f"Deep params must compare unequal: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w11_parse_file(outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        metrics.MetricsError,
        None,
        f"Metric file {path.with_suffix('.yaml')} is nested too deep to parse",
    )
    assert outcome == expected, f"Deep metric file parsing refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w11_parse_content(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (metrics.MetricsError, None, "Metric file m.yaml is nested too deep to parse")
    assert outcome == expected, f"Deep metric content parsing refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w11_diff(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (metrics.MetricsError, None, "Metric file m.yaml is nested too deep to compare")
    assert outcome == expected, f"Deep metric comparison refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w12_read_jsonl(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome[0] is RecursionError, (
        f"Deep JSONL load must propagate RecursionError, got {outcome!r}"
    )
    assert outcome[1] is None, f"Deep JSONL load must not return a frame: {outcome!r}"
    assert "maximum recursion depth exceeded" in outcome[2], (
        f"Deep JSONL RecursionError message changed: {outcome!r}"
    )


def _helper_check_w12_diff(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        data.DataError,
        None,
        "Data file data/p/make_data.json is nested too deep to compare",
    )
    assert outcome == expected, f"Deep data comparison refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w12_format(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (data.DataError, None, "Data file data/p/deep.json is nested too deep to format")
    assert outcome == expected, f"Deep data formatting refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w12b(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, {"p/s": None}, ""), (
        f"Deep historical lock must be skipped: {outcome!r}"
    )
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w13_compare(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PivotError,
        None,
        "Parameter 'data' of stage 'p/s' is nested too deep to compare",
    )
    assert outcome == expected, f"Deep parameter comparison refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w13_format(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PivotError,
        None,
        "Parameter 'data' of stage 'p/s' is nested too deep to format",
    )
    assert outcome == expected, f"Deep parameter formatting refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w14_hints(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.StageDefinitionError,
        None,
        "Stage 'p/s': type annotations are nested too deep",
    )
    assert outcome == expected, f"Deep stage annotation refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w14_output(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.StageDefinitionError,
        None,
        "Stage 'p/s': output type annotation is nested too deep",
    )
    assert outcome == expected, f"Deep output annotation refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w15(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PipelineConfigError,
        None,
        "Pipeline 'parent' cannot include stage 'child/s' from 'child': metadata is nested too deep",
    )
    assert outcome == expected, f"Deep include refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w15b(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        registry.InstanceParametersTooDeepError,
        None,
        "Mapped stage 'p/cut' parameters are nested too deep to copy",
    )
    assert outcome == expected, f"Deep mapped-stage refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w17(outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        exceptions.CacheError,
        None,
        f"Directory '{path.with_suffix('.w17')}' is nested too deep to scan",
    )
    assert outcome == expected, f"Deep artifact walk refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w18(outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        exceptions.CacheError,
        None,
        f"Directory '{path.with_suffix('.w18')}' is nested too deep to scan",
    )
    assert outcome == expected, f"Deep directory scan refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w19(outcome: _Outcome, _path: pathlib.Path) -> None:
    rel_path = "a/" * 1200 + "leaf.txt"
    expected = (
        exceptions.PivotError,
        None,
        f"Git path '{rel_path}' is nested too deep to read",
    )
    assert outcome == expected, f"Deep git path refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w21(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, None, ""), f"Deep naming entry must be skipped: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w22(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (ValueError, None, "JSON is nested too deep to parse")
    assert outcome == expected, f"Deep GC entry refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w23(outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        gc._UninterpretableRecordError,
        None,
        f"cannot fully read the run-cache row {path.with_suffix('.w23') / 'state.lmdb'} p/s:h: "
        + "it is nested too deep to parse as JSON",
    )
    assert outcome == expected, f"Deep GC run-cache row refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w24(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (ValueError, None, "run-cache entry is nested too deep to parse")
    assert outcome == expected, f"Deep run-cache entry refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w27(outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        exceptions.ParamsError,
        None,
        f"Failed to parse {path.with_name('params_w27.yaml')}: YAML is nested too deep",
    )
    assert outcome == expected, f"Deep parameter YAML refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w28a(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, None, ""), f"Deep stage lock must remain a cache miss: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w28b(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, None, ""), f"Deep committed lock must remain a cache miss: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w28c(outcome: _Outcome, path: pathlib.Path) -> None:
    detail = (
        f"the lock {path.with_suffix('.w28c.lock')} does not parse as YAML: YAML is nested too deep"
    )
    assert outcome == (None, detail, ""), f"Deep lock must keep its unreadable detail: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])
    deep_input_support.assert_no_generic_report(detail)


def _helper_check_w29(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, None, ""), f"Deep instance metadata must be skipped: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w30a(outcome: _Outcome, _path: pathlib.Path) -> None:
    detail = "YAML is nested too deep"
    assert outcome == (None, detail, ""), f"Deep .pvt must keep its unreadable detail: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])
    deep_input_support.assert_no_generic_report(detail)


def _helper_check_w30b(outcome: _Outcome, path: pathlib.Path) -> None:
    target = path.with_suffix(".w30b.pvt")
    expected = (
        exceptions.ValidationError,
        None,
        f"Cannot read .pvt file {target}: YAML is nested too deep; "
        + "restore the sidecar from version control or run "
        + f"`pivot track --force {target.with_suffix('')}` to repair it",
    )
    assert outcome == expected, f"Deep .pvt repair refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w31a(outcome: _Outcome, _path: pathlib.Path) -> None:
    assert outcome == (None, None, ""), f"Deep historical lock must be skipped: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w31b(outcome: _Outcome, _path: pathlib.Path) -> None:
    detail = "YAML is nested too deep"
    assert outcome == (None, detail, ""), (
        f"Deep historical .pvt must keep its unreadable detail: {outcome!r}"
    )
    deep_input_support.assert_no_generic_report(outcome[2])
    deep_input_support.assert_no_generic_report(detail)


def _helper_check_w32a(outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        gc._UninterpretableRecordError,
        None,
        f"cannot fully read the stage lock {path.with_suffix('.w32a.lock')}: "
        + "it is nested too deep to parse as YAML",
    )
    assert outcome == expected, f"Deep GC lock refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w32b(outcome: _Outcome, path: pathlib.Path) -> None:
    expected = (
        gc._UninterpretableRecordError,
        None,
        f"cannot fully read the tracked-file record {path.with_suffix('.w32b.pvt')}: "
        + "it is nested too deep to parse as YAML",
    )
    assert outcome == expected, f"Deep GC tracked-file refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


def _helper_check_w33(outcome: _Outcome, path: pathlib.Path) -> None:
    detail = (
        f"the lock {path.with_suffix('.w33') / 'stages/p/s.lock'} for stage 'p/s' "
        + "has parameters nested too deep to hash"
    )
    expected = (None, run_cache.RowPush("failed", 0, detail), "")
    assert outcome == expected, f"Deep stage lock must keep its failed push detail: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])
    deep_input_support.assert_no_generic_report(detail)


def _helper_check_w34(outcome: _Outcome, _path: pathlib.Path) -> None:
    expected = (
        exceptions.PivotError,
        None,
        "Parameter 'a_deep' of stage 'p/s' is nested too deep to display",
    )
    assert outcome == expected, f"Deep console parameter refusal changed: {outcome!r}"
    deep_input_support.assert_no_generic_report(outcome[2])


_PLACES = [
    _helper_place("P01-checkout-mode-item", _helper_prepare_p01, _helper_error_p01),
    _helper_place("P02-compose-document", _helper_prepare_p02, _helper_error_p02),
    _helper_place("P03-refusing-too-deep", _helper_prepare_p03, _helper_error_p03),
    _helper_place(
        "P04-literal-value", _helper_prepare_p04, _helper_error_p04, fingerprint_case=True
    ),
    _helper_place(
        "P05-equals-literal-set", _helper_prepare_p05, _helper_error_p05, fingerprint_case=True
    ),
    _helper_place(
        "P06a-default-matches-eval",
        _helper_prepare_p06a,
        _helper_error_p06a,
        fingerprint_case=True,
    ),
    _helper_place(
        "P06b-default-matches-literal",
        _helper_prepare_p06b,
        _helper_error_p06b,
        fingerprint_case=True,
        gate=loaded_source._matches_literal.__code__,
        check=_helper_check_p06b,
    ),
    _helper_place("P07-written-text", _helper_prepare_p07, _helper_error_p07),
    _helper_place("P08-construct-document", _helper_prepare_p08, _helper_error_p08),
    _helper_place("P09-merged-config", _helper_prepare_p09, _helper_error_p09),
    _helper_place("P10-invalid-entries", _helper_prepare_p10, _helper_error_p10),
    _helper_place("P11-validate-config-value", _helper_prepare_p11, _helper_error_p11),
    _helper_place(
        "P12-resolved-type-hints", _helper_prepare_p12, _helper_error_p12, fingerprint_case=True
    ),
    _helper_place(
        "P13-resolve-annotations-individually",
        _helper_prepare_p13,
        _helper_error_p13,
        fingerprint_case=True,
    ),
    _helper_place("P14-merge-overrides", _helper_prepare_p14, _helper_error_p14),
    _helper_place(
        "C01-agent-rpc-decode",
        _helper_prepare_c01,
        _helper_error_c01,
        prearm=True,
        check=_helper_check_c01,
    ),
    _helper_place(
        "C02-installed-distributions-classify",
        _helper_prepare_c02,
        _helper_error_c02,
        prearm=True,
        check=_helper_check_c02,
    ),
    _helper_place(
        "C03-remote-run-cache-parse-row",
        _helper_prepare_c03,
        _helper_error_c03,
        prearm=True,
        check=_helper_check_c03,
    ),
    _helper_place(
        "C04-show-data-read-json",
        _helper_prepare_c04,
        _helper_error_c04,
        prearm=True,
        check=_helper_check_c04,
    ),
    _helper_place(
        "W16-read-remote-lock-file",
        _helper_prepare_w16,
        _helper_error_w16,
        check=_helper_check_w16,
    ),
    _helper_place(
        "W25-worker-load-dep-yaml",
        _helper_prepare_w25_yaml,
        _helper_error_w25_yaml,
        check=functools.partial(_helper_check_load_dep, "YAML", ".yaml"),
    ),
    _helper_place(
        "W25-worker-load-dep-directory",
        _helper_prepare_w25_directory,
        _helper_error_w25_directory,
        check=_helper_check_w25_directory,
    ),
    _helper_place(
        "W25-worker-load-dep-json",
        _helper_prepare_w25_json,
        _helper_error_w25_json,
        prearm=True,
        check=functools.partial(_helper_check_load_dep, "JSON", ".json"),
    ),
    _helper_place(
        "W25-worker-load-dep-headerless-jsonl",
        _helper_prepare_w25_headerless,
        _helper_error_w25_headerless,
        prearm=True,
        check=functools.partial(_helper_check_load_dep, "DataFrameJSONL", ".jsonl"),
    ),
    _helper_place(
        "W26-worker-write-staged-yaml",
        _helper_prepare_w26_yaml,
        _helper_error_w26_yaml,
        check=functools.partial(_helper_check_write_staged, "YAML", ".yaml"),
    ),
    _helper_place(
        "W26-worker-write-staged-jsonl",
        _helper_prepare_w26_jsonl,
        _helper_error_w26_jsonl,
        prearm=True,
        check=functools.partial(_helper_check_write_staged, "JSONL", ".dat"),
    ),
    _helper_place(
        "W26-worker-write-staged-pickle",
        _helper_prepare_w26_pickle,
        _helper_error_w26_pickle,
        prearm=True,
        check=functools.partial(_helper_check_write_staged, "Pickle", ".pkl"),
    ),
    _helper_place(
        "W17-walk-artifact-members", _helper_prepare_w17, _helper_error_w17, check=_helper_check_w17
    ),
    _helper_place(
        "W18-scan-entries", _helper_prepare_w18, _helper_error_w18, check=_helper_check_w18
    ),
    _helper_place(
        "W19-git-read-blobs", _helper_prepare_w19, _helper_error_w19, check=_helper_check_w19
    ),
    _helper_place(
        "W21-naming-entry-from-file",
        _helper_prepare_w21,
        _helper_error_w21,
        prearm=True,
        check=_helper_check_w21,
    ),
    _helper_place(
        "W22-gc-project-from-entry",
        _helper_prepare_w22,
        _helper_error_w22,
        prearm=True,
        check=_helper_check_w22,
    ),
    _helper_place(
        "W23-gc-run-cache-keys",
        _helper_prepare_w23,
        _helper_error_w23,
        prearm=True,
        check=_helper_check_w23,
    ),
    _helper_place(
        "W24-deserialize-run-cache-entry",
        _helper_prepare_w24,
        _helper_error_w24,
        prearm=True,
        check=_helper_check_w24,
    ),
    _helper_place(
        "W28a-stage-lock-load", _helper_prepare_w28a, _helper_error_w28a, check=_helper_check_w28a
    ),
    _helper_place(
        "W28b-lock-file-committed",
        _helper_prepare_w28b,
        _helper_error_w28b,
        check=_helper_check_w28b,
    ),
    _helper_place(
        "W28c-unreadable-lock", _helper_prepare_w28c, _helper_error_w28c, check=_helper_check_w28c
    ),
    _helper_place(
        "W29-write-instance-of", _helper_prepare_w29, _helper_error_w29, check=_helper_check_w29
    ),
    _helper_place(
        "W30a-track-load-pvt", _helper_prepare_w30a, _helper_error_w30a, check=_helper_check_w30a
    ),
    _helper_place(
        "W30b-track-refuse-unreadable-pvt",
        _helper_prepare_w30b,
        _helper_error_w30b,
        check=_helper_check_w30b,
    ),
    _helper_place(
        "W31a-restore-parse-lock-bytes",
        _helper_prepare_w31a,
        _helper_error_w31a,
        check=_helper_check_w31a,
    ),
    _helper_place(
        "W31b-restore-parse-pvt-bytes",
        _helper_prepare_w31b,
        _helper_error_w31b,
        check=_helper_check_w31b,
    ),
    _helper_place(
        "W32a-gc-lock-keys", _helper_prepare_w32a, _helper_error_w32a, check=_helper_check_w32a
    ),
    _helper_place(
        "W32b-gc-pvt-keys", _helper_prepare_w32b, _helper_error_w32b, check=_helper_check_w32b
    ),
    _helper_place(
        "W33-stage-row-run-key",
        _helper_prepare_w33,
        _helper_error_w33,
        prearm=True,
        check=_helper_check_w33,
    ),
    _helper_place(
        "W09-rpc-wire-text",
        _helper_prepare_w09_wire_text,
        _helper_error_w09_wire_text,
        check=_helper_check_w09_wire_text,
    ),
    _helper_place(
        "W09-rpc-held-events",
        _helper_prepare_w09_held_events,
        _helper_error_w09_held_events,
        check=_helper_check_w09_held_events,
    ),
    _helper_place(
        "W10-display-to-json",
        _helper_prepare_w10_display_to_json,
        _helper_error_w10_display_to_json,
        check=_helper_check_w10,
    ),
    _helper_place(
        "W10b-status-explain-json",
        _helper_prepare_w10b_status_explain_json,
        _helper_error_w10b_status_explain_json,
        check=_helper_check_w10b,
    ),
    _helper_place(
        "W10c-lock-record-params",
        _helper_prepare_w10c_lock_record_params,
        _helper_error_w10c_lock_record_params,
        prearm=True,
        check=_helper_check_w10c,
    ),
    _helper_place(
        "W11-metrics-parse-file",
        _helper_prepare_w11_metrics_parse_file,
        _helper_error_w11_metrics_parse_file,
        check=_helper_check_w11_parse_file,
    ),
    _helper_place(
        "W11-metrics-parse-content",
        _helper_prepare_w11_metrics_parse_content,
        _helper_error_w11_metrics_parse_content,
        check=_helper_check_w11_parse_content,
    ),
    _helper_place(
        "W11-metrics-diff",
        _helper_prepare_w11_metrics_diff,
        _helper_error_w11_metrics_diff,
        prearm=True,
        check=_helper_check_w11_diff,
    ),
    _helper_place(
        "W11-metrics-format",
        _helper_prepare_w11_metrics_format,
        _helper_error_w11_metrics_format,
        check=_helper_check_w10,
    ),
    _helper_place(
        "W11-metrics-format-diff",
        _helper_prepare_w11_metrics_format_diff,
        _helper_error_w11_metrics_format_diff,
        prearm=True,
        check=_helper_check_w11_format_diff,
    ),
    _helper_place(
        "W12-data-read-jsonl",
        _helper_prepare_w12_data_read_jsonl,
        _helper_error_w12_data_read_jsonl,
        prearm=True,
        check=_helper_check_w12_read_jsonl,
    ),
    _helper_place(
        "W12-data-diff-files",
        _helper_prepare_w12_data_diff_files,
        _helper_error_w12_data_diff_files,
        check=_helper_check_w12_diff,
    ),
    _helper_place(
        "W12-data-format-diff-table",
        _helper_prepare_w12_data_format_diff_table,
        _helper_error_w12_data_format_diff_table,
        check=_helper_check_w12_format,
    ),
    _helper_place(
        "W12b-common-parse-lock",
        _helper_prepare_w12b_parse_lock_contents,
        _helper_error_w12b_parse_lock_contents,
        check=_helper_check_w12b,
    ),
    _helper_place(
        "W34-console-print-changes",
        _helper_prepare_w34_console_print_changes,
        _helper_error_w34_console_print_changes,
        prearm=True,
        check=_helper_check_w34,
    ),
    _helper_place(
        "W06-holds-secret", _helper_prepare_w06, _helper_error_w06, check=_helper_check_w06
    ),
    _helper_place(
        "W06-describe-value",
        _helper_prepare_w06_value,
        _helper_error_w06_value,
        prearm=True,
        check=_helper_check_w06_value,
    ),
    _helper_place(
        "W13-show-params-compare",
        _helper_prepare_w13_compare,
        _helper_error_w13_compare,
        check=_helper_check_w13_compare,
    ),
    _helper_place(
        "W13-show-params-format",
        _helper_prepare_w13_format,
        _helper_error_w13_format,
        check=_helper_check_w13_format,
    ),
    _helper_place(
        "W14-compose-type-hints",
        _helper_prepare_w14_hints,
        _helper_error_w14_hints,
        check=_helper_check_w14_hints,
    ),
    _helper_place(
        "W14-compose-output-type",
        _helper_prepare_w14_output,
        _helper_error_w14_output,
        check=_helper_check_w14_output,
    ),
    _helper_place(
        "W15-compose-include-copy", _helper_prepare_w15, _helper_error_w15, check=_helper_check_w15
    ),
    _helper_place(
        "W15b-registry-instantiate",
        _helper_prepare_w15b,
        _helper_error_w15b,
        check=_helper_check_w15b,
    ),
    _helper_place(
        "W27-load-params-yaml-safeloader",
        _helper_prepare_w27,
        _helper_error_w27,
        check=_helper_check_w27,
    ),
    _helper_place(
        "W36-secret-digest",
        _helper_prepare_w36,
        _helper_error_w36,
        prearm=True,
        check=_helper_check_w36,
    ),
    _helper_place(
        "W02-hint-parts",
        _helper_prepare_w02,
        _helper_error_w02,
        fingerprint_case=True,
        check=_helper_check_w02,
    ),
    _helper_place(
        "W03-compute-schema-parts",
        _helper_prepare_w03,
        _helper_error_w03,
        fingerprint_case=True,
        check=_helper_check_w03,
    ),
    _helper_place(
        "W03-schema-json-payload",
        _helper_prepare_w03_serialized,
        _helper_error_w03_serialized,
        fingerprint_case=True,
        prearm=True,
        check=_helper_check_w03_serialized,
    ),
    _helper_place(
        "W04-model-field-classes",
        _helper_prepare_w04,
        _helper_error_w04,
        fingerprint_case=True,
        check=_helper_check_w04,
    ),
    _helper_place(
        "W05-compute-function-hash",
        _helper_prepare_w05,
        _helper_error_w05,
        fingerprint_case=True,
        check=_helper_check_w05,
    ),
    _helper_place(
        "W35a-read-manifest-cache",
        _helper_prepare_w35a,
        _helper_error_w35a,
        fingerprint_case=True,
        prearm=True,
        check=_helper_check_w35a,
    ),
    _helper_place(
        "W35b-manifest-references-paths",
        _helper_prepare_w35b,
        _helper_error_w35b,
        fingerprint_case=True,
        prearm=True,
        check=_helper_check_w35b,
    ),
    _helper_place(
        "W37-send-stage-task",
        _helper_prepare_w37,
        _helper_error_w37,
        prearm=True,
        check=_helper_check_w37,
    ),
]

GENERIC_PLACES = [
    pytest.param(place, id=place["name"]) for place in _PLACES if not place["fingerprint_case"]
]
FINGERPRINT_PLACES = [
    pytest.param(place, id=place["name"]) for place in _PLACES if place["fingerprint_case"]
]


def assert_row2(tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: Place) -> None:
    call = place["prepare"](tmp_path / "config.yaml")
    clean = support._helper_run(call, armed=False)
    armed = support._helper_run(call, armed=True, prearm=place["prearm"], gate=place["gate"])
    for check in place["checks"]:
        check(clean["outcome"], tmp_path / "config.yaml")
        check(armed["outcome"], tmp_path / "config.yaml")
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
    support._helper_assert_row2(clean, armed)


def assert_row3(tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: Place) -> None:
    call = place["prepare"](tmp_path / "config.yaml")
    clean = support._helper_run(call, armed=False)
    disabled = support._helper_run_state(call, enabled=False)
    for check in place["checks"]:
        check(clean["outcome"], tmp_path / "config.yaml")
        check(disabled["outcome"], tmp_path / "config.yaml")
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
    support._helper_assert_row2(clean, disabled)


def assert_row5(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    mocker: MockerFixture,
    place: Place,
    enabled: bool,
) -> None:
    call, check = place["prepare_error"](tmp_path / "config.yaml", mocker)
    clean = support._helper_run(call, armed=False)
    check(clean["outcome"])
    observation = support._helper_run_state(call, enabled=enabled)
    check(observation["outcome"])
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
    support._helper_assert_row2(clean, observation)


def assert_row6(tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: Place) -> None:
    calls = (
        place["prepare"](tmp_path / "thread-a.yaml"),
        place["prepare"](tmp_path / "thread-b.yaml"),
    )
    clean, armed = support._helper_run_threads(calls, prearm=place["prearm"], gate=place["gate"])
    paths = (tmp_path / "thread-a.yaml", tmp_path / "thread-b.yaml")
    for path, baseline, observation in zip(paths, clean, armed, strict=True):
        for check in place["checks"]:
            check(baseline["outcome"], path)
            check(observation["outcome"], path)
        support._helper_assert_row2(baseline, observation)
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
