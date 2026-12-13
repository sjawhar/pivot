from __future__ import annotations

import ast
import functools
import sys
import threading
import types
import typing
from typing import TYPE_CHECKING, Any, TypedDict, cast

import anyio
import pydantic
import pytest
import ruamel.yaml.error
import ruamel.yaml.nodes

from pivot import (
    config_files,
    display,
    exceptions,
    fingerprint,
    installed_distributions,
    loaded_source,
    parameters,
    stage_def,
)
from pivot.config import io as config_io
from pivot.config import models
from pivot.remote import run_cache
from pivot.show import data
from pivot.types import DataFileFormat
from tests import recursion_gc_support as support
from tests.cli import test_config_mapping_keys as mapping_keys
from tests.integration import serve_test_support

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from pytest_mock import MockerFixture

    from tests.recursion_gc_support import _Call, _ErrorCase, _Outcome, _PrepareError


class Place(TypedDict):
    name: str
    prepare: Callable[[pathlib.Path], _Call]
    prepare_error: _PrepareError
    fingerprint_case: bool
    prearm: bool
    gate: types.CodeType | None
    checks: tuple[Callable[[_Outcome], None], ...]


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


def _helper_check_p06b(outcome: _Outcome) -> None:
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
    return functools.partial(config_io._invalid_entries, "remotes", {_helper_key(path): "s3://b/x"})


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


def _helper_check_c01(outcome: _Outcome) -> None:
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


def _helper_check_c02(outcome: _Outcome) -> None:
    expected = installed_distributions.Classification(
        installed_distributions.InstallForm.UNCLASSIFIED,
        "its direct_url.json is nested too deeply to parse "
        + "(maximum recursion depth exceeded while decoding a JSON array from a unicode string)",
    )
    assert outcome == (None, expected, ""), "Deep direct_url.json must keep its complete refusal"


def _helper_prepare_c03(_path: pathlib.Path) -> _Call:
    return functools.partial(run_cache.parse_row, b"[" * 15000 + b"]" * 15000)


def _helper_check_c03(outcome: _Outcome) -> None:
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


def _helper_check_c04(outcome: _Outcome) -> None:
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


def _helper_error_p10(_path: pathlib.Path, _mocker: MockerFixture) -> _ErrorCase:
    expected = config_io._Refusal(
        ("remotes", "bad"),
        "not-a-url",
        "Remote 'bad': Invalid remote URL: ***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
    )
    return _helper_error(
        functools.partial(config_io._invalid_entries, "remotes", {"bad": "not-a-url"}),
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
    return functools.partial(anyio.run, call), _helper_check_c01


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
    check: Callable[[_Outcome], None] | None = None,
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
        check(clean["outcome"])
        check(armed["outcome"])
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
    support._helper_assert_row2(clean, armed)


def assert_row3(tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: Place) -> None:
    call = place["prepare"](tmp_path / "config.yaml")
    clean = support._helper_run(call, armed=False)
    disabled = support._helper_run_state(call, enabled=False)
    for check in place["checks"]:
        check(clean["outcome"])
        check(disabled["outcome"])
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
    for baseline, observation in zip(clean, armed, strict=True):
        for check in place["checks"]:
            check(baseline["outcome"])
            check(observation["outcome"])
        support._helper_assert_row2(baseline, observation)
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
