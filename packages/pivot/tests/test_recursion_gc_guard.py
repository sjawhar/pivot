from __future__ import annotations

import ast
import contextlib
import enum
import functools
import gc
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
import typing
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, Any, TypedDict, cast, final, override

import anyio
import click.testing
import pydantic
import pytest
import ruamel.yaml.error
import ruamel.yaml.nodes
from hypothesis.internal.conjecture import junkdrawer

from pivot import (
    cli,
    config_files,
    display,
    exceptions,
    fingerprint,
    gc_guard,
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
from tests.cli import test_config_mapping_keys as mapping_keys
from tests.integration import serve_test_support

if TYPE_CHECKING:
    import pathlib

    from pytest_mock import MockerFixture


# This only bounds a real deadlock, never measures speed. Keep it far above the slowest
# loaded CI machine.
_HANG_SECONDS = 300


type _Call = Callable[[], object]
type _Outcome = tuple[type[BaseException] | None, object, str]
type _ErrorCase = tuple[_Call, Callable[[_Outcome], None]]
type _PrepareError = Callable[[pathlib.Path, MockerFixture], _ErrorCase]


class _Observation(TypedDict):
    outcome: _Outcome
    stderr: str
    records: list[str]
    armed_codes: list[str]
    hook_unchanged: bool
    stderr_unchanged: bool


class _Place(TypedDict):
    prepare: Callable[[pathlib.Path], _Call]
    prearm: bool
    gate: types.CodeType | None
    checks: tuple[Callable[[_Outcome], None], ...]


def _helper_twenty(depth: int) -> None:
    if depth:
        _helper_twenty(depth - 1)


@final
class _Cycle:
    def __init__(self, number: int, records: list[str]) -> None:
        self.me = self
        self.records = records
        self.end = f"END {number}"
        self.fail = f"FAIL {number}"

    def __del__(self) -> None:
        try:
            _helper_twenty(20)
        except BaseException:
            self.records.append(self.fail)
            raise
        else:
            self.records.append(self.end)


@final
class _FailingCycle:
    def __init__(self) -> None:
        self.me = self

    def __del__(self) -> None:
        raise RuntimeError("row 7 finalizer always fails")


@final
class _Arm:
    def __init__(self, gate: types.CodeType | None = None) -> None:
        self.gate = gate
        self.target = sys.getrecursionlimit() - 10
        self.codes = list[str]()
        self.calls = 0
        tool = next((c for c in (2, 3, 4, 0, 5, 1) if sys.monitoring.get_tool(c) is None), None)
        assert tool is not None, "Every sys.monitoring tool id is in use"
        self.tool = tool
        sys.monitoring.use_tool_id(tool, "recursion automatic GC")

    def _helper_on_start(self, code: types.CodeType, _offset: int) -> None:
        # P06b must leave the cycles pending throughout ast.literal_eval, even at its limit.
        if self.gate is not None and code is not self.gate:
            return
        self.calls += 1
        if self.calls & 3:
            return
        try:
            sys._getframe(self.target)
        except ValueError:
            return
        sys.monitoring.set_events(self.tool, 0)
        self.codes.append(code.co_qualname)
        gc.set_threshold(1, 1, 1)

    def start(self) -> None:
        sys.monitoring.register_callback(
            self.tool, sys.monitoring.events.PY_START, self._helper_on_start
        )
        sys.monitoring.set_events(self.tool, sys.monitoring.events.PY_START)

    def close(self) -> None:
        sys.monitoring.set_events(self.tool, 0)
        sys.monitoring.register_callback(self.tool, sys.monitoring.events.PY_START, None)
        sys.monitoring.free_tool_id(self.tool)
        assert sys.monitoring.get_tool(self.tool) is None, "Monitoring tool id leaked"


@pytest.fixture(autouse=True)
def hypothesis_gc_timing() -> None:
    # Earlier @given tests leave this Python callback installed; gc.collect() does not remove it.
    junkdrawer.gc_cumulative_time()


def _helper_outcome(call: _Call) -> _Outcome:
    try:
        value = call()
    except Exception as error:
        # Pydantic renders the deep input again in str(error), outside the call under test.
        # Do not let that reporting walk create a second automatic-GC fault.
        with gc_guard.pause_gc():
            message = str(error)
        return type(error), None, message
    return None, value, ""


def _helper_run(
    call: _Call,
    *,
    armed: bool,
    prearm: bool = False,
    gate: types.CodeType | None = None,
    failing_finalizer: bool = False,
) -> _Observation:
    """Run one walk, collecting only before and after it, and restore all harness state."""
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    records = list[str]()
    arm: _Arm | None = None
    stream = io.StringIO()
    try:
        gc.collect()
        gc.set_threshold(10**9, 10**9, 10**9)
        gc.enable()
        if armed and not prearm:
            arm = _Arm(gate)
        with contextlib.redirect_stderr(stream):
            hook, stderr = sys.unraisablehook, sys.stderr
            if armed:
                if failing_finalizer:
                    _FailingCycle()
                else:
                    for number in range(5):
                        _Cycle(number, records)
                if arm is not None:
                    arm.start()
                if prearm:
                    gc.set_threshold(1, 1, 1)
            outcome = _helper_outcome(call)
            hook_unchanged = sys.unraisablehook is hook
            stderr_unchanged = sys.stderr is stderr
            assert gc.isenabled(), "Walk left automatic GC disabled"
            expected_thresholds = (
                (1, 1, 1) if prearm or (arm is not None and arm.codes) else (10**9,) * 3
            )
            assert gc.get_threshold() == expected_thresholds, "Walk changed automatic GC thresholds"
            if arm is not None:
                arm.close()
            gc.collect()
        return _Observation(
            outcome=outcome,
            stderr=stream.getvalue(),
            records=records,
            armed_codes=[] if arm is None else arm.codes,
            hook_unchanged=hook_unchanged,
            stderr_unchanged=stderr_unchanged,
        )
    finally:
        if arm is not None and sys.monitoring.get_tool(arm.tool) is not None:
            arm.close()
        gc.set_threshold(*before_thresholds)
        if before_enabled:
            gc.enable()
        else:
            gc.disable()
        assert gc.isenabled() is before_enabled, "Harness changed the caller's GC enabled state"
        assert gc.get_threshold() == before_thresholds, "Harness changed the caller's GC thresholds"


def _helper_assert_row2(clean: _Observation, armed: _Observation) -> None:
    ends = sorted(int(record[4:]) for record in armed["records"] if record.startswith("END "))
    fails = sorted(int(record[5:]) for record in armed["records"] if record.startswith("FAIL "))
    evidence = f"records={armed['records']}, armed_codes={armed['armed_codes']}"
    assert armed["outcome"] == clean["outcome"], f"Walk outcome changed; {evidence}"
    assert armed["hook_unchanged"], f"Walk replaced sys.unraisablehook; {evidence}"
    assert armed["stderr_unchanged"], f"Walk replaced sys.stderr; {evidence}"
    assert ends == [0, 1, 2, 3, 4] and fails == [], f"Finalizers did not finish; {evidence}"
    assert armed["stderr"] == clean["stderr"], f"Automatic GC added stderr; {evidence}"


def _helper_stack_depth() -> int:
    depth = 0
    frame = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    return depth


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
    depth = sys.getrecursionlimit() - _helper_stack_depth() - 5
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


def _helper_place(
    prepare: Callable[[pathlib.Path], _Call],
    *,
    prearm: bool = False,
    gate: types.CodeType | None = None,
    check: Callable[[_Outcome], None] | None = None,
) -> _Place:
    checks = () if check is None else (check,)
    return _Place(prepare=prepare, prearm=prearm, gate=gate, checks=checks)


_PLACES = [
    pytest.param(_helper_place(_helper_prepare_p01), id="P01-checkout-mode-item"),
    pytest.param(_helper_place(_helper_prepare_p02), id="P02-compose-document"),
    pytest.param(_helper_place(_helper_prepare_p03), id="P03-refusing-too-deep"),
    pytest.param(_helper_place(_helper_prepare_p04), id="P04-literal-value"),
    pytest.param(_helper_place(_helper_prepare_p05), id="P05-equals-literal-set"),
    pytest.param(_helper_place(_helper_prepare_p06a), id="P06a-default-matches-eval"),
    pytest.param(
        _helper_place(
            _helper_prepare_p06b,
            gate=loaded_source._matches_literal.__code__,
            check=_helper_check_p06b,
        ),
        id="P06b-default-matches-literal",
    ),
    pytest.param(_helper_place(_helper_prepare_p07), id="P07-written-text"),
    pytest.param(_helper_place(_helper_prepare_p08), id="P08-construct-document"),
    pytest.param(_helper_place(_helper_prepare_p09), id="P09-merged-config"),
    pytest.param(_helper_place(_helper_prepare_p10), id="P10-invalid-entries"),
    pytest.param(_helper_place(_helper_prepare_p11), id="P11-validate-config-value"),
    pytest.param(_helper_place(_helper_prepare_p12), id="P12-resolved-type-hints"),
    pytest.param(_helper_place(_helper_prepare_p13), id="P13-resolve-annotations-individually"),
    pytest.param(_helper_place(_helper_prepare_p14), id="P14-merge-overrides"),
    pytest.param(
        _helper_place(_helper_prepare_c01, prearm=True, check=_helper_check_c01),
        id="C01-agent-rpc-decode",
    ),
    pytest.param(
        _helper_place(_helper_prepare_c02, prearm=True, check=_helper_check_c02),
        id="C02-installed-distributions-classify",
    ),
    pytest.param(
        _helper_place(_helper_prepare_c03, prearm=True, check=_helper_check_c03),
        id="C03-remote-run-cache-parse-row",
    ),
    pytest.param(
        _helper_place(_helper_prepare_c04, prearm=True, check=_helper_check_c04),
        id="C04-show-data-read-json",
    ),
]


@pytest.mark.parametrize("place", _PLACES)
def test_row2_armed_automatic_gc_matches_row1_and_completes_finalizers(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: _Place
) -> None:
    call = place["prepare"](tmp_path / "config.yaml")
    clean = _helper_run(call, armed=False)
    armed = _helper_run(call, armed=True, prearm=place["prearm"], gate=place["gate"])
    for check in place["checks"]:
        check(clean["outcome"])
        check(armed["outcome"])
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
    _helper_assert_row2(clean, armed)


def _helper_cli_call(args: tuple[str, ...]) -> object:
    result = click.testing.CliRunner().invoke(cli.cli, list(args))
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        f"CLI escaped its refusal: {result.exception!r}"
    )
    return result.exit_code, result.stdout, result.stderr


@pytest.mark.parametrize(
    ("files", "args"),
    [
        pytest.param(
            {"local": mapping_keys._row1(1000)}, ("config", "list", "--local"), id="local"
        ),
        pytest.param(mapping_keys._row14("g", 1000), ("config", "list"), id="merged"),
    ],
)
def test_row2_cli_config_list_local_and_merged_match_row1(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    args: tuple[str, ...],
) -> None:
    home = set_project_root / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(set_project_root)
    paths = mapping_keys._helper_write_files(set_project_root, files)
    before = {scope: path.read_bytes() for scope, path in paths.items() if scope in files}
    call = functools.partial(_helper_cli_call, args)
    clean = _helper_run(call, armed=False)
    armed = _helper_run(call, armed=True)
    after = {scope: path.read_bytes() for scope, path in paths.items() if scope in files}
    assert after == before, "Config listing changed the config files"
    _helper_assert_row2(clean, armed)


def _helper_record_unraisable(records: list[tuple[type[BaseException], str]], event: Any) -> None:
    records.append((event.exc_type, str(event.exc_value)))


def test_row7_always_failing_finalizer_is_not_silenced(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = list[tuple[type[BaseException], str]]()
    monkeypatch.setattr(
        sys, "unraisablehook", functools.partial(_helper_record_unraisable, records)
    )
    observation = _helper_run(
        _helper_prepare_p04(tmp_path / "unused"), armed=True, failing_finalizer=True
    )
    assert records == [(RuntimeError, "row 7 finalizer always fails")], (
        f"The always-failing finalizer's unraisable report was silenced: {records}"
    )
    assert observation["hook_unchanged"], "Walk replaced the recording unraisable hook"
    assert observation["stderr_unchanged"], "Walk replaced sys.stderr"


def _helper_run_state(call: _Call, *, enabled: bool) -> _Observation:
    """Check the walk's GC state before collecting or restoring any harness state."""
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    records = list[str]()
    stream = io.StringIO()
    try:
        gc.collect()
        gc.disable()
        gc.set_threshold(711, 11, 11)
        for number in range(5):
            _Cycle(number, records)
        if enabled:
            gc.enable()
        with contextlib.redirect_stderr(stream):
            hook, stderr = sys.unraisablehook, sys.stderr
            outcome = _helper_outcome(call)
            hook_unchanged = sys.unraisablehook is hook
            stderr_unchanged = sys.stderr is stderr
            assert gc.isenabled() is enabled, "Walk changed the caller's GC enabled state"
            assert gc.get_threshold() == (711, 11, 11), "Walk changed the caller's GC thresholds"
            gc.collect()
        return _Observation(
            outcome=outcome,
            stderr=stream.getvalue(),
            records=records,
            armed_codes=[],
            hook_unchanged=hook_unchanged,
            stderr_unchanged=stderr_unchanged,
        )
    finally:
        gc.set_threshold(*before_thresholds)
        if before_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.parametrize("place", _PLACES)
def test_row3_caller_disabled_gc_stays_disabled_with_same_thresholds(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: _Place
) -> None:
    call = place["prepare"](tmp_path / "config.yaml")
    clean = _helper_run(call, armed=False)
    disabled = _helper_run_state(call, enabled=False)
    for check in place["checks"]:
        check(clean["outcome"])
        check(disabled["outcome"])
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
    _helper_assert_row2(clean, disabled)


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


_ERROR_PLACES = [
    pytest.param(_helper_error_p01, id="P01-checkout-mode-item"),
    pytest.param(_helper_error_p02, id="P02-compose-document"),
    pytest.param(_helper_error_p03, id="P03-refusing-too-deep"),
    pytest.param(_helper_error_p04, id="P04-literal-value"),
    pytest.param(_helper_error_p05, id="P05-equals-literal-set"),
    pytest.param(_helper_error_p06a, id="P06a-default-matches-eval"),
    pytest.param(_helper_error_p06b, id="P06b-default-matches-literal"),
    pytest.param(_helper_error_p07, id="P07-written-text"),
    pytest.param(_helper_error_p08, id="P08-construct-document"),
    pytest.param(_helper_error_p09, id="P09-merged-config"),
    pytest.param(_helper_error_p10, id="P10-invalid-entries"),
    pytest.param(_helper_error_p11, id="P11-validate-config-value"),
    pytest.param(_helper_error_p12, id="P12-resolved-type-hints"),
    pytest.param(_helper_error_p13, id="P13-resolve-annotations-individually"),
    pytest.param(_helper_error_p14, id="P14-merge-overrides"),
    pytest.param(_helper_error_c01, id="C01-agent-rpc-decode"),
    pytest.param(_helper_error_c02, id="C02-installed-distributions-classify"),
    pytest.param(_helper_error_c03, id="C03-remote-run-cache-parse-row"),
    pytest.param(_helper_error_c04, id="C04-show-data-read-json"),
]


@pytest.mark.parametrize("prepare_error", _ERROR_PLACES)
@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
def test_row5_non_recursion_error_preserves_outcome_and_restores_gc(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    mocker: MockerFixture,
    prepare_error: _PrepareError,
    enabled: bool,
) -> None:
    call, check = prepare_error(tmp_path / "config.yaml", mocker)
    clean = _helper_run(call, armed=False)
    check(clean["outcome"])
    observation = _helper_run_state(call, enabled=enabled)
    check(observation["outcome"])
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"
    _helper_assert_row2(clean, observation)


class _ThreadRun(TypedDict):
    call: _Call
    ready: threading.Lock
    start: threading.Lock
    outcomes: list[_Outcome]
    records: list[str]
    codes: list[str]
    errors: list[BaseException]


def _helper_locked() -> threading.Lock:
    lock = threading.Lock()
    lock.acquire()
    return lock


@final
class _OverlapArm:
    def __init__(self, workers: tuple[_ThreadRun, _ThreadRun], gate: types.CodeType | None) -> None:
        self.monitor = _Arm(gate)
        self.workers = workers
        self.indices = dict[int, int]()
        self.fired = [False, False]
        self.finished = [False, False]
        self.calls = [0, 0]
        self.a_deep = _helper_locked()
        self.b_deep = _helper_locked()
        self.a_exited = _helper_locked()

    def _helper_on_start(self, code: types.CodeType, _offset: int) -> None:
        index = self.indices.get(threading.get_ident())
        if index is None or self.fired[index]:
            return
        if self.monitor.gate is not None and code is not self.monitor.gate:
            return
        self.calls[index] += 1
        if self.calls[index] & 3:
            return
        try:
            sys._getframe(self.monitor.target)
        except ValueError:
            return
        self.fired[index] = True
        self.workers[index]["codes"].append(code.co_qualname)
        # Lock methods stay in C: Event.wait/Barrier.wait would exhaust the remaining frames.
        if index == 0:
            self.a_deep.release()
            assert self.b_deep.acquire(timeout=_HANG_SECONDS), "B never reached its deep callback"
        else:
            self.b_deep.release()
            assert self.a_exited.acquire(timeout=_HANG_SECONDS), "A never exited its walk"
            # A may already have collected its own cycles under a broken per-thread guard.
            # B's fresh gen0 cycles distinguish premature enable from a shared active count.
            gc.set_threshold(10**9, 10**9, 10**9)
            for number in range(5):
                _Cycle(number, self.workers[index]["records"])
        gc.set_threshold(1, 1, 1)
        if index == 1:
            # Schedule automatic GC and reach a Python safe point before B's deep callback exits.
            _pending = {None}
            _helper_twenty(0)
        self.finished[index] = True

    def start(self) -> None:
        sys.monitoring.register_callback(
            self.monitor.tool, sys.monitoring.events.PY_START, self._helper_on_start
        )
        sys.monitoring.set_events(self.monitor.tool, sys.monitoring.events.PY_START)

    def close(self) -> None:
        self.monitor.close()


def _helper_thread_walk(index: int, worker: _ThreadRun, overlap: _OverlapArm | None) -> None:
    ready = False
    try:
        if overlap is not None:
            overlap.indices[threading.get_ident()] = index
        # Both calls have exactly the same worker stack, including line-sensitive YAML refusals.
        worker["outcomes"].append(_helper_outcome(worker["call"]))
        worker["ready"].release()
        ready = True
        assert worker["start"].acquire(timeout=_HANG_SECONDS), (
            "The controller never released this worker"
        )
        worker["outcomes"].append(_helper_outcome(worker["call"]))
    except BaseException as error:
        worker["errors"].append(error)
    finally:
        if not ready:
            worker["ready"].release()
        if index == 0 and overlap is not None:
            _helper_release(overlap.a_exited)


def _helper_release(lock: threading.Lock) -> None:
    # After a failure, teardown and a worker can both release the same pre-acquired lock.
    with contextlib.suppress(RuntimeError):
        lock.release()


def _helper_thread_run(call: _Call) -> _ThreadRun:
    return _ThreadRun(
        call=call,
        ready=_helper_locked(),
        start=_helper_locked(),
        outcomes=[],
        records=[],
        codes=[],
        errors=[],
    )


def _helper_run_threads(
    calls: tuple[_Call, _Call], *, prearm: bool, gate: types.CodeType | None
) -> tuple[list[_Observation], list[_Observation]]:
    """Keep thresholds process-wide and join every worker before restoring harness state."""
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    workers = (_helper_thread_run(calls[0]), _helper_thread_run(calls[1]))
    overlap: _OverlapArm | None = None
    threads = list[threading.Thread]()
    clean_stream, armed_stream = io.StringIO(), io.StringIO()
    try:
        gc.collect()
        gc.set_threshold(10**9, 10**9, 10**9)
        gc.enable()
        if not prearm:
            overlap = _OverlapArm(workers, gate)
        with contextlib.redirect_stderr(clean_stream):
            hook, stderr = sys.unraisablehook, sys.stderr
            for index, worker in enumerate(workers):
                thread = threading.Thread(
                    target=_helper_thread_walk,
                    args=(index, worker, overlap),
                    name=f"GC-walk-{index}",
                )
                thread.start()
                threads.append(thread)
            for worker in workers:
                assert worker["ready"].acquire(timeout=_HANG_SECONDS), (
                    "Worker never completed row 1"
                )
            errors = [error for worker in workers for error in worker["errors"]]
            if errors:
                raise BaseExceptionGroup("Row-1 worker failed", errors)
            clean_hook_unchanged = sys.unraisablehook is hook
            clean_stderr_unchanged = sys.stderr is stderr
            with contextlib.redirect_stderr(armed_stream):
                stderr = sys.stderr
                for number in range(5):
                    _Cycle(number, workers[0]["records"])
                if overlap is None:
                    for number in range(5):
                        _Cycle(number, workers[1]["records"])
                    # C parsers have no Python pause scope; release both real calls together.
                    gc.set_threshold(1, 1, 1)
                    workers[0]["start"].release()
                    workers[1]["start"].release()
                else:
                    overlap.start()
                    workers[0]["start"].release()
                    assert overlap.a_deep.acquire(timeout=_HANG_SECONDS), (
                        "A never reached its deep callback"
                    )
                    workers[1]["start"].release()
                for thread in threads:
                    thread.join()
                if overlap is not None:
                    assert all(overlap.finished), "A deep monitoring callback failed or never ran"
                    overlap.close()
                    overlap = None
                errors = [error for worker in workers for error in worker["errors"]]
                if errors:
                    raise BaseExceptionGroup("Overlapping worker failed", errors)
                hook_unchanged = sys.unraisablehook is hook
                stderr_unchanged = sys.stderr is stderr
                # Checked after both joins, before any harness restore or explicit collection.
                assert gc.isenabled(), "Overlapping walks left automatic GC disabled"
                assert gc.get_threshold() == (1, 1, 1), "Walks changed the armed GC thresholds"
                gc.collect()
        clean, armed = list[_Observation](), list[_Observation]()
        for worker in workers:
            assert len(worker["outcomes"]) == 2, "Worker did not complete both calls"
            clean.append(
                _Observation(
                    outcome=worker["outcomes"][0],
                    stderr=clean_stream.getvalue(),
                    records=[],
                    armed_codes=[],
                    hook_unchanged=clean_hook_unchanged,
                    stderr_unchanged=clean_stderr_unchanged,
                )
            )
            armed.append(
                _Observation(
                    outcome=worker["outcomes"][1],
                    stderr=armed_stream.getvalue(),
                    records=worker["records"],
                    armed_codes=worker["codes"],
                    hook_unchanged=hook_unchanged,
                    stderr_unchanged=stderr_unchanged,
                )
            )
        return clean, armed
    finally:
        for worker in workers:
            _helper_release(worker["start"])
        if overlap is not None:
            _helper_release(overlap.b_deep)
            _helper_release(overlap.a_exited)
        for thread in threads:
            thread.join()
        if overlap is not None:
            overlap.close()
        gc.set_threshold(*before_thresholds)
        if before_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.parametrize("place", _PLACES)
def test_row6_concurrent_threads_preserve_outcome_and_gc_state(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture, place: _Place
) -> None:
    calls = (
        place["prepare"](tmp_path / "thread-a.yaml"),
        place["prepare"](tmp_path / "thread-b.yaml"),
    )
    clean, armed = _helper_run_threads(calls, prearm=place["prearm"], gate=place["gate"])
    for baseline, observation in zip(clean, armed, strict=True):
        for check in place["checks"]:
            check(baseline["outcome"])
            check(observation["outcome"])
        _helper_assert_row2(baseline, observation)
    assert serve_test_support.logged_errors(caplog) == [], "RPC server logged an error"


def _helper_set_gc_enabled(enabled: bool) -> None:
    if enabled:
        gc.enable()
    else:
        gc.disable()


@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
def test_gc_guard_nested_scopes_restore_state(enabled: bool) -> None:
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    try:
        gc.set_threshold(711, 11, 11)
        _helper_set_gc_enabled(enabled)
        with gc_guard.pause_gc():
            assert not gc.isenabled(), "The outer pause must disable automatic GC"
            assert gc.get_threshold() == (711, 11, 11), "The outer pause changed thresholds"
            with gc_guard.pause_gc():
                assert not gc.isenabled(), "A nested pause must keep automatic GC disabled"
                assert gc.get_threshold() == (711, 11, 11), "The inner pause changed thresholds"
            assert not gc.isenabled(), "The inner exit must leave the outer pause active"
            assert gc.get_threshold() == (711, 11, 11), "The inner exit changed thresholds"
        assert gc.isenabled() is enabled, "The outer exit must restore the caller's GC state"
        assert gc.get_threshold() == (711, 11, 11), "The outer exit changed thresholds"

        with (
            pytest.raises(RuntimeError, match="nested pause failure"),
            gc_guard.pause_gc(),
        ):
            try:
                with gc_guard.pause_gc():
                    assert not gc.isenabled(), "The raising inner pause must disable GC"
                    assert gc.get_threshold() == (711, 11, 11), (
                        "The raising inner pause changed thresholds"
                    )
                    raise RuntimeError("nested pause failure")
            finally:
                assert not gc.isenabled(), "The raising inner exit ended the outer pause"
                assert gc.get_threshold() == (711, 11, 11), (
                    "The raising inner exit changed thresholds"
                )
        assert gc.isenabled() is enabled, "An exception must still restore the caller's GC state"
        assert gc.get_threshold() == (711, 11, 11), "The raising outer exit changed thresholds"
    finally:
        gc.set_threshold(*before_thresholds)
        _helper_set_gc_enabled(before_enabled)


class _EntryFault(enum.Enum):
    BEFORE_DISABLE = enum.auto()
    AFTER_DISABLE = enum.auto()
    BEFORE_REGISTER = enum.auto()
    AFTER_REGISTER = enum.auto()


class _EntryInterruption(BaseException):
    pass


@final
class _FailDisableGc:
    def __init__(self, error: BaseException, *, after: bool) -> None:
        self.error = error
        self.after = after
        self.armed = True
        self.disable = gc.disable

    def __call__(self) -> None:
        if not self.armed:
            self.disable()
            return
        self.armed = False
        if self.after:
            self.disable()
        raise self.error


class _FailThreadRegistration(dict[int, int]):
    error: BaseException
    after: bool
    armed: bool

    def __init__(self, depths: dict[int, int], error: BaseException, *, after: bool) -> None:
        super().__init__(depths)
        self.error = error
        self.after = after
        self.armed = True

    @override
    def __setitem__(self, ident: int, depth: int) -> None:
        if not self.armed:
            super().__setitem__(ident, depth)
            return
        self.armed = False
        if self.after:
            super().__setitem__(ident, depth)
        raise self.error


@pytest.fixture
def isolated_gc_guard_entry(monkeypatch: pytest.MonkeyPatch) -> Generator[pytest.MonkeyPatch]:
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    try:
        with monkeypatch.context() as isolated:
            # A red assertion must not leave the old guard's leaked counts in the test process.
            isolated.setattr(gc_guard, "_depth", 0)
            isolated.setattr(gc_guard, "_was_enabled", False)
            isolated.setattr(gc_guard, "_thread_depths", dict[int, int]())
            yield isolated
    finally:
        gc.set_threshold(*before_thresholds)
        _helper_set_gc_enabled(before_enabled)


def _helper_failed_gc_entry(
    monkeypatch: pytest.MonkeyPatch, fault: _EntryFault, error_type: type[BaseException]
) -> None:
    error = error_type("GC guard entry injection")
    match fault:
        case _EntryFault.BEFORE_DISABLE | _EntryFault.AFTER_DISABLE:
            monkeypatch.setattr(
                gc, "disable", _FailDisableGc(error, after=fault is _EntryFault.AFTER_DISABLE)
            )
        case _EntryFault.BEFORE_REGISTER | _EntryFault.AFTER_REGISTER:
            monkeypatch.setattr(
                gc_guard,
                "_thread_depths",
                _FailThreadRegistration(
                    gc_guard._thread_depths, error, after=fault is _EntryFault.AFTER_REGISTER
                ),
            )
    with pytest.raises(error_type) as caught, gc_guard.pause_gc():
        pytest.fail("The injected entry failure was swallowed")
    assert caught.value is error, "Failed entry must re-raise the original exception object"


def _helper_later_balanced_gc_pause() -> None:
    thresholds = gc.get_threshold()
    # Starting enabled exposes stale counts even when the failed entry started disabled.
    gc.enable()
    with gc_guard.pause_gc():
        assert not gc.isenabled(), "A later balanced pause must disable automatic GC"
        assert gc.get_threshold() == thresholds, "A later pause changed thresholds on entry"
    assert gc.isenabled(), "A later balanced pause must restore enabled automatic GC"
    assert gc.get_threshold() == thresholds, "A later pause changed thresholds on exit"


_ENTRY_ERROR_TYPES = [
    pytest.param(MemoryError, id="memory-error"),
    pytest.param(_EntryInterruption, id="base-exception"),
]
_REGISTRATION_FAULTS = [
    pytest.param(_EntryFault.BEFORE_REGISTER, id="before-registration"),
    pytest.param(_EntryFault.AFTER_REGISTER, id="after-registration"),
]


@pytest.mark.parametrize("error_type", _ENTRY_ERROR_TYPES)
@pytest.mark.parametrize(
    ("enabled", "fault"),
    [
        pytest.param(True, _EntryFault.BEFORE_DISABLE, id="enabled-before-disable"),
        pytest.param(True, _EntryFault.AFTER_DISABLE, id="enabled-after-disable"),
        pytest.param(True, _EntryFault.BEFORE_REGISTER, id="enabled-before-registration"),
        pytest.param(True, _EntryFault.AFTER_REGISTER, id="enabled-after-registration"),
        pytest.param(False, _EntryFault.BEFORE_REGISTER, id="disabled-before-registration"),
        pytest.param(False, _EntryFault.AFTER_REGISTER, id="disabled-after-registration"),
    ],
)
def test_gc_guard_failed_entry_restores_state(
    isolated_gc_guard_entry: pytest.MonkeyPatch,
    enabled: bool,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> None:
    gc.set_threshold(711, 11, 11)
    _helper_set_gc_enabled(enabled)
    _helper_failed_gc_entry(isolated_gc_guard_entry, fault, error_type)
    assert gc.isenabled() is enabled, "Failed entry must restore the collector's prior state"
    assert gc.get_threshold() == (711, 11, 11), "Failed entry changed thresholds"
    _helper_later_balanced_gc_pause()


@contextlib.contextmanager
def _helper_guard_pauses(count: int) -> Generator[None]:
    with contextlib.ExitStack() as scopes:
        for _ in range(count):
            scopes.enter_context(gc_guard.pause_gc())
        yield


def _helper_guard_thread(
    entered: threading.Event,
    leave: threading.Event,
    errors: list[BaseException],
    pauses: int = 1,
) -> None:
    try:
        with _helper_guard_pauses(pauses):
            entered.set()
            assert leave.wait(timeout=_HANG_SECONDS), "The controller never released the pause"
    except BaseException as error:
        errors.append(error)
    finally:
        # Wake the controller on failure as well, so it can propagate the worker's exception.
        entered.set()


def _helper_guard_entered(entered: threading.Event, errors: list[BaseException]) -> None:
    assert entered.wait(timeout=_HANG_SECONDS), "The worker never entered its pause"
    if errors:
        raise BaseExceptionGroup("GC guard worker failed", errors)


@contextlib.contextmanager
def _helper_guard_pauses_elsewhere(count: int) -> Generator[None]:
    if count == 0:
        yield
        return
    entered, leave = threading.Event(), threading.Event()
    errors = list[BaseException]()
    thread = threading.Thread(target=_helper_guard_thread, args=(entered, leave, errors, count))
    started = False
    try:
        thread.start()
        started = True
        _helper_guard_entered(entered, errors)
        yield
    finally:
        leave.set()
        if started:
            thread.join()
    if errors:
        raise BaseExceptionGroup("GC guard worker failed", errors)


@pytest.mark.parametrize("error_type", _ENTRY_ERROR_TYPES)
@pytest.mark.parametrize("fault", _REGISTRATION_FAULTS)
@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
@pytest.mark.parametrize(
    "scope",
    [
        pytest.param(_helper_guard_pauses, id="this-thread"),
        pytest.param(_helper_guard_pauses_elsewhere, id="another-thread"),
    ],
)
@pytest.mark.parametrize(
    "count", [pytest.param(1, id="one-pause"), pytest.param(2, id="two-pauses")]
)
def test_gc_guard_failed_entry_preserves_active_pause(
    isolated_gc_guard_entry: pytest.MonkeyPatch,
    scope: Callable[[int], contextlib.AbstractContextManager[None]],
    count: int,
    enabled: bool,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> None:
    gc.set_threshold(711, 11, 11)
    _helper_set_gc_enabled(enabled)
    with scope(count):
        assert not gc.isenabled(), "Existing pauses must disable automatic GC"
        assert gc.get_threshold() == (711, 11, 11), "Existing pauses changed thresholds"
        _helper_failed_gc_entry(isolated_gc_guard_entry, fault, error_type)
        assert not gc.isenabled(), "Failed entry must not end existing pauses"
        assert gc.get_threshold() == (711, 11, 11), "Failed entry changed thresholds"
    assert gc.isenabled() is enabled, "The last existing pause must restore the original GC state"
    assert gc.get_threshold() == (711, 11, 11), "The last existing exit changed thresholds"
    _helper_later_balanced_gc_pause()


@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
def test_gc_guard_thread_overlap_keeps_gc_disabled_until_last_thread_exits(enabled: bool) -> None:
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    a_entered, b_entered = threading.Event(), threading.Event()
    a_leave, b_leave = threading.Event(), threading.Event()
    errors = list[BaseException]()
    a = threading.Thread(target=_helper_guard_thread, args=(a_entered, a_leave, errors))
    b = threading.Thread(target=_helper_guard_thread, args=(b_entered, b_leave, errors))
    started = list[threading.Thread]()
    try:
        gc.set_threshold(711, 11, 11)
        _helper_set_gc_enabled(enabled)
        a.start()
        started.append(a)
        _helper_guard_entered(a_entered, errors)
        assert not gc.isenabled(), "A must disable automatic GC before B enters"
        assert gc.get_threshold() == (711, 11, 11), "A changed thresholds on entry"
        b.start()
        started.append(b)
        _helper_guard_entered(b_entered, errors)
        assert not gc.isenabled(), "Overlapping pauses must keep automatic GC disabled"
        assert gc.get_threshold() == (711, 11, 11), "B changed thresholds on entry"
        a_leave.set()
        a.join()
        if errors:
            raise BaseExceptionGroup("GC guard worker failed", errors)
        assert not gc.isenabled(), "A exiting must not enable GC while B is paused"
        assert gc.get_threshold() == (711, 11, 11), "A changed thresholds on exit"
        b_leave.set()
        b.join()
        if errors:
            raise BaseExceptionGroup("GC guard worker failed", errors)
        assert gc.isenabled() is enabled, "The last thread must restore the original GC state"
        assert gc.get_threshold() == (711, 11, 11), "B changed thresholds on exit"
    finally:
        a_leave.set()
        b_leave.set()
        for thread in started:
            thread.join()
        gc.set_threshold(*before_thresholds)
        _helper_set_gc_enabled(before_enabled)


def _helper_fork_gc_guard(
    scope: Callable[[], contextlib.AbstractContextManager[None]],
    read_fd: int,
    write_fd: int,
    *,
    enable_fresh_probe: bool = False,
) -> int:
    child: int | None = None
    observations = dict[str, object]()
    try:
        with scope():
            child = os.fork()
            if child == 0:
                os.close(read_fd)
                observations["at_fork"] = gc.isenabled()
                observations["thresholds_at_fork"] = list(gc.get_threshold())
    except BaseException as error:
        if child != 0:
            raise
        observations["error"] = repr(error)
    if child != 0:
        assert child is not None, "The scope did not reach the fork"
        return child

    try:
        observations["after_inherited"] = gc.isenabled()
        observations["thresholds_after_inherited"] = list(gc.get_threshold())
        if enable_fresh_probe:
            gc.enable()
        with gc_guard.pause_gc():
            observations["fresh_inside"] = gc.isenabled()
            observations["thresholds_fresh_inside"] = list(gc.get_threshold())
        observations["fresh_after"] = gc.isenabled()
        observations["thresholds_fresh_after"] = list(gc.get_threshold())
    except BaseException as error:
        observations["error"] = repr(error)
    exit_code = 1
    try:
        with os.fdopen(write_fd, "w") as stream:
            json.dump(observations, stream)
        exit_code = 1 if "error" in observations else 0
    finally:
        # The child must never return to pytest or run its inherited teardown.
        os._exit(exit_code)


def _helper_wait_gc_guard_child(child: int) -> int:
    reaped = False
    try:
        deadline = time.monotonic() + _HANG_SECONDS
        while time.monotonic() < deadline:
            pid, status = os.waitpid(child, os.WNOHANG)
            if pid == child:
                reaped = True
                return status
            time.sleep(0.01)
        pytest.fail("The forked child did not finish; its GC guard may hold a stuck lock")
    finally:
        if not reaped:
            # Reap this exact child on failure; no process from this test may outlive teardown.
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)


@pytest.mark.parametrize(
    ("scope", "enabled", "expected_at_fork"),
    [
        pytest.param(contextlib.nullcontext, True, True, id="outside-pause-enabled-before"),
        pytest.param(contextlib.nullcontext, False, False, id="outside-pause-disabled-before"),
        pytest.param(gc_guard.pause_gc, True, False, id="inside-pause-enabled-before"),
        pytest.param(gc_guard.pause_gc, False, False, id="inside-pause-disabled-before"),
    ],
)
def test_gc_guard_fork_child_restores_state(
    scope: Callable[[], contextlib.AbstractContextManager[None]],
    enabled: bool,
    expected_at_fork: bool,
) -> None:
    # Job/CI only: forking or reaping in the shared issue pod can end other agents' work.
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    entered, leave = threading.Event(), threading.Event()
    errors = list[BaseException]()
    thread = threading.Thread(target=_helper_guard_thread, args=(entered, leave, errors))
    started = False
    try:
        gc.set_threshold(711, 11, 11)
        _helper_set_gc_enabled(enabled)
        thread.start()
        started = True
        _helper_guard_entered(entered, errors)
        assert not gc.isenabled(), "The other thread must hold the collector paused before fork"
        read_fd, write_fd = os.pipe()
        try:
            try:
                child = _helper_fork_gc_guard(scope, read_fd, write_fd)
            finally:
                os.close(write_fd)
            parent_paused = not gc.isenabled()
            status = _helper_wait_gc_guard_child(child)
            observations = json.loads(os.read(read_fd, 65536))
        finally:
            os.close(read_fd)
        assert os.waitstatus_to_exitcode(status) == 0, f"The child failed: {observations}"
        assert observations == {
            "at_fork": expected_at_fork,
            "thresholds_at_fork": [711, 11, 11],
            "after_inherited": enabled,
            "thresholds_after_inherited": [711, 11, 11],
            "fresh_inside": False,
            "thresholds_fresh_inside": [711, 11, 11],
            "fresh_after": enabled,
            "thresholds_fresh_after": [711, 11, 11],
        }, "The child must discard vanished threads' pauses but keep and balance its own"
        assert parent_paused, "Forking must not end the other thread's pause in the parent"
        assert not gc.isenabled(), "The parent must remain paused until the other thread exits"
        assert gc.get_threshold() == (711, 11, 11), "Forking changed the parent's thresholds"
        leave.set()
        thread.join()
        if errors:
            raise BaseExceptionGroup("GC guard worker failed", errors)
        assert gc.isenabled() is enabled, "The parent must restore GC after its last pause ends"
        assert gc.get_threshold() == (711, 11, 11), "The parent's last exit changed thresholds"
    finally:
        leave.set()
        if started:
            thread.join()
        gc.set_threshold(*before_thresholds)
        _helper_set_gc_enabled(before_enabled)


@contextlib.contextmanager
def _helper_failed_entry_fork_scope(
    monkeypatch: pytest.MonkeyPatch,
    surviving: int,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> Generator[None]:
    with _helper_guard_pauses(surviving):
        _helper_failed_gc_entry(monkeypatch, fault, error_type)
        yield


@pytest.mark.parametrize("error_type", _ENTRY_ERROR_TYPES)
@pytest.mark.parametrize("fault", _REGISTRATION_FAULTS)
@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
@pytest.mark.parametrize(
    "surviving",
    [
        pytest.param(0, id="no-surviving-pauses"),
        pytest.param(1, id="one-surviving-pause"),
        pytest.param(2, id="two-surviving-pauses"),
    ],
)
@pytest.mark.parametrize(
    "other_pauses",
    [pytest.param(0, id="no-other-thread"), pytest.param(1, id="other-thread-paused")],
)
def test_gc_guard_failed_entry_fork_keeps_only_surviving_pauses(
    isolated_gc_guard_entry: pytest.MonkeyPatch,
    surviving: int,
    other_pauses: int,
    enabled: bool,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> None:
    # Job/CI only: forking or reaping in the shared issue pod can end other agents' work.
    gc.set_threshold(711, 11, 11)
    _helper_set_gc_enabled(enabled)
    with _helper_guard_pauses_elsewhere(other_pauses):
        read_fd, write_fd = os.pipe()
        try:
            try:
                child = _helper_fork_gc_guard(
                    functools.partial(
                        _helper_failed_entry_fork_scope,
                        isolated_gc_guard_entry,
                        surviving,
                        fault,
                        error_type,
                    ),
                    read_fd,
                    write_fd,
                    enable_fresh_probe=True,
                )
            finally:
                os.close(write_fd)
            parent_enabled = gc.isenabled()
            status = _helper_wait_gc_guard_child(child)
            observations = json.loads(os.read(read_fd, 65536))
        finally:
            os.close(read_fd)
        assert os.waitstatus_to_exitcode(status) == 0, f"The child failed: {observations}"
        assert observations == {
            "at_fork": enabled and surviving == 0,
            "thresholds_at_fork": [711, 11, 11],
            "after_inherited": enabled,
            "thresholds_after_inherited": [711, 11, 11],
            "fresh_inside": False,
            "thresholds_fresh_inside": [711, 11, 11],
            "fresh_after": True,
            "thresholds_fresh_after": [711, 11, 11],
        }, "Failed entry must leave no phantom surviving pause in the child"
        assert parent_enabled is (enabled and other_pauses == 0), (
            "Forking must preserve only the parent's remaining real pauses"
        )
        assert gc.get_threshold() == (711, 11, 11), "Forking changed the parent's thresholds"
    assert gc.isenabled() is enabled, "The parent's last real pause must restore its original state"
    assert gc.get_threshold() == (711, 11, 11), "The parent's last exit changed thresholds"
    _helper_later_balanced_gc_pause()


def test_gc_guard_fork_callback_registered_first_can_pause() -> None:
    # Job/CI only: this subprocess forks; forking in the shared issue pod can end other agents' work.
    script = """
import functools
import gc
import importlib
import os

def _helper_pause(marker: str) -> None:
    before = gc.isenabled(), gc.get_threshold()
    with importlib.import_module("pivot.gc_guard").pause_gc():
        assert not gc.isenabled(), "The fork callback must pause GC"
    assert (gc.isenabled(), gc.get_threshold()) == before, "The callback changed GC state"
    print(marker, flush=True)

os.register_at_fork(
    before=functools.partial(_helper_pause, "before"),
    after_in_parent=functools.partial(_helper_pause, "after-in-parent"),
    after_in_child=functools.partial(_helper_pause, "after-in-child"),
)
importlib.import_module("pivot.gc_guard")
before = gc.isenabled(), gc.get_threshold()
child = os.fork()
assert (gc.isenabled(), gc.get_threshold()) == before, "Forking changed GC state"
if child == 0:
    os.write(1, b"child-state-restored\\n")
    os._exit(0)
waited, status = os.waitpid(child, 0)
assert waited == child, "The parent must reap its exact child"
assert os.waitstatus_to_exitcode(status) == 0, "The forked child failed"
print("parent-state-restored", flush=True)
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [sys.executable, "-c", script],
        timeout=_HANG_SECONDS,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == "", result.stderr
    assert sorted(result.stdout.splitlines()) == sorted(
        [
            "before",
            "after-in-parent",
            "after-in-child",
            "child-state-restored",
            "parent-state-restored",
        ]
    ), result.stdout
