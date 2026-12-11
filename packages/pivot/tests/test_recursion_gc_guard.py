from __future__ import annotations

import ast
import contextlib
import functools
import gc
import io
import sys
import types
import typing
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypedDict, cast, final

import anyio
import click.testing
import pydantic
import pytest
import ruamel.yaml.error
import ruamel.yaml.nodes

from pivot import (
    cli,
    config_files,
    display,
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
from tests.cli import test_config_mapping_keys as mapping_keys
from tests.integration import serve_test_support

if TYPE_CHECKING:
    import pathlib


type _Call = Callable[[], object]
type _Outcome = tuple[type[BaseException] | None, object, str]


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


def _helper_outcome(call: _Call) -> _Outcome:
    try:
        value = call()
    except Exception as error:
        return type(error), None, str(error)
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
