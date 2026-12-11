from __future__ import annotations

import json
import linecache
import pathlib
import subprocess
import sys
import types
from typing import TYPE_CHECKING, Any, cast, override

import pytest
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, ast_utils, fingerprint, loaded_source, project
from pivot import registry as pivot_registry

if TYPE_CHECKING:
    import collections.abc

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


@pytest.mark.parametrize("case", ["A1", "A2", "A3", "A4", "A5", "A6"])
def test_no_source_file_distinguishes_absent_and_unknown_origins(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    module, unsafe = source_races.source_free(same_stat_project, monkeypatch, case)
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from source_free import value\n\n\ndef stage():\n    return value()\n",
    )
    first = source_races.fingerprint_stage(stage)
    second = source_races.fingerprint_stage(stage)
    assert stage() == 17
    assert first.manifest == second.manifest
    assert fingerprint.hash_function_ast(module.value) == fingerprint._hash_code_object(
        module.value.__code__
    )
    assert bool(source_races.native_unreadable(second.manifest)) is (case == "A5")
    source_races.assert_reuse(second.manifest, reusable=case != "A5")
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    with pytest.raises(OSError):
        loaded_source.getsource(module.value.__code__)
    assert unsafe.reads == 0


def _assert_shared_code_globals_context(
    safe_function: types.FunctionType,
    unsafe_function: types.FunctionType,
    target_for: collections.abc.Callable[[types.FunctionType], Any],
    *,
    reverse: bool,
) -> None:
    functions = [safe_function, unsafe_function]
    if reverse:
        functions.reverse()
    for function in functions:
        target = target_for(function)
        with pytest.raises(OSError):
            loaded_source.getsource(target, follow_wrapped=False)
        found = source_races.fingerprint_stage(target)
        assert bool(source_races.native_unreadable(found.manifest)) is (function is unsafe_function)
        source_races.assert_reuse(found.manifest, reusable=function is safe_function)


@pytest.mark.parametrize("reverse", [False, True])
def test_one_code_object_keeps_each_functions_actual_globals_context(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    safe, unrelated = source_races.source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = source_races.source_free(
        same_stat_project, monkeypatch, "A5", safe.value.__code__
    )
    assert safe.value.__code__ is unsafe.value.__code__
    _assert_shared_code_globals_context(safe.value, unsafe.value, lambda fn: fn, reverse=reverse)
    assert origin.reads == unrelated.reads == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_one_code_object_keeps_each_methods_actual_globals_context(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    safe, unrelated = source_races.source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = source_races.source_free(
        same_stat_project, monkeypatch, "A5", safe.value.__code__
    )
    _assert_shared_code_globals_context(
        safe.value,
        unsafe.value,
        lambda fn: types.MethodType(fn, object()),
        reverse=reverse,
    )
    assert origin.reads == unrelated.reads == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_one_code_object_keeps_each_wrappers_actual_globals_context(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    safe, unrelated = source_races.source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = source_races.source_free(
        same_stat_project, monkeypatch, "A5", safe.value.__code__
    )
    terminal = source_races.load_stage(
        same_stat_project, monkeypatch, b"def stage():\n    return 0\n"
    )
    safe.value.__wrapped__ = terminal
    unsafe.value.__wrapped__ = terminal
    try:
        _assert_shared_code_globals_context(
            safe.value, unsafe.value, lambda fn: fn, reverse=reverse
        )
    finally:
        del safe.value.__wrapped__
        del unsafe.value.__wrapped__
    assert origin.reads == unrelated.reads == 0


def test_live_origin_metadata_invalidates_registry_and_manifest_replay_without_a_revision(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, _ = source_races.source_free(same_stat_project, monkeypatch, "A1")
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from source_free import value\n\n\ndef stage():\n    return value()\n",
    )
    info = helpers.registry_stage_info(stage)
    registry = pivot_registry.StageRegistry()
    registry.add_existing(info)
    first = registry.ensure_fingerprint(info["name"])
    assert not source_races.native_unreadable(first)
    fingerprint.flush_manifest_cache()
    revision = loaded_source.source_revision()
    unsafe = source_races.UnsafeOrigin()
    vars(module)["__spec__"] = unsafe
    assert loaded_source.source_revision() is revision
    second = registry.ensure_fingerprint(info["name"])
    assert source_races.native_unreadable(second) == {"source_free"}
    source_races.assert_reuse(second, reusable=False)
    assert (
        api.stage_fingerprint(info["name"], helpers.registry_stage_info(stage)).manifest == second
    )
    assert unsafe.reads == 0


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_registry_recomputes_rebound_helper_while_an_unrelated_holder_keeps_old_code(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    module = helper.load(monkeypatch)
    unrelated_holder = [module.value]
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
    )
    info = helpers.registry_stage_info(stage)
    registry = pivot_registry.StageRegistry()
    registry.add_existing(info)
    first = dict(registry.ensure_fingerprint(info["name"]))
    assert stage() == unrelated_holder[0]() == "old"

    helper.write(source_races.NEW)
    helper.reload(module)

    assert stage() == "new"
    assert unrelated_holder[0]() == "old"
    second = registry.ensure_fingerprint(info["name"])
    uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert second == uncached
    assert second != first
    assert not source_races.native_unreadable(second), second


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_registry_recomputes_same_byte_reexecution_that_changes_a_tracked_global(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    source = b'COUNT = globals().get("COUNT", 0) + 1\n\n\ndef value():\n    return COUNT\n'
    helper.write(source)
    module = helper.load(monkeypatch)
    unrelated_holder = [module.value]
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
    )
    info = helpers.registry_stage_info(stage)
    registry = pivot_registry.StageRegistry()
    registry.add_existing(info)
    first = dict(registry.ensure_fingerprint(info["name"]))
    assert stage() == 1
    original_record = loaded_source.digests()[helper.name]
    helper.reload(module)

    assert stage() == unrelated_holder[0]() == 2
    assert loaded_source.digests()[helper.name] == original_record
    second = registry.ensure_fingerprint(info["name"])
    uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert second == uncached
    assert second != first
    assert second["const:reload_helper.COUNT"] == "2"
    assert not source_races.native_unreadable(second), second


def _helper_source_free_process(root: str, kind: str, value: int) -> None:
    directory = pathlib.Path(root)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(project, "_project_root_cache", directory)
        module = types.ModuleType("source_free")
        filename = str(directory / "no-cell-file")
        if kind == "eval":
            function = eval(compile(f"lambda: {value}", filename, "eval"), vars(module))
        else:
            exec(compile(f"def value():\n    return {value}\n", filename, "exec"), vars(module))
            function = module.value
        vars(module)["value"] = function
        monkeypatch.setitem(sys.modules, module.__name__, module)
        if kind == "notebook":
            text = ["def value():\n", "    return 999999\n"]
            monkeypatch.setitem(linecache.cache, filename, (1, None, text, filename))
        stage = source_races.load_stage(
            directory,
            monkeypatch,
            b"from source_free import value\n\n\ndef stage():\n    return value()\n",
        )
        found = source_races.fingerprint_stage(stage)
        assert not source_races.native_unreadable(found.manifest)
        assert fingerprint.hash_function_ast(function) == fingerprint._hash_code_object(
            function.__code__
        )
        source_races.assert_reuse(found.manifest, reusable=True)
        if kind == "notebook":
            code = function.__code__
            code_hash = fingerprint._hash_code_object(code)
            for replacement in (["def value():\n", "    return -1\n"], ["not Python source\n"]):
                monkeypatch.setitem(linecache.cache, filename, (1, None, replacement, filename))
                assert function.__code__ is code
                assert fingerprint.hash_function_ast(function) == code_hash
                assert source_races.fingerprint_stage(stage).manifest == found.manifest
                assert stage() == value
        with pytest.raises(OSError):
            loaded_source.getsource(function)
        print(json.dumps({"value": stage(), "manifest": found.manifest}))


@pytest.mark.parametrize("kind", ["eval", "exec", "notebook"])
def test_code_without_a_source_file_is_stable_across_processes_and_ignores_linecache(
    tmp_path: pathlib.Path, kind: str
) -> None:
    results = list[dict[str, Any]]()
    for value in (17, 17, 18):
        program = (
            "import sys\n"
            + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
            + "from tests.fingerprint import test_source_free_origins as tests\n"
            + f"tests._helper_source_free_process({str(tmp_path)!r}, {kind!r}, {value})\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", program],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        results.append(json.loads(done.stdout))
    assert results[0] == results[1]
    assert results[0]["manifest"] != results[2]["manifest"]
    assert results[2]["value"] == 18


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_a_deleted_recorded_origin_does_not_become_source_free(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    module = helper.load(monkeypatch)
    filename = str(helper.path)
    if route == "project":
        helper.path.unlink()
    else:
        helper.archive.unlink()
    unknown = dict[str, Any](__name__=helper.name)
    exec(compile(source_races.NEW, filename, "exec"), unknown)
    with pytest.raises(OSError):
        loaded_source.getsource(unknown["value"])
    assert source_races.native_unreadable(source_races.fingerprint_stage(unknown["value"]).manifest)
    assert loaded_source.getsource(module.value) == source_races.OLD.decode()


@pytest.mark.parametrize("reverse", [False, True])
def test_attribute_source_cache_keeps_own_source_mode_and_function_globals(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    helper = source_races.Route(same_stat_project, "attribute_source", "project")
    helper.write(
        b"import functools\n\n"
        + b"def terminal():\n    return wrapped.value\n\n"
        + b"@functools.wraps(terminal)\n"
        + b"def wrapper():\n    return own.value\n"
    )
    module = helper.load(monkeypatch)
    modes = [False, True]
    if reverse:
        modes.reverse()
    for mode in modes * 2:
        expected = [("wrapped", "value")] if mode else [("own", "value"), ("functools", "wraps")]
        assert ast_utils.extract_module_attr_usage(module.wrapper, follow_wrapped=mode) == expected
    safe, _ = source_races.source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = source_races.source_free(
        same_stat_project, monkeypatch, "A5", safe.value.__code__
    )
    functions = [safe.value, unsafe.value]
    if reverse:
        functions.reverse()
    for function in functions * 2:
        function.__wrapped__ = module.terminal
        assert ast_utils.extract_module_attr_usage(function) == [("wrapped", "value")]
        assert ast_utils.extract_module_attr_usage(function, follow_wrapped=False) == []
        assert False not in ast_utils._module_attr_cache.get(function, {})
        del function.__wrapped__
    assert origin.reads == 0


@pytest.mark.parametrize("no_fingerprint", [False, True], ids=["ast", "file-hash"])
def test_nonmodule_sys_modules_entries_do_not_change_source_free_admission(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, no_fingerprint: bool
) -> None:
    monkeypatch.setitem(cast("dict[str, object]", sys.modules), "not_a_module", object())
    module, origin = source_races.source_free(same_stat_project, monkeypatch, "A1")
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from source_free import value\n\n" + b"def stage():\n    return value()\n",
    )
    info = helpers.registry_stage_info(stage)
    info["no_fingerprint"] = no_fingerprint
    first = api.stage_fingerprint(info["name"], info).manifest
    second = api.stage_fingerprint(info["name"], info).manifest
    assert stage() == module.value() == 17
    assert second == first and not source_races.native_unreadable(first)
    source_races.assert_reuse(second, reusable=True)
    assert origin.reads == 0


class _RawGlobals(dict[str, Any]):
    reads: int = 0

    @override
    def get(self, key: str, default: Any = None) -> Any:
        self.reads += 1
        raise AssertionError("source admission called a globals dictionary override")


@pytest.mark.parametrize("unsafe", [False, True], ids=["known-absence", "unsafe-spec"])
def test_actual_globals_metadata_uses_raw_dictionary_reads(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unsafe: bool
) -> None:
    module, origin = source_races.source_free(same_stat_project, monkeypatch, "A1")
    namespace = _RawGlobals(
        __name__=module.__name__, __spec__=origin if unsafe else None, answer=17
    )
    compiled = compile(
        "def value():\n    return answer\n", str(same_stat_project / "raw-globals-cell"), "exec"
    )
    code = next(item for item in compiled.co_consts if type(item) is types.CodeType)
    function = types.FunctionType(code, namespace)
    assert function.__globals__ is namespace
    with pytest.raises(OSError):
        loaded_source.getsource(function)
    first = source_races.fingerprint_stage(function)
    second = source_races.fingerprint_stage(function)
    assert second.manifest == first.manifest
    assert source_races.native_unreadable(first.manifest) == (
        {module.__name__} if unsafe else set()
    )
    source_races.assert_reuse(second.manifest, reusable=not unsafe)
    assert namespace.reads == origin.reads == 0


@pytest.mark.parametrize(
    ("builtins_expr", "body_expr", "expected_first", "expected_second"),
    [
        pytest.param(
            "types.MappingProxyType(vars(builtins))",
            "SCALE + len(text)",
            6,
            7,
            id="mapping-proxy",
        ),
        pytest.param("None", "SCALE", 3, 4, id="none-builtins"),
    ],
)
def test_closure_vars_reads_globals_when_builtins_is_a_mapping_proxy(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    builtins_expr: str,
    body_expr: str,
    expected_first: int,
    expected_second: int,
) -> None:
    template = (
        "import builtins\n"
        + "import types\n\n"
        + "SCALE = {scale}\n"
        + f"__builtins__ = {builtins_expr}\n\n\n"
        + "def stage(text: str = 'abc') -> int:\n"
        + f"    return {body_expr}\n"
    )
    first_stage = source_races.load_stage(
        same_stat_project, monkeypatch, template.format(scale=3).encode()
    )
    assert first_stage() == expected_first
    first = source_races.fingerprint_stage(first_stage)
    assert not source_races.native_unreadable(first.manifest), first.manifest

    second_stage = source_races.load_stage(
        same_stat_project, monkeypatch, template.format(scale=4).encode()
    )
    assert second_stage() == expected_second
    second = source_races.fingerprint_stage(second_stage)
    assert not source_races.native_unreadable(second.manifest), second.manifest
    assert second.manifest != first.manifest, (
        "changing SCALE must change the complete manifest even with non-dict __builtins__"
    )
