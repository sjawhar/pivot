import contextlib
import functools
import gc
import importlib.machinery
import json
import multiprocessing
import pathlib
import subprocess
import sys
import threading
import types
import weakref
import zipimport
from typing import TYPE_CHECKING, Any, NamedTuple, cast, final

import pytest
import xxhash
from tests.execution import test_worker_skip_tiers
from tests.fingerprint import source_races, test_reload_source

from pivot import api, compose, decorators, exceptions, loaded_source, project
from pivot import registry as pivot_registry
from pivot.executor import core, worker
from pivot.storage import cache, state
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    from collections.abc import Callable

    type _LifetimeCase = Callable[[pathlib.Path, pytest.MonkeyPatch, str], None]

    type _AfterAction = Callable[
        [test_reload_source._Route, bytes, pytest.MonkeyPatch],
        None,
    ]

    type _SymlinkSetup = Callable[
        [
            pathlib.Path,
            test_reload_source._Route,
            pathlib.Path,
            pathlib.Path,
            pytest.MonkeyPatch,
        ],
        tuple[compose.Pipeline, str],
    ]

# Opt out of package-wide test-module bootstrap: this regression isolates loaded-source
# state to exercise real loaders without seeding private source payloads.
_PIVOT_SOURCE_ISOLATION = True
_isolated_record = test_reload_source._isolated_record


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
def test_file_hash_keeps_the_declared_files_owner_after_same_named_replacement(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    (root / "first").mkdir()
    (root / "second").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        first = test_reload_source._Route(root / "first", "reload_helper", route)
        first.write(test_reload_source._OLD)
        module_a = first.load(monkeypatch)
        original_value = module_a.value
        pipeline_a = test_reload_source._helper_row23_pipeline(root, monkeypatch, first)
        info_a = pipeline_a.get_stage("row23/stage")
        stage_a = info_a["func"]
        assert isinstance(stage_a, types.FunctionType), "stage function should be a Python function"
        assert stage_a.__globals__["reload_helper"] is module_a, (
            "stage globals should bind the first module object"
        )
        assert stage_a() == original_value() == "old"

        first.write(test_reload_source._REPLACEMENT)
        first.reload(module_a, monkeypatch)
        assert sys.modules[first.name] is module_a, "reload should reuse the first module object"
        assert module_a.value is original_value, "second run should retain run-1 value()"
        assert module_a.replacement() == "new"
        assert stage_a() == "old"
        before = dict(pipeline_a.ensure_fingerprint(info_a["name"]))
        test_reload_source._helper_row23_assert_unreadable(before, first, root)

        second = test_reload_source._Route(root / "second", first.name, route)
        second_source = b'def value() -> str:\n    return "other-file"\n'
        second.write(second_source)
        module_b = second.load(monkeypatch)
        assert module_b is not module_a, "second load should create a fresh module object"
        assert sys.modules[first.name] is module_b, "sys.modules should bind the replacement object"
        assert module_b.value() == "other-file"
        assert module_a.value is original_value, "object A should keep run-1 value()"
        assert stage_a.__globals__["reload_helper"] is module_a, (
            "stage globals should still retain object A"
        )
        assert stage_a() == original_value() == "old"

        # A same-named owner from another file cannot certify A's two executions as one.
        after = dict(pipeline_a.ensure_fingerprint(info_a["name"]))
        test_reload_source._helper_row23_assert_unreadable(after, first, root)

        declared_b = str(second.path.relative_to(root))
        with compose.Pipeline("row23-current") as pipeline_b:
            compose.stage(decorators.no_fingerprint(code_deps=[declared_b])(module_b.value))()
        info_b = pipeline_b.get_stage("row23-current/value")
        assert info_b["func"]() == "other-file"
        clean = dict(pipeline_b.ensure_fingerprint(info_b["name"]))
        assert clean[f"file:{declared_b}"] == xxhash.xxh64(second_source).hexdigest(), clean
        assert not test_reload_source._helper_native_unreadable(clean), clean
        test_reload_source._helper_assert_reuse(clean, reusable=True)
        assert pipeline_b.ensure_fingerprint(info_b["name"]) == clean

        # B's reusable manifest must not replace A's cached refusal or source evidence.
        assert stage_a.__globals__["reload_helper"] is module_a, (
            "stage globals should still retain object A after checking B"
        )
        assert module_a.value is original_value, "object A should still keep run-1 value()"
        assert stage_a() == "old"
        rechecked = dict(pipeline_a.ensure_fingerprint(info_a["name"]))
        test_reload_source._helper_row23_assert_unreadable(rechecked, first, root)
        uncached = api.stage_fingerprint(info_a["name"], info_a, use_manifest_cache=False).manifest
        test_reload_source._helper_row23_assert_unreadable(uncached, first, root)
        assert rechecked == uncached == before


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
def test_file_hash_keeps_unreadable_after_same_file_replacement_while_old_code_lives(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        first = test_reload_source._Route(root, "reload_helper", route)
        first.write(test_reload_source._OLD)
        module_a = first.load(monkeypatch)
        original_value = module_a.value
        pipeline_a = test_reload_source._helper_row23_pipeline(root, monkeypatch, first)
        info_a = pipeline_a.get_stage("row23/stage")
        assert info_a["func"]() == original_value() == "old"

        first.write(test_reload_source._REPLACEMENT)
        first.reload(module_a, monkeypatch)
        assert sys.modules[first.name] is module_a, "reload should reuse the first module object"
        assert module_a.value is original_value, "second run should retain run-1 value()"
        assert module_a.replacement() == "new"
        assert info_a["func"]() == "old"
        before = dict(pipeline_a.ensure_fingerprint(info_a["name"]))
        test_reload_source._helper_row23_assert_unreadable(before, first, root)

        first.write(b'def value() -> str:\n    return "new"\n')
        module_b = first.load(monkeypatch)
        assert module_b is not module_a, "fresh load should create a new module object"
        assert sys.modules[first.name] is module_b, "sys.modules should bind the fresh object"
        assert module_b.value() == "new"
        assert module_a.value is original_value, "object A should still keep run-1 value()"
        assert info_a["func"]() == "old"

        # While A's twice-run code still lives at this file, B's single load cannot certify it.
        after_a = dict(pipeline_a.ensure_fingerprint(info_a["name"]))
        test_reload_source._helper_row23_assert_unreadable(after_a, first, root)
        uncached_a = api.stage_fingerprint(
            info_a["name"], info_a, use_manifest_cache=False
        ).manifest
        test_reload_source._helper_row23_assert_unreadable(uncached_a, first, root)
        assert after_a == uncached_a == before

        declared = str(first.path.relative_to(root))
        with compose.Pipeline("row23-fresh") as pipeline_b:
            compose.stage(decorators.no_fingerprint(code_deps=[declared])(module_b.value))()
        info_b = pipeline_b.get_stage("row23-fresh/value")
        assert info_b["func"]() == "new"
        fresh_b = dict(pipeline_b.ensure_fingerprint(info_b["name"]))
        test_reload_source._helper_row23_assert_unreadable(fresh_b, first, root)
        uncached_b = api.stage_fingerprint(
            info_b["name"], info_b, use_manifest_cache=False
        ).manifest
        test_reload_source._helper_row23_assert_unreadable(uncached_b, first, root)
        assert fresh_b == uncached_b


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
def test_file_hash_keeps_unreadable_after_twice_run_module_is_popped_and_pruned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        helper = test_reload_source._Route(root, "reload_helper", route)
        helper.write(test_reload_source._OLD)
        module = helper.load(monkeypatch)
        original_value = module.value
        pipeline = test_reload_source._helper_row23_pipeline(root, monkeypatch, helper)
        info = pipeline.get_stage("row23/stage")
        assert info["func"]() == original_value() == "old"

        helper.write(test_reload_source._REPLACEMENT)
        helper.reload(module, monkeypatch)
        assert module.value is original_value, "second run should retain run-1 value()"
        assert info["func"]() == "old"
        before = dict(pipeline.ensure_fingerprint(info["name"]))
        test_reload_source._helper_row23_assert_unreadable(before, helper, root)

        # helper.load already registered restoration with monkeypatch; popping directly avoids
        # adding an extra undo entry while keeping the stage's reference to module alive.
        sys.modules.pop(helper.name)
        loaded_source.prune()
        assert loaded_source.file_record(str(helper.path)) is None, (
            "prune should drop by_file for a popped module"
        )
        assert info["func"]() == "old", "stage must still execute the retained run-1 function"

        after = dict(pipeline.ensure_fingerprint(info["name"]))
        test_reload_source._helper_row23_assert_unreadable(after, helper, root)
        uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
        test_reload_source._helper_row23_assert_unreadable(uncached, helper, root)
        assert after == uncached == before


class _TwiceRunCase(NamedTuple):
    run1: bytes
    run2: bytes
    fresh: bytes
    import_line: bytes
    return_expr: bytes
    module_stays_alive: bool


_METHODLESS_CLASS_CASE = _TwiceRunCase(
    run1=b'class Config:\n    X = "old"\n',
    run2=b'class Replacement:\n    Y = "new"\n',
    fresh=b'class Config:\n    X = "new"\n',
    import_line=b"from reload_helper import Config\n",
    return_expr=b"Config.X",
    module_stays_alive=False,
)
_DATA_ONLY_CASE = _TwiceRunCase(
    run1=b'VALUE = "old"\n',
    run2=b'OTHER = "new"\n',
    fresh=b'VALUE = "new"\n',
    import_line=b"import reload_helper\n",
    return_expr=b"reload_helper.VALUE",
    module_stays_alive=True,
)


def _helper_pop_and_prune(
    helper: test_reload_source._Route,
    _fresh: bytes,
    _monkeypatch: pytest.MonkeyPatch,
) -> None:
    sys.modules.pop(helper.name)
    loaded_source.prune()
    gc.collect()
    loaded_source.prune()
    assert loaded_source.file_record(str(helper.path)) is None, (
        "prune should drop by_file for a popped module"
    )


def _helper_replace_same_file_and_prune(
    helper: test_reload_source._Route,
    fresh: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pop before loading the replacement so monkeypatch does not keep the first module alive.
    sys.modules.pop(helper.name)
    helper.write(fresh)
    module_b = helper.load(monkeypatch)
    assert sys.modules[helper.name] is module_b
    loaded_source.prune()
    gc.collect()
    loaded_source.prune()
    assert loaded_source.file_record(str(helper.path)) == xxhash.xxh64(fresh).hexdigest()


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_METHODLESS_CLASS_CASE, id="methodless-class"),
        pytest.param(_DATA_ONLY_CASE, id="data-only"),
    ],
)
@pytest.mark.parametrize(
    "after_action",
    [
        pytest.param(_helper_pop_and_prune, id="popped-and-pruned"),
        pytest.param(_helper_replace_same_file_and_prune, id="same-file-replaced-and-pruned"),
    ],
)
def test_file_hash_keeps_unreadable_for_live_markers_and_data_only_owners_after_prune(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    case: _TwiceRunCase,
    after_action: "_AfterAction",
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        helper = test_reload_source._Route(root, "reload_helper", route)
        helper.write(case.run1)
        module_a = helper.load(monkeypatch)
        retired = weakref.ref(module_a)
        declared = str(helper.path.relative_to(root))
        stage_source = (
            b"import pivot\n"
            + case.import_line
            + b"\n\n"
            + f"@pivot.no_fingerprint(code_deps=[{declared!r}])\n".encode()
            + b"def stage() -> str:\n    return "
            + case.return_expr
            + b"\n\n\nwith pivot.Pipeline('row23') as pipeline:\n    pivot.stage(stage)()\n"
        )
        stage = test_reload_source._helper_stage(root, monkeypatch, stage_source)
        pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
        info = pipeline.get_stage("row23/stage")
        assert info["func"]() == "old"

        helper.write(case.run2)
        helper.reload(module_a, monkeypatch)
        del module_a
        assert info["func"]() == "old"
        before = dict(pipeline.ensure_fingerprint(info["name"]))
        test_reload_source._helper_row23_assert_unreadable(before, helper, root)

        after_action(helper, case.fresh, monkeypatch)
        assert (retired() is not None) is case.module_stays_alive
        assert info["func"]() == "old", "stage must still read run-1 state after prune"

        after = dict(pipeline.ensure_fingerprint(info["name"]))
        test_reload_source._helper_row23_assert_unreadable(after, helper, root)
        uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
        test_reload_source._helper_row23_assert_unreadable(uncached, helper, root)
        assert after == uncached == before


def _helper_setup_retargeted_overlap(
    root: pathlib.Path,
    helper: test_reload_source._Route,
    first_target: pathlib.Path,
    second_target: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[compose.Pipeline, str]:
    module = test_reload_source._helper_resident(helper, monkeypatch)
    bridge = types.ModuleType("reload_bridge")
    entered = threading.Event()
    finished = threading.Event()

    def reenter() -> None:
        entered.set()
        first_target.write_bytes(b'def overlap_only():\n    return "overlap"\n')
        helper.execute(module)
        finished.set()

    vars(bridge)["reenter"] = reenter
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    first_target.write_bytes(
        test_reload_source._OLD + b"\nimport reload_bridge\nreload_bridge.reenter()\n"
    )
    helper.execute(module)
    assert entered.is_set() and finished.is_set()
    assert loaded_source.file_record(str(helper.path)) == ""
    pipeline = test_reload_source._helper_row23_pipeline(root, monkeypatch, helper)
    helper.path.unlink()
    helper.path.symlink_to(second_target)
    return pipeline, "row23/stage"


def _helper_setup_retargeted_twice_run(
    root: pathlib.Path,
    helper: test_reload_source._Route,
    first_target: pathlib.Path,
    second_target: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[compose.Pipeline, str]:
    first_target.write_bytes(test_reload_source._OLD)
    module = helper.load(monkeypatch)
    pipeline = test_reload_source._helper_row23_pipeline(root, monkeypatch, helper)
    first_target.write_bytes(test_reload_source._REPLACEMENT)
    helper.reload(module, monkeypatch)
    assert (
        loaded_source.file_record(str(helper.path))
        == xxhash.xxh64(test_reload_source._REPLACEMENT).hexdigest()
    )
    helper.path.unlink()
    helper.path.symlink_to(second_target)
    return pipeline, "row23/stage"


def _helper_setup_retargeted_once_run(
    root: pathlib.Path,
    helper: test_reload_source._Route,
    first_target: pathlib.Path,
    second_target: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[compose.Pipeline, str]:
    first_target.write_bytes(test_reload_source._OLD)
    helper.load(monkeypatch)
    pipeline = test_reload_source._helper_row23_pipeline(root, monkeypatch, helper)
    helper.path.unlink()
    helper.path.symlink_to(second_target)

    other = test_reload_source._Route(root, "other_helper", "project")
    other.path = second_target
    other_module = other.load(monkeypatch)
    second_target.write_bytes(test_reload_source._REPLACEMENT)
    other.reload(other_module, monkeypatch)
    assert loaded_source.modules_without_one_run({str(second_target)}) == {"other_helper"}
    return pipeline, "row23/stage"


@pytest.mark.parametrize(
    ("setup", "expected_digest", "expected_unreadable"),
    [
        pytest.param(_helper_setup_retargeted_overlap, "", {"reload_helper"}, id="overlap"),
        pytest.param(_helper_setup_retargeted_twice_run, "", {"reload_helper"}, id="twice-run"),
        pytest.param(
            _helper_setup_retargeted_once_run,
            xxhash.xxh64(test_reload_source._OLD).hexdigest(),
            set[str](),
            id="once-run",
        ),
    ],
)
def test_file_hash_retargeted_symlink_uses_the_matched_records_module_and_runs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    setup: "_SymlinkSetup",
    expected_digest: str,
    expected_unreadable: set[str],
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    first_target = root / "first.py"
    second_target = root / "second.py"
    first_target.write_bytes(test_reload_source._OLD)
    second_target.write_bytes(test_reload_source._NEW)
    link = root / "reload_helper.py"
    link.symlink_to(first_target)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        helper = test_reload_source._Route(root, "reload_helper", "project")
        assert helper.path == link
        pipeline, stage_name = setup(root, helper, first_target, second_target, monkeypatch)
        info = pipeline.get_stage(stage_name)
        assert info["func"]() == "old"
        manifest = dict(pipeline.ensure_fingerprint(stage_name))
        uncached = api.stage_fingerprint(stage_name, info, use_manifest_cache=False).manifest
        assert manifest == uncached
        assert manifest["file:reload_helper.py"] == expected_digest, manifest
        assert test_reload_source._helper_native_unreadable(manifest) == expected_unreadable, (
            manifest
        )
        test_reload_source._helper_assert_reuse(manifest, reusable=not expected_unreadable)


_SCALAR_OLD = b"VALUE = 'old'\n"
_SCALAR_NEW = b"VALUE = 'new'\n"
_SCALAR_STAGE = b"from reload_helper import VALUE\n\n\ndef stage() -> str:\n    return VALUE\n"
_LITERAL_STAGE = b"def stage() -> str:\n    return 'literal'\n"


@final
class _ModuleCodeRefs:
    def __init__(self, path: pathlib.Path) -> None:
        self.module_name = path.stem
        self.refs = list[weakref.ReferenceType[types.CodeType]]()

    def __call__(self, frame: types.FrameType, event: str, _arg: object) -> None:
        if (
            event == "call"
            and frame.f_code.co_name == "<module>"
            and "__name__" in frame.f_globals
            and frame.f_globals["__name__"] == self.module_name
        ):
            self.refs.append(weakref.ref(frame.f_code))


def _helper_lifetime_pipeline(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper: test_reload_source._Route,
    *,
    declared: pathlib.Path | None = None,
    definition: bytes = _SCALAR_STAGE,
    file_hash: bool = True,
) -> compose.Pipeline:
    dependency = str((helper.path if declared is None else declared).relative_to(root))
    decorator = f"@pivot.no_fingerprint(code_deps=[{dependency!r}])\n" if file_hash else ""
    source = (
        b"import pivot\n\n"
        + definition.replace(b"def stage()", decorator.encode() + b"def stage()", 1)
        + b"\n\nwith pivot.Pipeline('row23') as pipeline:\n    pivot.stage(stage)()\n"
    )
    # A monkeypatch undo entry must not keep the previous stage's globals/pipeline alive.
    sys.modules.pop("reload_stage", None)
    stage = test_reload_source._helper_stage(root, monkeypatch, source)
    return cast("compose.Pipeline", stage.__globals__["pipeline"])


def _helper_lifetime_manifests(pipeline: compose.Pipeline) -> dict[str, dict[str, str]]:
    info = pipeline.get_stage("row23/stage")
    manifests = {
        "pipeline-cached": dict(pipeline.ensure_fingerprint(info["name"])),
        "api-cached": dict(api.stage_fingerprint(info["name"], info).manifest),
        "api-uncached": dict(
            api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
        ),
    }
    assert manifests["pipeline-cached"] == manifests["api-cached"] == manifests["api-uncached"]
    return manifests


def _helper_lifetime_assert(
    pipeline: compose.Pipeline,
    root: pathlib.Path,
    helper: test_reload_source._Route,
    *,
    digest: str | None = None,
) -> dict[str, dict[str, str]]:
    info = pipeline.get_stage("row23/stage")
    files = pivot_registry.code_files(info["func"], info["code_deps"], root, info["name"])
    dependency = next(item for item in files if item.declared == info["code_deps"][0])
    manifests = _helper_lifetime_manifests(pipeline)
    expected = {helper.name} if digest is None else set[str]()
    for manifest in manifests.values():
        assert manifest[f"file:{dependency.key}"] == ("" if digest is None else digest), manifest
        assert test_reload_source._helper_native_unreadable(manifest) == expected, manifest
        test_reload_source._helper_assert_reuse(manifest, reusable=digest is not None)
    return manifests


def _helper_lifetime_collect(
    retired: weakref.ReferenceType[types.ModuleType], codes: _ModuleCodeRefs
) -> None:
    for _ in range(3):
        gc.collect()
        loaded_source.prune()
    assert retired() is None, "the helper object must die, not merely leave sys.modules"
    assert codes.refs, "the profiler must observe actual executed module-frame code"
    assert all(ref() is None for ref in codes.refs), "all helper module-frame code must die"


class _ScalarRetirement(NamedTuple):
    helper: test_reload_source._Route
    pipeline: compose.Pipeline
    retired: weakref.ReferenceType[types.ModuleType]
    codes: _ModuleCodeRefs


def _helper_lifetime_retire(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    *,
    intermediate: bool = False,
    helper: test_reload_source._Route | None = None,
) -> _ScalarRetirement:
    helper = test_reload_source._Route(root, "reload_helper", route) if helper is None else helper
    helper.write(_SCALAR_OLD)
    codes = _ModuleCodeRefs(helper.path)
    module = source_races._profiled(codes, functools.partial(helper.load, monkeypatch))
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper)
    assert pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(pipeline, root, helper, digest=xxhash.xxh64(_SCALAR_OLD).hexdigest())
    retired = weakref.ref(module)
    helper.write(_SCALAR_NEW)
    source_races._profiled(codes, functools.partial(helper.reload, module, monkeypatch))
    assert module.VALUE == "new"
    assert pipeline.get_stage("row23/stage")["func"]() == "old"
    assert len(codes.refs) == 2, "both real module bodies must have executed"
    if intermediate:
        _helper_lifetime_assert(pipeline, root, helper)
    sys.modules.pop(helper.name)
    del module
    _helper_lifetime_collect(retired, codes)
    assert loaded_source.file_record(str(helper.path)) is None
    return _ScalarRetirement(helper, pipeline, retired, codes)


def _helper_lifetime_disk(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    helper = test_reload_source._Route(root, "reload_helper", route)
    helper.write(_SCALAR_OLD)
    # An unimported ZIP member has no disk-file fallback; the archive itself does.
    disk = helper.archive if route == "zip" else helper.path
    pipeline = _helper_lifetime_pipeline(
        root, monkeypatch, helper, declared=disk, definition=_LITERAL_STAGE
    )
    assert helper.name not in loaded_source.digests()
    assert pipeline.get_stage("row23/stage")["func"]() == "literal"
    _helper_lifetime_assert(
        pipeline, root, helper, digest=xxhash.xxh64(disk.read_bytes()).hexdigest()
    )
    disk.unlink()
    pipeline = _helper_lifetime_pipeline(
        root, monkeypatch, helper, declared=disk, definition=_LITERAL_STAGE
    )
    info = pipeline.get_stage("row23/stage")
    assert info["func"]() == "literal", "missing declared data must not fail stage setup"
    with pytest.raises(exceptions.PivotError) as api_error:
        api.stage_fingerprint(info["name"], info, use_manifest_cache=False)
    assert isinstance(api_error.value.__cause__, FileNotFoundError)
    with pytest.raises(exceptions.PivotError) as pipeline_error:
        pipeline.ensure_fingerprint(info["name"])
    assert isinstance(pipeline_error.value.__cause__, FileNotFoundError)


def _helper_lifetime_once(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    helper = test_reload_source._Route(root, "reload_helper", route)
    helper.write(_SCALAR_OLD)
    module = helper.load(monkeypatch)
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper)
    expected = xxhash.xxh64(_SCALAR_OLD).hexdigest()
    _helper_lifetime_assert(pipeline, root, helper, digest=expected)
    helper.write(_SCALAR_NEW)
    assert module.VALUE == pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(pipeline, root, helper, digest=expected)


def _helper_lifetime_repeated(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    *,
    executions: int,
    changed: bool,
) -> None:
    helper = test_reload_source._Route(root, "reload_helper", route)
    helper.write(_SCALAR_OLD)
    module = helper.load(monkeypatch)
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper)
    _helper_lifetime_assert(pipeline, root, helper, digest=xxhash.xxh64(_SCALAR_OLD).hexdigest())
    for execution in range(1, executions):
        helper.write(_SCALAR_NEW if changed and execution % 2 else _SCALAR_OLD)
        helper.reload(module, monkeypatch)
        assert pipeline.get_stage("row23/stage")["func"]() == "old"
        _helper_lifetime_assert(pipeline, root, helper)


@final
class _ScalarPause:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> None:
        self.entered.set()
        source_races.wait(self.release)


def _helper_lifetime_overlap(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = test_reload_source._Route(root, "reload_helper", route)
    helper.write(_SCALAR_OLD)
    codes = _ModuleCodeRefs(helper.path)
    module = source_races._profiled(codes, functools.partial(helper.load, monkeypatch))
    retired = weakref.ref(module)
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper)
    _helper_lifetime_assert(pipeline, root, helper, digest=xxhash.xxh64(_SCALAR_OLD).hexdigest())
    pause = _ScalarPause()
    bridge = types.ModuleType("reload_bridge")
    vars(bridge)["pause"] = pause
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    helper.write(_SCALAR_OLD + b"import reload_bridge\nreload_bridge.pause()\n")
    outer = source_races.Call(
        functools.partial(source_races._profiled, codes, functools.partial(helper.execute, module))
    ).start()
    try:
        source_races.wait(pause.entered)
        helper.write(_SCALAR_NEW)
        source_races._profiled(codes, functools.partial(helper.execute, module))
        _helper_lifetime_assert(pipeline, root, helper)
    finally:
        pause.release.set()
        outer.join()
    _helper_lifetime_assert(pipeline, root, helper)
    sys.modules.pop(helper.name)
    del outer, module
    _helper_lifetime_collect(retired, codes)
    assert pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(pipeline, root, helper)


def _helper_lifetime_unobserved(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = test_reload_source._Route(root, "reload_helper", route)
    helper.write(_SCALAR_OLD)
    loader = (
        zipimport.zipimporter(str(helper.archive))
        if route == "zip"
        else importlib.machinery.SourceFileLoader(helper.name, str(helper.path))
    )
    codes = _ModuleCodeRefs(helper.path)
    monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
    module = source_races._profiled(
        codes,
        functools.partial(
            source_races.import_with, helper.name, cast("Any", loader), str(helper.path)
        ),
    )
    assert helper.name not in loaded_source.digests()
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper)
    helper.write(_SCALAR_NEW)
    source_races._profiled(codes, functools.partial(helper.execute, module))
    assert pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(pipeline, root, helper)
    retired = weakref.ref(module)
    sys.modules.pop(helper.name)
    del module
    _helper_lifetime_collect(retired, codes)
    _helper_lifetime_assert(pipeline, root, helper)


def _helper_lifetime_scalar(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    *,
    intermediate: bool,
) -> None:
    case = _helper_lifetime_retire(root, monkeypatch, route, intermediate=intermediate)
    assert case.pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(case.pipeline, root, case.helper)


def _helper_lifetime_replacement(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    case = _helper_lifetime_retire(root, monkeypatch, route)
    _helper_lifetime_assert(case.pipeline, root, case.helper)
    fresh = case.helper.load(monkeypatch)
    current = _helper_lifetime_pipeline(root, monkeypatch, case.helper)
    assert fresh.VALUE == current.get_stage("row23/stage")["func"]() == "new"
    assert case.pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(current, root, case.helper)
    _helper_lifetime_assert(case.pipeline, root, case.helper)


def _helper_lifetime_all_stages_die(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    case = _helper_lifetime_retire(root, monkeypatch, route)
    helper, codes, retired = case.helper, case.codes, case.retired
    stage_ref = weakref.ref(case.pipeline.get_stage("row23/stage")["func"])
    pipeline_ref = weakref.ref(case.pipeline)
    stage_module_ref = weakref.ref(sys.modules.pop("reload_stage"))
    del case
    _helper_lifetime_collect(retired, codes)
    assert stage_ref() is None, "no old declaring stage may survive this case"
    assert pipeline_ref() is None
    assert stage_module_ref() is None
    fresh = helper.load(monkeypatch)
    current = _helper_lifetime_pipeline(root, monkeypatch, helper)
    assert current.get_stage("row23/stage")["func"]() == fresh.VALUE == "new"
    _helper_lifetime_assert(current, root, helper)


def _helper_lifetime_fresh_report(root: pathlib.Path, route: str) -> dict[str, Any]:
    with project.bound_root(root), pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "dont_write_bytecode", True)
        helper = test_reload_source._Route(root, "reload_helper", route)
        module = helper.load(patch)
        pipeline = _helper_lifetime_pipeline(root, patch, helper)
        manifests = _helper_lifetime_assert(
            pipeline, root, helper, digest=xxhash.xxh64(_SCALAR_NEW).hexdigest()
        )
        assert pipeline.get_stage("row23/stage")["func"]() == module.VALUE == "new"
        return {"output": module.VALUE, "manifests": manifests}


def _helper_lifetime_fresh(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    case = _helper_lifetime_retire(root, monkeypatch, route)
    _helper_lifetime_assert(case.pipeline, root, case.helper)
    program = (
        f"import sys; sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
        "import json\nimport pathlib\n"
        "from tests.fingerprint import test_file_hash_source_owners as cases\n"
        f"print(json.dumps(cases._helper_lifetime_fresh_report("
        f"pathlib.Path({str(root)!r}), {route!r})))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], cwd=root, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["output"] == "new"
    assert report["manifests"]
    _helper_lifetime_assert(case.pipeline, root, case.helper)


def _helper_lifetime_fork_child(
    root: pathlib.Path, case: _ScalarRetirement, report_path: pathlib.Path
) -> None:
    manifests = _helper_lifetime_assert(case.pipeline, root, case.helper)
    assert case.pipeline.get_stage("row23/stage")["func"]() == "old"
    report_path.write_text(json.dumps(manifests))


def _helper_lifetime_fork(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    case = _helper_lifetime_retire(root, monkeypatch, route)
    report = root / "fork.json"
    child = multiprocessing.get_context("fork").Process(
        target=_helper_lifetime_fork_child, args=(root, case, report)
    )
    child.start()
    child.join(60)
    assert not child.is_alive(), "forked reader must finish"
    assert child.exitcode == 0
    assert json.loads(report.read_text())
    _helper_lifetime_assert(case.pipeline, root, case.helper)


def _helper_lifetime_different_file(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    case = _helper_lifetime_retire(root, monkeypatch, route)
    (root / "different").mkdir()
    other = test_reload_source._Route(root / "different", case.helper.name, route)
    other.write(_SCALAR_NEW)
    module = other.load(monkeypatch)
    clean = _helper_lifetime_pipeline(root, monkeypatch, other)
    assert clean.get_stage("row23/stage")["func"]() == module.VALUE == "new"
    _helper_lifetime_assert(clean, root, other, digest=xxhash.xxh64(_SCALAR_NEW).hexdigest())
    assert case.pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(case.pipeline, root, case.helper)


def _helper_lifetime_alias(
    root: pathlib.Path, route: str, spelling: str
) -> tuple[test_reload_source._Route, test_reload_source._Route, pathlib.Path]:
    first, second = root / "first", root / "second"
    (first / "nested").mkdir(parents=True)
    (second / "nested").mkdir(parents=True)
    link = root / "alias"
    if spelling == "symlink-dotdot":
        link.symlink_to(first / "nested", target_is_directory=True)
        directory = link / ".."
    else:
        link.symlink_to(first, target_is_directory=True)
        directory = link
    helper = test_reload_source._Route(directory, "reload_helper", route)
    other = test_reload_source._Route(second, helper.name, route)
    other.write(_SCALAR_NEW)
    return helper, other, link


def _helper_lifetime_retarget(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper, other, link = _helper_lifetime_alias(root, route, "symlink")
    case = _helper_lifetime_retire(root, monkeypatch, route, helper=helper)
    assert loaded_source.file_record(str(helper.path)) is None
    link.unlink()
    link.symlink_to(root / "second", target_is_directory=True)
    fresh = other.load(monkeypatch)
    clean = _helper_lifetime_pipeline(root, monkeypatch, other)
    assert clean.get_stage("row23/stage")["func"]() == fresh.VALUE == "new"
    _helper_lifetime_assert(clean, root, other, digest=xxhash.xxh64(_SCALAR_NEW).hexdigest())
    # No ordinary alias record remains to distinguish this spelling from its new target.
    assert loaded_source.file_record(str(helper.path)) is None
    assert case.pipeline.get_stage("row23/stage")["func"]() == "old"
    _helper_lifetime_assert(case.pipeline, root, helper)


def _helper_lifetime_retarget_loaded_alias(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    *,
    live_code: bool,
) -> None:
    helper, other, link = _helper_lifetime_alias(root, route, "symlink")
    retained = None
    retained_code = None
    if live_code:
        first_source = _SCALAR_OLD + test_reload_source._OLD
        helper.write(first_source)
        codes = _ModuleCodeRefs(helper.path)
        module = source_races._profiled(codes, functools.partial(helper.load, monkeypatch))
        retired = weakref.ref(module)
        retained = cast("types.FunctionType", module.value)
        retained_code = weakref.ref(retained.__code__)
        old = _helper_lifetime_pipeline(root, monkeypatch, helper)
        _helper_lifetime_assert(old, root, helper, digest=xxhash.xxh64(first_source).hexdigest())
        helper.write(_SCALAR_NEW + test_reload_source._REPLACEMENT)
        source_races._profiled(codes, functools.partial(helper.reload, module, monkeypatch))
        assert module.value is retained
        sys.modules.pop(helper.name)
        del module
        _helper_lifetime_collect(retired, codes)
        assert retained_code() is retained.__code__, "old F code must remain live"
    else:
        case = _helper_lifetime_retire(root, monkeypatch, route, helper=helper)
        old = case.pipeline
    assert old.get_stage("row23/stage")["func"]() == "old"
    assert loaded_source.file_record(str(helper.path)) is None
    link.unlink()
    link.symlink_to(root / "second", target_is_directory=True)

    # G is loaded through the reused spelling A, not through its direct origin.
    fresh = helper.load(monkeypatch)
    assert fresh.VALUE == "new"
    direct_g = _helper_lifetime_pipeline(root, monkeypatch, other)
    assert direct_g.get_stage("row23/stage")["func"]() == "new"
    expected = xxhash.xxh64(_SCALAR_NEW).hexdigest()
    _helper_lifetime_assert(direct_g, root, other, digest=expected)

    first = test_reload_source._Route(root / "first", helper.name, route)
    direct_f = _helper_lifetime_pipeline(root, monkeypatch, first)
    _helper_lifetime_assert(direct_f, root, first)
    new_alias = _helper_lifetime_pipeline(root, monkeypatch, helper)
    assert new_alias.get_stage("row23/stage")["func"]() == "new"
    _helper_lifetime_assert(new_alias, root, helper)
    _helper_lifetime_assert(old, root, helper)
    _helper_lifetime_assert(direct_g, root, other, digest=expected)
    if retained is not None:
        assert retained_code is not None and retained_code() is retained.__code__
        assert retained() == "old"


def _helper_lifetime_failed_load(
    helper: test_reload_source._Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="body failed"):
        helper.load(monkeypatch)


def _helper_lifetime_unknown(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    *,
    failure: str,
) -> None:
    helper = test_reload_source._Route(root, "reload_helper", route)
    helper.write(_SCALAR_OLD)
    if failure == "failed":
        helper.write(_SCALAR_OLD + b"raise RuntimeError('body failed')\n")
        _helper_lifetime_failed_load(helper, monkeypatch)
    else:
        loader = test_reload_source._UnrecordedLoader(str(helper.path), _SCALAR_OLD)
        monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
        source_races.import_with(helper.name, loader, str(helper.path))
        if failure == "missing":
            (helper.archive if route == "zip" else helper.path).unlink()
        loaded_source.record_unseen_modules()
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper, definition=_LITERAL_STAGE)
    assert pipeline.get_stage("row23/stage")["func"]() == "literal"
    _helper_lifetime_assert(pipeline, root, helper)


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_helper_lifetime_disk, id="L0-unrecorded-disk-and-missing"),
        pytest.param(_helper_lifetime_once, id="L1-one-recorded-run"),
        pytest.param(
            functools.partial(_helper_lifetime_repeated, executions=2, changed=False),
            id="L2-second-equal",
        ),
        pytest.param(
            functools.partial(_helper_lifetime_repeated, executions=2, changed=True),
            id="L2-second-changed",
        ),
        pytest.param(
            functools.partial(_helper_lifetime_repeated, executions=3, changed=False),
            id="L2-third-equal",
        ),
        pytest.param(
            functools.partial(_helper_lifetime_repeated, executions=3, changed=True),
            id="L2-third-changed",
        ),
        pytest.param(_helper_lifetime_overlap, id="L3-overlap"),
        pytest.param(_helper_lifetime_unobserved, id="L3-earlier-unobserved-run"),
        pytest.param(
            functools.partial(_helper_lifetime_scalar, intermediate=True),
            id="L4-scalar-retired-after-request",
        ),
        pytest.param(
            functools.partial(_helper_lifetime_scalar, intermediate=False),
            id="L4-scalar-retired-without-request",
        ),
        pytest.param(_helper_lifetime_replacement, id="L5-fresh-object-same-file"),
        pytest.param(_helper_lifetime_all_stages_die, id="L6-all-old-stages-dead"),
        pytest.param(_helper_lifetime_fresh, id="L7-fresh-interpreter"),
        pytest.param(_helper_lifetime_fork, id="L8-fork-without-exec"),
        pytest.param(_helper_lifetime_different_file, id="L9-clean-different-file-same-name"),
        pytest.param(_helper_lifetime_retarget, id="L10-retarget-after-alias-prune"),
        pytest.param(
            functools.partial(_helper_lifetime_retarget_loaded_alias, live_code=False),
            id="L10-retarget-load-through-alias-retired",
        ),
        pytest.param(
            functools.partial(_helper_lifetime_retarget_loaded_alias, live_code=True),
            id="L10-retarget-load-through-alias-live-code",
        ),
        pytest.param(
            functools.partial(_helper_lifetime_unknown, failure="missing"), id="L11-missing-source"
        ),
        pytest.param(
            functools.partial(_helper_lifetime_unknown, failure="failed"), id="L11-failed-body"
        ),
        pytest.param(
            functools.partial(_helper_lifetime_unknown, failure="unknown"),
            id="L11-unreadable-loader",
        ),
    ],
)
def test_file_hash_run_history_survives_retirement(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str, case: "_LifetimeCase"
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    with project.bound_root(root):
        case(root, monkeypatch, route)


def _helper_lifetime_worker_info(
    root: pathlib.Path, pipeline: compose.Pipeline
) -> worker.WorkerStageInfo:
    info = core.prepare_worker_info(
        pipeline.get_stage("row23/stage"),
        pipeline,
        overrides={},
        run_id="retirement",
        force=False,
        no_commit=False,
        project_root=root,
        default_state_dir=root / ".pivot",
        store_spec=store_mod.StoreSpec(
            project_root=str(root),
            pipeline_name=pipeline.name,
            input_bindings=pipeline.input_bindings,
            cache_dir=str(root / ".pivot" / "cache" / "files"),
            checkout_modes=[cache.CheckoutMode.COPY],
        ),
        pickle_trials={},
    )
    info["fingerprint"] = dict(info["fingerprint"])
    if "loaded_sources" in info:
        info["loaded_sources"] = dict(info["loaded_sources"])
    return info


@final
class _RunCacheReads:
    def __init__(self) -> None:
        self.local = 0
        self.remote = list[str]()

    def __call__(self, frame: types.FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is state.StateDB.lookup_run_cache.__code__:
            self.local += 1

    def read_remote(self, key: str, _objects: pathlib.Path) -> None:
        self.remote.append(key)


def _helper_lifetime_worker_tiers(
    root: pathlib.Path, manifest: dict[str, str], *, reusable: bool
) -> None:
    test_reload_source._helper_assert_reuse(manifest, reusable=reusable)
    with state.StateDB(root / ".pivot") as db:
        generation = test_worker_skip_tiers._GenerationCase(root, db)
        generation.lock_data["code_manifest"] = dict(manifest)
        assert generation.can_skip(fingerprint=manifest) is reusable
        reads = _RunCacheReads()
        store = store_mod.WorkspaceStore(
            project_root=root,
            pipeline_name="retirement",
            input_bindings={},
            cache_dir=root / ".pivot" / "cache" / "files",
        )
        request = worker.RunCacheStage(
            name="row23/stage",
            deps={},
            outs=[],
            incremental=False,
            unsafe_fingerprint=False,
            force=False,
            code_manifest=dict(manifest),
            params={},
            dep_hashes={},
            hashed_dirs={},
            lock_data=None,
            instance_of=None,
        )
        taken = source_races._profiled(
            reads,
            functools.partial(
                worker.take_run_cache_row,
                request,
                store,
                db,
                state_dir=root / ".pivot",
                project_root=root,
                read_remote=reads.read_remote,
                restore=False,
                unit=contextlib.nullcontext,
                commit=lambda restored: restored,
            ),
        )
        assert taken is None
        assert bool(reads.local) is reusable, "native refusal must precede local run-cache reads"
        assert bool(reads.remote) is reusable, "native refusal must precede remote run-cache reads"


def _helper_lifetime_worker_trust(
    root: pathlib.Path,
    info: worker.WorkerStageInfo,
    *,
    unreadable: set[str],
) -> None:
    frozen = dict(info["fingerprint"])
    effective = worker._effective_source_fingerprint(info, frozen)
    assert test_reload_source._helper_native_unreadable(effective) == unreadable, effective
    _helper_lifetime_worker_tiers(root, effective, reusable=not unreadable)
    edited, refused = worker._untrusted_modules(
        info, frozen, frozenset(), worker._StageImports(frozenset()), root
    )
    if not unreadable:
        assert edited == []
    assert set(refused) == unreadable, "the outgoing lock must retain the local refusal"
    assert info["fingerprint"] == frozen, "worker checks must not mutate the coordinator payload"


def _helper_lifetime_worker_case(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str, spelling: str
) -> None:
    link = None
    if spelling == "direct":
        helper = test_reload_source._Route(root, "reload_helper", route)
        (root / "second").mkdir()
        other = test_reload_source._Route(root / "second", helper.name, route)
        other.write(_SCALAR_NEW)
    else:
        helper, other, link = _helper_lifetime_alias(root, route, spelling)
    helper.write(_SCALAR_OLD)
    codes = _ModuleCodeRefs(helper.path)
    module = source_races._profiled(codes, functools.partial(helper.load, monkeypatch))
    retired = weakref.ref(module)
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper)
    _helper_lifetime_assert(pipeline, root, helper, digest=xxhash.xxh64(_SCALAR_OLD).hexdigest())
    frozen = _helper_lifetime_worker_info(root, pipeline)
    original = dict(frozen["fingerprint"])
    loaded_source.set_coordinator(loaded_source.digests())
    _helper_lifetime_worker_trust(root, frozen, unreadable=set[str]())

    # Equal bytes distinguish a local execution fact from coordinator/disk digest comparison.
    source_races._profiled(codes, functools.partial(helper.reload, module, monkeypatch))
    assert module.VALUE == pipeline.get_stage("row23/stage")["func"]() == "old"
    sys.modules.pop(helper.name)
    del module
    _helper_lifetime_collect(retired, codes)
    assert loaded_source.file_record(str(helper.path)) is None
    if link is not None:
        link.unlink()
        target = root / "second" / "nested" if spelling == "symlink-dotdot" else root / "second"
        link.symlink_to(target, target_is_directory=True)
    _helper_lifetime_worker_trust(root, frozen, unreadable={helper.name})
    assert frozen["fingerprint"] == original

    current_module = (other if link is None else helper).load(monkeypatch)
    current = _helper_lifetime_pipeline(root, monkeypatch, other)
    assert current.get_stage("row23/stage")["func"]() == current_module.VALUE == "new"
    clean_info = _helper_lifetime_worker_info(root, current)
    _helper_lifetime_worker_trust(root, clean_info, unreadable=set[str]())
    _helper_lifetime_worker_trust(root, frozen, unreadable={helper.name})

    # This is a real AST fingerprint, not a file-hash manifest with its flag changed.
    ast_pipeline = _helper_lifetime_pipeline(root, monkeypatch, other, file_hash=False)
    ast_info = _helper_lifetime_worker_info(root, ast_pipeline)
    assert not ast_info["no_fingerprint"]
    assert any(key.startswith("self:") for key in ast_info["fingerprint"])
    assert ast_info["func"]() == "new"
    _helper_lifetime_worker_trust(root, ast_info, unreadable=set[str]())


def _helper_lifetime_worker_retarget_before_freeze(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper, other, link = _helper_lifetime_alias(root, route, "symlink-dotdot")
    helper.write(_SCALAR_OLD)
    codes = _ModuleCodeRefs(helper.path)
    module = source_races._profiled(codes, functools.partial(helper.load, monkeypatch))
    retired = weakref.ref(module)
    pipeline = _helper_lifetime_pipeline(root, monkeypatch, helper)
    assert pipeline.get_stage("row23/stage")["func"]() == "old"

    # Retarget before the first fingerprint: the portable key now names G, while the original
    # declared spelling still selects F's loaded record.
    link.unlink()
    link.symlink_to(root / "second" / "nested", target_is_directory=True)
    old_digest = xxhash.xxh64(_SCALAR_OLD).hexdigest()
    _helper_lifetime_assert(pipeline, root, helper, digest=old_digest)
    frozen = _helper_lifetime_worker_info(root, pipeline)
    g_key = f"file:{other.path.relative_to(root)}"
    assert frozen["fingerprint"][g_key] == old_digest, frozen["fingerprint"]
    original = dict(frozen["fingerprint"])
    loaded_source.set_coordinator(loaded_source.digests())
    _helper_lifetime_worker_trust(root, frozen, unreadable=set[str]())

    # Equal bytes, through F's direct origin: the retargeted alias would also touch G.
    first = test_reload_source._Route(root / "first", helper.name, route)
    source_races._profiled(codes, functools.partial(first.execute, module))
    assert len(codes.refs) == 2, "both real module bodies must have executed"
    assert module.VALUE == pipeline.get_stage("row23/stage")["func"]() == "old"
    sys.modules.pop(helper.name)
    del module
    _helper_lifetime_collect(retired, codes)
    assert loaded_source.file_record(str(helper.path)) is None
    assert loaded_source.file_record(str(first.path)) is None
    _helper_lifetime_worker_trust(root, frozen, unreadable={helper.name})
    assert frozen["fingerprint"] == original
    _helper_lifetime_assert(pipeline, root, helper)

    current_module = other.load(monkeypatch)
    current = _helper_lifetime_pipeline(root, monkeypatch, other)
    assert current.get_stage("row23/stage")["func"]() == current_module.VALUE == "new"
    new_digest = xxhash.xxh64(_SCALAR_NEW).hexdigest()
    _helper_lifetime_assert(current, root, other, digest=new_digest)
    clean_info = _helper_lifetime_worker_info(root, current)
    assert clean_info["fingerprint"][g_key] == new_digest, clean_info["fingerprint"]
    _helper_lifetime_worker_trust(root, clean_info, unreadable=set[str]())
    _helper_lifetime_worker_trust(root, frozen, unreadable={helper.name})
    _helper_lifetime_assert(pipeline, root, helper)


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            functools.partial(_helper_lifetime_worker_case, spelling="direct"), id="direct"
        ),
        pytest.param(
            functools.partial(_helper_lifetime_worker_case, spelling="symlink"), id="symlink"
        ),
        pytest.param(
            functools.partial(_helper_lifetime_worker_case, spelling="symlink-dotdot"),
            id="symlink-dotdot",
        ),
        pytest.param(
            _helper_lifetime_worker_retarget_before_freeze,
            id="symlink-dotdot-retargeted-before-freeze",
        ),
    ],
)
def test_worker_file_hash_retirement_refuses_frozen_clean_payload(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str, case: "_LifetimeCase"
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    with project.bound_root(root):
        case(root, monkeypatch, route)
