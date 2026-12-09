import functools
import gc
import importlib.abc
import importlib.machinery
import pathlib
import sys
import threading
import types
import weakref
import zipimport
from typing import TYPE_CHECKING, NamedTuple, cast, final

import pytest
import xxhash
from tests.fingerprint import source_races, test_reload_source

from pivot import (
    api,
    compose,
    decorators,
    discovery,
    loaded_source,
    project,
    skip,
    source_types,
)
from pivot.executor import core, worker
from pivot.storage import cache
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    from collections.abc import Callable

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


class _CustomSourceFileLoader(importlib.machinery.SourceFileLoader):
    """Distinct SourceFileLoader subclass that Pivot cannot trust to run only its source."""


def _helper_wrapped_untrusted_loader(
    helper: test_reload_source._Route,
) -> discovery._RecordingLoader:
    if helper.route == "project":
        return discovery._RecordingLoader(_CustomSourceFileLoader(helper.name, str(helper.path)))
    importer = zipimport.zipimporter(str(helper.archive))
    importer.invalidate_caches()
    return discovery._RecordingLoader(
        source_races.ProxyLoader(cast("importlib.abc.Loader", cast("object", importer)))
    )


def _helper_worker_info(root: pathlib.Path, pipeline: compose.Pipeline) -> worker.WorkerStageInfo:
    info = core.prepare_worker_info(
        pipeline.get_stage("row23/stage"),
        pipeline,
        overrides={},
        run_id="untrusted-owner",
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


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
@pytest.mark.parametrize(
    "after_action",
    [
        pytest.param(_helper_pop_and_prune, id="pop-prune"),
        pytest.param(_helper_replace_same_file_and_prune, id="same-file-clean-replacement"),
    ],
)
def test_file_hash_keeps_unreadable_for_live_wrapped_untrusted_loader_after_prune_or_replacement(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    after_action: "_AfterAction",
) -> None:
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        helper = test_reload_source._Route(root, "reload_helper", route)
        helper.write(test_reload_source._OLD)
        monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
        module_a = source_races.import_with(
            helper.name, _helper_wrapped_untrusted_loader(helper), str(helper.path)
        )
        alive = weakref.ref(module_a)
        owner = loaded_source.snapshot().owners[id(module_a)]
        assert (
            owner.executions,
            owner.completed,
            owner.poisoned,
            owner.failed,
            owner.unreadable,
        ) == (1, 1, False, False, True), owner

        pipeline = test_reload_source._helper_row23_pipeline(root, monkeypatch, helper)
        info = pipeline.get_stage("row23/stage")
        assert info["func"]() == "old"
        before = dict(pipeline.ensure_fingerprint(info["name"]))
        test_reload_source._helper_row23_assert_unreadable(before, helper, root)

        after_action(helper, test_reload_source._NEW, monkeypatch)
        assert alive() is module_a, "the unreadable module object must stay alive"
        assert info["func"]() == "old", "stage must still execute the unreadable module's code"
        assert helper.name in loaded_source.modules_without_one_run({str(helper.path)})

        after = dict(pipeline.ensure_fingerprint(info["name"]))
        test_reload_source._helper_row23_assert_unreadable(after, helper, root)
        uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
        test_reload_source._helper_row23_assert_unreadable(uncached, helper, root)
        assert after == uncached == before

        # Warm worker must also refuse reuse for a clean frozen coordinator payload.
        worker_info = _helper_worker_info(root, pipeline)
        clean_digests = dict(loaded_source.digests())
        clean_digests.setdefault(
            helper.name, source_races.text(helper.path, test_reload_source._NEW)
        )
        loaded_source.set_coordinator(clean_digests)
        clean_manifest = {
            key: value
            for key, value in worker_info["fingerprint"].items()
            if not key.startswith(skip.UNREADABLE_SOURCE_KEY_PREFIX)
        }
        clean_manifest[f"file:{helper.path.relative_to(root)}"] = xxhash.xxh64(
            test_reload_source._NEW
        ).hexdigest()
        worker_info["fingerprint"] = dict(clean_manifest)
        worker_info["loaded_sources_token"] = loaded_source._token_of(clean_digests)
        if "loaded_sources" in worker_info:
            del worker_info["loaded_sources"]

        checked_manifest, _used = worker._used_modules(worker_info, clean_manifest, root)
        assert test_reload_source._helper_native_unreadable(checked_manifest) == {helper.name}, (
            checked_manifest
        )
        effective = worker._effective_source_fingerprint(worker_info, clean_manifest)
        assert test_reload_source._helper_native_unreadable(effective) == {helper.name}, effective
        test_reload_source._helper_assert_reuse(effective, reusable=False)
        edited, refused = worker._untrusted_modules(
            worker_info, clean_manifest, frozenset(), worker._StageImports(frozenset()), root
        )
        assert edited == []
        assert refused == [helper.name]
        assert worker_info["fingerprint"] == clean_manifest


_FAILS_AFTER_CLASS = (
    b'class Config:\n    X = "old"\n\n\nraise RuntimeError("after the class statement")\n'
)
_RUNS_AGAIN = b'class Config:\n    X = "new"\n'


@final
class _FileCodes:
    """A profile function that keeps a weak reference to each code object run from one file."""

    def __init__(self, path: pathlib.Path) -> None:
        self.filename = str(path)
        self.names = set[str]()
        self.refs = list[weakref.ReferenceType[types.CodeType]]()

    def __call__(self, frame: types.FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code.co_filename == self.filename:
            self.names.add(frame.f_code.co_name)
            self.refs.append(weakref.ref(frame.f_code))


def _helper_fail_after_class(
    helper: test_reload_source._Route, monkeypatch: pytest.MonkeyPatch, codes: _FileCodes
) -> None:
    """Run a fresh module object once through the real loader; its body raises after its class."""
    helper.write(_FAILS_AFTER_CLASS)
    with pytest.raises(RuntimeError, match="after the class statement"):
        source_races._profiled(codes, functools.partial(helper.load, monkeypatch))
    assert {"<module>", "Config"} <= codes.names, codes.names
    owner = loaded_source.snapshot().owners[id(sys.modules[helper.name])]
    assert (owner.executions, owner.completed, owner.failed) == (1, 1, True), owner
    assert loaded_source.file_record(str(helper.path)) == "", "a failed run records no bytes"


def _helper_retire(helper: test_reload_source._Route, codes: _FileCodes) -> None:
    """Pop the helper's module object and prune until it, its record and its code are gone."""
    retired = weakref.ref(sys.modules.pop(helper.name))
    # Each round frees the next holder: the failed run's traceback, then the payload that holds
    # the popped module, then its classes' reference cycles, whose markers the last prune sees.
    for _ in range(3):
        gc.collect()
        loaded_source.prune()
    assert retired() is None, "the helper's module object must die, not merely leave sys.modules"
    assert all(ref() is None for ref in codes.refs), "every code object run from the file must die"
    assert loaded_source.file_record(str(helper.path)) is None
    assert helper.name not in loaded_source.digests()


def _helper_class_outliving_failed_run(
    helper: test_reload_source._Route, monkeypatch: pytest.MonkeyPatch
) -> type:
    """The class a failed run defined, returned after that run's module, code and record die."""
    codes = _FileCodes(helper.path)
    _helper_fail_after_class(helper, monkeypatch, codes)
    held = cast("type", vars(sys.modules[helper.name])["Config"])
    _helper_retire(helper, codes)
    return held


def _helper_marker_entries(
    state: source_types.Payload, helper: test_reload_source._Route
) -> list[source_types.ClassMarker]:
    return [entry for entry in state.markers.values() if entry.loaded.module == helper.name]


def _helper_failed_runs_marker(helper: test_reload_source._Route) -> source_types.ClassMarker:
    """The helper's one recorded class marker, whose owner failed its only execution."""
    state = loaded_source.snapshot()
    entries = _helper_marker_entries(state, helper)
    assert len(entries) == 1, entries
    owner = state.history[entries[0].owner]
    assert (owner.executions, owner.failed) == (1, True), owner
    return entries[0]


def _helper_declared_pipeline(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, helper: test_reload_source._Route
) -> compose.Pipeline:
    """A file-hash stage that declares the helper's file and holds nothing the helper defined."""
    declared = str(helper.path.relative_to(root))
    source = (
        b"import pivot\n\n\n"
        + f"@pivot.no_fingerprint(code_deps=[{declared!r}])\n".encode()
        + b'def stage() -> str:\n    return "declared"\n'
        + b"\n\nwith pivot.Pipeline('declared') as pipeline:\n    pivot.stage(stage)()\n"
    )
    stage = test_reload_source._helper_stage(root, monkeypatch, source)
    return cast("compose.Pipeline", stage.__globals__["pipeline"])


def _helper_assert_declared_file_refused(
    pipeline: compose.Pipeline, helper: test_reload_source._Route, root: pathlib.Path
) -> None:
    assert loaded_source.modules_without_one_run({str(helper.path)}) == {helper.name}
    info = pipeline.get_stage("declared/stage")
    assert info["func"]() == "declared"
    cached = dict(pipeline.ensure_fingerprint(info["name"]))
    test_reload_source._helper_row23_assert_unreadable(cached, helper, root)
    uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert uncached == cached


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
def test_file_hash_keeps_unreadable_while_a_failed_runs_class_holds_its_only_marker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """A class that outlives its module's failed run keeps the declared file refused through its
    live marker alone: no repeated-file fact, record, module object or code remains."""
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        helper = test_reload_source._Route(root, "reload_helper", route)
        held = _helper_class_outliving_failed_run(helper, monkeypatch)
        pipeline = _helper_declared_pipeline(root, monkeypatch, helper)
        entry = _helper_failed_runs_marker(helper)
        assert vars(held)["__firstlineno__"] is entry.marker, "the class must hold the marker"
        repeated = loaded_source.snapshot().repeated_files
        assert not any(helper.name in names for names in repeated.values()), repeated

        _helper_assert_declared_file_refused(pipeline, helper, root)
        assert vars(held)["X"] == "old", "the class must stay alive through the reads"


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
def test_file_hash_ignores_an_orphan_marker_of_a_failed_run_that_prune_has_not_reclaimed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """Once nothing holds a failed run's class marker, its still-recorded entry supplies no
    refusal for the declared file, which has no repeated-file fact."""
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        helper = test_reload_source._Route(root, "reload_helper", route)
        held = _helper_class_outliving_failed_run(helper, monkeypatch)
        marker_id = id(vars(held)["__firstlineno__"])
        retired = weakref.ref(held)
        del held
        gc.collect()
        assert retired() is None, "no holder may keep the failed run's class alive"

        # No prune or other publication ran since the class died, so its entry is still recorded.
        entry = _helper_failed_runs_marker(helper)
        assert id(entry.marker) == marker_id, "the dead class's marker entry must remain"
        repeated = loaded_source.snapshot().repeated_files
        assert not any(helper.name in names for names in repeated.values()), repeated

        assert loaded_source.modules_without_one_run({str(helper.path)}) == set(), (
            "an orphan marker must not refuse its declared file"
        )


@pytest.mark.parametrize("route", test_reload_source._ROUTES)
def test_file_hash_keeps_unreadable_for_a_twice_run_file_after_its_markers_and_code_die(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """A module object that ran twice keeps its declared file refused through the repeated-file
    fact after its classes, markers, code and module object die and prune reclaims them."""
    root = tmp_path.resolve()
    (root / ".pivot").mkdir()
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    with project.bound_root(root):
        helper = test_reload_source._Route(root, "reload_helper", route)
        codes = _FileCodes(helper.path)
        _helper_fail_after_class(helper, monkeypatch, codes)
        module = sys.modules[helper.name]
        first = weakref.ref(vars(module)["Config"])
        helper.write(_RUNS_AGAIN)
        source_races._profiled(codes, functools.partial(helper.reload, module, monkeypatch))
        second = weakref.ref(vars(module)["Config"])
        assert module.Config.X == "new"
        assert any(
            vars(module.Config)["__firstlineno__"] is entry.marker
            for entry in _helper_marker_entries(loaded_source.snapshot(), helper)
        ), "the second run's class must hold a recorded marker"
        assert helper.name in loaded_source.snapshot().repeated_files[str(helper.path)]

        del module
        _helper_retire(helper, codes)
        assert first() is None and second() is None, "every class the file defined must die"
        assert not _helper_marker_entries(loaded_source.snapshot(), helper), (
            "prune must reclaim every dead marker"
        )
        assert helper.name in loaded_source.snapshot().repeated_files[str(helper.path)]

        pipeline = _helper_declared_pipeline(root, monkeypatch, helper)
        _helper_assert_declared_file_refused(pipeline, helper, root)
