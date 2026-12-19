from __future__ import annotations

import collections.abc
import copy
import linecache
import pickle
import sys
import threading
import types
from typing import TYPE_CHECKING, cast, final

import cloudpickle
import pytest
import xxhash
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, compose, discovery, fingerprint, loaded_source
from pivot import registry as pivot_registry

if TYPE_CHECKING:
    import pathlib

    from pivot import source_provenance

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


def test_pickled_included_stages_and_templates_drop_evidence_without_mutating_live_caches(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "pickle_pipeline", "project")
    route.write(
        b"from typing import Annotated\n"
        + b"from pivot import compose, loaders, stage_def\n\n\n"
        + b"class Options(stage_def.StageParams):\n    suffix: str = '!'\n\n\n"
        + b"with compose.Pipeline('child') as child:\n"
        + b"    RAW = child.input('raw.txt', t=str)\n"
        + b"    @compose.stage\n"
        + b"    def plan(raw: str = RAW) -> "
        + b"Annotated[dict[str, str], compose.directory, loaders.Text()]:\n"
        + b"        return {'one.txt': raw}\n"
        + b"    @compose.stage\n"
        + b"    def consume(entry: str, params: Options) -> str:\n"
        + b"        return entry + params.suffix\n"
        + b"    consume(child.map(plan()), params=Options())\n\n"
        + b"parent = compose.Pipeline('all')\n"
    )
    module = route.load(monkeypatch)
    child = cast("compose.Pipeline", module.child)
    parent = cast("compose.Pipeline", module.parent)
    child.ensure_fingerprint("child/plan")
    template = child.get_template("child/consume")
    with fingerprint.source_evidence(merge=False) as evidence:
        computed = api.stage_fingerprint("child/consume", template["info"])
    template["info"]["fingerprint"] = computed.manifest
    template["info"]["source_evidence"] = evidence
    parent.include(child)
    stage = parent.get_stage("child/plan")
    mapped = parent.get_template("child/consume")["info"]
    assert "source_evidence" in stage and "source_evidence" in mapped
    held_manifest = stage["fingerprint"]
    held_template_manifest = mapped["fingerprint"]
    cloned = copy.deepcopy(parent)
    cloned_stage = cloned.get_stage("child/plan")
    cloned_template = cloned.get_template("child/consume")["info"]
    assert "source_evidence" in cloned_stage and "source_evidence" in cloned_template
    assert cloned_stage["source_evidence"].revision is stage["source_evidence"].revision
    assert cloned_template["source_evidence"].current()
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps((parent, module.RAW))
        assert stage["fingerprint"] is held_manifest
        assert mapped["fingerprint"] is held_template_manifest
        assert stage["source_evidence"].current() and mapped["source_evidence"].current()
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    restored, restored_raw = cast(
        "tuple[compose.Pipeline, compose.ArtifactHandle]", pickle.loads(payload)
    )
    for pipeline in (restored, api.handle_pipeline(restored_raw)):
        for name in pipeline.list_stages():
            info = pipeline.get_stage(name)
            assert info["fingerprint"] is None
            assert "source_evidence" not in info
        for name in pipeline.list_templates():
            info = pipeline.get_template(name)["info"]
            assert info["fingerprint"] is None
            assert "source_evidence" not in info
    with restored:
        pass
    assert restored.list_stages() == parent.list_stages()
    assert restored.list_templates() == parent.list_templates()
    info = restored.get_template("child/consume")["info"]
    assert info["fingerprint"] is None and "source_evidence" not in info
    assert info["params"] is not None and mapped["params"] is not None
    assert info["params"].model_dump() == mapped["params"].model_dump()
    assert info["func"]("x", info["params"]) == "x!"
    restored_child = api.handle_pipeline(restored_raw)
    plan = cast("types.FunctionType", restored_child.get_stage("child/plan")["func"])
    assert plan.__defaults__ is not None and plan.__defaults__[0] is restored_raw
    assert plan("x") == {"one.txt": "x"}


def test_a_reentrant_source_publication_invalidates_the_old_package_mapping(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = source_races.Route(same_stat_project, "collections.bet2467_child", "project")
    helper.write(source_races.OLD)
    old = helper.load(monkeypatch)
    monkeypatch.setattr(collections, "bet2467_child", old, raising=False)
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import collections\n\n" + b"def stage():\n    return collections.bet2467_child.value()\n",
    )
    published = False

    def observe(frame: types.FrameType, event: str, _arg: object) -> None:
        nonlocal published
        caller = frame.f_back
        if (
            not published
            and event == "return"
            and frame.f_code.co_name == "find"
            and caller is not None
            and caller.f_code is fingerprint._memoized.__code__
            and caller.f_locals["obj"] is collections
        ):
            published = True
            helper.write(source_races.NEW)
            monkeypatch.setattr(collections, "bet2467_child", helper.load(monkeypatch))

    with fingerprint._collecting_sources() as sources, fingerprint.fingerprint_pass():
        found, _ = source_races._profiled(
            observe,
            lambda: fingerprint.until_current(lambda: source_races.fingerprint_stage(stage)),
        )
    assert published, "the real package mapping computation did not publish reentrantly"
    assert stage() == "new"
    assert sources[helper.path.name] == xxhash.xxh64(source_races.NEW).hexdigest()
    source_races.assert_selected(helper, found, source_races.NEW, source_races.NEW)
    assert found.manifest == source_races.fingerprint_stage(stage).manifest


@final
class _ReloadAfterSourceChecks:
    def __init__(
        self,
        check: collections.abc.Callable[
            [collections.abc.Mapping[int, source_provenance.SourceCheck]], bool
        ],
        helper: source_races.Route,
        module: types.ModuleType,
    ) -> None:
        self.check = check
        self.helper = helper
        self.module = module
        self.published = False

    def __call__(self, checks: collections.abc.Mapping[int, source_provenance.SourceCheck]) -> bool:
        current = self.check(checks)
        if current and not self.published:
            self.published = True
            self.helper.write(source_races.NEW)
            self.helper.reload(self.module)
        return current


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_source_evidence_rejects_a_publication_during_its_final_checks(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    module = helper.load(monkeypatch)
    kept = module.value
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
    )
    before = source_races.fingerprint_stage(stage)
    evidence = before.scope["source_evidence"]
    observer = _ReloadAfterSourceChecks(loaded_source.checks_current, helper, module)
    with monkeypatch.context() as patch:
        patch.setattr(loaded_source, "checks_current", observer)
        assert evidence.current() is False
    assert observer.published
    assert kept() == "old" and stage() == "new"
    assert loaded_source.checks_current(evidence.checks)
    assert loaded_source.getsource(kept) == source_races.OLD.decode()
    after = source_races.fingerprint_stage(stage)
    assert after.manifest != before.manifest
    assert after.scope["source_evidence"].current()
    assert not source_races.native_unreadable(after.manifest)


@final
class _PinGrowth:
    def __init__(self, function: types.FunctionType) -> None:
        self.function = function
        self.paused = threading.Event()
        self.release = threading.Event()
        self.armed = False

    def __call__(self, frame: types.FrameType, event: str, argument: object) -> None:
        if (
            event == "c_call"
            and frame.f_code is loaded_source._pin.__code__
            and argument is all
            and not self.armed
        ):
            self.armed = True
            self.paused.set()
            source_races.wait(self.release)

    def read(self) -> str:
        return loaded_source.getsource(self.function)

    def profiled(self) -> str:
        return source_races._profiled(self, self.read)


def test_public_source_read_repairs_a_concurrently_growing_pin(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(source_races.OLD)
    module = helper.load(monkeypatch)
    assert loaded_source.getsource(module.value) == source_races.OLD.decode()
    previous = linecache.cache[str(helper.path)]
    assert len(previous) == 4
    schedule = _PinGrowth(module.value)
    reader = source_races.Call(schedule.profiled).start()
    try:
        source_races.wait(schedule.paused)
        assert schedule.armed
        previous[2].append("corrupted pin grows\n")
    finally:
        schedule.release.set()
        result = reader.join()
    assert result == source_races.OLD.decode()
    repaired = linecache.cache[str(helper.path)]
    assert len(repaired) == 4
    assert repaired is not previous
    assert repaired[2] == source_races.OLD.decode().splitlines(keepends=True)


_ABA_CALLBACK_LOADER = (
    b"from collections.abc import Callable\n"
    b"import dataclasses\n"
    b"from pivot import loaders\n\n"
    b"@dataclasses.dataclass(frozen=True)\n"
    b"class CallbackWithExtra(loaders.Loader[str]):\n"
    b"    callback: Callable[[], object]\n"
    b"    extra: Callable[[], object]\n"
    b"    def load(self, path):\n"
    b"        return f'{self.callback()}:{self.extra()}'\n"
    b"    def save(self, value, path):\n"
    b"        path.write_text(value)\n"
)


def _helper_run_aba[T](
    call: collections.abc.Callable[[], T],
    *,
    should_mutate: collections.abc.Callable[[types.FrameType, str], bool],
    mutate: collections.abc.Callable[[], object],
    should_restore: collections.abc.Callable[[types.FrameType, str], bool],
    restore: collections.abc.Callable[[], object],
) -> tuple[T, int]:
    """Run `call` while flipping state A -> B -> A once; return `(result, compute_attempts)`."""
    attempts = 0
    mutated = False
    restored = False

    def observe(frame: types.FrameType, event: str, _arg: object) -> None:
        nonlocal attempts, mutated, restored
        if event == "call" and frame.f_code is pivot_registry._fingerprint_and_hashed.__code__:
            attempts += 1
        if not mutated and should_mutate(frame, event):
            mutate()
            mutated = True
        elif mutated and not restored and should_restore(frame, event):
            restore()
            restored = True

    try:
        result = source_races._profiled(observe, call)
    finally:
        if mutated and not restored:
            restore()
            restored = True
    assert mutated and restored, "ABA hook did not observe both mutation and restoration"
    return result, attempts


def test_stale_child_loader_aba_retries_and_preserves_unreadable_source_mark(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper_route = source_races.Route(same_stat_project, "aba_helper", "project")
    helper_route.write(b'def helper():\n    return "A"\n\n\ndef alt():\n    return "B"\n')
    helper_mod = helper_route.load(monkeypatch)

    loader_route = source_races.Route(same_stat_project, "aba_loader", "project")
    loader_route.write(_ABA_CALLBACK_LOADER)
    loader_mod = loader_route.load(monkeypatch)

    unreadable_path = same_stat_project / "aba_unreadable.py"
    unreadable_source = b"def extra():\n    return 99\n"
    unreadable_path.write_bytes(unreadable_source)
    monkeypatch.setitem(sys.modules, "aba_unreadable", types.ModuleType("aba_unreadable"))
    unreadable_mod = source_races.import_with(
        "aba_unreadable",
        discovery._RecordingLoader(
            source_races.UnrecordedLoader(str(unreadable_path), unreadable_source)
        ),
        str(unreadable_path),
    )

    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from aba_helper import helper\n\n\ndef stage():\n    return helper()\n",
    )
    helper_fn = cast("types.FunctionType", helper_mod.helper)
    code_a = helper_fn.__code__
    code_b = cast("types.FunctionType", helper_mod.alt).__code__
    loader_format = loader_mod.CallbackWithExtra(callback=helper_fn, extra=unreadable_mod.extra)

    def make_info() -> pivot_registry.RegistryStageInfo:
        info = helpers.registry_stage_info(stage)
        info["name"] = "aba/stale_child"
        info["deps"]["data"].format = loader_format
        return info

    revision_before = loaded_source.source_revision()
    computed, api_attempts = _helper_run_aba(
        lambda: api.stage_fingerprint("aba/stale_child", make_info(), use_manifest_cache=False),
        should_mutate=lambda frame, event: (
            event == "call" and frame.f_code is fingerprint._loader_manifest.__code__
        ),
        mutate=lambda: setattr(helper_fn, "__code__", code_b),
        should_restore=lambda frame, event: (
            event == "return" and frame.f_code is fingerprint._loader_manifest.__code__
        ),
        restore=lambda: setattr(helper_fn, "__code__", code_a),
    )

    fresh = api.stage_fingerprint("aba/stale_child", make_info(), use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision_before
    assert api_attempts >= 2
    assert computed.manifest == fresh
    assert source_races.native_unreadable(computed.manifest) == {"aba_unreadable"}
    source_races.assert_reuse(computed.manifest, reusable=False)

    registry = pivot_registry.StageRegistry()
    registry.add_existing(make_info())
    registry_manifest, reg_attempts = _helper_run_aba(
        lambda: registry.ensure_fingerprint("aba/stale_child"),
        should_mutate=lambda frame, event: (
            event == "call" and frame.f_code is fingerprint._loader_manifest.__code__
        ),
        mutate=lambda: setattr(helper_fn, "__code__", code_b),
        should_restore=lambda frame, event: (
            event == "return" and frame.f_code is fingerprint._loader_manifest.__code__
        ),
        restore=lambda: setattr(helper_fn, "__code__", code_a),
    )
    assert reg_attempts >= 2
    assert registry_manifest == fresh
    assert registry.ensure_fingerprint("aba/stale_child") == fresh
    assert source_races.native_unreadable(registry_manifest) == {"aba_unreadable"}
    source_races.assert_reuse(registry_manifest, reusable=False)


def test_within_scope_function_code_aba_retries_and_never_poisons_manifest_cache(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage_route = source_races.Route(same_stat_project, "aba_stage_code", "project")
    stage_route.write(b'def stage():\n    return "A"\n\n\ndef stage_b():\n    return "B"\n')
    stage_mod = stage_route.load(monkeypatch)
    stage_fn = cast("types.FunctionType", stage_mod.stage)
    code_a = stage_fn.__code__
    code_b = cast("types.FunctionType", stage_mod.stage_b).__code__
    hash_a = fingerprint.hash_function_ast(stage_fn)
    hash_b = fingerprint.hash_function_ast(stage_mod.stage_b)
    assert hash_a != hash_b
    fingerprint._hash_function_ast_cache.clear()
    fingerprint._pending_ast_writes.clear()

    def is_walk_self_hash(frame: types.FrameType) -> bool:
        return (
            frame.f_code is fingerprint.hash_function_ast.__code__
            and frame.f_locals.get("func") is stage_fn
            and frame.f_back is not None
            and frame.f_back.f_code is fingerprint._walk_stage_manifest.__code__
        )

    def make_info() -> pivot_registry.RegistryStageInfo:
        info = helpers.registry_stage_info(stage_fn)
        info["name"] = "aba/within_code"
        return info

    revision_before = loaded_source.source_revision()
    computed, attempts = _helper_run_aba(
        lambda: api.stage_fingerprint("aba/within_code", make_info(), use_manifest_cache=True),
        should_mutate=lambda frame, event: event == "call" and is_walk_self_hash(frame),
        mutate=lambda: setattr(stage_fn, "__code__", code_b),
        should_restore=lambda frame, event: event == "return" and is_walk_self_hash(frame),
        restore=lambda: setattr(stage_fn, "__code__", code_a),
    )

    assert loaded_source.source_revision() is revision_before
    assert attempts >= 2
    assert computed.manifest["self:stage"] == hash_a
    assert computed.manifest["self:stage"] != hash_b

    fingerprint.flush_manifest_cache()
    fingerprint._close_state_db()
    walk_calls = 0

    def count_walks(frame: types.FrameType, event: str, _arg: object) -> None:
        nonlocal walk_calls
        if event == "call" and frame.f_code is fingerprint._walk_stage_manifest.__code__:
            walk_calls += 1

    replayed = source_races._profiled(
        count_walks,
        lambda: api.stage_fingerprint("aba/within_code", make_info(), use_manifest_cache=True),
    )
    fresh = api.stage_fingerprint("aba/within_code", make_info(), use_manifest_cache=False).manifest
    assert walk_calls == 0
    assert replayed.manifest == computed.manifest == fresh
    assert replayed.manifest["self:stage"] == hash_a


def test_within_scope_raw_origin_metadata_aba_retries_and_stays_reusable(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf_mod, unsafe = source_races.source_free(same_stat_project, monkeypatch, "A1")
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from source_free import value\n\n\ndef stage():\n    return value()\n",
    )
    target_value = sf_mod.value

    def is_value_expand(frame: types.FrameType) -> bool:
        return (
            frame.f_code is fingerprint._expand.__code__
            and getattr(frame.f_locals.get("node"), "obj", None) is target_value
        )

    def make_info() -> pivot_registry.RegistryStageInfo:
        info = helpers.registry_stage_info(stage)
        info["name"] = "aba/within_origin"
        return info

    revision_before = loaded_source.source_revision()
    computed, attempts = _helper_run_aba(
        lambda: api.stage_fingerprint("aba/within_origin", make_info(), use_manifest_cache=False),
        should_mutate=lambda frame, event: event == "call" and is_value_expand(frame),
        mutate=lambda: vars(sf_mod).__setitem__("__spec__", unsafe),
        should_restore=lambda frame, event: event == "return" and is_value_expand(frame),
        restore=lambda: vars(sf_mod).pop("__spec__", None),
    )

    fresh = api.stage_fingerprint(
        "aba/within_origin", make_info(), use_manifest_cache=False
    ).manifest
    assert loaded_source.source_revision() is revision_before
    assert attempts >= 2
    assert computed.manifest == fresh
    assert not source_races.native_unreadable(computed.manifest), computed.manifest
    source_races.assert_reuse(computed.manifest, reusable=True)
    assert unsafe.reads == 0
