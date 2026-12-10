from __future__ import annotations

import functools
from typing import TYPE_CHECKING, cast, final

import pytest
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, fingerprint, loaded_source, registry

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Callable

    from pivot import compose

# These tests load fresh projects rather than borrowing the test-package source bootstrap.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_PIPELINE_SOURCE = (
    b"from pivot import compose\n"
    + b"from registry_default_helper import helper\n\n\n"
    + b"def stage() -> str:\n    return helper()\n\n\n"
    + b"with compose.Pipeline('defaults') as pipeline:\n    compose.stage(stage)()\n"
)
_LIST_HELPER = b"def helper(values: list[str] = ['a']) -> str:\n    return ','.join(values)\n"


@final
class _FingerprintComputations:
    def __init__(self) -> None:
        self.calls = 0
        self.manifests = list[dict[str, str]]()

    def __call__(self, frame: types.FrameType, event: str, arg: object) -> None:
        if frame.f_code is not registry._compute_fingerprint.__code__:
            return
        if event == "call":
            self.calls += 1
            assert self.calls <= 2, "Formed-default lookups must finish without fingerprint retries"
        elif event == "return" and isinstance(arg, registry.ComputedFingerprint):
            self.manifests.append(arg.manifest)


@pytest.mark.parametrize(
    ("helper_source", "attribute", "assigned", "before_output", "after_output"),
    [
        pytest.param(
            b"def helper(value: int = 1) -> str:\n    return repr(value)\n",
            "__defaults__",
            (2,),
            "1",
            "2",
            id="positional-scalar",
        ),
        pytest.param(
            b"def helper(*, value: int = 1) -> str:\n    return repr(value)\n",
            "__kwdefaults__",
            {"value": 2},
            "1",
            "2",
            id="keyword-only-scalar",
        ),
        pytest.param(
            b"def helper(value: tuple[float, ...] = (1, 2)) -> str:\n    return repr(value)\n",
            "__defaults__",
            ((1.0, 2),),
            "(1, 2)",
            "(1.0, 2)",
            id="equal-value-other-type",
        ),
    ],
)
def test_registered_manifest_changes_when_reached_helper_defaults_are_reassigned(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    assigned: object,
    before_output: str,
    after_output: str,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)

    assert stage() == before_output
    before = dict(pipeline.ensure_fingerprint(name))
    assert "func:registry_default_helper.helper" in before
    assert not source_races.native_unreadable(before), before
    revision = loaded_source.source_revision()

    monkeypatch.setattr(helper, attribute, assigned)

    assert stage() == after_output
    assert after_output != before_output
    assert loaded_source.source_revision() is revision
    after = pipeline.ensure_fingerprint(name)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != before, "An uncached walk must detect the helper's changed default"
    assert after != before, "The registered manifest must detect the helper's changed default"
    assert after == fresh


def test_registered_manifest_changes_when_reached_helper_literal_default_mutates_in_place(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(_LIST_HELPER)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    defaults = helper.__defaults__
    assert defaults is not None
    values = cast("list[str]", defaults[0])

    assert stage() == "a"
    previous = dict(pipeline.ensure_fingerprint(name))
    assert "func:registry_default_helper.helper" in previous
    assert not source_races.native_unreadable(previous), previous
    key = "default:registry_default_helper.helper.values"
    assert key not in previous, "The unchanged literal is covered by the helper's AST"
    revision = loaded_source.source_revision()

    values.append("b")

    assert helper.__defaults__ is defaults
    assert defaults[0] is values
    assert stage() == "a,b"
    assert loaded_source.source_revision() is revision
    current = pipeline.ensure_fingerprint(name)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != previous, "An uncached walk must detect the in-place default mutation"
    assert current != previous, "The registered manifest must detect the literal default mutation"
    assert current == fresh
    assert key in current, "The mutated literal default must be recorded by value"

    # After this list is form-recorded, a retained pipeline compares it by identity,
    # so another in-place change is outside the memo's detection rule.
    values.append("c")

    assert helper.__defaults__ is defaults
    assert defaults[0] is values
    assert stage() == "a,b,c"
    assert loaded_source.source_revision() is revision
    assert pipeline.ensure_fingerprint(name) is current, (
        "An in-place change to an already form-recorded default retains the memo"
    )
    fresh_after = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh_after != current, "An uncached walk must still detect the second default mutation"
    assert fresh_after[key] != current[key]


def test_registered_manifest_reuses_unchanged_reached_helper_defaults(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(_LIST_HELPER)
    route.load(monkeypatch)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)

    assert stage() == "a"
    memo = pipeline.ensure_fingerprint(name)
    assert "func:registry_default_helper.helper" in memo
    assert not source_races.native_unreadable(memo), memo
    revision = loaded_source.source_revision()

    assert stage() == "a"
    assert pipeline.ensure_fingerprint(name) is memo
    assert api.stage_fingerprint(name, info, use_manifest_cache=False).manifest == memo
    assert pipeline.ensure_fingerprint(name) is memo
    assert loaded_source.source_revision() is revision


@pytest.mark.parametrize(
    ("helper_source", "attribute", "initial_defaults", "assigned"),
    [
        pytest.param(
            _LIST_HELPER,
            "__defaults__",
            (["a", "b"],),
            (["a", "b", "c"],),
            id="positional",
        ),
        pytest.param(
            b"def helper(*, values: list[str] = ['a']) -> str:\n    return ','.join(values)\n",
            "__kwdefaults__",
            {"values": ["a", "b"]},
            {"values": ["a", "b", "c"]},
            id="keyword-only",
        ),
    ],
)
def test_registered_manifest_reuses_formed_helper_default_until_reassigned(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    initial_defaults: object,
    assigned: object,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    monkeypatch.setattr(helper, attribute, initial_defaults)

    assert stage() == "a,b"
    assert getattr(helper, attribute) is initial_defaults
    computations = _FingerprintComputations()
    lookup = functools.partial(pipeline.ensure_fingerprint, name)
    first = source_races._profiled(computations, lookup)
    assert computations.calls == 1, "The first formed-default lookup must compute exactly once"
    assert computations.manifests == [first], "The real computation must return its manifest"
    assert "func:registry_default_helper.helper" in first
    assert "default:registry_default_helper.helper.values" in first
    assert not source_races.native_unreadable(first), first
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert first == fresh
    assert stage() == "a,b"
    revision = loaded_source.source_revision()

    second = source_races._profiled(computations, lookup)
    assert computations.calls == 1, "Reusing the same formed-default object must not compute again"
    assert computations.manifests == [first], "A memo hit must not run a real computation"
    assert second is first
    assert second == fresh
    assert stage() == "a,b"
    assert getattr(helper, attribute) is initial_defaults
    assert loaded_source.source_revision() is revision

    monkeypatch.setattr(helper, attribute, assigned)

    assert stage() == "a,b,c"
    assert getattr(helper, attribute) is assigned
    assert loaded_source.source_revision() is revision
    after = source_races._profiled(computations, lookup)
    assert computations.calls == 2, "Reassigning a formed default must compute exactly once more"
    assert computations.manifests == [first, after], "Both real computations must return"
    fresh_after = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh_after != first, "An uncached walk must detect the reassigned formed default"
    assert after != first, "The registered manifest must detect the reassigned formed default"
    assert after == fresh_after
    assert not source_races.native_unreadable(after), after


@final
class _Walks:
    """Count the stage walks (`fingerprint._walk_stage_manifest`) a lookup runs."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, frame: types.FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is fingerprint._walk_stage_manifest.__code__:
            self.calls += 1


def test_registered_manifest_rechecks_defaults_a_persistent_hit_replayed_in_one_pass(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(_LIST_HELPER)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    defaults = helper.__defaults__
    assert defaults is not None
    values = cast("list[str]", defaults[0])

    assert stage() == "a"
    walked = dict(pipeline.ensure_fingerprint(name))
    fingerprint.flush_manifest_cache()
    fingerprint._close_state_db()
    held = registry.StageRegistry()
    held.add_existing(registry.pickle_stage_info(info))
    walks = _Walks()
    # One pass keeps the helper's identity token as the hit read it, so only the token of the
    # default itself can turn the stale persistent entry away.
    with fingerprint.fingerprint_pass():
        replayed = source_races._profiled(walks, functools.partial(held.ensure_fingerprint, name))
        assert walks.calls == 0, "A second registry must take its manifest from the persistent hit"
        assert replayed == walked
        assert held.ensure_fingerprint(name) is replayed, "An unchanged default keeps the memo"
        revision = loaded_source.source_revision()

        values.append("b")

        assert stage() == "a,b"
        after = held.ensure_fingerprint(name)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != walked, "An uncached walk must detect the in-place default mutation"
    assert after != walked, "A memo from a persistent hit must recheck the default it replayed"
    assert after == fresh


_LOADER_SOURCE = (
    b"import dataclasses\n\n"
    + b"from pivot import loaders\n\n\n"
    + b"@dataclasses.dataclass(frozen=True)\n"
    + b"class Joined(loaders.Loader[str]):\n"
    + b"    def load(self, path, parts: list[str] = ['a']):\n"
    + b"        return ','.join(parts)\n\n"
    + b"    def save(self, value, path):\n"
    + b"        path.write_text(value)\n"
)


def test_registered_manifest_rechecks_a_reached_loader_methods_literal_default(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_loader", "project")
    route.write(_LOADER_SOURCE)
    module = route.load(monkeypatch)
    loader = module.Joined()
    load = cast("types.FunctionType", module.Joined.load)
    defaults = load.__defaults__
    assert defaults is not None
    parts = cast("list[str]", defaults[0])
    stage = source_races.load_stage(
        same_stat_project, monkeypatch, b"def stage() -> str:\n    return 'stage'\n"
    )
    info = helpers.registry_stage_info(stage)
    info["deps"]["data"].format = loader
    name = info["name"]
    held = registry.StageRegistry()
    held.add_existing(info)

    assert loader.load(same_stat_project) == "a"
    first = held.ensure_fingerprint(name)
    assert not source_races.native_unreadable(first), first
    assert held.ensure_fingerprint(name) is first, "An unchanged loader default keeps the memo"
    revision = loaded_source.source_revision()

    parts.append("b")

    assert loader.load(same_stat_project) == "a,b"
    after = held.ensure_fingerprint(name)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != first, "An uncached walk must detect the loader method's changed default"
    assert after != first, "The registered manifest must detect the changed loader default"
    assert after == fresh


# Each method of these classes runs code of the helper module: an `__eq__` that finds any value
# equal, and container methods that a subclass assigned to `__defaults__` or `__kwdefaults__` runs.
_HOOKED_HELPER = (
    b"class HookedValue:\n"
    + b"    def __eq__(self, other):\n        return True\n\n"
    + b"    def __hash__(self):\n        return 0\n\n"
    + b"    def __repr__(self):\n        return repr('a')\n\n\n"
    + b"class HookedTuple(tuple):\n"
    + b"    def __len__(self):\n        return tuple.__len__(self)\n\n"
    + b"    def __iter__(self):\n        return tuple.__iter__(self)\n\n\n"
    + b"class HookedDict(dict):\n"
    + b"    def __len__(self):\n        return dict.__len__(self)\n\n"
    + b"    def __iter__(self):\n        return dict.__iter__(self)\n\n"
    + b"    def items(self):\n        return dict.items(self)\n\n\n"
    + b"class HookedInt(int):\n"
    + b"    def __eq__(self, other):\n        return True\n\n"
    + b"    def __hash__(self):\n        return 0\n\n"
    + b"    def __repr__(self):\n        return '1'\n\n\n"
    + b"def helper(values: list[object] = ['a'], *, scale: int = 1) -> str:\n"
    + b"    return repr(len(values) * scale)\n"
)


@final
class _CodeOutsideComputation:
    """Record each function of the module whose namespace is `namespace` that runs outside every
    fingerprint computation (`registry._compute_fingerprint`), and count the computations."""

    def __init__(self, namespace: object) -> None:
        self.namespace = namespace
        self.depth = 0
        self.computations = 0
        self.ran = list[str]()

    def __call__(self, frame: types.FrameType, event: str, arg: object) -> None:
        if frame.f_code is registry._compute_fingerprint.__code__:
            if event == "call":
                self.computations += 1
                self.depth += 1
            elif event == "return":
                self.depth -= 1
        elif event == "call" and not self.depth and frame.f_globals is self.namespace:
            self.ran.append(frame.f_code.co_qualname)


def _helper_hook_list_item(
    module: types.ModuleType, helper: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = helper.__defaults__
    assert defaults is not None
    cast("list[object]", defaults[0])[0] = module.HookedValue()


def _helper_hook_defaults_tuple(
    module: types.ModuleType, helper: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(helper, "__defaults__", module.HookedTuple(helper.__defaults__))


def _helper_hook_kwdefaults_dict(
    module: types.ModuleType, helper: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(helper, "__kwdefaults__", module.HookedDict(scale=1))


def _helper_hook_scalar(
    module: types.ModuleType, helper: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(helper, "__kwdefaults__", {"scale": module.HookedInt(1)})


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_helper_hook_list_item, id="list-item-equal-to-anything"),
        pytest.param(_helper_hook_defaults_tuple, id="defaults-tuple-subclass"),
        pytest.param(_helper_hook_kwdefaults_dict, id="kwdefaults-dict-subclass"),
        pytest.param(_helper_hook_scalar, id="scalar-subclass-equal-to-anything"),
    ],
)
def test_registered_manifest_checks_defaults_without_running_their_code(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[types.ModuleType, types.FunctionType, pytest.MonkeyPatch], None],
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(_HOOKED_HELPER)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)

    assert stage() == "1"
    memo = pipeline.ensure_fingerprint(name)
    assert pipeline.ensure_fingerprint(name) is memo, "Unchanged defaults keep the memo"
    revision = loaded_source.source_revision()

    change(module, helper, monkeypatch)

    observer = _CodeOutsideComputation(vars(module))
    after = source_races._profiled(observer, functools.partial(pipeline.ensure_fingerprint, name))
    assert observer.ran == [], "The memo check must run no code of a default or its container"
    assert observer.computations == 1, "A default the memo cannot match computes again, once"
    assert loaded_source.source_revision() is revision
    assert after == api.stage_fingerprint(name, info, use_manifest_cache=False).manifest


_HOOKED_KEYWORD_NAME_HELPER = (
    b"class HookedName(str):\n"
    + b"    def __ne__(self, other):\n        return False\n\n\n"
    + b"def helper(x: int = 1, *, value: int = 1) -> str:\n"
    + b"    return repr(value)\n"
)


@pytest.mark.parametrize(
    ("assigned", "expected_output"),
    [
        pytest.param(2, "2", id="changed-keyword-value"),
        pytest.param(1, "1", id="equal-keyword-value"),
    ],
)
def test_registered_manifest_does_not_match_a_retained_keyword_name_by_its_hook(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    assigned: int,
    expected_output: str,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(_HOOKED_KEYWORD_NAME_HELPER)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    hooked_name = module.HookedName("value")
    keyword = {hooked_name: 1}
    monkeypatch.setattr(helper, "__kwdefaults__", keyword)
    assert type(keyword) is dict
    assert next(iter(keyword)) is hooked_name
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    lookup = functools.partial(pipeline.ensure_fingerprint, name)

    assert helper.__defaults__ == (1,)
    assert stage() == "1"
    first_observer = _CodeOutsideComputation(vars(module))
    before = dict(source_races._profiled(first_observer, lookup))
    assert first_observer.computations == 1
    assert first_observer.ran == []
    assert not source_races.native_unreadable(before), before
    assert before["default:registry_default_helper.helper.x"] == "1"
    key = "default:registry_default_helper.helper.value"
    assert before[key] == "1"
    revision = loaded_source.source_revision()

    # No hooked key remains in the live defaults: a hook the lookup runs was kept from
    # the first computation. Its false inequality can spoof a match against positional x.
    monkeypatch.setattr(helper, "__kwdefaults__", {"value": assigned})
    assert stage() == expected_output
    assert helper.__defaults__ == (1,)
    observer = _CodeOutsideComputation(vars(module))
    after = source_races._profiled(observer, lookup)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest

    assert fresh[key] == expected_output
    assert (fresh != before) is (expected_output != "1")
    assert after == fresh, "A retained keyword name must not hide a changed keyword default"
    assert observer.ran == [], "The memo check must run no code of a retained keyword name"
    assert observer.computations == 1, "An unchecked keyword name must compute again, once"
    assert loaded_source.source_revision() is revision
