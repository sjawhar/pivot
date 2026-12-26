from __future__ import annotations

import functools
import json
from typing import TYPE_CHECKING, cast, final

import pytest
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, fingerprint, loaded_source, registry
from pivot.storage import state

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
_SCALAR_HELPER = b"def helper(value: int = 1) -> str:\n    return repr(value)\n"
_KEYWORD_SCALAR_HELPER = b"def helper(*, value: int = 1) -> str:\n    return repr(value)\n"


@final
class _FingerprintComputations:
    def __init__(self) -> None:
        self.calls = 0
        self.manifests = list[dict[str, str]]()

    def __call__(self, frame: types.FrameType, event: str, arg: object) -> None:
        if frame.f_code is not registry._fingerprint_and_hashed.__code__:
            return
        if event == "call":
            self.calls += 1
            assert self.calls <= 2, "Formed-default lookups must finish without fingerprint retries"
        elif event == "return":
            match arg:
                case (registry.ComputedFingerprint() as computed, dict()):
                    self.manifests.append(computed.manifest)
                case _:
                    pass


@pytest.mark.parametrize(
    ("helper_source", "attribute", "assigned", "before_output", "after_output"),
    [
        pytest.param(_SCALAR_HELPER, "__defaults__", (2,), "1", "2", id="positional-scalar"),
        pytest.param(
            _KEYWORD_SCALAR_HELPER,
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


def _second_registry(info: registry.RegistryStageInfo) -> registry.StageRegistry:
    """A new registry holding a pickled copy of `info` (`registry.pickle_stage_info`), with no
    memo of its own."""
    held = registry.StageRegistry()
    held.add_existing(registry.pickle_stage_info(info))
    return held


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
    lookup = functools.partial(_persistent_hit_memo(pipeline, info), name)
    walks = _Walks()
    # One pass keeps the helper's identity token as the hit read it, so only the token of the
    # default itself can turn the stale persistent entry away.
    with fingerprint.fingerprint_pass():
        replayed = source_races._profiled(walks, lookup)
        assert walks.calls == 0, "A second registry must take its manifest from the persistent hit"
        assert replayed == walked
        assert lookup() is replayed, "An unchanged default keeps the memo"
        revision = loaded_source.source_revision()

        values.append("b")

        assert stage() == "a,b"
        after = lookup()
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


# A `tuple` and a `dict` subclass whose methods run code of the helper module when an instance
# assigned to `__defaults__` or `__kwdefaults__` is listed.
_HOOKED_CONTAINERS = (
    b"class HookedTuple(tuple):\n"
    + b"    def __len__(self):\n        return tuple.__len__(self)\n\n"
    + b"    def __iter__(self):\n        return tuple.__iter__(self)\n\n\n"
    + b"class HookedDict(dict):\n"
    + b"    def __len__(self):\n        return dict.__len__(self)\n\n"
    + b"    def __iter__(self):\n        return dict.__iter__(self)\n\n"
    + b"    def items(self):\n        return dict.items(self)\n\n\n"
)
# Each method of these classes runs code of the helper module: an `__eq__` that finds any value
# equal, and the container methods of `_HOOKED_CONTAINERS`.
_HOOKED_HELPER = (
    b"class HookedValue:\n"
    + b"    def __eq__(self, other):\n        return True\n\n"
    + b"    def __hash__(self):\n        return 0\n\n"
    + b"    def __repr__(self):\n        return repr('a')\n\n\n"
    + _HOOKED_CONTAINERS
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
    fingerprint computation (`registry._fingerprint_and_hashed`), and count the computations."""

    def __init__(self, namespace: object) -> None:
        self.namespace = namespace
        self.depth = 0
        self.computations = 0
        self.ran = list[str]()

    def __call__(self, frame: types.FrameType, event: str, arg: object) -> None:
        if frame.f_code is registry._fingerprint_and_hashed.__code__:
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


# A required parameter of the reached helper gains a default, so the stage's call of the helper
# stops raising: the default set the computation read changes, with no source revision.
_ADDED_DEFAULT_PIPELINE = (
    b"from pivot import compose\n"
    + b"from registry_default_helper import helper\n\n\n"
    + b"def stage() -> str:\n"
    + b"    try:\n        return helper()\n    except TypeError:\n        return 'zero'\n\n\n"
    + b"with compose.Pipeline('defaults') as pipeline:\n    compose.stage(stage)()\n"
)
_POSITIONAL_HELPER = b"def helper(value: int) -> str:\n    return repr(value)\n"
_KEYWORD_ONLY_HELPER = b"def helper(*, value: int) -> str:\n    return repr(value)\n"
_FIRST_DEFAULT_ROWS = [
    pytest.param(_POSITIONAL_HELPER, "__defaults__", (1,), id="positional-empty"),
    pytest.param(_KEYWORD_ONLY_HELPER, "__kwdefaults__", {"value": 1}, id="keyword-only-empty"),
]
_ADDED_DEFAULT_ROWS = [
    *_FIRST_DEFAULT_ROWS,
    pytest.param(
        b"def helper(value: int, unused: int = 0) -> str:\n    return repr(value)\n",
        "__defaults__",
        (1, 0),
        id="positional-existing",
    ),
    pytest.param(
        b"def helper(*, value: int, unused: int = 0) -> str:\n    return repr(value)\n",
        "__kwdefaults__",
        {"unused": 0, "value": 1},
        id="keyword-only-existing",
    ),
]


def _computed_memo(
    pipeline: compose.Pipeline, info: registry.RegistryStageInfo
) -> Callable[[str], dict[str, str]]:
    """The retained pipeline, whose first lookup computes its memo."""
    return pipeline.ensure_fingerprint


def _persistent_hit_memo(
    pipeline: compose.Pipeline, info: registry.RegistryStageInfo
) -> Callable[[str], dict[str, str]]:
    """A second registry, whose first lookup takes the entry the retained pipeline stored."""
    pipeline.ensure_fingerprint(info["name"])
    fingerprint.flush_manifest_cache()
    fingerprint._close_state_db()
    return _second_registry(info).ensure_fingerprint


@pytest.mark.parametrize(("helper_source", "attribute", "assigned"), _ADDED_DEFAULT_ROWS)
@pytest.mark.parametrize(
    ("strategy", "memo_walks"),
    [
        pytest.param(_computed_memo, 1, id="walk"),
        pytest.param(_persistent_hit_memo, 0, id="persistent"),
    ],
)
def test_registered_manifest_detects_changed_default_sets(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    assigned: object,
    strategy: Callable[
        [compose.Pipeline, registry.RegistryStageInfo], Callable[[str], dict[str, str]]
    ],
    memo_walks: int,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _ADDED_DEFAULT_PIPELINE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)

    assert stage() == "zero"
    lookup = functools.partial(strategy(pipeline, info), name)
    walks = _Walks()
    # One pass keeps the helper's identity token as the memo read it, so only evidence of the
    # default set itself can refuse the memo and a stored entry.
    with fingerprint.fingerprint_pass():
        before = source_races._profiled(walks, lookup)
        assert walks.calls == memo_walks, "The memo must come from one walk or a persistent hit"
        assert "func:registry_default_helper.helper" in before
        assert not source_races.native_unreadable(before), before
        assert lookup() is before, "An unchanged default set keeps the memo"
        revision = loaded_source.source_revision()

        monkeypatch.setattr(helper, attribute, assigned)

        assert stage() == "1"
        after = source_races._profiled(walks, lookup)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != before, "An uncached walk must detect the added default"
    assert after != before, "The registered manifest must detect the added default"
    assert after == fresh
    assert walks.calls == memo_walks + 1, (
        "The added default must refuse the memo and any stored entry, then walk once"
    )


class _Name(str):
    """A default's name that is a `str` subclass: the `ds` read counts it but never sorts it."""


@pytest.mark.parametrize(
    ("helper_source", "attribute", "assigned"),
    [
        pytest.param(
            b"def helper(x: int, *, value: int = 1) -> str:\n    return repr(x + value)\n",
            "__defaults__",
            (5,),
            id="positional",
        ),
        pytest.param(
            b"def helper(*, x: int, value: int = 1) -> str:\n    return repr(x + value)\n",
            "__kwdefaults__",
            {_Name("value"): 1, _Name("x"): 5},
            id="str-subclass-keyword",
        ),
    ],
)
def test_persistent_hit_sees_a_default_added_beside_a_str_subclass_keyword_name(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    assigned: object,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    helper = cast("types.FunctionType", route.load(monkeypatch).helper)
    monkeypatch.setattr(helper, "__kwdefaults__", {_Name("value"): 1})
    stage = source_races.load_stage(same_stat_project, monkeypatch, _ADDED_DEFAULT_PIPELINE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    key = "default:registry_default_helper.helper.x"

    assert stage() == "zero"
    lookup = functools.partial(_persistent_hit_memo(pipeline, info), name)
    walks = _Walks()
    # One pass keeps the helper's identity token as the hit read it, so only the read of the
    # default set can turn the stored entry away.
    with fingerprint.fingerprint_pass():
        before = source_races._profiled(walks, lookup)
        assert walks.calls == 0, "The first lookup must take the stored entry"

        monkeypatch.setattr(helper, attribute, assigned)

        assert stage() == "6"
        after = lookup()
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert key not in before
    assert after == fresh, "A hit must see a default added beside a str-subclass keyword name"
    assert after[key] == "5"


@pytest.mark.parametrize(
    ("helper_source", "attribute", "restored"),
    [
        pytest.param(_SCALAR_HELPER, "__defaults__", (1,), id="positional"),
        pytest.param(_KEYWORD_SCALAR_HELPER, "__kwdefaults__", {"value": 1}, id="keyword-only"),
    ],
)
def test_registered_manifest_rechecks_removed_and_restored_defaults(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    restored: object,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _ADDED_DEFAULT_PIPELINE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    key = "default:registry_default_helper.helper.value"
    lookup = functools.partial(pipeline.ensure_fingerprint, name)

    assert stage() == "1"
    first = pipeline.ensure_fingerprint(name)
    assert first[key] == "1"
    assert not source_races.native_unreadable(first), first
    assert pipeline.ensure_fingerprint(name) is first, "An unchanged default keeps the memo"
    revision = loaded_source.source_revision()

    monkeypatch.setattr(helper, attribute, None)

    assert stage() == "zero"
    removing = _FingerprintComputations()
    removed = source_races._profiled(removing, lookup)
    assert removing.calls == 1, "The removed default must compute again, once"
    fresh_removed = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert key not in fresh_removed, "An uncached walk must detect the removed default"
    assert removed == fresh_removed
    assert pipeline.ensure_fingerprint(name) is removed, "An unchanged empty set keeps the memo"

    monkeypatch.setattr(helper, attribute, restored)

    assert stage() == "1"
    restoring = _FingerprintComputations()
    after = source_races._profiled(restoring, lookup)
    assert restoring.calls == 1, "The restored default must compute again, once"
    fresh_after = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh_after[key] == "1", "An uncached walk must detect the restored default"
    assert after != removed, "The empty default set the memo read must not hide the restored one"
    assert after == fresh_after


# The fields of a manifest cache row (`fingerprint._cached_stage_manifest`) of the unreleased
# schema 46, which took no `ds` read of a function's defaults, with the user-module lookups (`u`)
# that the reader asks again of every row.
_SCHEMA_46_FIELDS = ("m", "s", "r", "o", "u", "p", "w")


def _schema_46_row(stored: bytes) -> bytes:
    """A stored manifest cache row with only the fields a schema-46 row holds and without its
    `ds` reads."""
    row = cast("dict[str, object]", json.loads(stored))
    reads = cast("list[tuple[list[str], str]]", row["r"])
    row["r"] = [[path, token] for path, token in reads if path[-1] != "ds"]
    return json.dumps({field: row[field] for field in _SCHEMA_46_FIELDS}).encode()


@pytest.mark.parametrize(("helper_source", "attribute", "assigned"), _ADDED_DEFAULT_ROWS)
def test_manifest_cache_without_default_set_evidence_is_a_miss(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    assigned: object,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _ADDED_DEFAULT_PIPELINE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)

    assert stage() == "zero"
    with monkeypatch.context() as old:
        old.setattr(fingerprint, "_CACHE_SCHEMA_VERSION", 46)
        legacy = dict(pipeline.ensure_fingerprint(name))
        fingerprint.flush_manifest_cache()
        fingerprint._close_state_db()
        key = fingerprint._make_manifest_cache_key(name, info["func"])
        with state.StateDB(same_stat_project / ".pivot") as db:
            stored = db.get_raw(key)
            assert stored is not None, "The schema-46 lookup must store a real cache row"
            db.put_raw(key, _schema_46_row(stored))
        probe = _second_registry(info)
        probe_walks = _Walks()
        hit = source_races._profiled(probe_walks, functools.partial(probe.ensure_fingerprint, name))
        assert probe_walks.calls == 0, "The schema-46 row must be a hit at schema 46"
        assert hit == legacy
    assert "func:registry_default_helper.helper" in legacy
    assert not source_races.native_unreadable(legacy), legacy
    held = _second_registry(info)
    replayed = _second_registry(info)
    walks = _Walks()
    # One pass keeps the helper's identity token as the first lookup read it, so no read the
    # schema-46 row holds changes with the added default. `replayed` has no memo to refuse.
    with fingerprint.fingerprint_pass():
        assert held.ensure_fingerprint(name) == legacy
        revision = loaded_source.source_revision()

        monkeypatch.setattr(helper, attribute, assigned)

        assert stage() == "1"
        after = source_races._profiled(walks, functools.partial(replayed.ensure_fingerprint, name))
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != legacy, "An uncached walk must detect the added default"
    assert walks.calls == 1, "A stored row without default-set evidence must miss, then walk once"
    assert after == fresh


_INCLUDED_DEFAULT_PIPELINE = _ADDED_DEFAULT_PIPELINE + b"\n\nparent = compose.Pipeline('all')\n"


@pytest.mark.parametrize(("helper_source", "attribute", "assigned"), _FIRST_DEFAULT_ROWS)
def test_included_pipeline_rechecks_the_default_set_of_its_copied_memo(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    assigned: object,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _INCLUDED_DEFAULT_PIPELINE)
    child = cast("compose.Pipeline", stage.__globals__["pipeline"])
    parent = cast("compose.Pipeline", stage.__globals__["parent"])
    name = "defaults/stage"

    assert stage() == "zero"
    seeded = dict(child.ensure_fingerprint(name))
    assert "func:registry_default_helper.helper" in seeded
    assert not source_races.native_unreadable(seeded), seeded
    parent.include(child)
    info = parent.get_stage(name)
    computations = _FingerprintComputations()
    lookup = functools.partial(parent.ensure_fingerprint, name)
    copied = source_races._profiled(computations, lookup)
    assert computations.calls == 0, "The include must copy the child's memo"
    assert copied == seeded
    assert lookup() is copied, "An unchanged default set keeps the copied memo"
    revision = loaded_source.source_revision()

    monkeypatch.setattr(helper, attribute, assigned)

    assert stage() == "1"
    after = source_races._profiled(computations, lookup)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != seeded, "An uncached walk must detect the added default"
    assert after != seeded, "The included copy of the memo must detect the added default"
    assert after == fresh
    assert computations.calls == 1, "The added default must compute the included stage once"


_NO_FINGERPRINT_PIPELINE = (
    b"import pivot\n"
    + b"from registry_default_helper import helper\n\n\n"
    + b"@pivot.no_fingerprint(code_deps=['registry_default_helper.py'])\n"
    + b"def stage() -> str:\n"
    + b"    try:\n        return helper()\n    except TypeError:\n        return 'zero'\n\n\n"
    + b"with pivot.Pipeline('defaults') as pipeline:\n    pivot.stage(stage)()\n"
)


def _assign_positional_default(
    module: types.ModuleType, function: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(function, "__defaults__", (1,))


def _assign_keyword_default(
    module: types.ModuleType, function: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(function, "__kwdefaults__", {"value": 1})


def _assign_hooked_positional_default(
    module: types.ModuleType, function: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(function, "__defaults__", module.HookedTuple((1,)))


def _assign_hooked_keyword_default(
    module: types.ModuleType, function: types.FunctionType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(function, "__kwdefaults__", module.HookedDict(value=1))


@pytest.mark.parametrize(
    ("helper_source", "owner", "change", "after_output"),
    [
        pytest.param(
            _HOOKED_CONTAINERS + _POSITIONAL_HELPER,
            "helper",
            _assign_positional_default,
            "1",
            id="helper-positional-first-default",
        ),
        pytest.param(
            _HOOKED_CONTAINERS + _KEYWORD_ONLY_HELPER,
            "helper",
            _assign_keyword_default,
            "1",
            id="helper-keyword-only-first-default",
        ),
        pytest.param(
            _HOOKED_CONTAINERS + _POSITIONAL_HELPER,
            "helper",
            _assign_hooked_positional_default,
            "1",
            id="helper-hooked-defaults-tuple",
        ),
        pytest.param(
            _HOOKED_CONTAINERS + _KEYWORD_ONLY_HELPER,
            "helper",
            _assign_hooked_keyword_default,
            "1",
            id="helper-hooked-kwdefaults-dict",
        ),
        pytest.param(
            _HOOKED_CONTAINERS + _POSITIONAL_HELPER,
            "stage",
            _assign_keyword_default,
            "zero",
            id="stage-keyword-default",
        ),
        pytest.param(
            _HOOKED_CONTAINERS + _POSITIONAL_HELPER,
            "stage",
            _assign_hooked_keyword_default,
            "zero",
            id="stage-hooked-kwdefaults-dict",
        ),
    ],
)
def test_file_hash_stage_keeps_its_memo_and_reads_no_defaults(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    owner: str,
    change: Callable[[types.ModuleType, types.FunctionType, pytest.MonkeyPatch], None],
    after_output: str,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _NO_FINGERPRINT_PIPELINE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    lookup = functools.partial(pipeline.ensure_fingerprint, name)

    assert info["no_fingerprint"]
    assert stage() == "zero"
    memo = lookup()
    assert f"file:{route.path.relative_to(same_stat_project)}" in memo, memo
    assert not source_races.native_unreadable(memo), memo
    assert lookup() is memo, "An unchanged file-hash stage keeps its memo"
    revision = loaded_source.source_revision()

    change(module, cast("types.FunctionType", stage.__globals__[owner]), monkeypatch)

    assert stage() == after_output
    observer = _CodeOutsideComputation(vars(module))
    after = source_races._profiled(observer, lookup)
    assert observer.ran == [], "The memo check must run no code of a default or its container"
    assert observer.computations == 0, "A file-hash stage reads no default, so it keeps its memo"
    assert after is memo
    assert loaded_source.source_revision() is revision
    assert after == api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
