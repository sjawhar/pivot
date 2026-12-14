from __future__ import annotations

import functools
import typing

import pytest
from tests.fingerprint import source_races

from pivot import api

if typing.TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterable

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_ORDER_SOURCE = b"PAIRS = []\n"
_HELD_SOURCE = b"""import typing
import order

FIRST, SECOND = order.PAIRS.pop(0)

def hinted() -> tuple[FIRST, SECOND]:
    return None

def marker(value=0):
    return value

def read():
    return marker() * (1 if typing.get_args(hinted.__annotations__["return"])[0] is int else 2)
"""
_PYDANTIC_HELD_SOURCE = b"""import typing
import pydantic
import pydantic.json_schema
import order

PAIR = tuple[order.PAIRS.pop(0)]

class Model(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)
    pair: pydantic.json_schema.SkipJsonSchema[PAIR] = None

def marker(value=0):
    return value

def read():
    return marker() * (
        1 if typing.get_args(Model.model_fields["pair"].annotation)[0] is int else 2
    )
"""
_PARTIAL_DISPATCH_HELD_SOURCE = b"""class Token:
    pass

def marker(value=0):
    return value

def read(*_args, scale=1):
    return marker() * scale
"""
_BOUND_METHOD_DISPATCH_HELD_SOURCE = b"""import pipeline

class Token:
    pass

def marker(value=0):
    return value

class Sub(pipeline.Base):
    @classmethod
    def read_value(cls):
        return marker()
"""
_BOUND_METHOD_DISPATCH_PIPELINE_SOURCE = b"""import functools
from pivot import Pipeline, stage

LEFT_TOKEN = None
RIGHT_TOKEN = None

class Base:
    @classmethod
    def dispatch_read(cls, _item):
        return cls.read_value()

class Router:
    @functools.singledispatchmethod
    def handle(self, item):
        return 0

@stage
def result() -> str:
    router = Router()
    return str(router.handle(LEFT_TOKEN()) + 2 * router.handle(RIGHT_TOKEN()))

with Pipeline("probe") as pipeline:
    result()
"""
_PARTIAL_DISPATCH_PIPELINE_SOURCE = b"""import functools
from pivot import Pipeline, stage

LEFT_TOKEN = None
RIGHT_TOKEN = None

class Router:
    @functools.singledispatchmethod
    def handle(self, item):
        return 0

@stage
def result() -> str:
    router = Router()
    return str(router.handle(LEFT_TOKEN()) + 2 * router.handle(RIGHT_TOKEN()))

with Pipeline("probe") as pipeline:
    result()
"""
_LOADER_MRO_HELD_SOURCE = b"""class Mixin:
    pass

def marker(value=0):
    return value

def read(loader):
    return marker() * (1 if isinstance(loader, Mixin) else 2)
"""
_LOADER_MRO_LOADER_SOURCE = b"""import dataclasses
import pathlib
from pivot import loaders
import order

BASE = order.BASE

@dataclasses.dataclass(frozen=True)
class CustomLoader(BASE, loaders.Reader[int]):
    def load(self, path: pathlib.Path) -> int:
        return 0
"""
_LOADER_MRO_PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

def _helper_collect(readers, loader):
    return sum(reader(loader) for reader in readers)

_BOUND = None

@stage
def result() -> str:
    return str(_BOUND())

with Pipeline("probe") as pipeline:
    result()
"""
_PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

class Token:
    pass

def _helper_collect(readers):
    return sum(reader() for reader in readers)

_BOUND = None

@stage
def result() -> str:
    return str(_BOUND())

with Pipeline("probe") as pipeline:
    result()
"""
_VALUE_KEY = "values:default:held.marker.value"


@pytest.mark.parametrize(
    ("container", "before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param(set, (1, 2), (2, 1), "5", "4", id="set-forward"),
        pytest.param(set, (2, 1), (1, 2), "4", "5", id="set-reverse"),
        pytest.param(frozenset, (1, 2), (2, 1), "5", "4", id="frozenset-forward"),
        pytest.param(frozenset, (2, 1), (1, 2), "4", "5", id="frozenset-reverse"),
        pytest.param(tuple, (1, 2), (2, 1), "5", "4", id="tuple-control-forward"),
        pytest.param(tuple, (2, 1), (1, 2), "4", "5", id="tuple-control-reverse"),
    ],
)
def test_user_class_generic_hint_routes_preserve_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    order_route = source_races.Route(same_stat_project, "order", "project")
    order_route.write(_ORDER_SOURCE)
    order = order_route.load(monkeypatch)
    monkeypatch.setattr(order, "PAIRS", [(int, module.Token), (module.Token, int)])
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_HELD_SOURCE)
    left, right = held_route.load(monkeypatch), held_route.load(monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container((left.read, right.read))),
    )
    monkeypatch.setattr(left.marker, "__defaults__", (before_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (before_values[1],))
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in after)
    assert _VALUE_KEY in after, "Both scalar default holders must remain eligible after the swap"
    assert before != after, "User-class hint positions must preserve their scalar default pairing"


@pytest.mark.parametrize(
    ("container", "before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param(set, (1, 2), (2, 1), "5", "4", id="set-forward"),
        pytest.param(set, (2, 1), (1, 2), "4", "5", id="set-reverse"),
        pytest.param(frozenset, (1, 2), (2, 1), "5", "4", id="frozenset-forward"),
        pytest.param(frozenset, (2, 1), (1, 2), "4", "5", id="frozenset-reverse"),
        pytest.param(tuple, (1, 2), (2, 1), "5", "4", id="tuple-control-forward"),
        pytest.param(tuple, (2, 1), (1, 2), "4", "5", id="tuple-control-reverse"),
    ],
)
def test_pydantic_field_user_class_routes_preserve_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    order_route = source_races.Route(same_stat_project, "order", "project")
    order_route.write(_ORDER_SOURCE)
    order = order_route.load(monkeypatch)
    monkeypatch.setattr(order, "PAIRS", [(int, module.Token), (module.Token, int)])
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_PYDANTIC_HELD_SOURCE)
    left, right = held_route.load(monkeypatch), held_route.load(monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container((left.read, right.read))),
    )
    monkeypatch.setattr(left.marker, "__defaults__", (before_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (before_values[1],))
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in after)
    assert _VALUE_KEY in after, "Both scalar default holders must remain eligible after the swap"
    assert before != after, (
        "Pydantic field user-class positions must preserve their scalar default pairing"
    )


@pytest.mark.parametrize(
    ("wrap_partial", "before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param(True, (1, 2), (2, 1), "5", "4", id="partial-forward"),
        pytest.param(True, (2, 1), (1, 2), "4", "5", id="partial-reverse"),
        pytest.param(False, (1, 2), (2, 1), "5", "4", id="function-control-forward"),
        pytest.param(False, (2, 1), (1, 2), "4", "5", id="function-control-reverse"),
    ],
)
def test_singledispatchmethod_partial_registrations_preserve_type_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    wrap_partial: bool,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_PARTIAL_DISPATCH_HELD_SOURCE)
    left, right = held_route.load(monkeypatch), held_route.load(monkeypatch)
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_PARTIAL_DISPATCH_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    monkeypatch.setattr(module, "LEFT_TOKEN", left.Token)
    monkeypatch.setattr(module, "RIGHT_TOKEN", right.Token)
    if wrap_partial:
        left_impl: Callable[..., int] = functools.partial(left.read, scale=1)
        right_impl: Callable[..., int] = functools.partial(right.read, scale=1)
    else:
        left_impl = left.read
        right_impl = right.read
    module.Router.handle.register(left.Token, left_impl)
    module.Router.handle.register(right.Token, right_impl)
    monkeypatch.setattr(left.marker, "__defaults__", (before_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (before_values[1],))
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in after)
    assert _VALUE_KEY in after, "Both scalar default holders must remain eligible after the swap"
    assert before != after, (
        "Colliding singledispatchmethod partial registrations must preserve type-to-implementation pairing"
    )


@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param((1, 2), (2, 1), "5", "4", id="bound-classmethod-forward"),
        pytest.param((2, 1), (1, 2), "4", "5", id="bound-classmethod-reverse"),
    ],
)
def test_singledispatchmethod_bound_classmethod_registrations_preserve_type_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_BOUND_METHOD_DISPATCH_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_BOUND_METHOD_DISPATCH_HELD_SOURCE)
    left, right = held_route.load(monkeypatch), held_route.load(monkeypatch)
    monkeypatch.setattr(module, "LEFT_TOKEN", left.Token)
    monkeypatch.setattr(module, "RIGHT_TOKEN", right.Token)
    module.Router.handle.register(left.Token, left.Sub.dispatch_read)
    module.Router.handle.register(right.Token, right.Sub.dispatch_read)
    monkeypatch.setattr(left.marker, "__defaults__", (before_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (before_values[1],))
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in after)
    assert _VALUE_KEY in after, "Both scalar default holders must remain eligible after the swap"
    assert before != after, (
        "Colliding singledispatchmethod bound-classmethod registrations must preserve type pairing"
    )


@pytest.mark.parametrize(
    ("container", "before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param(set, (1, 2), (2, 1), "5", "4", id="set-forward"),
        pytest.param(set, (2, 1), (1, 2), "4", "5", id="set-reverse"),
        pytest.param(frozenset, (1, 2), (2, 1), "5", "4", id="frozenset-forward"),
        pytest.param(frozenset, (2, 1), (1, 2), "4", "5", id="frozenset-reverse"),
        pytest.param(tuple, (1, 2), (2, 1), "5", "4", id="tuple-control-forward"),
        pytest.param(tuple, (2, 1), (1, 2), "4", "5", id="tuple-control-reverse"),
    ],
)
def test_loader_class_user_mro_routes_preserve_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: Callable[[Iterable[Callable[[object], int]]], Iterable[Callable[[object], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_LOADER_MRO_HELD_SOURCE)
    left, right = held_route.load(monkeypatch), held_route.load(monkeypatch)
    order_route = source_races.Route(same_stat_project, "order", "project")
    order_route.write(b"BASE = object\n")
    order = order_route.load(monkeypatch)
    monkeypatch.setattr(order, "BASE", left.Mixin)
    loader_route = source_races.Route(same_stat_project, "loader_mod", "project")
    loader_route.write(_LOADER_MRO_LOADER_SOURCE)
    loader_mod = loader_route.load(monkeypatch)
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_LOADER_MRO_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect,
            container((left.read, right.read)),
            loader_mod.CustomLoader(),
        ),
    )
    monkeypatch.setattr(left.marker, "__defaults__", (before_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (before_values[1],))
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in after)
    assert _VALUE_KEY in after, "Both scalar default holders must remain eligible after the swap"
    assert before != after, "Loader-class user MRO bases must preserve their scalar default pairing"
