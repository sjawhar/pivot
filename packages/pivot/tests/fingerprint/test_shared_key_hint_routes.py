from __future__ import annotations

import functools
import logging
import os
import pathlib
import random
import subprocess
import sys
import types
import typing

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint

if typing.TYPE_CHECKING:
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
    caplog: pytest.LogCaptureFixture,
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
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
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
    caplog: pytest.LogCaptureFixture,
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
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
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
    caplog: pytest.LogCaptureFixture,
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
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    assert info["func"]() == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert _VALUE_KEY in before, "Both scalar default holders must have eligible observations"

    monkeypatch.setattr(left.marker, "__defaults__", (after_values[0],))
    monkeypatch.setattr(right.marker, "__defaults__", (after_values[1],))
    assert info["func"]() == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert not any(key.startswith("unreadable-source:") for key in after)
    assert _VALUE_KEY in after, "Both scalar default holders must remain eligible after the swap"
    assert before != after, "Loader-class user MRO bases must preserve their scalar default pairing"


_FALLBACK = "Using non-deterministic fallback"
_METADATA_ORDER_SOURCE = b"METAS = []\n"
_METADATA_HELD_TEMPLATE = """{future}import dataclasses
import typing
import pydantic
import order

META = order.METAS.pop(0)

{declaration}

def marker(value=0):
    return value

def read():
    meta = {lookup}
    return marker() * (1 if {test} else 2)
"""
_HINT_DECLARATION = "def hinted() -> typing.Annotated[int, META]:\n    return 0"
_HINT_LOOKUP = 'typing.get_type_hints(hinted, include_extras=True)["return"].__metadata__[0]'
_FIELD_LOOKUP = 'Model.model_fields["value"].metadata[0]'
_CLASS_LOOKUP = 'typing.get_type_hints(C, include_extras=True)["value"].__metadata__[0]'
# Each route: the `from __future__` line, the declaration that carries `META`, and its lookup.
_METADATA_ROUTES = {
    "hint": ("", _HINT_DECLARATION, _HINT_LOOKUP),
    "future-hint": ("from __future__ import annotations\n\n", _HINT_DECLARATION, _HINT_LOOKUP),
    "nested-hint": (
        "",
        "def hinted() -> list[typing.Annotated[int, META]]:\n    return []",
        'typing.get_args(typing.get_type_hints(hinted, include_extras=True)["return"])[0]'
        + ".__metadata__[0]",
    ),
    "field": (
        "",
        "class Model(pydantic.BaseModel):\n"
        + "    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)\n"
        + "    value: typing.Annotated[int, META] = 0",
        _FIELD_LOOKUP,
    ),
    "appended-field": (
        "",
        "class Model(pydantic.BaseModel):\n"
        + "    value: int = 0\n\n"
        + 'Model.model_fields["value"].metadata.append(META)',
        _FIELD_LOOKUP,
    ),
    "plain-class": ("", "class C:\n    value: typing.Annotated[int, META] = 0", _CLASS_LOOKUP),
    "dataclass": (
        "",
        "@dataclasses.dataclass\nclass C:\n    value: typing.Annotated[int, META] = 0",
        "dataclasses.fields(C)[0].type.__metadata__[0]",
    ),
    "typeddict": (
        "",
        "class C(typing.TypedDict):\n    value: typing.Annotated[int, META]",
        _CLASS_LOOKUP,
    ),
    "namedtuple": (
        "",
        "class C(typing.NamedTuple):\n    value: typing.Annotated[int, META] = 0",
        _CLASS_LOOKUP,
    ),
    "alias-hint": (
        "",
        "type Alias = typing.Annotated[int, META]\n\ndef hinted() -> Alias:\n    return 0",
        'typing.get_type_hints(hinted, include_extras=True)["return"].__value__.__metadata__[0]',
    ),
    "generic-alias-hint": (
        "",
        "type Alias[T] = typing.Annotated[T, META]\n\ndef hinted() -> Alias[int]:\n    return 0",
        'typing.get_type_hints(hinted, include_extras=True)["return"]'
        + ".__origin__.__value__.__metadata__[0]",
    ),
    "alias-hint-class": (
        "",
        "type Alias = tuple[META]\n\ndef hinted() -> Alias:\n    return None",
        'typing.get_args(typing.get_type_hints(hinted)["return"].__value__)[0]',
    ),
    "dataclass-field-metadata": (
        "",
        "@dataclasses.dataclass\nclass C:\n"
        + '    value: int = dataclasses.field(default=0, metadata={"k": META})',
        'dataclasses.fields(C)[0].metadata["k"]',
    ),
    "serialization-alias": (
        "",
        "class Model(pydantic.BaseModel):\n"
        + "    value: int = pydantic.Field(0, serialization_alias=META)",
        'Model.model_fields["value"].serialization_alias',
    ),
    "description": (
        "",
        "class Model(pydantic.BaseModel):\n    value: int = pydantic.Field(0, description=META)",
        'Model.model_fields["value"].description',
    ),
    "typevar-bound": (
        "",
        'T = typing.TypeVar("T", bound=META)\n\ndef hinted() -> T:\n    return 0',
        'typing.get_type_hints(hinted)["return"].__bound__',
    ),
    "typevar-default": (
        "",
        'T = typing.TypeVar("T", default=META)\n\ndef hinted() -> T:\n    return 0',
        'typing.get_type_hints(hinted)["return"].__default__',
    ),
    "type-param-bound": (
        "",
        "def hinted[T: META]() -> T:\n    return 0",
        "hinted.__type_params__[0].__bound__",
    ),
    "newtype": (
        "",
        'NT = typing.NewType("NT", META)\n\ndef hinted() -> NT:\n    return 0',
        'typing.get_type_hints(hinted)["return"].__supertype__',
    ),
    "literal": (
        "",
        "def hinted() -> typing.Literal[META]:\n    return 0",
        'typing.get_args(typing.get_type_hints(hinted)["return"])[0]',
    ),
    "callable-argument": (
        "",
        "def hinted() -> typing.Callable[[META], int]:\n    return None",
        'typing.get_args(typing.get_type_hints(hinted)["return"])[0][0]',
    ),
    "object-annotation": ("", "class C:\n    value: META = 0", 'C.__annotations__["value"]'),
}
# Each kind: the test `read` applies to its metadata, true for the first load's value only.
_METADATA_KINDS = {
    "class": "meta is int",
    "text": 'meta == "left"',
    "bool": "meta is True",
    "float": "type(meta) is int",
    "zero": 'str(meta) == "0.0"',
    "instance": 'meta.label == "left"',
    "cycle": "meta[0] == 5",
}
_METADATA_PIPELINE_SOURCE = (
    _PIPELINE_SOURCE
    + b"""
class Metadata:
    def __init__(self, label):
        self.label = label

HOOK_CALLS = []

class Hooked(type):
    def __getattr__(cls, name):
        HOOK_CALLS.append(name)
        raise AttributeError(name)

def make_hooked(tag):
    class Marker(metaclass=Hooked):
        TAG = tag

    return Marker
"""
)
_DEEP_PIPELINE_SOURCE = (
    _PIPELINE_SOURCE
    + b"""
def make_deep(tag):
    value = []
    for _ in range(15000):
        value = [value]

    class Deep:
        TAG = tag
        VALUE = value

    return Deep
"""
)
# Bounds no holder value equals: the value-blind graph masks a metadata part equal to one.
_READABLE_ORDER_SOURCE = b"METAS = [5, 6]\n"
# Each load pops its own bound, so only the readable library metadata tells the holders apart.
_READABLE_HELD_SOURCE = b"""import typing
import annotated_types
import order

BOUND = order.METAS.pop(0)

def marker(value=0):
    return value

def read() -> typing.Annotated[int, annotated_types.Ge(BOUND)]:
    return marker()
"""
_READABLE_PIPELINE_SOURCE = b"""import typing
from pivot import Pipeline, loaders, stage

def _helper_collect(readers):
    return sum(reader() for reader in readers)

_BOUND = None

@stage
def result() -> typing.Annotated[str, loaders.Text()]:
    return str(_BOUND())

with Pipeline("probe") as pipeline:
    result()
"""
_READABLE_PROCESS_MANIFEST = """import functools
import json
import pathlib
import sys

import pytest
from tests.fingerprint import source_races

from pivot import api


root = pathlib.Path(sys.argv[1])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    source_races.Route(root, "order", "project").load(patch)
    held_route = source_races.Route(root, "held", "project")
    left, right = held_route.load(patch), held_route.load(patch)
    patch.setattr(left.marker, "__defaults__", (1,))
    patch.setattr(right.marker, "__defaults__", (2,))
    module = source_races.Route(root, "pipeline", "project").load(patch)
    readers = {left.read, right.read}
    patch.setattr(module, "_BOUND", functools.partial(module._helper_collect, readers))
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "3"
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert "values:default:held.marker.value" in manifest, manifest
    print(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
"""
_SWAPS = [
    pytest.param(set, (1, 2), (2, 1), "5", "4", id="set-forward"),
    pytest.param(set, (2, 1), (1, 2), "4", "5", id="set-reverse"),
    pytest.param(frozenset, (1, 2), (2, 1), "5", "4", id="frozenset-forward"),
    pytest.param(frozenset, (2, 1), (1, 2), "4", "5", id="frozenset-reverse"),
    pytest.param(tuple, (1, 2), (2, 1), "5", "4", id="tuple-control-forward"),
    pytest.param(tuple, (2, 1), (1, 2), "4", "5", id="tuple-control-reverse"),
]
_SWAP_NAMES = ("container", "before_values", "after_values", "expected_before", "expected_after")


def _helper_cyclic_metadata() -> tuple[object, object]:
    # Items no holder value equals: the value-blind graph masks a metadata part equal to one.
    left: list[object] = [5]
    right: list[object] = [6]
    left.append(left)
    right.append(right)
    return left, right


def _helper_metadata_holders(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    held_source: str,
    metas: Callable[[types.ModuleType], tuple[object, object]],
    pipeline_source: bytes = _METADATA_PIPELINE_SOURCE,
) -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    pipeline_route = source_races.Route(root, "pipeline", "project")
    pipeline_route.write(pipeline_source)
    module = pipeline_route.load(monkeypatch)
    order_route = source_races.Route(root, "order", "project")
    order_route.write(_METADATA_ORDER_SOURCE)
    order = order_route.load(monkeypatch)
    monkeypatch.setattr(order, "METAS", list(metas(module)))
    held_route = source_races.Route(root, "held", "project")
    held_route.write(held_source.encode())
    left, right = held_route.load(monkeypatch), held_route.load(monkeypatch)
    return module, left, right


def _helper_scalar(_held: types.ModuleType, value: int) -> object:
    return value


def _helper_set_markers(
    left: types.ModuleType,
    right: types.ModuleType,
    values: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
    default: Callable[[types.ModuleType, int], object] = _helper_scalar,
) -> None:
    monkeypatch.setattr(left.marker, "__defaults__", (default(left, values[0]),))
    monkeypatch.setattr(right.marker, "__defaults__", (default(right, values[1]),))


def _helper_fallback_count(caplog: pytest.LogCaptureFixture) -> int:
    count = sum(_FALLBACK in record.getMessage() for record in caplog.records)
    caplog.clear()
    return count


def _helper_metadata_manifest(
    info: api.RegistryStageInfo,
    caplog: pytest.LogCaptureFixture,
    fallbacks: int,
    value_key: str | None = _VALUE_KEY,
) -> dict[str, str]:
    """The fresh manifest, after checking that each fingerprint warned of the fallback `fallbacks`
    times and that a cache-enabled fingerprint, a second call outside a pipeline's memo, gives the
    same manifest, or, where the stage takes the fallback, the same keys and the same entries but
    for those `_has_values_entries` counts, whose labelled `values:` entry differs, as each
    fingerprint draws its own label. `value_key`, unless None, is a `values:` key the manifest
    must hold."""
    _helper_fallback_count(caplog)
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == fallbacks
    cached = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert _helper_fallback_count(caplog) == fallbacks
    assert not any(key.startswith("unreadable-source:") for key in fresh)
    assert value_key is None or value_key in fresh, "Both holders must have eligible observations"
    if fallbacks:
        labelled = {key for key in fresh if key.startswith("values:") or ":values:" in key}
        assert cached.keys() == fresh.keys()
        assert {key: value for key, value in cached.items() if key not in labelled} == {
            key: value for key, value in fresh.items() if key not in labelled
        }
        drawn = [value_key] if value_key is not None else sorted(labelled)
        assert any(cached[key] != fresh[key] for key in drawn), (
            "Each fingerprint of a fallback stage must draw its own label"
        )
    else:
        assert cached == fresh, "A cache-enabled fingerprint must equal the fresh one"
    return fresh


def _helper_assert_metadata_swap(
    module: types.ModuleType,
    left: types.ModuleType,
    right: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    swap: tuple[
        Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
        tuple[int, int],
        tuple[int, int],
        str,
        str,
    ],
    fallbacks: int,
    default: Callable[[types.ModuleType, int], object] = _helper_scalar,
) -> None:
    container, before_values, after_values, expected_before, expected_after = swap
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container((left.read, right.read))),
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    _helper_set_markers(left, right, before_values, monkeypatch, default)
    assert info["func"]() == expected_before
    before = _helper_metadata_manifest(info, caplog, fallbacks)

    _helper_set_markers(left, right, after_values, monkeypatch, default)
    assert info["func"]() == expected_after
    after = _helper_metadata_manifest(info, caplog, fallbacks)
    assert before != after, "Annotated metadata must preserve its scalar default pairing"


@pytest.mark.parametrize(
    ("route", "kind"),
    [
        pytest.param(route, kind, id=f"{route}-{kind}")
        for route, kind in (
            ("hint", "class"),
            ("hint", "text"),
            ("hint", "bool"),
            ("hint", "float"),
            ("appended-field", "zero"),
            ("hint", "instance"),
            ("hint", "cycle"),
            ("future-hint", "class"),
            ("future-hint", "text"),
            ("nested-hint", "text"),
            ("field", "class"),
            ("field", "text"),
            ("appended-field", "class"),
            ("appended-field", "text"),
            ("plain-class", "class"),
            ("plain-class", "text"),
            ("dataclass", "text"),
            ("typeddict", "text"),
            ("namedtuple", "text"),
            ("dataclass-field-metadata", "text"),
            ("serialization-alias", "text"),
            ("description", "text"),
        )
    ],
)
@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_annotated_metadata_preserves_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    route: str,
    kind: str,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    future, declaration, lookup = _METADATA_ROUTES[route]
    source = _METADATA_HELD_TEMPLATE.format(
        future=future, declaration=declaration, lookup=lookup, test=_METADATA_KINDS[kind]
    )
    metas: dict[str, Callable[[types.ModuleType], tuple[object, object]]] = {
        # `Token` is named only by the metadata, so the walk does not reach its class node.
        "class": lambda module: (int, module.Token),
        "text": lambda _module: ("left", "right"),
        "bool": lambda _module: (True, 1),
        "float": lambda _module: (1, 1.0),
        "zero": lambda _module: (0.0, -0.0),
        "instance": lambda module: (module.Metadata("left"), module.Metadata("right")),
        "cycle": lambda _module: _helper_cyclic_metadata(),
    }
    module, left, right = _helper_metadata_holders(
        same_stat_project, monkeypatch, source, metas[kind]
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0,
    )


@pytest.mark.parametrize(
    ("route", "kind"),
    [
        pytest.param(route, kind, id=f"{route}-{kind}")
        for route, kind in (
            ("alias-hint", "text"),
            ("generic-alias-hint", "text"),
            ("alias-hint-class", "class"),
            ("typevar-bound", "class"),
            ("typevar-default", "class"),
            ("type-param-bound", "class"),
            ("newtype", "class"),
            ("literal", "text"),
            ("callable-argument", "class"),
            ("object-annotation", "instance"),
        )
    ],
)
@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_holders_told_apart_only_by_unread_state_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    route: str,
    kind: str,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """The relation graph does not hold these routes' state, so their holders look symmetric with
    the values masked: the stage takes the per-object fallback, unless an ordered container
    already tells the holders apart."""
    future, declaration, lookup = _METADATA_ROUTES[route]
    source = _METADATA_HELD_TEMPLATE.format(
        future=future, declaration=declaration, lookup=lookup, test=_METADATA_KINDS[kind]
    )
    metas: dict[str, Callable[[types.ModuleType], tuple[object, object]]] = {
        "class": lambda module: (int, module.Token),
        "text": lambda _module: ("left", "right"),
        "instance": lambda module: (module.Metadata("left"), module.Metadata("right")),
    }
    module, left, right = _helper_metadata_holders(
        same_stat_project, monkeypatch, source, metas[kind]
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0 if container is tuple else 1,
    )


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_hooked_metadata_class_takes_a_per_object_fallback_without_running_its_hook(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    _, declaration, lookup = _METADATA_ROUTES["hint"]
    source = _METADATA_HELD_TEMPLATE.format(
        future="", declaration=declaration, lookup=lookup, test='meta.TAG == "left"'
    )
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        source,
        lambda module: (module.make_hooked("left"), module.make_hooked("right")),
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0 if container is tuple else 1,
    )
    assert module.HOOK_CALLS == [], "Fingerprinting must not run a metaclass attribute hook"


_PROPERTY_ANNOTATION_DECLARATION = """class Probe:
    READS = []

    @property
    def __class__(self):
        Probe.READS.append(1)
        return Probe

class C:
    probe: Probe() = 0
    value: typing.Annotated[int, META] = 0"""


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_class_annotation_metadata_runs_no_annotation_property(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    source = _METADATA_HELD_TEMPLATE.format(
        future="",
        declaration=_PROPERTY_ANNOTATION_DECLARATION,
        lookup='C.__annotations__["value"].__metadata__[0]',
        test=_METADATA_KINDS["text"],
    )
    module, left, right = _helper_metadata_holders(
        same_stat_project, monkeypatch, source, lambda _module: ("left", "right")
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0,
    )
    assert left.Probe.READS == right.Probe.READS == [], (
        "Reading class annotations must not run an annotation object's `__class__` property"
    )


_ALIAS_LOOKUP = (
    'typing.get_type_hints(hinted, include_extras=True)["return"].__value__.__metadata__[0]'
)
_RING_HELD_SOURCE = f"""import typing
import order

META = order.METAS.pop(0)
NEXT = None

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

def weight(meta):
    return 10 ** "abcd".index(meta)

def marker(value=0):
    return value

def read():
    meta = {_ALIAS_LOOKUP}
    return marker() * weight(meta) + (0 if NEXT is None else 0)
"""


@pytest.mark.parametrize("size", [3, 4])
@pytest.mark.parametrize("container", [frozenset, set])
def test_holders_a_rotation_maps_onto_each_other_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    size: int,
) -> None:
    """Holders in a directed ring (`NEXT`), told apart only by alias metadata: rotating their
    values is a symmetry of the value-blind graph that no swap of two holders shows."""
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    order_route = source_races.Route(same_stat_project, "order", "project")
    order_route.write(_METADATA_ORDER_SOURCE)
    order = order_route.load(monkeypatch)
    monkeypatch.setattr(order, "METAS", list("abcd"[:size]))
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_RING_HELD_SOURCE.encode())
    ring = [held_route.load(monkeypatch) for _ in range(size)]
    for index, held in enumerate(ring):
        monkeypatch.setattr(held, "NEXT", ring[(index + 1) % size].read)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container(held.read for held in ring)),
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    values = list(range(1, size + 1))
    manifests = list[dict[str, str]]()
    for assigned in (values, values[-1:] + values[:-1]):
        for held, value in zip(ring, assigned, strict=True):
            monkeypatch.setattr(held.marker, "__defaults__", (value,))
        expected = sum(value * 10**index for index, value in enumerate(assigned))
        assert info["func"]() == str(expected)
        manifests.append(_helper_metadata_manifest(info, caplog, fallbacks=1))
    assert manifests[0] != manifests[1], "A rotation of the values must change the manifest"


_DUPLICATED_HELD_SOURCE = f"""import typing
import order

META = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

def marker(value=0):
    return value

def read(source=marker):
    meta = {_ALIAS_LOOKUP}
    return source() * (1 if meta == "left" else 2)
"""


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_a_value_copied_into_a_member_form_still_takes_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """`read`'s default holds `marker`, so each `read` member's form copies `marker`'s default:
    the copy must be masked too, or it alone breaks the symmetry the fallback needs."""
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _DUPLICATED_HELD_SOURCE,
        lambda _module: ("left", "right"),
        pipeline_source=_PIPELINE_SOURCE,
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0 if container is tuple else 1,
    )


_SELF_HELD_SOURCE = f"""import typing
import order

META = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

def read(value=0):
    meta = {_ALIAS_LOOKUP}
    return value * (1 if meta == "left" else 2)
"""


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_a_holder_held_in_the_set_still_takes_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """Each `read` is a set member and holds the eligible value as its own default, so the only
    other copy of the value is in the member's identity form: that copy must be masked too."""
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _SELF_HELD_SOURCE,
        lambda _module: ("left", "right"),
        pipeline_source=_PIPELINE_SOURCE,
    )
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container((left.read, right.read))),
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    fallbacks = 0 if container is tuple else 1
    manifests = list[dict[str, str]]()
    for values, expected in ((before_values, expected_before), (after_values, expected_after)):
        monkeypatch.setattr(left.read, "__defaults__", (values[0],))
        monkeypatch.setattr(right.read, "__defaults__", (values[1],))
        assert info["func"]() == expected
        manifests.append(
            _helper_metadata_manifest(info, caplog, fallbacks, "values:default:held.read.value")
        )
    assert manifests[0] != manifests[1], "A holder held in the set must keep its value pairing"


def test_the_orbit_fallback_warning_names_the_stage_key_and_holders(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _SELF_HELD_SOURCE,
        lambda _module: ("left", "right"),
        pipeline_source=_PIPELINE_SOURCE,
    )
    monkeypatch.setattr(
        module, "_BOUND", functools.partial(module._helper_collect, {left.read, right.read})
    )
    monkeypatch.setattr(left.read, "__defaults__", (1,))
    monkeypatch.setattr(right.read, "__defaults__", (2,))
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    api.stage_fingerprint("probe/result", info, use_manifest_cache=False)
    messages = [record.getMessage() for record in caplog.records]
    warned = [message for message in messages if _FALLBACK in message]
    assert len(warned) == 1, messages
    assert "Stage 'probe/result'" in warned[0]
    assert "'values:default:held.read.value'" in warned[0]
    assert warned[0].count("'held.read'") == 2, "Both holders the orbit check found are named"


_DISPATCH_STAGE = b"""

@stage
def result() -> str:
    return f"{Fmt().show(0)}:{Fmt().show('x')}"


with Pipeline("probe") as pipeline:
    result()
"""
# Registered by their annotations, the two `_` differ in source; registered by call, only the
# dispatch type tells them apart.
_DISPATCH_SOURCES = {
    "annotated": b"""import functools
from pivot import Pipeline, stage


class Fmt:
    @functools.singledispatchmethod
    def show(self, value):
        return 0

    @show.register
    def _(self, value: int, scale=0):
        return scale

    @show.register
    def _(self, value: str, scale=0):
        return scale
"""
    + _DISPATCH_STAGE,
    "registered-by-call": b"""import functools
from pivot import Pipeline, stage


def _(self, value, scale=0):
    return scale


FIRST = _


def _(self, value, scale=0):
    return scale


SECOND = _


class Fmt:
    @functools.singledispatchmethod
    def show(self, value):
        return 0


Fmt.show.register(int, FIRST)
Fmt.show.register(str, SECOND)
"""
    + _DISPATCH_STAGE,
}
_DISPATCH_KEYS = {
    "annotated": "values:default:pipeline.Fmt._.scale",
    "registered-by-call": "values:default:pipeline._.scale",
}


@pytest.mark.parametrize("form", list(_DISPATCH_SOURCES))
@pytest.mark.parametrize(
    ("before_values", "after_values"),
    [pytest.param((1, 2), (2, 1), id="forward"), pytest.param((2, 1), (1, 2), id="reverse")],
)
def test_dispatch_registrations_named_underscore_keep_their_defaults_without_a_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    form: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Two registrations named `_` with the same body differ only in their defaults; the
    dispatch type each is registered under is a step the walk reads, so the swap changes the
    manifest without the fallback."""
    source = _DISPATCH_SOURCES[form]
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(source)
    module = route.load(monkeypatch)
    registry = module.Fmt.__dict__["show"].dispatcher.registry
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    manifests = list[dict[str, str]]()
    for values in (before_values, after_values):
        for registered, value in zip((int, str), values, strict=True):
            monkeypatch.setattr(registry[registered], "__defaults__", (value,))
        assert info["func"]() == f"{values[0]}:{values[1]}"
        manifests.append(_helper_metadata_manifest(info, caplog, 0, _DISPATCH_KEYS[form]))
    assert route.path.read_bytes() == source
    assert manifests[0] != manifests[1], "Each dispatch type must keep its registration's default"


_HOLDERS_PIPELINE_TEMPLATE = """import functools

from pivot import Pipeline, stage

A = 1
B = 2


def make(value, tag):
    def _helper():
        return value

    _helper.tag = tag
    return _helper


def make_offset(value, tag):
    def _helper():
        return value + 0

    _helper.tag = tag
    return _helper


{holders}


def _helper_collect(helpers):
    return sum(helper() * (1 if helper.tag == "left" else 2) for helper in helpers)


def _helper_sum(helpers):
    return sum(helper() for helper in helpers)


def _helper_members(pairs):
    return sum(helper() * (1 if helper.tag == "left" else 2) for _, helper in pairs)


def _helper_held_keys(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(key() * value * (1 if key.tag == "left" else 2) for key, value in items)


def _helper_keyed(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(key * helper() * (1 if helper.tag == "left" else 2) for key, helper in items)


def _helper_valued(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(helper() * (1 if helper.tag == "left" else 2) for _, helper in items)


def _helper_boxed(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(key[0] * helper() * (1 if helper.tag == "left" else 2) for key, helper in items)


def _helper_named(entries):
    return sum(helper() * (1 if name == "left" else 2) for name, helper in entries.items())


def _helper_with_mode(helpers):
    pair = Holder.MODE.value
    return sum(
        helper() * (1 if helper.tag == "left" else 2) for helper in helpers if helper in pair
    )


def _helper_named_sizes(entries):
    return sum(
        helper.cache_parameters()["maxsize"] * (1 if name == "left" else 2)
        for name, helper in entries.items()
    )


_BOUND = functools.partial({collect}, {container})


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
_TAGGED_DEFAULT_HOLDERS = """def _helper(x={first}):
    return x


_helper.tag = "left"
_H0 = _helper


def _helper(x={second}):
    return x


_helper.tag = "right"
_H1 = _helper"""
_UNTAGGED_DEFAULT_HOLDERS = """def _helper(x={first}):
    return x


_H0 = _helper


def _helper(x={second}):
    return x


_H1 = _helper"""
_BODY_CONSTANT_HOLDERS = """def _helper(x={first}):
    return x * 1


_H0 = _helper


def _helper(x={second}):
    return x * 2


_H1 = _helper"""
_CACHED_HOLDERS = """@functools.lru_cache(maxsize={first})
def _helper():
    return 0


_H0 = _helper


@functools.lru_cache(maxsize={second})
def _helper():
    return 0


_H1 = _helper"""
_LAMBDA_HOLDERS = """_H0 = lambda x={first}: x
_H0.tag = "left"
_H1 = lambda x={second}: x
_H1.tag = "right\""""
# The tagged defaults also held, as a frozenset, by an enum member a class attribute holds: the
# walk reaches that frozenset's members through the member's value (`enum-value`).
_ENUM_PAIR_HOLDERS = (
    _TAGGED_DEFAULT_HOLDERS
    + """


import enum


class Mode(enum.Enum):
    PAIR = frozenset((_H0, _H1))


class Holder:
    MODE = Mode.PAIR"""
)
# Each kind: the module code that binds the holders `_H0` and `_H1`, and the source expression of
# each value from 1 up, which the code writes as `{first}` and `{second}`. Only the `tag` of the
# closures, the tagged defaults and the lambdas tells their holders apart, and the pipeline reads
# no `tag`.
_HOLDER_KINDS = {
    "default-literal": (_TAGGED_DEFAULT_HOLDERS, ("1", "2")),
    "default-name": (_TAGGED_DEFAULT_HOLDERS, ("A", "B")),
    "closure": ('_H0 = make({first}, "left")\n_H1 = make({second}, "right")', ("1", "2")),
    "offset-closure": (
        '_H0 = make({first}, "left")\n_H1 = make_offset({second}, "right")',
        ("1", "2"),
    ),
    "untagged-default": (_UNTAGGED_DEFAULT_HOLDERS, ("1", "2")),
    "body-constant": (_BODY_CONSTANT_HOLDERS, ("1", "2")),
    "lru-cache": (_CACHED_HOLDERS, ("1", "2")),
    "lambda-literal": (_LAMBDA_HOLDERS, ("1", "2")),
    "lambda-name": (_LAMBDA_HOLDERS, ("A", "B")),
    "enum-pair": (_ENUM_PAIR_HOLDERS, ("1", "2")),
}
_FORWARD_REVERSE = [
    pytest.param((1, 2), (2, 1), id="forward"),
    pytest.param((2, 1), (1, 2), id="reverse"),
]
# The output of each collector, by the values of `_H0` and `_H1`.
_TAGGED_OUTPUTS = {(1, 2): "5", (2, 1): "4"}
_KEYED_OUTPUTS = {(1, 2): "9", (2, 1): "6"}
_TENFOLD_OUTPUTS = {(1, 2): "90", (2, 1): "60"}
_DEFAULT_VALUE_KEY = "values:default:pipeline._helper.x"


def _helper_holders_source(kind: str, values: tuple[int, int], collect: str, container: str) -> str:
    holders, expressions = _HOLDER_KINDS[kind]
    first, second = (expressions[value - 1] for value in values)
    return _HOLDERS_PIPELINE_TEMPLATE.format(
        holders=holders.format(first=first, second=second), collect=collect, container=container
    )


def _helper_moved_manifests[Values: tuple[int, ...]](
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    source: Callable[[Values], str],
    move: str,
    steps: Iterable[tuple[Values, str, int]],
    value_key: str | None,
) -> list[dict[str, str]]:
    """The manifest after each step `(holders' values, expected output, fallback warnings per
    fingerprint)`. The first step, and with the `source` move each step, writes `source(values)`
    and loads it as a new module, with as many holders as values; the `runtime` move writes the
    cells of two closure holders, `_H0` and `_H1`."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(root, "pipeline", "project")
    module: types.ModuleType | None = None
    manifests = list[dict[str, str]]()
    for values, expected, fallbacks in steps:
        if module is None or move == "source":
            route.write(source(values).encode())
            module = route.load(monkeypatch)
        else:
            for helper, value in zip((module._H0, module._H1), values, strict=True):
                helper.__closure__[0].cell_contents = value
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
        assert info["func"]() == expected
        manifests.append(_helper_metadata_manifest(info, caplog, fallbacks, value_key))
    return manifests


def _helper_recorded_runs(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    source: Callable[[tuple[int, int]], str],
    steps: Iterable[tuple[int, int]],
    fallbacks: int,
) -> list[tuple[str, dict[str, str]]]:
    """For each step's values of `_H0` and `_H1`, written by `source` and loaded as a new module,
    the stage's output and the manifest, which a cache-enabled fingerprint and a fresh one give
    alike, each with `fallbacks` fallback warnings."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    route = source_races.Route(root, "pipeline", "project")
    runs = list[tuple[str, dict[str, str]]]()
    for values in steps:
        route.write(source(values).encode())
        module = route.load(monkeypatch)
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
        output = info["func"]()
        runs.append(
            (output, _helper_metadata_manifest(info, caplog, fallbacks, _DEFAULT_VALUE_KEY))
        )
    return runs


@pytest.mark.parametrize("container", ["set((_H0, _H1))", "frozenset((_H0, _H1))"])
@pytest.mark.parametrize("move", ["runtime", "source"])
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_closures_whose_code_differs_keep_their_pairing_without_a_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    move: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Closures from two makers whose bodies differ (`value`, `value + 0`) have set ranks their
    code decides: a move of the cells, at runtime or in the source, changes the manifest with
    no fallback."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(
            "offset-closure", values, "_helper_collect", container
        ),
        move,
        [(values, _TAGGED_OUTPUTS[values], 0) for values in (before_values, after_values)],
        value_key=None,
    )
    assert manifests[0] != manifests[1], "Closures of different code must keep their pairing"


@pytest.mark.parametrize("kind", ["default-literal", "default-name"])
@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("set((_H0, _H1))", 1, id="set"),
        pytest.param("frozenset((_H0, _H1))", 1, id="frozenset"),
        pytest.param("(_H0, _H1)", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_holder_default_expressions_swapped_in_the_source_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    container: str,
    fallbacks: int,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Two `_helper` that only an unread `tag` tells apart, with default expressions (literals
    or names) swapped in the source: a holder's code digest leaves out its default expression,
    so in a set the holders stay symmetric and take the fallback, and a tuple's indices change
    the manifest with no fallback. Loaded again unchanged, the tuple keeps its manifest, while
    the fallback's holders give a new one."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(kind, values, "_helper_collect", container),
        "source",
        [
            (values, _TAGGED_OUTPUTS[values], fallbacks)
            for values in (before_values, before_values, after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert manifests[0] != manifests[2], "Swapped default expressions must change the manifest"
    assert (manifests[1] == manifests[0]) is (fallbacks == 0), (
        "An unchanged reload keeps the manifest exactly when no fallback labels the holders"
    )


@pytest.mark.parametrize("kind", ["default-literal", "default-name"])
@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("{_H0: 1, _H1: 1}", 1, id="dict"),
        pytest.param("((_H0, 1), (_H1, 1))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_holders_as_dict_keys_swapping_their_defaults_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    container: str,
    fallbacks: int,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """The two `_helper` holders of the one key `default:pipeline._helper.x`, told apart only by
    an unread `tag`, are the keys of a dict with equal values, and a source edit swaps their
    default expressions (literals or names). A dict key's exact text is its holder's form, whose
    default and code digest follow the value, so the value-blind graph writes each key as its
    holder without that state and the keys tie: the swap changes the manifest with the fallback.
    Pairs in a tuple keep their indices, so there the swap changes the manifest with no fallback."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(kind, values, "_helper_held_keys", container),
        "source",
        [(values, _TAGGED_OUTPUTS[values], fallbacks) for values in (before_values, after_values)],
        _DEFAULT_VALUE_KEY,
    )
    assert manifests[0] != manifests[1], "Holders as dict keys must keep their default pairing"


# Three `_helper` holders of one key, told apart only by an unread `weight`, which weighs each
# holder's value in the stage's output.
_THREE_HOLDERS_TEMPLATE = """import functools

from pivot import Pipeline, stage

_HS = []


def _helper(x={values[0]}):
    return x


_helper.weight = 1
_HS.append(_helper)


def _helper(x={values[1]}):
    return x


_helper.weight = 10
_HS.append(_helper)


def _helper(x={values[2]}):
    return x


_helper.weight = 100
_HS.append(_helper)


def _helper_collect(holders):
    return sum(holder() * holder.weight for holder in holders)


_BOUND = functools.partial(_helper_collect, {container})


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
_THREE_HOLDER_OUTPUTS = {(1, 1, 2): "211", (1, 2, 1): "121", (2, 1, 1): "112"}


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("frozenset(_HS)", 1, id="frozenset"),
        pytest.param("{holder: 0 for holder in _HS}", 1, id="dict-keys"),
        pytest.param("tuple(_HS)", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize("after_values", [(1, 2, 1), (2, 1, 1)])
def test_three_holders_with_a_repeated_value_rerun_on_a_swap(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    after_values: tuple[int, int, int],
) -> None:
    """Two of three holders share a value, and a source edit moves the other value to another
    holder. Which members' or keys' exact texts are equal follows the values, so the value-blind
    graph groups the members and keys by their value-blind texts, which tie all three: in a
    frozenset and as dict keys the swap takes the fallback, and a tuple's indices change the
    manifest with no fallback."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _THREE_HOLDERS_TEMPLATE.format(values=values, container=container),
        "source",
        [
            (values, _THREE_HOLDER_OUTPUTS[values], fallbacks)
            for values in ((1, 1, 2), (1, 1, 2), after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert (manifests[1] == manifests[0]) is (fallbacks == 0), (
        "Only the fallback reruns an unchanged stage"
    )
    assert manifests[0] != manifests[2], "A moved value must change the manifest"


# Holders of one key in `_HS`, told apart only by an unread `weight`, which weighs each holder's
# value in the stage's output; the stage reaches them through a frozenset and through the
# `Annotated` metadata `META` of `read`'s return hint, which `{metadata}` binds.
_METADATA_COPIES_HEAD = """import functools
import typing

from pivot import Pipeline, stage

_HS = []
"""
_METADATA_COPIES_HOLDER = """

def _helper(x={value}):
    return x


_helper.weight = {weight}
_HS.append(_helper)
"""
_METADATA_COPIES_TAIL = """

def _helper_collect(holders):
    return sum(holder() * holder.weight for holder in holders)


_BOUND = functools.partial(_helper_collect, frozenset(_HS))
{metadata}


def read() -> typing.Annotated[int, META]:
    return _BOUND()


@stage
def result() -> str:
    return str(read())


with Pipeline("probe") as pipeline:
    result()
"""
# Where the metadata holds the container of copies: as the metadata itself, as a namespace
# entry of a class with no source, and as one of a class from source, which a form names by its
# definition and the walk knows by its code, so the walk reads no part of its namespace.
_METADATA_PLACEMENTS = {
    "metadata": "META = {container}",
    "sourceless-class": "META = type('Registry', (), {{'ITEMS': {container}}})",
    "class": "\n\nclass META:\n    ITEMS = {container}",
}
# Each container holds every holder with a copy of its value: as a frozenset of pairs, as the
# keys of a dict, and, the control, as a tuple of pairs, which keeps each holder at its index.
_METADATA_CONTAINERS = {
    "frozenset-pairs": "frozenset((h.__defaults__[0], h) for h in _HS)",
    "dict-keys": "{h.__defaults__[0]: h for h in _HS}",
    "tuple-control": "tuple((h.__defaults__[0], h) for h in _HS)",
}
_WEIGHTED_OUTPUTS: dict[tuple[int, ...], str] = {
    (1, 2): "21",
    (2, 1): "12",
    (1, 1, 2): "211",
    (1, 2, 1): "121",
}


def _helper_metadata_copies_source(values: tuple[int, ...], placement: str, container: str) -> str:
    holders = "".join(
        _METADATA_COPIES_HOLDER.format(value=value, weight=10**index)
        for index, value in enumerate(values)
    )
    metadata = _METADATA_PLACEMENTS[placement].format(container=_METADATA_CONTAINERS[container])
    return _METADATA_COPIES_HEAD + holders + _METADATA_COPIES_TAIL.format(metadata=metadata)


@pytest.mark.parametrize("container", list(_METADATA_CONTAINERS))
@pytest.mark.parametrize("placement", list(_METADATA_PLACEMENTS))
@pytest.mark.parametrize(
    ("before_values", "after_values"),
    [pytest.param((1, 2), (2, 1), id="two"), pytest.param((1, 1, 2), (1, 2, 1), id="three")],
)
def test_copies_of_holder_values_inside_metadata_rerun_on_a_swap(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    placement: str,
    container: str,
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Metadata that holds each holder beside a copy of its value, in a frozenset of pairs or as
    dict keys, directly or in a class's namespace (with source or none): a member's rank and a
    key's text inside that form follow the values, so the value-blind graph writes them as their
    twins, which tie, and a source swap of the values takes the fallback; with three holders, two
    of which share a value, the grouping of tied members follows the values too. A tuple of pairs
    keeps each holder at its index, so there the swap changes the manifest with no fallback,
    except in a class from source, whose namespace the walk does not read."""
    fallbacks = 0 if container == "tuple-control" and placement != "class" else 1
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_metadata_copies_source(values, placement, container),
        "source",
        [
            (values, _WEIGHTED_OUTPUTS[values], fallbacks)
            for values in (before_values, before_values, after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert (manifests[1] == manifests[0]) is (fallbacks == 0), (
        "Only the fallback reruns an unchanged stage"
    )
    assert manifests[0] != manifests[2], "A moved value must change the manifest"


# Holders of one key in `_HS`, as `_METADATA_COPIES_HEAD` writes them, each labelled by a name in
# `LABELLED`, as a dict key or in a set member, beside `_BOX`, whose `ref` is `LABELLED`, or
# `_DEEP`, a tuple nested past the recursion limit; `{bound}` and `{metadata}` place `LABELLED`
# in the walk or in the `Annotated` metadata of `read`'s return hint. A holder's value is a
# number or a frozenset of one number, which `_number` reads.
_LABELLED_HOLDERS_TAIL = """

class Box:
    pass


_BOX = Box()
_DEEP = 0
for _ in range(1500):
    _DEEP = (_DEEP,)
LABELLED = {labelled}
_BOX.ref = LABELLED


def _number(value):
    return value if type(value) is int else min(value)


def _helper_collect(labelled):
    holders = (
        labelled.values()
        if type(labelled) is dict
        else [member if callable(member) else member[2] for member in labelled]
    )
    return sum(_number(holder()) * holder.weight for holder in holders)


_BOUND = functools.partial(_helper_collect, {bound})


def read() -> typing.Annotated[int, {metadata}]:
    return _BOUND()


@stage
def result() -> str:
    return str(read())


with Pipeline("probe") as pipeline:
    result()
"""
_LABELLED_CONTAINERS = {
    "cyclic-keys": "{(_BOX, name): h for name, h in zip('ABC', _HS)}",
    "cyclic-members": "frozenset((_BOX, name, h) for name, h in zip('ABC', _HS))",
    "deep-keys": "{(_DEEP, name): h for name, h in zip('ABC', _HS)}",
    "deep-members": "frozenset((_DEEP, name, h) for name, h in zip('ABC', _HS))",
}
_LABELLED_PLACEMENTS = {"walk": ("LABELLED", "None"), "metadata": ("frozenset(_HS)", "LABELLED")}
# A holder's value as a scalar, or as a frozenset, whose observation, its form's text, a part
# that is not a scalar can equal, so the value-blind graph decodes each form to mask its copies.
_LABELLED_VALUES = {"scalar": "{value}", "structured": "frozenset({{{value}}})"}


def _helper_labelled_source(
    values: tuple[int, ...], placement: str, labelled: str, observation: str
) -> str:
    holders = "".join(
        _METADATA_COPIES_HOLDER.format(
            value=_LABELLED_VALUES[observation].format(value=value), weight=10**index
        )
        for index, value in enumerate(values)
    )
    bound, metadata = _LABELLED_PLACEMENTS[placement]
    tail = _LABELLED_HOLDERS_TAIL.format(
        labelled=_LABELLED_CONTAINERS[labelled], bound=bound, metadata=metadata
    )
    return _METADATA_COPIES_HEAD + holders + tail


@pytest.mark.parametrize("observation", list(_LABELLED_VALUES))
@pytest.mark.parametrize("labelled", list(_LABELLED_CONTAINERS))
@pytest.mark.parametrize("placement", list(_LABELLED_PLACEMENTS))
@pytest.mark.parametrize(
    ("before_values", "after_values"),
    [pytest.param((1, 2), (2, 1), id="two"), pytest.param((1, 1, 2), (1, 2, 1), id="three")],
)
def test_holders_labelled_beside_a_cycle_or_a_deep_part_take_no_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    placement: str,
    labelled: str,
    observation: str,
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Holders labelled by names, as dict keys or in set members, beside a part that refers back
    to their container or nests past the recursion limit, in the walk or in metadata: the
    value-blind graph resolves each key and member step to what the walk or the form built there,
    not to the part formed on its own, whose text differs where it refers back, and masks a form
    of any depth, whether the holders' values are scalars or frozensets, so the names tell the
    holders apart. A swap of the values changes the manifest with no fallback, and an unchanged
    stage keeps it."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_labelled_source(values, placement, labelled, observation),
        "source",
        [
            (values, _WEIGHTED_OUTPUTS[values], 0)
            for values in (before_values, before_values, after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert manifests[1] == manifests[0], "An unchanged stage must keep its manifest"
    assert manifests[0] != manifests[2], "A moved value must change the manifest"


@pytest.mark.parametrize("kind", ["lambda-literal", "lambda-name"])
@pytest.mark.parametrize(
    "container",
    [
        pytest.param("set((_H0, _H1))", id="set"),
        pytest.param("frozenset((_H0, _H1))", id="frozenset"),
        pytest.param("(_H0, _H1)", id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_rank_keyed_lambdas_swapping_their_defaults_change_the_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    container: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Tagged lambdas on separate lines, with their default expressions (literals or names)
    swapped in the source. In a set, as in a tuple, the two lambdas share no key, so the
    manifest has no `values:` entry, no value-blind graph is built and no fallback fires: the
    swap changes the members' `default:` and `func:` entries."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(kind, values, "_helper_collect", container),
        "source",
        [(values, _TAGGED_OUTPUTS[values], 0) for values in (before_values, after_values)],
        value_key=None,
    )
    assert not any(key.startswith("values:") for manifest in manifests for key in manifest), (
        "The lambdas must share no key"
    )
    assert manifests[0] != manifests[1], "Swapped lambda defaults must change the manifest"


@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_an_unreadable_member_step_with_differing_values_reruns_on_a_swap(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """`_helper_with_mode` reads `Holder.MODE`, an enum member whose value is a frozenset of the
    two holders, so the walk also reaches them through the member's value (`enum-value`), a step
    the value-blind graph cannot read again: their rank steps there are `s:*`
    (`_RelationTwins.steps`). The holders differ in their defaults, and the tuple that `_BOUND`
    holds tells them apart: an unchanged fingerprint and an unchanged reload keep the manifest
    with no fallback, and a swap of the defaults in the source changes it."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(
            "enum-pair", values, "_helper_with_mode", "(_H0, _H1)"
        ),
        "source",
        [
            (values, _TAGGED_OUTPUTS[values], 0)
            for values in (before_values, before_values, after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert manifests[1] == manifests[0], "An unchanged reload must keep the manifest"
    assert manifests[0] != manifests[2], "Swapped defaults must change the manifest"


_NAMED_READERS_HELD_SOURCE = b"""import order

VALUE = order.METAS.pop(0)


def read_a():
    return VALUE


def read_b():
    return VALUE
"""
_NAMED_READERS_PIPELINE_SOURCE = (
    _PIPELINE_SOURCE
    + b"""
def _helper_named_readers(readers):
    return sum(reader() * (1 if reader.__name__ == "read_a" else 2) for reader in readers)
"""
)


@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_an_unrendered_member_key_with_differing_values_reruns_on_a_swap(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """`read_a` and `read_b`, from two loads of `held`, each read their own load's `VALUE` (1 and
    2, or 2 and 1), and a frozenset holds them. Each reader's key is its qualified name, which
    does not render its rank, so the value-blind graph writes the key as `*`
    (`_relation_twin_keys`), while the readers' names still rank them: an unchanged fingerprint
    and an unchanged reload keep the manifest with no fallback, and a swap of the values between
    the loads changes it."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    manifests = list[dict[str, str]]()
    for values in (before_values, before_values, after_values):
        pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
        pipeline_route.write(_NAMED_READERS_PIPELINE_SOURCE)
        module = pipeline_route.load(monkeypatch)
        order_route = source_races.Route(same_stat_project, "order", "project")
        order_route.write(_METADATA_ORDER_SOURCE)
        order = order_route.load(monkeypatch)
        monkeypatch.setattr(order, "METAS", list(values))
        held_route = source_races.Route(same_stat_project, "held", "project")
        held_route.write(_NAMED_READERS_HELD_SOURCE)
        first, second = held_route.load(monkeypatch), held_route.load(monkeypatch)
        readers = frozenset((first.read_a, second.read_b))
        monkeypatch.setattr(
            module, "_BOUND", functools.partial(module._helper_named_readers, readers)
        )
        info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
        assert info["func"]() == _TAGGED_OUTPUTS[values]
        manifests.append(_helper_metadata_manifest(info, caplog, 0, "values:const:held.VALUE"))
    assert manifests[1] == manifests[0], "An unchanged reload must keep the manifest"
    assert manifests[0] != manifests[2], "Swapped values must change the manifest"


@pytest.mark.parametrize(
    ("kind", "collect", "value_key"),
    [
        pytest.param("untagged-default", "_helper_named", _DEFAULT_VALUE_KEY, id="default"),
        pytest.param(
            "lru-cache",
            "_helper_named_sizes",
            "values:default:pipeline._helper.cache_parameters",
            id="lru-cache",
        ),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_holders_told_apart_by_string_dict_keys_take_no_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    collect: str,
    value_key: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Holders of one code that differ only in their default or `lru_cache` `maxsize`, under the
    keys `"left"` and `"right"`, are told apart by the keys: a swap of those values in the source
    changes the manifest with no fallback, and an unchanged reload keeps it."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(kind, values, collect, '{"left": _H0, "right": _H1}'),
        "source",
        [
            (values, _TAGGED_OUTPUTS[values], 0)
            for values in (before_values, before_values, after_values)
        ],
        value_key,
    )
    assert manifests[1] == manifests[0], "An unchanged reload must keep the manifest"
    assert manifests[0] != manifests[2], "Swapped values must change the manifest"


@pytest.mark.parametrize("container", ["set((_H0, _H1))", "frozenset((_H0, _H1))"])
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_holders_told_apart_by_a_body_constant_take_no_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Holders whose bodies differ in a constant (`x * 1`, `x * 2`) keep their code digests apart
    once their default expressions are left out: a swap of the defaults in the source changes
    the manifest with no fallback, and an unchanged reload keeps it."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source("body-constant", values, "_helper_sum", container),
        "source",
        [
            (values, _TAGGED_OUTPUTS[values], 0)
            for values in (before_values, before_values, after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert manifests[1] == manifests[0], "An unchanged reload must keep the manifest"
    assert manifests[0] != manifests[2], "Swapped defaults must change the manifest"


# Each reader holds one of `_H0` and `_H1` in its closure and one of two classes, both named
# `Cfg`, only as its return hint's metadata, which the walk reads; the reader weighs its holder's
# value by its class's `V`. `{classes}` binds the classes to `_CA` and `_CB`.
_CLASS_METADATA_READERS_TEMPLATE = """import functools
import typing

from pivot import Pipeline, stage

{classes}


def _helper(x={first}):
    return x


_H0 = _helper


def _helper(x={second}):
    return x


_H1 = _helper


def make(cfg, helper):
    def read() -> typing.Annotated[int, cfg]:
        meta = typing.get_type_hints(read, include_extras=True)["return"].__metadata__[0]
        return helper() * meta.V

    return read


def _helper_collect(readers):
    return sum(reader() for reader in readers)


_BOUND = functools.partial(_helper_collect, frozenset((make(_CA, _H0), make(_CB, _H1))))


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""
_METADATA_CLASSES = {
    # `del Cfg` leaves neither class held by the name `Cfg`, as with the sourceless classes.
    "source": (
        "class Cfg:\n    V = {left}\n\n\n_CA = Cfg\n\n\n"
        "class Cfg:\n    V = {right}\n\n\n_CB = Cfg\ndel Cfg"
    ),
    "sourceless": "_CA = type('Cfg', (), {{'V': {left}}})\n_CB = type('Cfg', (), {{'V': {right}}})",
}


@pytest.mark.parametrize("kind", ["source", "sourceless"])
@pytest.mark.parametrize(
    ("weights", "fallbacks", "outputs"),
    [
        pytest.param((10, 20), 0, {(1, 2): "50", (2, 1): "40"}, id="weights-differ"),
        pytest.param((10, 10), 1, {(1, 2): "30", (2, 1): "30"}, id="equal-weights-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_readers_told_apart_by_a_metadata_class_namespace_take_no_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    weights: tuple[int, int],
    fallbacks: int,
    outputs: dict[tuple[int, int], str],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Two classes of one name, from source or with none, that differ in their namespace tell
    the readers apart through their hint metadata, which the walk reads: the value-blind graph
    labels each class by its value-blind identity, so a swap of the holders' defaults changes the
    manifest with no fallback, and an unchanged reload keeps it. Classes with equal namespaces
    tell the readers apart only by identity, so the control takes the fallback."""
    classes = _METADATA_CLASSES[kind].format(left=weights[0], right=weights[1])
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _CLASS_METADATA_READERS_TEMPLATE.format(
            classes=classes, first=values[0], second=values[1]
        ),
        "source",
        [
            (values, outputs[values], fallbacks)
            for values in (before_values, before_values, after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert (manifests[1] == manifests[0]) is (fallbacks == 0), (
        "Only the fallback reruns an unchanged stage"
    )
    assert manifests[0] != manifests[2], "Swapped defaults must change the manifest"


@pytest.mark.parametrize("kind", ["default-literal", "default-name"])
@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("{_H0(): _H0, _H1(): _H1}", 1, id="dict"),
        pytest.param("((_H0(), _H0), (_H1(), _H1))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_dict_keys_copied_from_holder_values_in_the_source_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    container: str,
    fallbacks: int,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Each holder is keyed by a copy of its own value, computed at load; a source swap of the
    values moves each key with its value. The value-blind graph masks a scalar key equal to an
    observation of the holder its entry reaches, so a dict takes the fallback, and a tuple of
    pairs changes the manifest with no fallback."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(kind, values, "_helper_keyed", container),
        "source",
        [(values, _KEYED_OUTPUTS[values], fallbacks) for values in (before_values, after_values)],
        value_key=None,
    )
    assert manifests[0] != manifests[1], "Keys copied from holder values must keep their pairing"


@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_dict_keys_equal_to_no_holder_value_take_no_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Scalar keys `10` and `20` equal no value a holder observes, so they stay in the
    value-blind graph and tell the holders apart: a source swap of the defaults changes the
    manifest with no fallback, and an unchanged reload keeps it."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(
            "default-literal", values, "_helper_keyed", "{10: _H0, 20: _H1}"
        ),
        "source",
        [
            (values, _TENFOLD_OUTPUTS[values], 0)
            for values in (before_values, before_values, after_values)
        ],
        _DEFAULT_VALUE_KEY,
    )
    assert manifests[1] == manifests[0], "An unchanged reload must keep the manifest"
    assert manifests[0] != manifests[2], "Swapped defaults must change the manifest"


@pytest.mark.parametrize(
    "container",
    [
        pytest.param("{10: _H0, 20: _H1}", id="dict"),
        pytest.param("frozenset(((10, _H0), (20, _H1)))", id="frozenset"),
    ],
)
@pytest.mark.parametrize(
    ("kind", "values", "output", "eligible"),
    [
        pytest.param("closure", (1, 2), "90", False, id="closures-sharing-no-key"),
        pytest.param("default-literal", (1, 1), "50", False, id="equal-defaults"),
        pytest.param("default-literal", (1, 2), "90", True, id="eligible-control"),
    ],
)
def test_a_projection_with_no_eligible_key_builds_no_relation_graph(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    kind: str,
    values: tuple[int, int],
    output: str,
    eligible: bool,
) -> None:
    """Two same-code holders keyed `10` and `20`, in a dict or as frozenset pairs: closures,
    whose cells each sit under a key of their own, and `_helper` defaults that share a key but
    observe one value, give the projection no eligible key, so it builds no relation graph and
    no twins (`_relation_graph`, `_RelationTwins`), and such a stage pays nothing for them.
    Defaults that observe two values under their shared key make it build both. It reads private
    `fingerprint` names, against `docs/contributing/testing.md`, because no public surface shows
    whether a projection builds the relation graph."""
    calls = list[str]()
    graph = fingerprint._relation_graph
    twins = fingerprint._RelationTwins

    def _counted_graph(*args: typing.Any) -> fingerprint._RelationGraph:
        calls.append("graph")
        return graph(*args)

    def _counted_twins(*args: typing.Any, **kwargs: typing.Any) -> fingerprint._RelationTwins:
        calls.append("twins")
        return twins(*args, **kwargs)

    monkeypatch.setattr(fingerprint, "_relation_graph", _counted_graph)
    monkeypatch.setattr(fingerprint, "_RelationTwins", _counted_twins)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_helper_holders_source(kind, values, "_helper_keyed", container).encode())
    module = route.load(monkeypatch)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == output
    manifest = _helper_metadata_manifest(info, caplog, 0, _DEFAULT_VALUE_KEY if eligible else None)
    assert any(key.startswith("values:") for key in manifest) is eligible
    built = {"graph", "twins"} if eligible else set[str]()
    assert set(calls) == built, f"Relation builds: {calls}"


@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_a_tuple_of_computed_value_pairs_changes_the_manifest_on_a_swap(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """A tuple of the pairs `(_H0() * 10, _H0)` and `(_H1() * 10, _H1)` keeps each pair at its
    index, so a source swap of the defaults, which changes the stage's output, changes the
    manifest, with no fallback. In a dict, the same keys are a named limit
    (`test_shared_key_named_limits.py`)."""
    (before_output, before), (after_output, after) = _helper_recorded_runs(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(
            "default-literal", values, "_helper_keyed", "((_H0() * 10, _H0), (_H1() * 10, _H1))"
        ),
        (before_values, after_values),
        0,
    )
    assert before_output == _TENFOLD_OUTPUTS[before_values]
    assert after_output == _TENFOLD_OUTPUTS[after_values]
    assert before != after, "A tuple of pairs must keep each pair's index through the swap"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("{_H1(): _H0, _H0(): _H1}", 1, id="dict-calls"),
        pytest.param("{_H1.__defaults__[0]: _H0, _H0.__defaults__[0]: _H1}", 1, id="dict-defaults"),
        pytest.param("((_H1(), _H0), (_H0(), _H1))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_dict_keys_copied_from_the_other_holders_value_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Each dict key is a copy of the other holder's value: the value-blind graph masks each key
    equal to any eligible observation, whichever holder it reaches
    (dispatch://BET-2642/comment/a987a8b9-0c24-4cb3-86cf-cdc0c6cbbded), so the holders
    look symmetric and a source swap of the defaults, which moves each key with the value it
    copies, takes the fallback, and the swap, which changes the stage's output, changes the
    manifest. A tuple of the same pairs keeps its indices, so there the swap changes the manifest
    with no fallback."""
    (before_output, before), (after_output, after) = _helper_recorded_runs(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(
            "default-literal", values, "_helper_valued", container
        ),
        (before_values, after_values),
        fallbacks,
    )
    assert before_output == _TAGGED_OUTPUTS[before_values]
    assert after_output == _TAGGED_OUTPUTS[after_values]
    assert before != after, "Dict keys copying the other holder's value must keep their pairing"


@pytest.mark.parametrize("kind", ["default-literal", "default-name"])
@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("set(((_H0(), _H0), (_H1(), _H1)))", 1, id="set"),
        pytest.param("frozenset(((_H0(), _H0), (_H1(), _H1)))", 1, id="frozenset"),
        pytest.param("((_H0(), _H0), (_H1(), _H1))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_set_members_copying_their_holders_values_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    container: str,
    fallbacks: int,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Each set member pairs a copy of its holder's value with the holder, so the copy ranks the
    members: the value-blind graph masks it, and a source swap of the values takes the fallback.
    A tuple keeps its indices, so the swap changes it with no fallback."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(kind, values, "_helper_members", container),
        "source",
        [(values, _TAGGED_OUTPUTS[values], fallbacks) for values in (before_values, after_values)],
        value_key=None,
    )
    assert manifests[0] != manifests[1], "Members copying holder values must keep their pairing"


@pytest.mark.parametrize("kind", ["default-literal", "default-name"])
@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("{(_H0(),): _H0, (_H1(),): _H1}", 1, id="dict"),
        pytest.param("(((_H0(),), _H0), ((_H1(),), _H1))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _FORWARD_REVERSE)
def test_tuple_dict_keys_copying_their_holders_values_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    container: str,
    fallbacks: int,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
) -> None:
    """Each dict key is a tuple holding a copy of its holder's value: the value-blind graph masks
    the copy inside the key, so a source swap of the default expressions takes the fallback, and
    a tuple of pairs changes the manifest with no fallback."""
    manifests = _helper_moved_manifests(
        same_stat_project,
        monkeypatch,
        caplog,
        lambda values: _helper_holders_source(kind, values, "_helper_boxed", container),
        "source",
        [(values, _KEYED_OUTPUTS[values], fallbacks) for values in (before_values, after_values)],
        _DEFAULT_VALUE_KEY,
    )
    assert manifests[0] != manifests[1], "Tuple keys copying holder values keep their pairing"


_SITE_SWAP_HELD_SOURCE = f"""import typing
import order

META = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

def marker(__wrapped__=None):
    return __wrapped__.v

def read():
    meta = {_ALIAS_LOOKUP}
    return (marker() * 10 + marker.__wrapped__.v) * (1 if meta == "left" else 2)
"""
_SITE_SWAP_PIPELINE_SOURCE = (
    _PIPELINE_SOURCE
    + b"""
from pivot import StageParams

class Source(StageParams):
    v: int = 0
"""
)


@pytest.mark.parametrize(("container", "fallbacks"), [(set, 1), (frozenset, 1), (tuple, 0)])
@pytest.mark.parametrize(
    ("before_sites", "after_sites", "expected_before", "expected_after"),
    [
        pytest.param(((0, 1), (1, 0)), ((1, 0), (0, 1)), "54", "45", id="forward"),
        pytest.param(((1, 0), (0, 1)), ((0, 1), (1, 0)), "45", "54", id="reverse"),
    ],
)
def test_holders_swapping_which_site_writes_which_value_change_the_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    fallbacks: int,
    before_sites: tuple[tuple[int, int], tuple[int, int]],
    after_sites: tuple[tuple[int, int], tuple[int, int]],
    expected_before: str,
    expected_after: str,
) -> None:
    """Each `marker` writes two `Source` values under one key, one as its `__wrapped__` default
    and one as its `__wrapped__` target; the swap moves which site writes which value, while
    each holder keeps the same two. Only an unread alias tells the holders apart, so in a set
    they take the fallback, and a tuple's indices change the manifest with no fallback."""
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _SITE_SWAP_HELD_SOURCE,
        lambda _module: ("left", "right"),
        pipeline_source=_SITE_SWAP_PIPELINE_SOURCE,
    )
    sources = (module.Source(v=1), module.Source(v=2))
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container((left.read, right.read))),
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    manifests = list[dict[str, str]]()
    for sites, expected in ((before_sites, expected_before), (after_sites, expected_after)):
        for held, (default, wrapped) in zip((left, right), sites, strict=True):
            monkeypatch.setattr(held.marker, "__defaults__", (sources[default],))
            monkeypatch.setattr(held.marker, "__wrapped__", sources[wrapped], raising=False)
        assert info["func"]() == expected
        manifests.append(
            _helper_metadata_manifest(
                info, caplog, fallbacks, "values:default:held.marker.<wrapper>.__wrapped__"
            )
        )
    assert manifests[0] != manifests[1], "Which site writes which value must reach the manifest"


_SITES_HELD_SOURCE = b"""class CFG:
    VALUE = 0

def read():
    return CFG.VALUE
"""


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize("container", [set, frozenset, tuple])
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"),
    [
        pytest.param(0, 1, "4", "5", id="two-sites-to-one"),
        pytest.param(1, 0, "5", "4", id="one-site-to-two"),
    ],
)
def test_an_owner_writing_one_value_from_more_sites_changes_the_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    """Three same-code readers each read their module's `CFG`; the middle one's `CFG` is moved
    from one holder to the other, so each holder keeps its one value and only the number of
    sites that write it changes. It rebinds which holder a reader reads (`rewired_relations`)."""
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    held_route = source_races.Route(same_stat_project, "held", "project")
    held_route.write(_SITES_HELD_SOURCE)
    readers = [held_route.load(monkeypatch) for _ in range(3)]
    configs = [readers[0].CFG, readers[2].CFG]
    monkeypatch.setattr(configs[0], "VALUE", 1)
    monkeypatch.setattr(configs[1], "VALUE", 2)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container(held.read for held in readers)),
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    manifests = list[dict[str, str]]()
    for index, expected in ((before_index, expected_before), (after_index, expected_after)):
        monkeypatch.setattr(readers[1], "CFG", configs[index])
        assert info["func"]() == expected
        manifests.append(_helper_metadata_manifest(info, caplog, 0, "values:const:held.CFG.VALUE"))
    assert held_route.path.read_bytes() == _SITES_HELD_SOURCE
    assert manifests[0] != manifests[1], "A holder's count of writing sites must reach the manifest"


_SYMMETRIC_HELD_TEMPLATE = """import typing
import order

META = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

{declarations}

def read():
    meta = {lookup}
    return {result} * (1 if meta == "left" else 2)
"""
# Each route: the declarations that give `marker` its eligible default, the expression `read`
# scales, and the default that holds value N. The alias hides `META`, so only these copies of a
# holder's value could tell the two holders apart. A walked default is the last load's object, so
# a swap moves the same two objects between the holders, except `own-module-class`: each holder
# takes the class of its own load, which only the last load's module holds by name.
_SYMMETRIC_ROUTES: dict[str, tuple[str, str, Callable[[types.ModuleType, int], object]]] = {
    "walked-function": (
        "def f1():\n    return 1\n\ndef f2():\n    return 2\n\n"
        + "def marker(value=None):\n    return value()",
        "marker()",
        lambda _held, value: getattr(sys.modules["held"], f"f{value}"),
    ),
    "walked-class": (
        "class K1:\n    V = 1\n\nclass K2:\n    V = 2\n\n"
        + "def marker(value=None):\n    return value.V",
        "marker()",
        lambda _held, value: getattr(sys.modules["held"], f"K{value}"),
    ),
    "own-module-class": (
        "class K1:\n    V = 1\n\nclass K2:\n    V = 2\n\n"
        + "def marker(value=None):\n    return value.V",
        "marker()",
        lambda held, value: getattr(held, f"K{value}"),
    ),
    "metadata-naming-the-holder": (
        "def marker(value=0):\n    return value\n\n"
        + "def named() -> typing.Annotated[int, marker]:\n    return 0",
        "(marker() + named())",
        lambda _held, value: value,
    ),
}

_SOURCELESS_HELD_SOURCE = f"""import typing
import order

META = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

CFG = type("CFG", (), {{"VALUE": 0}})

def read():
    meta = {_ALIAS_LOOKUP}
    return CFG.VALUE * (1 if meta == "left" else 2)
"""


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_holders_whose_code_digest_holds_their_value_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """`CFG` has no source, so its node's key and code digest hash the `VALUE` it holds: the
    value-blind graph masks both, keeping the holders symmetric."""
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _SOURCELESS_HELD_SOURCE,
        lambda _module: ("left", "right"),
        pipeline_source=_PIPELINE_SOURCE,
    )
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container((left.read, right.read))),
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    fallbacks = 0 if container is tuple else 1
    manifests = list[dict[str, str]]()
    for values, expected in ((before_values, expected_before), (after_values, expected_after)):
        monkeypatch.setattr(left.CFG, "VALUE", values[0])
        monkeypatch.setattr(right.CFG, "VALUE", values[1])
        assert info["func"]() == expected
        manifests.append(
            _helper_metadata_manifest(info, caplog, fallbacks, "values:const:held.CFG.VALUE")
        )
    assert manifests[0] != manifests[1], "Holders with no source must keep their value pairing"


@pytest.mark.parametrize("route", list(_SYMMETRIC_ROUTES))
@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_holders_symmetric_but_for_their_values_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    route: str,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """A holder's value can also reach the relation graph as a walked function or class, or as
    metadata naming the holder. Masking each copy keeps the holders symmetric, so set and
    frozenset holders take the fallback."""
    declarations, result, default = _SYMMETRIC_ROUTES[route]
    source = _SYMMETRIC_HELD_TEMPLATE.format(
        declarations=declarations, lookup=_ALIAS_LOOKUP, result=result
    )
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        source,
        lambda _module: ("left", "right"),
        pipeline_source=_PIPELINE_SOURCE,
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0 if container is tuple else 1,
        default=default,
    )


_ENTRY_HELD_SOURCE = f"""import typing
import order

META = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

def marker(value=0):
    return value

def read():
    meta = {_ALIAS_LOOKUP}
    return 1 if meta == "left" else 2
""".encode()
_PAIRS_PIPELINE_SOURCE = (
    _PIPELINE_SOURCE
    + b"""
def _helper_pairs(pairs):
    items = pairs.items() if type(pairs) is dict else pairs
    return sum(key() * value() for key, value in items)
"""
)
_ENTRY_SWAPS = [
    pytest.param(dict, (1, 2), (2, 1), "5", "4", id="dict-forward"),
    pytest.param(dict, (2, 1), (1, 2), "4", "5", id="dict-reverse"),
    pytest.param(tuple, (1, 2), (2, 1), "5", "4", id="tuple-control-forward"),
    pytest.param(tuple, (2, 1), (1, 2), "4", "5", id="tuple-control-reverse"),
]


@pytest.mark.parametrize(_SWAP_NAMES, _ENTRY_SWAPS)
def test_entries_under_one_key_text_keep_their_value_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[tuple[object, object]]], object],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """Two `read` keys of equal text map to the holders: each entry's value text copies its
    holder's default, so the masked entry must keep the holders symmetric and a dict takes the
    fallback."""
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _ENTRY_HELD_SOURCE.decode(),
        lambda _module: ("left", "right"),
        pipeline_source=_PAIRS_PIPELINE_SOURCE,
    )
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_pairs,
            container(((left.read, left.marker), (right.read, right.marker))),
        ),
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    fallbacks = 0 if container is tuple else 1
    _helper_set_markers(left, right, before_values, monkeypatch)
    assert info["func"]() == expected_before
    before = _helper_metadata_manifest(info, caplog, fallbacks)
    _helper_set_markers(left, right, after_values, monkeypatch)
    assert info["func"]() == expected_after
    after = _helper_metadata_manifest(info, caplog, fallbacks)
    assert before != after, "Entries under one key text must keep their value pairing"


_KEYED_HELD_SOURCE = f"""import typing
import order

META = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]

def hinted() -> Alias:
    return 0

def marker(value=0):
    return value

def read():
    meta = {_ALIAS_LOOKUP}
    return marker() * (1 if meta == "left" else 2)
"""
_KEYED_PIPELINE_SOURCE = (
    _PIPELINE_SOURCE
    + b"""
def _helper_keyed(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(key * reader() for key, reader in items)
"""
)
_KEYED_SWAPS = [
    pytest.param(dict, (1, 2), (2, 1), "9", "6", id="dict-forward"),
    pytest.param(dict, (2, 1), (1, 2), "6", "9", id="dict-reverse"),
    pytest.param(tuple, (1, 2), (2, 1), "9", "6", id="tuple-control-forward"),
    pytest.param(tuple, (2, 1), (1, 2), "6", "9", id="tuple-control-reverse"),
]


@pytest.mark.parametrize(_SWAP_NAMES, _KEYED_SWAPS)
def test_dict_keys_that_copy_a_holder_value_still_take_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[tuple[int, Callable[[], int]]]], object],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """Each `read` is keyed by its holder's value, so the key text is a copy of that value:
    the walk path's `k:`/`kk:` text must be masked too, or it alone breaks the symmetry the
    fallback needs."""
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _KEYED_HELD_SOURCE,
        lambda _module: ("left", "right"),
        pipeline_source=_KEYED_PIPELINE_SOURCE,
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    fallbacks = 0 if container is tuple else 1
    manifests = list[dict[str, str]]()
    for values, expected in ((before_values, expected_before), (after_values, expected_after)):
        _helper_set_markers(left, right, values, monkeypatch)
        entries = container(((values[0], left.read), (values[1], right.read)))
        monkeypatch.setattr(module, "_BOUND", functools.partial(module._helper_keyed, entries))
        assert info["func"]() == expected
        manifests.append(_helper_metadata_manifest(info, caplog, fallbacks))
    assert manifests[0] != manifests[1], "Readers keyed by their holders' values keep their pairing"


def test_metadata_naming_a_function_without_readable_source_adds_no_ordinary_entry(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`ghost` is compiled under a project path with no file, so its source cannot be read: a
    metadata read of it writes no `unreadable-source:` entry."""
    gone = types.ModuleType("gone_module")
    gone.__file__ = str(same_stat_project / "gone_module.py")
    exec(compile("def ghost():\n    return 1\n", gone.__file__, "exec"), gone.__dict__)  # noqa: S102
    monkeypatch.setitem(sys.modules, "gone_module", gone)
    source = _METADATA_HELD_TEMPLATE.format(
        future="",
        declaration="import gone_module\n\n"
        + "def hinted() -> typing.Annotated[int, META, gone_module.ghost]:\n    return 0",
        lookup=_HINT_LOOKUP,
        test=_METADATA_KINDS["text"],
    )
    module, left, right = _helper_metadata_holders(
        same_stat_project, monkeypatch, source, lambda _module: ("left", "right")
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (set, (1, 2), (2, 1), "5", "4"),
        fallbacks=0,
    )


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_opaque_metadata_takes_a_per_object_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    first, second = random.Random(1), random.Random(2)
    word = first.getstate()[1][1]
    assert second.getstate()[1][1] != word
    _, declaration, lookup = _METADATA_ROUTES["hint"]
    source = _METADATA_HELD_TEMPLATE.format(
        future="", declaration=declaration, lookup=lookup, test=f"meta.getstate()[1][1] == {word}"
    )
    module, left, right = _helper_metadata_holders(
        same_stat_project, monkeypatch, source, lambda _module: (first, second)
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0 if container is tuple else 1,
    )


_ENUM_HELD_SOURCE = """import enum
import order

class Mode(enum.Enum):
    A = order.METAS.pop(0)

class Holder:
    MODE = Mode.A

def marker(value=0):
    return value

def read():
    return marker() * (1 if Holder.MODE.value.getstate()[1][1] == {word} else 2)
"""


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_opaque_enum_value_takes_a_per_object_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    first, second = random.Random(1), random.Random(2)
    word = first.getstate()[1][1]
    assert second.getstate()[1][1] != word
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _ENUM_HELD_SOURCE.format(word=word),
        lambda _module: (first, second),
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0 if container is tuple else 1,
    )


@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_metadata_only_class_too_deep_to_identify_takes_a_per_object_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    _, declaration, lookup = _METADATA_ROUTES["hint"]
    source = _METADATA_HELD_TEMPLATE.format(
        future="", declaration=declaration, lookup=lookup, test='meta.TAG == "left"'
    )
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        source,
        lambda module: (module.make_deep("left"), module.make_deep("right")),
        pipeline_source=_DEEP_PIPELINE_SOURCE,
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0 if container is tuple else 1,
    )


def test_readable_library_metadata_keeps_an_eligible_manifest_stable(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    order_route = source_races.Route(same_stat_project, "order", "project")
    order_route.write(_READABLE_ORDER_SOURCE)
    source_races.Route(same_stat_project, "held", "project").write(_READABLE_HELD_SOURCE)
    source_races.Route(same_stat_project, "pipeline", "project").write(_READABLE_PIPELINE_SOURCE)
    order_route.load(monkeypatch)
    held_route = source_races.Route(same_stat_project, "held", "project")
    left, right = held_route.load(monkeypatch), held_route.load(monkeypatch)
    module = source_races.Route(same_stat_project, "pipeline", "project").load(monkeypatch)
    _helper_set_markers(left, right, (1, 2), monkeypatch)
    monkeypatch.setattr(
        module, "_BOUND", functools.partial(module._helper_collect, {left.read, right.read})
    )
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    assert info["func"]() == "3"
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    first = _helper_metadata_manifest(info, caplog, fallbacks=0)
    assert _helper_metadata_manifest(info, caplog, fallbacks=0) == first

    manifests = list[bytes]()
    tests_path = str(pathlib.Path(source_races.__file__).resolve().parents[2])
    for seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-c", _READABLE_PROCESS_MANIFEST, str(same_stat_project)],
            cwd=same_stat_project,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join((tests_path, *sys.path)),
                "PYTHONHASHSEED": seed,
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr.decode()
        assert _FALLBACK not in result.stderr.decode()
        manifests.append(result.stdout)
    assert manifests[0] == manifests[1], (
        "Readable library metadata must keep complete manifest bytes across processes"
    )


_CALLABLE_PIPELINE_SOURCE = (
    _PIPELINE_SOURCE
    + b"""
import dataclasses
from pivot import loaders

@dataclasses.dataclass(frozen=True)
class CallLoader(loaders.Text):
    tag: str = "x"

    def __call__(self):
        return self.tag
"""
)
_CALLABLE_HELD_TEMPLATE = """import typing
import order
import pipeline

META = order.METAS.pop(0)

def hinted() -> typing.Annotated[int, META]:
    return 0

def marker(value=0):
    return value

def read():
    meta = typing.get_type_hints(hinted, include_extras=True)["return"].__metadata__[0]
    return marker() * (1 if {test} else 2)
"""
# Whether walked code names the loader's class, which walks its `__call__`, or only the metadata
# holds an instance of it.
_CALLABLE_TESTS = {
    "walked-class": 'isinstance(meta, pipeline.CallLoader) and meta.tag == "left"',
    "metadata-only": 'meta.tag == "left"',
}
_CALLABLE_PROCESS_MANIFEST = """import functools
import json
import pathlib
import sys

import pytest
from tests.fingerprint import source_races

from pivot import api


root = pathlib.Path(sys.argv[1])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    module = source_races.Route(root, "pipeline", "project").load(patch)
    order = source_races.Route(root, "order", "project").load(patch)
    patch.setattr(order, "METAS", [module.CallLoader("left"), module.CallLoader("right")])
    held_route = source_races.Route(root, "held", "project")
    left, right = held_route.load(patch), held_route.load(patch)
    patch.setattr(left.marker, "__defaults__", (1,))
    patch.setattr(right.marker, "__defaults__", (2,))
    bound = functools.partial(module._helper_collect, {left.read, right.read})
    patch.setattr(module, "_BOUND", bound)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "5"
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert "values:default:held.marker.value" in manifest, manifest
    print(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
"""


@pytest.mark.parametrize("reach", list(_CALLABLE_TESTS))
@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_callable_loader_metadata_keeps_its_pairing_without_a_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    reach: str,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """The holders' metadata holds `CallLoader` instances whose readable `tag` field tells them
    apart, whether walked code names the loader's class or only the metadata holds it: the swap
    changes the manifest with no fallback."""
    module, left, right = _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _CALLABLE_HELD_TEMPLATE.format(test=_CALLABLE_TESTS[reach]),
        lambda module: (module.CallLoader("left"), module.CallLoader("right")),
        pipeline_source=_CALLABLE_PIPELINE_SOURCE,
    )
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    _helper_assert_metadata_swap(
        module,
        left,
        right,
        monkeypatch,
        caplog,
        (container, before_values, after_values, expected_before, expected_after),
        fallbacks=0,
    )


def test_walked_callable_loader_metadata_keeps_manifest_bytes_across_processes(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _helper_metadata_holders(
        same_stat_project,
        monkeypatch,
        _CALLABLE_HELD_TEMPLATE.format(test=_CALLABLE_TESTS["walked-class"]),
        lambda module: (module.CallLoader("left"), module.CallLoader("right")),
        pipeline_source=_CALLABLE_PIPELINE_SOURCE,
    )
    manifests = list[bytes]()
    tests_path = str(pathlib.Path(source_races.__file__).resolve().parents[2])
    for seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-c", _CALLABLE_PROCESS_MANIFEST, str(same_stat_project)],
            cwd=same_stat_project,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join((tests_path, *sys.path)),
                "PYTHONHASHSEED": seed,
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr.decode()
        assert _FALLBACK not in result.stderr.decode()
        manifests.append(result.stdout)
    assert manifests[0] == manifests[1], (
        "A callable loader whose class the walk reads must keep complete manifest bytes"
    )
