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

from pivot import api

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
    "cycle": "meta[0] == 1",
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
_READABLE_ORDER_SOURCE = b"METAS = [1, 2]\n"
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
    left: list[object] = [1]
    right: list[object] = [2]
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
    value_key: str = _VALUE_KEY,
) -> dict[str, str]:
    """The fresh manifest, after checking that a cache-enabled fingerprint gives the same one and
    that each fingerprint warned of the fallback `fallbacks` times."""
    _helper_fallback_count(caplog)
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == fallbacks
    cached = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert _helper_fallback_count(caplog) == fallbacks
    assert cached == fresh, "A cache-enabled fingerprint must equal the fresh one"
    assert not any(key.startswith("unreadable-source:") for key in fresh)
    assert value_key in fresh, "Both holders must have eligible observations"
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
        fallbacks=1,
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
        fallbacks=1,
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
        fallbacks=1,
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
        fallbacks=1,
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


@pytest.mark.parametrize(
    ("reach", "fallbacks"),
    [
        pytest.param("walked-class", 0, id="walked-class"),
        pytest.param("metadata-only", 1, id="metadata-only"),
    ],
)
@pytest.mark.parametrize(_SWAP_NAMES, _SWAPS)
def test_callable_loader_metadata_falls_back_only_when_its_class_is_not_walked(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    reach: str,
    fallbacks: int,
    container: Callable[[Iterable[Callable[[], int]]], Iterable[Callable[[], int]]],
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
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
        fallbacks=fallbacks,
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
