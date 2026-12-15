from __future__ import annotations

import functools
import json
import logging
import os
import pathlib
import subprocess
import sys
from typing import TYPE_CHECKING, cast, final, override

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint
from pivot.storage import state as state_mod

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterable

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_DIRECTIONS = [
    pytest.param((1, 2), (2, 1), "1:2", "2:1", id="forward"),
    pytest.param((2, 1), (1, 2), "2:1", "1:2", id="reverse"),
]
_CONTAINERS = [
    pytest.param(frozenset, id="frozenset"),
    pytest.param(tuple, id="tuple-control"),
]
_VALUE_KEY = "values:default:held.impl.value"

_SEPARATE_TOKENS = """class Token:
    pass
A = Token
class Token:
    pass
B = Token
"""
_SAME_DEFINITION_TOKENS = """def _helper_make_token():
    class Token:
        pass
    return Token

A = _helper_make_token()
B = _helper_make_token()
"""
_DISTINCT_TOKENS = """class Token:
    pass
A = Token
class OtherToken:
    pass
B = OtherToken
"""
_DISPATCH_SOURCE = """import functools
from pivot import Pipeline, stage

{definitions}
def impl(self, item, value=0):
    return value
FIRST = impl
def impl(self, item, value=0):
    return value
SECOND = impl
FIRST.__defaults__ = ({first},)
SECOND.__defaults__ = ({second},)

class Router:
    @functools.singledispatchmethod
    def run(self, item):
        return 0

Router.run.register(A, FIRST)
Router.run.register(B, SECOND)

@stage
def result() -> str:
    return str(Router().run(A())) + ":" + str(Router().run(B()))

with Pipeline("probe") as pipeline:
    result()
"""

_ENUM_SOURCE = """import enum

class Kind(enum.Enum):
    PICK = "pick"

class Holder:
    PICK = Kind.PICK

def impl(value=0):
    return {member}, value
"""
_ENUM_PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

A = None
B = None
_BOUND = None

def _helper_collect(readers):
    return dict(reader() for reader in readers)

@stage
def result() -> str:
    values = _BOUND()
    return str(values[A.PICK]) + ":" + str(values[B.PICK])

with Pipeline("probe") as pipeline:
    result()
"""

# Each module copy builds its classes in a factory: a class `sys.modules` still names would keep
# a bare key inside a value and its copy a suffixed one, which would tell the two readers apart.
_LOADER_DECLARING_OWNER_SOURCE = b"""from pivot import loaders

def impl(value=0):
    return value

def _helper_make_reader():
    class Owner:
        OFFSET = 0

    class Reader(Owner, loaders.Reader[int]):
        def load(self, path):
            return self.OFFSET + impl()

    return Owner, Reader()

OWNER, READER = _helper_make_reader()
"""
_SLOT_DECLARING_CLASS_SOURCE = b"""from pivot import loaders

def impl(value=0):
    return value

def _helper_make_reader():
    class Owner:
        __slots__ = ("operation",)

    class Reader(Owner, loaders.Reader[int]):
        def load(self, path):
            return self.operation()

    reader = Reader()
    reader.operation = impl
    return Owner, reader

OWNER, READER = _helper_make_reader()
"""
_READER_PIPELINE_SOURCE = b"""import pathlib
from pivot import Pipeline, stage

A = None
B = None
_BOUND = None

def _helper_value(readers, owner):
    return next(
        reader.load(pathlib.Path("unused")) for reader in readers if isinstance(reader, owner)
    )

@stage
def result() -> str:
    return str(_BOUND(A)) + ":" + str(_BOUND(B))

with Pipeline("probe") as pipeline:
    result()
"""

_FALLBACK = "Using non-deterministic fallback"


@final
class _WarningRecords(logging.Handler):
    """The messages `pivot.fingerprint` warns while it is attached."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages = list[str]()

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _helper_manifest(
    info: api.RegistryStageInfo, expected_output: str, value_key: str
) -> dict[str, str]:
    assert info["func"]() == expected_output
    logger = logging.getLogger("pivot.fingerprint")
    records = _WarningRecords()
    level = logger.level
    logger.addHandler(records)
    logger.setLevel(logging.WARNING)
    try:
        fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
        cached = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    finally:
        logger.removeHandler(records)
        logger.setLevel(level)
    assert cached == fresh, "Cache-enabled and fresh calls must return the same complete manifest"
    assert value_key in fresh, "Both holders of the shared default key must be observed"
    assert not any(key.startswith("unreadable-source:") for key in fresh)
    assert not any(_FALLBACK in message for message in records.messages), (
        "Readable identities, slots included, must not take the per-object fallback"
    )
    return fresh


def _helper_held_pair(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: bytes
) -> tuple[source_races.Route, tuple[types.ModuleType, types.ModuleType]]:
    route = source_races.Route(root, "held", "project")
    route.write(source)
    return route, (route.load(monkeypatch), route.load(monkeypatch))


def _helper_defaults(
    modules: tuple[types.ModuleType, types.ModuleType],
    values: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module, value in zip(modules, values, strict=True):
        monkeypatch.setattr(module.impl, "__defaults__", (value,))


@pytest.mark.parametrize(
    ("definitions", "before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param(_SEPARATE_TOKENS, (2, 1), (1, 2), "2:1", "1:2", id="separate-reverse"),
        pytest.param(
            _SAME_DEFINITION_TOKENS, (1, 2), (2, 1), "1:2", "2:1", id="same-definition-forward"
        ),
        pytest.param(
            _SAME_DEFINITION_TOKENS, (2, 1), (1, 2), "2:1", "1:2", id="same-definition-reverse"
        ),
        pytest.param(
            _DISTINCT_TOKENS, (2, 1), (1, 2), "2:1", "1:2", id="distinct-type-control-reverse"
        ),
    ],
)
def test_dispatch_type_identity_preserves_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    definitions: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    source = _DISPATCH_SOURCE.format(
        definitions=definitions, first=before_values[0], second=before_values[1]
    ).encode()
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(source)
    module = route.load(monkeypatch)
    assert module.A is not module.B
    assert module.FIRST is not module.SECOND
    info = cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    before = _helper_manifest(info, expected_before, "values:default:pipeline.impl.value")

    monkeypatch.setattr(module.FIRST, "__defaults__", (after_values[0],))
    monkeypatch.setattr(module.SECOND, "__defaults__", (after_values[1],))
    after = _helper_manifest(info, expected_after, "values:default:pipeline.impl.value")
    assert route.path.read_bytes() == source, "Only scalar defaults may change"
    assert before != after, "Dispatch type identities must keep their implementation/value pairing"


@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize(
    "member",
    [
        pytest.param("Kind.PICK", id="enum-class-read"),
        pytest.param("Holder.PICK", id="enum-member-held-by-another-class"),
    ],
)
@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"), _DIRECTIONS
)
def test_same_named_enum_class_identity_preserves_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: Callable[[Iterable[object]], Iterable[object]],
    member: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    held_source = _ENUM_SOURCE.format(member=member).encode()
    held_route, modules = _helper_held_pair(same_stat_project, monkeypatch, held_source)
    assert modules[0].Kind is not modules[1].Kind
    assert modules[0].impl is not modules[1].impl
    _helper_defaults(modules, before_values, monkeypatch)
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _ENUM_PIPELINE_SOURCE
    )
    monkeypatch.setattr(module, "A", modules[0].Kind)
    monkeypatch.setattr(module, "B", modules[1].Kind)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container(held.impl for held in modules)),
    )
    before = _helper_manifest(info, expected_before, _VALUE_KEY)

    _helper_defaults(modules, after_values, monkeypatch)
    after = _helper_manifest(info, expected_after, _VALUE_KEY)
    assert held_route.path.read_bytes() == held_source, "Only scalar defaults may change"
    assert route.path.read_bytes() == _ENUM_PIPELINE_SOURCE
    assert before != after, "Enum member class identity must keep its helper/value pairing"


@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize(
    "held_source",
    [
        pytest.param(_LOADER_DECLARING_OWNER_SOURCE, id="loader-declaring-owner"),
        pytest.param(_SLOT_DECLARING_CLASS_SOURCE, id="slot-declaring-class"),
    ],
)
@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"), _DIRECTIONS
)
def test_declaring_class_identity_preserves_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: Callable[[Iterable[object]], Iterable[object]],
    held_source: bytes,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    held_route, modules = _helper_held_pair(same_stat_project, monkeypatch, held_source)
    assert modules[0].OWNER is not modules[1].OWNER
    assert type(modules[0].READER) is not type(modules[1].READER)
    assert modules[0].impl is not modules[1].impl
    _helper_defaults(modules, before_values, monkeypatch)
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _READER_PIPELINE_SOURCE
    )
    monkeypatch.setattr(module, "A", modules[0].OWNER)
    monkeypatch.setattr(module, "B", modules[1].OWNER)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_value, container(held.READER for held in modules)),
    )
    before = _helper_manifest(info, expected_before, _VALUE_KEY)

    _helper_defaults(modules, after_values, monkeypatch)
    after = _helper_manifest(info, expected_after, _VALUE_KEY)
    assert held_route.path.read_bytes() == held_source, "Only scalar defaults may change"
    assert route.path.read_bytes() == _READER_PIPELINE_SOURCE
    assert before != after, "A declaring class identity must keep its helper/value pairing"


_IDENTITY_DIRECTIONS = [
    pytest.param(0, 1, "a:1:2", "b:1:2", id="first-to-second"),
    pytest.param(1, 0, "b:1:2", "a:1:2", id="second-to-first"),
]
_FIXED_VALUE_KEY = "values:default:pipeline.impl.value"
_FIXED_STAGE_PREFIX = """import enum
import functools
import pathlib
import types
from pivot import Pipeline, loaders, stage

def impl(value=0):
    return value
FIRST = impl
def impl(value=0):
    return value
SECOND = impl
FIRST.__defaults__ = (1,)
SECOND.__defaults__ = (2,)

"""
_TOKEN_ANCHORS = """def _helper_make_token():
    class Token:
        pass
    return Token

A = _helper_make_token()
B = _helper_make_token()

"""
_IDENTIFY_REFERENCE = """def _helper_identify(value):
    if value is A:
        return "a"
    if value is B:
        return "b"
    raise ValueError("Expected one of the two anchored objects")

"""
_FIXED_STAGE_SUFFIX = """
@stage
def result() -> str:
    return _helper_result() + ":" + str(FIRST()) + ":" + str(SECOND())

with Pipeline("probe") as pipeline:
    result()
"""
_ENUM_VALUE_BODY = """PAYLOAD = types.SimpleNamespace(ref=A)

class Mode(enum.Enum):
    PICK = PAYLOAD

def _helper_result():
    return _helper_identify(Mode.PICK.value.ref)
"""
_LOADER_OWNER_ANCHORS = """def _helper_make_owner():
    class Owner:
        X = 0
    return Owner

A = _helper_make_owner()
B = _helper_make_owner()

"""
_LOADER_OWNER_BODY = """class Reader(A, loaders.Reader[int]):
    def load(self, path):
        return self.X

READER = Reader()

def _helper_read(reader):
    value = reader.load(pathlib.Path("unused"))
    if value != 0:
        raise ValueError("The loader value must stay unchanged")
    if isinstance(reader, A):
        return "a"
    if isinstance(reader, B):
        return "b"
    raise ValueError("Expected a reader of one anchored owner")

_BOUND = functools.partial(_helper_read, READER)

def _helper_result():
    return _BOUND()
"""
_SLOT_CLASS_ANCHORS = """def _helper_load(self, path):
    return self.payload

def _helper_make_reader():
    class Reader(loaders.Reader[int]):
        __slots__ = ("payload",)
        load = _helper_load
    return Reader

A = _helper_make_reader()
B = _helper_make_reader()

"""
_SLOT_CLASS_BODY = """READER = A()
READER.payload = 7

def _helper_read(reader):
    value = reader.load(pathlib.Path("unused"))
    if value != 7:
        raise ValueError("The scalar slot value must stay unchanged")
    return _helper_identify(type(reader))

_BOUND = functools.partial(_helper_read, READER)

def _helper_result():
    return _BOUND()
"""
_DICT_CLASS_ANCHORS = """def _helper_make_dict():
    class Token(dict):
        pass
    return Token

A = _helper_make_dict()
B = _helper_make_dict()

"""
_NATIVE_GLOBAL_BODY = """def _helper_bind(call):
    return call

BOUND = A.fromkeys

def _helper_result():
    return _helper_identify(type(BOUND(("key",))))
"""
_NATIVE_FORM_BODY = """def _helper_invoke(call):
    return call(("key",))

def _helper_bind(call):
    return functools.partial(_helper_invoke, call)

BOUND = _helper_bind(A.fromkeys)

def _helper_result():
    return _helper_identify(type(BOUND()))
"""
_CLASS_IDENTITY_BODY = """def _helper_make_holder():
    class Holder:
        choice = (A,)
    return Holder

HELD = _helper_make_holder()

def _helper_choice(cls):
    return _helper_identify(cls.choice[0])

_BOUND = functools.partial(_helper_choice, HELD)

def _helper_result():
    return _BOUND()
"""
_QUIET_MODEL_BODY = """import pydantic

class Base(pydantic.BaseModel):
    _token: object = pydantic.PrivateAttr(default=A)

MODEL = pydantic.create_model("Model", __base__=Base)
PRIVATE = MODEL.__private_attributes__["_token"]

def _helper_choice(model):
    return _helper_identify(model()._token)

_BOUND = functools.partial(_helper_choice, MODEL)

def _helper_result():
    return _BOUND()
"""
_ENUM_KIND_SOURCE = b"""import enum

class Mode(enum.Enum):
    PICK = 1
"""
_ENUM_CLASS_PICK_SOURCE = b"""class Holder:
    PICK = None
    TAG = 0

def impl():
    return Holder.PICK, Holder.TAG
"""
_ENUM_INSTANCE_PICK_SOURCE = b"""class Holder:
    PICK = None
    TAG = 0

    def read(self):
        return self.PICK, self.TAG

def impl():
    return Holder().read()
"""
_MODULE_IDENTITY_SOURCE = b"""import functools
from pivot import Pipeline, stage

A = None
B = None
_BOUND = None

def _helper_identity(candidate):
    if candidate is A:
        return "a"
    if candidate is B:
        return "b"
    raise ValueError("Expected one of the two anchored modules")

@stage
def result() -> str:
    return _BOUND() + ":" + str(A.VALUE) + ":" + str(B.VALUE)

with Pipeline("probe") as pipeline:
    result()
"""
_LOADER_DISPATCH_SOURCE = """import functools
import pathlib
from pivot import Pipeline, loaders, stage

def _helper_make_token():
    class Token:
        pass
    return Token

A = _helper_make_token()
B = _helper_make_token()

def impl(self, item, value=0):
    return value
FIRST = impl
def impl(self, item, value=0):
    return value
SECOND = impl
FIRST.__defaults__ = ({first},)
SECOND.__defaults__ = ({second},)

def _helper_dispatch(router):
    return str(router.run(A())) + ":" + str(router.run(B()))

class Router(loaders.Reader[str]):
    @functools.singledispatchmethod
    def run(self, item):
        return 0

    def load(self, path):
        return {dispatch}

Router.run.register(A, FIRST)
Router.run.register(B, SECOND)

def _helper_read(reader):
    return reader.load(pathlib.Path("unused"))

_BOUND = functools.partial(_helper_read, Router())

@stage
def result() -> str:
    return _BOUND()

with Pipeline("probe") as pipeline:
    result()
"""


def _helper_identity_source(body: str, anchors: str = _TOKEN_ANCHORS) -> bytes:
    return (
        _FIXED_STAGE_PREFIX + anchors + _IDENTIFY_REFERENCE + body + _FIXED_STAGE_SUFFIX
    ).encode()


def _helper_load_identity_stage(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: bytes
) -> tuple[source_races.Route, types.ModuleType, api.RegistryStageInfo]:
    route = source_races.Route(root, "pipeline", "project")
    route.write(source)
    module = route.load(monkeypatch)
    return route, module, cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))


@pytest.mark.parametrize(
    "dispatch",
    [
        pytest.param('str(self.run(A())) + ":" + str(self.run(B()))', id="static-loader-members"),
        pytest.param("_helper_dispatch(self)", id="dynamic-loader-members"),
    ],
)
@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"), _DIRECTIONS
)
def test_loader_dispatch_registration_identity_preserves_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    dispatch: str,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    source = _LOADER_DISPATCH_SOURCE.format(
        first=before_values[0], second=before_values[1], dispatch=dispatch
    ).encode()
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(module.FIRST, "__defaults__", (after_values[0],))
    monkeypatch.setattr(module.SECOND, "__defaults__", (after_values[1],))
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "A loader registration must keep its implementation/type pairing"


@pytest.mark.parametrize(
    "held_source",
    [
        pytest.param(_ENUM_CLASS_PICK_SOURCE, id="class-attribute-fast-path"),
        pytest.param(_ENUM_INSTANCE_PICK_SOURCE, id="instance-attribute-fast-path"),
    ],
)
@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"), _DIRECTIONS
)
def test_fast_enum_member_observations_preserve_their_class_identity(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    held_source: bytes,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    kind_route = source_races.Route(same_stat_project, "kind", "project")
    kind_route.write(_ENUM_KIND_SOURCE)
    kinds = (kind_route.load(monkeypatch), kind_route.load(monkeypatch))
    held_route, holders = _helper_held_pair(same_stat_project, monkeypatch, held_source)
    for index, holder in enumerate(holders):
        monkeypatch.setattr(holder.Holder, "TAG", index + 1)
        monkeypatch.setattr(holder.Holder, "PICK", kinds[before_values[index] - 1].Mode.PICK)
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _ENUM_PIPELINE_SOURCE
    )
    monkeypatch.setattr(module, "A", kinds[0].Mode)
    monkeypatch.setattr(module, "B", kinds[1].Mode)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, frozenset(holder.impl for holder in holders)),
    )
    before = _helper_manifest(info, expected_before, "values:const:held.Holder.TAG")

    for index, holder in enumerate(holders):
        monkeypatch.setattr(holder.Holder, "PICK", kinds[after_values[index] - 1].Mode.PICK)
    after = _helper_manifest(info, expected_after, "values:const:held.Holder.TAG")
    assert kind_route.path.read_bytes() == _ENUM_KIND_SOURCE
    assert held_route.path.read_bytes() == held_source
    assert route.path.read_bytes() == _ENUM_PIPELINE_SOURCE
    assert before != after, "The enum observation must retain the actual member class"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_fast_enum_value_form_preserves_reached_identity_references(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(_ENUM_VALUE_BODY)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    anchors = (module.A, module.B)
    assert anchors[0] is not anchors[1]
    monkeypatch.setattr(module.PAYLOAD, "ref", anchors[before_index])
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(module.PAYLOAD, "ref", anchors[after_index])
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "References inside an enum value must retain their reached identities"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_loader_declaring_owner_identity_survives_an_equal_layout_base_switch(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(_LOADER_OWNER_BODY, _LOADER_OWNER_ANCHORS)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    owners = (module.A, module.B)
    assert owners[0] is not owners[1]
    original_bases = module.Reader.__bases__
    reader_base = original_bases[1]
    try:
        module.Reader.__bases__ = (owners[before_index], reader_base)
        before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

        module.Reader.__bases__ = (owners[after_index], reader_base)
        after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
        assert route.path.read_bytes() == source
        assert before != after, "The reached loader member must retain its actual declaring owner"
    finally:
        module.Reader.__bases__ = original_bases


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_scalar_slot_declaring_class_identity_survives_an_equal_layout_class_switch(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(_SLOT_CLASS_BODY, _SLOT_CLASS_ANCHORS)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    classes = (module.A, module.B)
    assert classes[0] is not classes[1]
    monkeypatch.setattr(module.READER, "__class__", classes[before_index])
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(module.READER, "__class__", classes[after_index])
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "A scalar slot must retain its reached declaring-class identity"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_held_user_module_identity_joins_its_namespace_value_holders(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    cfg_source = b"VALUE = 0\n"
    cfg_route = source_races.Route(same_stat_project, "cfg", "project")
    cfg_route.write(cfg_source)
    configs = (cfg_route.load(monkeypatch), cfg_route.load(monkeypatch))
    assert configs[0] is not configs[1]
    for index, config in enumerate(configs):
        monkeypatch.setattr(config, "VALUE", index + 1)
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _MODULE_IDENTITY_SOURCE
    )
    monkeypatch.setattr(module, "A", configs[0])
    monkeypatch.setattr(module, "B", configs[1])
    monkeypatch.setattr(
        module, "_BOUND", functools.partial(module._helper_identity, configs[before_index])
    )
    before = _helper_manifest(info, expected_before, "values:const:cfg.VALUE")

    monkeypatch.setattr(
        module, "_BOUND", functools.partial(module._helper_identity, configs[after_index])
    )
    after = _helper_manifest(info, expected_after, "values:const:cfg.VALUE")
    assert cfg_route.path.read_bytes() == cfg_source
    assert route.path.read_bytes() == _MODULE_IDENTITY_SOURCE
    assert before != after, "A held user module must join the identity of its namespace holders"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_NATIVE_GLOBAL_BODY, id="global-external-binding"),
        pytest.param(_NATIVE_FORM_BODY, id="callable-in-partial-arguments"),
    ],
)
@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_native_callable_retains_its_reached_user_class_receiver(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(body, _DICT_CLASS_ANCHORS)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    classes = (module.A, module.B)
    assert classes[0] is not classes[1]
    monkeypatch.setattr(module, "BOUND", module._helper_bind(classes[before_index].fromkeys))
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(module, "BOUND", module._helper_bind(classes[after_index].fromkeys))
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "A library callable must retain its independently reached user receiver"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_class_identity_metadata_preserves_reached_namespace_references(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(_CLASS_IDENTITY_BODY)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    anchors = (module.A, module.B)
    assert anchors[0] is not anchors[1]
    monkeypatch.setattr(module.HELD, "choice", (anchors[before_index],))
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(module.HELD, "choice", (anchors[after_index],))
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "A class identity's namespace metadata must retain reached references"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_quiet_generated_model_metadata_preserves_reached_private_default_references(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(_QUIET_MODEL_BODY)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    anchors = (module.A, module.B)
    assert anchors[0] is not anchors[1]
    monkeypatch.setattr(module.PRIVATE, "default", anchors[before_index])
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(module.PRIVATE, "default", anchors[after_index])
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "Quiet model metadata must retain independently reached default classes"


_SLOT_BASE_ANCHORS = """def _helper_make_base():
    class SlotBase:
        __slots__ = ("payload",)
    return SlotBase

A = _helper_make_base()
B = _helper_make_base()

"""
_SLOT_BASE_BODY = """def _helper_make_reader(base):
    class Reader(base, loaders.Reader[int]):
        def load(self, path):
            return self.payload
    reader = Reader()
    reader.payload = 7
    return reader

READERS = (_helper_make_reader(A), _helper_make_reader(B))

def _helper_read(reader):
    value = reader.load(pathlib.Path("unused"))
    if value != 7:
        raise ValueError("The scalar slot value must stay unchanged")
    if isinstance(reader, A):
        return "a"
    if isinstance(reader, B):
        return "b"
    raise ValueError("Expected a reader of one anchored slot base")

_BOUND = functools.partial(_helper_read, READERS[0])

def _helper_result():
    return _BOUND()
"""
_TWO_MODULES_SOURCE = b"""import functools
from pivot import Pipeline, stage

A = None
B = None
_BOUND = None

def _helper_pair(pair):
    first, second = pair
    if first is A and second is B:
        return "a"
    if first is B and second is A:
        return "b"
    raise ValueError("Expected both anchored user modules")

@stage
def result() -> str:
    return _BOUND() + ":" + str(A.VALUE) + ":" + str(B.VALUE)

with Pipeline("probe") as pipeline:
    result()
"""
_CHAIN_NONE_MODULE_SOURCE = b"""from pivot import Pipeline, stage

A = None
B = None

class Holder:
    MOD = None

def _helper_read_holder():
    candidate = Holder.MOD
    if candidate is A:
        return "a"
    if candidate is B:
        return "b"
    raise ValueError("Expected one anchored user module on Holder.MOD")

@stage
def result() -> str:
    return _helper_read_holder() + ":" + str(A.VALUE) + ":" + str(B.VALUE)

with Pipeline("probe") as pipeline:
    result()
"""
_USER_MODULE_RECEIVER_SOURCE = b"""import functools
from pivot import Pipeline, stage

A = None
B = None
BOUND = None

def _helper_invoke(call):
    return str(call("VALUE"))

@stage
def result() -> str:
    return BOUND() + ":" + str(A.VALUE) + ":" + str(B.VALUE)

with Pipeline("probe") as pipeline:
    result()
"""
_BY_NAME_RECEIVER_ANCHORS = """import pivot

@pivot.fingerprint_by_name
def _helper_tag(cls):
    return cls
def _helper_make_tagged():
    class Token:
        tag = classmethod(_helper_tag)
    return Token

A = _helper_make_tagged()
B = _helper_make_tagged()

"""
_BY_NAME_RECEIVER_BODY = """def _helper_invoke(call):
    return call()

def _helper_bind(call):
    return functools.partial(_helper_invoke, call)

_BOUND = _helper_bind(A.tag)

def _helper_result():
    return _helper_identify(_BOUND())
"""
_CACHE_WRAPPER_RECEIVER_BODY = """def _helper_invoke(call):
    return call(("key",))

def _helper_bind(call):
    return functools.partial(_helper_invoke, functools.lru_cache(maxsize=4)(call))

BOUND = _helper_bind(A.fromkeys)

def _helper_result():
    return _helper_identify(type(BOUND()))
"""
_SCHEMA_FACTORY_ANCHORS = """import pydantic

def _helper_make_factory():
    def make() -> int:
        return 0
    return make

A = _helper_make_factory()
B = _helper_make_factory()

"""
_SCHEMA_FACTORY_BODY = """def _helper_make_model(factory):
    class Config(pydantic.BaseModel):
        item: int = pydantic.Field(default_factory=factory)
    return Config

MODELS = (_helper_make_model(A), _helper_make_model(B))
MODEL = MODELS[0]

def _helper_result():
    return _helper_identify(MODEL.model_fields["item"].default_factory)
"""
_SCHEMA_ORIGIN_ANCHORS = """import dataclasses
import typing
import pydantic

def _helper_make_box():
    @dataclasses.dataclass
    class Box[T]:
        item: T
    return Box

A = _helper_make_box()
B = _helper_make_box()

"""
_SCHEMA_ORIGIN_BODY = """def _helper_make_model(box_cls):
    class Config(pydantic.BaseModel):
        box: box_cls[int] | None = None
    return Config

MODELS = (_helper_make_model(A), _helper_make_model(B))
MODEL = MODELS[0]

def _helper_result():
    args = typing.get_args(MODEL.model_fields["box"].annotation)
    return _helper_identify(typing.get_origin(args[0]))
"""
_HINT_LITERAL_CALLABLE_ANCHORS = """import typing

def _helper_make_mode():
    class Mode(enum.Enum):
        PICK = 1
    return Mode

A = _helper_make_mode()
B = _helper_make_mode()

"""
_HINT_LITERAL_BODY = """def _helper_make_reader(mode_cls):
    def reader(value: typing.Literal[mode_cls.PICK]) -> str:
        return _helper_identify(type(typing.get_args(reader.__annotations__["value"])[0]))
    return reader

READERS = (_helper_make_reader(A), _helper_make_reader(B))
READER = READERS[0]

def _helper_result():
    return READER(A.PICK)
"""
_HINT_CALLABLE_BODY = """import collections.abc
import typing

def _helper_make_reader(token_cls):
    def reader(cb: collections.abc.Callable[[token_cls], int] | None = None) -> str:
        args = typing.get_args(reader.__annotations__["cb"])
        return _helper_identify(typing.get_args(args[0])[0][0])
    return reader

READERS = (_helper_make_reader(A), _helper_make_reader(B))
READER = READERS[0]

def _helper_result():
    return READER()
"""

_WARM_SECOND_PROCESS = """import json
import pathlib
import sys

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint


root = pathlib.Path(sys.argv[1])
state_dir = pathlib.Path(sys.argv[2])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    patch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
    module = source_races.Route(root, "pipeline", "project").load(patch)
    info = module.pipeline.get_stage("probe/result")
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    print(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
"""


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_slot_declaring_base_class_identity_survives_base_switch(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    """Isolate `_read_layout`'s slot-declaring base class from `loader_rows`' `cls` report."""
    source = _helper_identity_source(_SLOT_BASE_BODY, _SLOT_BASE_ANCHORS)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    assert module.A is not module.B
    assert type(module.READERS[0]) is not type(module.READERS[1])
    monkeypatch.setattr(
        module, "_BOUND", functools.partial(module._helper_read, module.READERS[before_index])
    )
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(
        module, "_BOUND", functools.partial(module._helper_read, module.READERS[after_index])
    )
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "Unanchored loader subclasses must retain slot-declaring base identity"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_two_same_named_user_modules_in_one_form_preserve_order(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    cfg_source = b"VALUE = 0\n"
    cfg_route = source_races.Route(same_stat_project, "cfg", "project")
    cfg_route.write(cfg_source)
    configs = (cfg_route.load(monkeypatch), cfg_route.load(monkeypatch))
    for index, config in enumerate(configs):
        monkeypatch.setattr(config, "VALUE", index + 1)
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _TWO_MODULES_SOURCE
    )
    monkeypatch.setattr(module, "A", configs[0])
    monkeypatch.setattr(module, "B", configs[1])
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_pair, (configs[before_index], configs[after_index])),
    )
    before = _helper_manifest(info, expected_before, "values:const:cfg.VALUE")

    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_pair, (configs[after_index], configs[before_index])),
    )
    after = _helper_manifest(info, expected_after, "values:const:cfg.VALUE")
    assert cfg_route.path.read_bytes() == cfg_source
    assert route.path.read_bytes() == _TWO_MODULES_SOURCE
    assert before != after, "Two same-named user modules in one form must keep distinct identities"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_class_attribute_user_module_preserves_namespace_identity(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    cfg_source = b"VALUE = 0\n"
    cfg_route = source_races.Route(same_stat_project, "cfg", "project")
    cfg_route.write(cfg_source)
    configs = (cfg_route.load(monkeypatch), cfg_route.load(monkeypatch))
    for index, config in enumerate(configs):
        monkeypatch.setattr(config, "VALUE", index + 1)
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _CHAIN_NONE_MODULE_SOURCE
    )
    monkeypatch.setattr(module, "A", configs[0])
    monkeypatch.setattr(module, "B", configs[1])
    monkeypatch.setattr(module.Holder, "MOD", configs[before_index])
    before = _helper_manifest(info, expected_before, "values:const:cfg.VALUE")

    monkeypatch.setattr(module.Holder, "MOD", configs[after_index])
    after = _helper_manifest(info, expected_after, "values:const:cfg.VALUE")
    assert cfg_route.path.read_bytes() == cfg_source
    assert route.path.read_bytes() == _CHAIN_NONE_MODULE_SOURCE
    assert before != after, "A user module reached with chain=None must keep namespace identity"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"),
    [
        pytest.param(0, 1, "1:1:2", "2:1:2", id="first-to-second"),
        pytest.param(1, 0, "2:1:2", "1:1:2", id="second-to-first"),
    ],
)
def test_builtin_callable_bound_to_user_module_preserves_namespace_identity(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    cfg_source = b"VALUE = 0\n"
    cfg_route = source_races.Route(same_stat_project, "cfg", "project")
    cfg_route.write(cfg_source)
    configs = (cfg_route.load(monkeypatch), cfg_route.load(monkeypatch))
    for index, config in enumerate(configs):
        monkeypatch.setattr(config, "VALUE", index + 1)
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _USER_MODULE_RECEIVER_SOURCE
    )
    monkeypatch.setattr(module, "A", configs[0])
    monkeypatch.setattr(module, "B", configs[1])
    monkeypatch.setattr(
        module,
        "BOUND",
        functools.partial(module._helper_invoke, configs[before_index].__getattribute__),
    )
    before = _helper_manifest(info, expected_before, "values:const:cfg.VALUE")

    monkeypatch.setattr(
        module,
        "BOUND",
        functools.partial(module._helper_invoke, configs[after_index].__getattribute__),
    )
    after = _helper_manifest(info, expected_after, "values:const:cfg.VALUE")
    assert cfg_route.path.read_bytes() == cfg_source
    assert route.path.read_bytes() == _USER_MODULE_RECEIVER_SOURCE
    assert before != after, "A builtin bound to a user module must retain its namespace receiver"


@pytest.mark.parametrize(
    ("body", "anchors", "attr", "wrapper"),
    [
        pytest.param(
            _BY_NAME_RECEIVER_BODY,
            _BY_NAME_RECEIVER_ANCHORS,
            "_BOUND",
            "tag",
            id="by-name-classmethod",
        ),
        pytest.param(
            _CACHE_WRAPPER_RECEIVER_BODY,
            _DICT_CLASS_ANCHORS,
            "BOUND",
            "fromkeys",
            id="non-user-lru-cache",
        ),
    ],
)
@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_by_name_and_cached_external_callables_preserve_user_class_receivers(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    anchors: str,
    attr: str,
    wrapper: str,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(body, anchors)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    classes = (module.A, module.B)
    before_bound = module._helper_bind(getattr(classes[before_index], wrapper))
    after_bound = module._helper_bind(getattr(classes[after_index], wrapper))
    monkeypatch.setattr(module, attr, before_bound)
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)
    monkeypatch.setattr(module, attr, after_bound)
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "Marked or cached external callables must retain user receivers"


@pytest.mark.parametrize(
    ("body", "anchors", "attr", "pool"),
    [
        pytest.param(
            _SCHEMA_FACTORY_BODY, _SCHEMA_FACTORY_ANCHORS, "MODEL", "MODELS", id="schema-factory"
        ),
        pytest.param(
            _SCHEMA_ORIGIN_BODY, _SCHEMA_ORIGIN_ANCHORS, "MODEL", "MODELS", id="schema-origin"
        ),
        pytest.param(
            _HINT_LITERAL_BODY,
            _HINT_LITERAL_CALLABLE_ANCHORS,
            "READER",
            "READERS",
            id="hint-literal-enum",
        ),
        pytest.param(
            _HINT_CALLABLE_BODY, _TOKEN_ANCHORS, "READER", "READERS", id="hint-callable-list"
        ),
    ],
)
@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_index", "after_index", "expected_before", "expected_after"), _IDENTITY_DIRECTIONS
)
def test_schema_and_hint_identity_references_preserve_reached_objects(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    anchors: str,
    attr: str,
    pool: str,
    before_index: int,
    after_index: int,
    expected_before: str,
    expected_after: str,
) -> None:
    source = _helper_identity_source(body, anchors)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    items = getattr(module, pool)
    monkeypatch.setattr(module, attr, items[before_index])
    before = _helper_manifest(info, expected_before, _FIXED_VALUE_KEY)

    monkeypatch.setattr(module, attr, items[after_index])
    after = _helper_manifest(info, expected_after, _FIXED_VALUE_KEY)
    assert route.path.read_bytes() == source
    assert before != after, "Schema and type-hint metadata must retain reached object identities"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_CLASS_IDENTITY_BODY, id="class-identity-f8"),
        pytest.param(_QUIET_MODEL_BODY, id="sourceless-model-f9"),
    ],
)
def test_class_identity_and_sourceless_model_manifests_match_cold_warm_and_second_process(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
) -> None:
    state_dir = same_stat_project / ".pivot"
    source = _helper_identity_source(body)
    _route, _module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    assert info["func"]() == "a:1:2"
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _FIXED_VALUE_KEY in cold
    assert not any(key.startswith("unreadable-source:") for key in cold)
    fingerprint.flush_ast_hash_cache()
    warm = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    cold_bytes = json.dumps(cold, sort_keys=True, separators=(",", ":")).encode()
    warm_bytes = json.dumps(warm, sort_keys=True, separators=(",", ":")).encode()
    assert warm_bytes == cold_bytes, "Warm same-process walk must preserve cold identity edges"
    cached = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert cached == cold
    with state_mod.StateDB(state_dir, readonly=True) as db:
        assert db.iter_prefix(b"fp:"), "The second process needs actual persisted AST rows"

    tests_path = str(pathlib.Path(source_races.__file__).resolve().parents[2])
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _WARM_SECOND_PROCESS,
            str(same_stat_project),
            str(state_dir),
        ],
        cwd=same_stat_project,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((tests_path, *sys.path)),
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()
    assert result.stdout.strip() == cold_bytes, (
        "Second process sharing warm StateDB must preserve cold identity edges"
    )


_PRIVATE_PAIRING_READER_SOURCE = b"""TOKEN = None

def marker(value=0):
    return value

def read():
    return TOKEN, marker()
"""
_PRIVATE_PAIRING_BODY = """import pydantic

def _helper_make_token():
    class Token:
        pass
    return Token

class Base(pydantic.BaseModel):
    _choices: object = pydantic.PrivateAttr(default=None)

MODEL = pydantic.create_model("Model", __base__=Base)
PRIVATE = MODEL.__private_attributes__["_choices"]
_BOUND = None

def _helper_select(readers):
    selected = next(token for token, tag in MODEL()._choices if tag == "tag-x")
    values = dict(read() for read in readers)
    return str(values[selected])

def _helper_result():
    return _BOUND()
"""


@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param((1, 2), (2, 1), "1:1:2", "2:1:2", id="forward"),
        pytest.param((2, 1), (1, 2), "2:1:2", "1:1:2", id="reverse"),
    ],
)
def test_quiet_private_default_preserves_token_tag_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    """No module name binds the two tokens, which one factory makes, so only their tags in the
    model's private default tell them apart. The stage reads the model by name: passed as a
    partial's argument, the model would also be labelled by its namespace identity, whose
    `__private_attributes__` entry carries the same default (`_relation_descriptor_form`), and
    that copy would keep the pairing even where the class hash's private form
    (`_pydantic_model_parts`) loses it."""
    source = (_FIXED_STAGE_PREFIX + _PRIVATE_PAIRING_BODY + _FIXED_STAGE_SUFFIX).encode()
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    reader_route, readers = _helper_held_pair(
        same_stat_project, monkeypatch, _PRIVATE_PAIRING_READER_SOURCE
    )
    tokens = (module._helper_make_token(), module._helper_make_token())
    assert tokens[0] is not tokens[1]
    choices = frozenset(((tokens[0], "tag-x"), (tokens[1], "tag-y")))
    monkeypatch.setattr(module.PRIVATE, "default", choices)
    for reader, token, value in zip(readers, tokens, before_values, strict=True):
        monkeypatch.setattr(reader, "TOKEN", token)
        monkeypatch.setattr(reader.marker, "__defaults__", (value,))
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_select, frozenset(reader.read for reader in readers)),
    )
    before = _helper_manifest(info, expected_before, "values:default:held.marker.value")

    for reader, value in zip(readers, after_values, strict=True):
        monkeypatch.setattr(reader.marker, "__defaults__", (value,))
    after = _helper_manifest(info, expected_after, "values:default:held.marker.value")
    assert module.PRIVATE.default is choices
    assert route.path.read_bytes() == source
    assert reader_route.path.read_bytes() == _PRIVATE_PAIRING_READER_SOURCE
    assert before != after, "Private metadata must retain token/tag incidences, not a flat ref set"


_ANNOTATION_LIST_SOURCE = b"""import functools
import pydantic
from pivot import Pipeline, stage

METADATA = []

def _helper_value():
    return "1"

_helper_value.__annotations__["return"] = METADATA

class Config(pydantic.BaseModel):
    value: int = 1

Config.model_fields["value"].annotation = METADATA

def _helper_model(model):
    return str(model().value)

_BOUND = None

@stage
def result() -> str:
    return _BOUND()

with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize("site", ["function", "schema"])
@pytest.mark.parametrize("shape", ["cycle", "deep"])
def test_annotation_lists_preserve_unchanged_manifests_without_new_refusals(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    shape: str,
) -> None:
    route, module, info = _helper_load_identity_stage(
        same_stat_project, monkeypatch, _ANNOTATION_LIST_SOURCE
    )
    bound = (
        module._helper_value
        if site == "function"
        else functools.partial(module._helper_model, module.Config)
    )
    monkeypatch.setattr(module, "_BOUND", bound)
    assert info["func"]() == "1"
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith(("values:", "unreadable-source:")) for key in before)

    if shape == "cycle":
        module.METADATA.append(module.METADATA)
    else:
        nested = module.METADATA
        for _ in range(1500):
            child = list[object]()
            nested.append(child)
            nested = child

    assert info["func"]() == "1"
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert after == replayed == before
    assert route.path.read_bytes() == _ANNOTATION_LIST_SOURCE


_ANNOTATION_ALIAS_BODY = """import pydantic

FUNCTION_METADATA = []
SCHEMA_METADATA = []

class Config(pydantic.BaseModel):
    value: int = 1

Config.model_fields["value"].annotation = SCHEMA_METADATA

def _helper_annotated(model):
    return _helper_identify(A)

_helper_annotated.__annotations__["return"] = FUNCTION_METADATA

def _helper_result():
    return _helper_annotated(Config)
"""


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize("site", ["FUNCTION_METADATA", "SCHEMA_METADATA"])
def test_annotation_list_aliases_retain_each_reached_target_occurrence(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
) -> None:
    source = _helper_identity_source(_ANNOTATION_ALIAS_BODY)
    route, module, info = _helper_load_identity_stage(same_stat_project, monkeypatch, source)
    metadata = getattr(module, site)
    shared = [module.A]
    metadata.extend((shared, shared))
    aliased = _helper_manifest(info, "a:1:2", _FIXED_VALUE_KEY)

    metadata[:] = [[module.A], [module.A]]
    copied = _helper_manifest(info, "a:1:2", _FIXED_VALUE_KEY)
    assert aliased == copied, "List aliasing must not erase a repeated annotation target path"

    metadata[:] = [[module.A], [module.B]]
    distinct = _helper_manifest(info, "a:1:2", _FIXED_VALUE_KEY)
    assert distinct != copied, "Each annotation list's target must reach the manifest"
    assert route.path.read_bytes() == source
