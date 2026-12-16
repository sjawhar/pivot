"""The value shapes of the R2 guard (`test_form_r2_guard.py`) and the generator of its expected
outputs: `fingerprint._form`'s text and reports for each shape, under the pivot it imports.

Regenerate `r2_guard_forms.json` with 90a763ee's pivot, from `packages/pivot`:

    python -m tests.fingerprint.r2_guard_forms tests/fingerprint/r2_guard_forms.json

The shapes are the values the stages of the c-r2 corpus (`shared_key_corpus.py`) and of the
shared-key probes hold (probe33 to probe41, under
gs://theorem-build-io/out/BET-2642/01a267b2-37ca-70ab-bd24-f4d145dfe2c8/), and the value kinds
each row of `fingerprint._FormBuilder` forms. Each function and class a shape holds is defined
here, so its source exists in every run.
"""

import collections
import dataclasses
import datetime
import decimal
import enum
import fractions
import functools
import importlib
import json
import math
import os
import pathlib
import random
import re
import sys
import tempfile
import types
import typing
import unittest.mock
import uuid
import zlib
from collections.abc import Callable

import pydantic

from pivot import api, fingerprint, loaders

_FROZEN_ONE = frozenset({1})
_FROZEN_TWO = frozenset({2})

# ---------------------------------------------------------------------------------------------
# Same-code holders: one function name defined again with another default, as the probes' and
# the corpus's pipelines bind them (`_H0 = _helper`, then `def _helper(...)` again).
# ---------------------------------------------------------------------------------------------


def _helper(x: object = 1) -> object:
    return x


_H0 = _helper


def _helper(x: object = 2) -> object:
    return x


_H1 = _helper


def _helper(x: object = 1) -> object:
    return x


_H2 = _helper


def _helper(x: object = 3) -> object:
    return x


_H3 = _helper


def _helper(x: object = "a, b") -> object:
    return x


_H_COMMA = _helper


def _helper(x: object = 'a"b') -> object:
    return x


_H_QUOTE = _helper


def _helper(x: object = "]") -> object:
    return x


_H_BRACKET = _helper


def _helper(x: object = "it's") -> object:
    return x


_H_APOSTROPHE = _helper


def _helper(x: object = -1) -> object:
    return x


_H_NEGATIVE = _helper


def _helper(x: object = 1.5) -> object:
    return x


_H_FLOAT = _helper


def _helper(x: object = math.inf) -> object:
    return x


_H_INF = _helper


def _helper(x: object = True) -> object:
    return x


_H_TRUE = _helper


def _helper(x: object = None) -> object:
    return x


_H_NONE = _helper


def _helper(x: object = b"a") -> object:
    return x


_H_BYTES = _helper


def _helper(x: object = b"bb") -> object:
    return x


_H_BYTES_2 = _helper


def _helper(x: object = 10**20) -> object:
    return x


_H_BIG = _helper


def _helper(x: object = _FROZEN_ONE) -> object:
    return x


_H_FROZENSET = _helper


def _helper(x: object = _FROZEN_TWO) -> object:
    return x


_H_FROZENSET_2 = _helper


def _helper(x: object = (1, 2)) -> object:
    return x


_H_TUPLE = _helper


def _helper(x: object = (3, 4)) -> object:
    return x


_H_TUPLE_2 = _helper


def _helper(x: object = "a") -> object:
    return x


_H_STR = _helper


def _helper(x: object = "b") -> object:
    return x


_H_STR_2 = _helper


def _default(holder: Callable[..., object]) -> object:
    """The value of the one default of a same-code holder above."""
    defaults = typing.cast("types.FunctionType", holder).__defaults__
    return typing.cast("tuple[object, ...]", defaults)[0]


def _collect(items: object) -> object:
    return items


def _add(x: int, y: int = 1) -> int:
    return x + y


def _plain() -> int:
    return 1


def _leaf() -> int:
    return 0


def _with_defaults(x: int = 1, *, y: str = "a") -> object:
    return (x, y)


def _default_holder(f: Callable[[], int] = _plain) -> int:
    return f()


def _extra_keyword_default() -> int:
    return 1


_extra_keyword_default.__kwdefaults__ = {"extra": 2}


@functools.cache
def _cached_impl(x: int) -> int:
    return x + 1


_LRU_CACHE_TYPE = type(_cached_impl)

_LAMBDAS: tuple[Callable[[int], int], ...] = (lambda x: x + 1,)

# ---------------------------------------------------------------------------------------------
# Factories: the closures and classes one definition makes many times, as the probes' and the
# corpus's factories (`_make`, `make`, `_meta`) make them
# ---------------------------------------------------------------------------------------------


def _make_cell(n: int) -> Callable[[], int]:
    def h() -> int:
        return n

    return h


def _make_default(n: int) -> Callable[..., int]:
    def h(x: int = n) -> int:
        return x

    return h


def _make_key() -> Callable[[], int]:
    def key() -> int:
        return 0

    return key


def _make_reader(cfg: object, helper: Callable[[], object]) -> Callable[[], object]:
    def read() -> typing.Annotated[object, cfg]:
        return helper()

    return read


def _make_class_reader(cfg: type) -> Callable[[], object]:
    def read() -> object:
        return cfg

    return read


def _make_meta_reader(h0: object, h1: object, deep: object) -> Callable[[], int]:
    def read() -> typing.Annotated[int, (frozenset(((1, h0), (2, h1))), deep)]:
        return 0

    return read


def _make_local_class(value: int) -> type:
    class Local:
        V: int = value

    return Local


# ---------------------------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------------------------


class _Cfg:
    V: int = 1


class _Box:
    def __init__(self, **attributes: object) -> None:
        self.__dict__.update(attributes)

    def method(self) -> int:
        return 1


class _Slotted:
    __slots__: tuple[str, ...] = ("a", "b")

    def __init__(self, a: object, b: object) -> None:
        self.a: object = a
        self.b: object = b


class _SlotBase:
    __slots__: tuple[str, ...] = ("base",)

    def __init__(self, base: object) -> None:
        self.base: object = base


class _SlotChild(_SlotBase):
    __slots__: tuple[str, ...] = ("child",)

    def __init__(self, base: object, child: object) -> None:
        super().__init__(base)
        self.child: object = child


class _SlotsAndDict:
    __slots__: tuple[str, ...] = ("__dict__", "a")

    def __init__(self, a: object, b: object) -> None:
        self.a: object = a
        self.b: object = b


@dataclasses.dataclass(frozen=True)
class _Point:
    x: int
    y: object


@dataclasses.dataclass(slots=True)
class _SlotPoint:
    x: int
    y: object


class _Config(pydantic.BaseModel):
    factor: int = 2


class _Color(enum.Enum):
    RED = 1
    GREEN = (2, "g")


class _Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class _Mode(enum.StrEnum):
    FAST = "fast"


# Made by `collections.namedtuple`, so they have no class statement of their own.
_Pair = collections.namedtuple("_Pair", "x y")  # pyright: ignore[reportUntypedNamedTuple] - above
_Doc = collections.namedtuple("_Doc", "x y")  # pyright: ignore[reportUntypedNamedTuple] - above
# A field accessor whose doc is a user function, so its form reports below the accessor.
vars(_Doc)["y"].__doc__ = _plain


class _Text(str):
    __slots__: tuple[str, ...] = ()


class _UserDict(dict[str, object]):
    pass


class _UserSet(frozenset[object]):
    pass


class _UserError(Exception):
    pass


class _HookMeta(type):
    def __getattr__(cls, name: str) -> object:
        raise AttributeError(name)


class _Hooked(metaclass=_HookMeta):
    pass


class _WithProperty:
    def __init__(self) -> None:
        self._x: int = 1

    @property
    def x(self) -> int:
        return self._x

    @x.setter
    def x(self, value: int) -> None:
        self._x = value


class _Fmt:
    @functools.singledispatchmethod
    def show(self, value: object, verbose: bool = False) -> str:
        return "other"

    @show.register
    def _(self, value: int, verbose: bool = False) -> str:
        return "int" + ("!" if verbose else "")


class _Owner:
    @classmethod
    def make(cls) -> "_Owner":
        return cls()

    @staticmethod
    def helper() -> int:
        return 1

    @functools.cached_property
    def cached(self) -> int:
        return 1


class _Settings:
    SCALE: int = 5

    def scaled(self, x: int) -> int:
        return x * self.SCALE


class _Registry:
    pass


def _register(registry: type, holders: tuple[Callable[..., object], ...]) -> type:
    """`registry` with each holder set as an attribute named by its default, at load."""
    for holder in holders:
        setattr(registry, typing.cast("str", _default(holder)), holder)
    return registry


class _Owners:
    SCALE: int = 1

    def scaled(self, x: int) -> int:
        return x * self.SCALE


_FIRST = _Owners


class _Owners:
    SCALE: int = 1


@dataclasses.dataclass(frozen=True)
class _TextLoader(loaders.Loader[str]):
    encoding: str = "utf-8"

    @typing.override
    def load(self, path: pathlib.Path) -> str:
        return path.read_text(self.encoding)

    @typing.override
    def save(self, data: str, path: pathlib.Path) -> None:
        path.write_text(data, self.encoding)

    @typing.override
    def empty(self) -> str:
        return ""


@dataclasses.dataclass(frozen=True)
class _CallableLoader(_TextLoader):
    def __call__(self) -> str:
        return self.encoding


class _NamespaceHolder:
    ITEMS: frozenset[tuple[object, Callable[..., object]]] = frozenset(
        (_default(h), h) for h in (_H0, _H1)
    )


type _IntList = list[int]

_T = typing.TypeVar("_T")
# `typing.Optional`'s alias, a library instance with slots, not `X | None`'s `types.UnionType`.
_OPTIONAL_CFG = typing.Optional[_Cfg]  # noqa: UP045  # pyright: ignore[reportDeprecated] - above

_SOURCELESS = type("Cfg", (), {"V": 1})
_SOURCELESS_A = type("Cfg", (), {"V": 1})
_SOURCELESS_B = type("Cfg", (), {"V": 2})
_SOURCELESS_SELF = type("Loop", (), {})
type.__setattr__(_SOURCELESS_SELF, "me", _SOURCELESS_SELF)

# ---------------------------------------------------------------------------------------------
# Builders of the shapes that take statements: nests, cycles and copies
# ---------------------------------------------------------------------------------------------


def _nest(kind: str, depth: int) -> object:
    nested: object = 0
    for _ in range(depth):
        part: object = nested
        match kind:
            case "tuple":
                nested = (part,)
            case "list":
                nested = [part]
            case "dict":
                nested = {"k": part}
            case "frozenset":
                nested = frozenset((part,))
            case _:
                raise ValueError(kind)
    return nested


def _cycle_list() -> object:
    items: list[object] = [1]
    items.append(items)
    return items


def _cycle_instance() -> object:
    box = _Box(v=1)
    vars(box)["me"] = box
    return box


def _cyclic_keys() -> object:
    box = _Box()
    held = {("A", box): _H0, ("B", box): _H1}
    vars(box)["ref"] = held
    return held


def _cyclic_members() -> object:
    box = _Box()
    held = frozenset([(("A", box), _H0), (("B", box), _H1)])
    vars(box)["ref"] = held
    return held


def _cyclic_chain(length: int) -> object:
    boxes = [_Box() for _ in range(length)]
    for first, second in zip(boxes, boxes[1:], strict=False):
        vars(first)["next"] = second
    held = {("A", boxes[0]): _H0, ("B", boxes[0]): _H1}
    vars(boxes[-1])["next"] = held
    return held


def _copies(form: str, holders: tuple[Callable[..., object], ...]) -> object:
    """The probes' copies of each holder's default beside the holder, in the container `form`
    names."""
    pairs = [(_default(holder), holder) for holder in holders]
    match form:
        case "dict":
            return dict(pairs)
        case "pairs":
            return frozenset(pairs)
        case "tuple-keys":
            return {(value,): holder for value, holder in pairs}
        case "tuple-control":
            return tuple(pairs)
        case "triples":
            return frozenset((value, holder, 2) for value, holder in pairs)
        case "values":
            return {value: (value, holder) for value, holder in pairs}
        case "fs-of-fs":
            return frozenset((frozenset({value}), holder) for value, holder in pairs)
        case "tuple-copies":
            return {(value, "k"): holder for value, holder in pairs}
        case "plus-literal":
            return frozenset([*pairs, (1, None)])
        case "closure-keys":
            return {_make_key(): (value, holder) for value, holder in pairs}
        case _:
            raise ValueError(form)


def _sourceless_instance() -> object:
    box = type("Box", (), {})()
    vars(box)["items"] = _copies("dict", (_H0, _H1))
    return box


def _nested_sourceless() -> object:
    inner = type("Inner", (), {"ITEMS": _copies("pairs", (_H0, _H1))})
    return type("Registry", (), {"INNER": inner})


# `json.dumps` writes about 10,000 levels whatever the recursion limit, and a tuple takes two, so
# a tuple 10,000 deep is too deep to write in any process; hashing it recurses 10,000 C frames,
# well within the C stack.
_DEEP = _nest("tuple", 10000)
_SHARED = [_plain]
_TABLE = tuple((i, str(i)) for i in range(50))
_REG = {f"k{i}": _leaf for i in range(10)}

# ---------------------------------------------------------------------------------------------
# The shapes, by name
# ---------------------------------------------------------------------------------------------

SHAPES: dict[str, object] = {
    # Scalars of every exact type
    "scalar-none": None,
    "scalar-true": True,
    "scalar-false": False,
    "scalar-int-zero": 0,
    "scalar-int-negative": -22,
    "scalar-int-big": 10**20,
    "scalar-float": 1.5,
    "scalar-float-nan": math.nan,
    "scalar-float-inf": math.inf,
    "scalar-float-negative-inf": -math.inf,
    "scalar-float-negative-zero": -0.0,
    "scalar-str-empty": "",
    "scalar-str-escapes": 'a"b\\c\n\t],',
    "scalar-str-non-ascii": "\u00fcn\u00ef\u20ac\U0001f600",
    "scalar-bytes": b"\x00a'\"\xff",
    "scalar-complex": complex(1, -2),
    "scalar-decimal": decimal.Decimal("1.10"),
    "scalar-fraction": fractions.Fraction(1, 3),
    "scalar-date": datetime.date(2020, 1, 2),
    "scalar-datetime-utc": datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=datetime.UTC),
    "scalar-path": pathlib.PurePosixPath("a/b"),
    "scalar-uuid": uuid.UUID(int=1),
    "scalar-range": range(1, 5, 2),
    "scalar-slice": slice(1, None, 2),
    "scalar-ellipsis": Ellipsis,
    # Sequences, sets and mappings
    "tuple-empty": (),
    "tuple-scalars": (1, "a", None, 2.5),
    "tuple-true-beside-one": (True, 1, 1.0, -1, "1"),
    "list-empty": [],
    "list-scalars": [3, 1, 2],
    "list-holders": [_H0, _H1],
    "set-strings": {"b", "a", "c"},
    "set-holders-repeated-values": {_H0, _H1, _H2},
    "frozenset-empty": frozenset(),
    "frozenset-mixed-scalars": frozenset({1, "1", 1.5, None}),
    "frozenset-nested-frozensets": frozenset({frozenset({1}), frozenset({2, frozenset({3})})}),
    "frozenset-equal-text-closures": frozenset((_make_cell(1), _make_cell(1))),
    "frozenset-holders": frozenset((_H0, _H1)),
    "frozenset-four-holders": frozenset((_H0, _H1, _H2, _H3)),
    "dict-scalars": {"b": 1, "a": 2},
    "dict-nested": {"k": {"j": [1, (2, 3)]}},
    "dict-equal-key-texts": {_make_cell(1): "first", _make_cell(1): "second"},
    "dict-holder-keys": {_H0: 1, _H1: 2},
    "dict-holder-values": {"left": _H0, "right": _H1},
    "ordered-dict-scalars": collections.OrderedDict([("b", 1), ("a", 2)]),
    "ordered-dict-function": collections.OrderedDict([("b", 1), ("a", _plain)]),
    "defaultdict-library-factory": collections.defaultdict(list, {"a": [1]}),
    "defaultdict-user-factory": collections.defaultdict(_plain, {"a": 1}),
    "counter": collections.Counter("abca"),
    "mappingproxy-scalars": types.MappingProxyType({"a": 1}),
    "mappingproxy-function": types.MappingProxyType({"f": _plain}),
    "deque": collections.deque([_plain, 1], maxlen=5),
    "chain-map": collections.ChainMap[str, object]({"a": _plain}, {"b": 2}),
    "simple-namespace": types.SimpleNamespace(a=1, f=_plain),
    "user-dict-subclass": _UserDict({"a": _plain}),
    "user-frozenset-subclass": _UserSet({1, 2}),
    "shared-sub-object": [_SHARED, _SHARED],
    # Instances
    "instance-dict": _Box(v=1, f=_plain),
    "instance-slots": _Slotted(1, _plain),
    "instance-slot-on-base": _SlotChild(1, _plain),
    "instance-slots-and-dict": _SlotsAndDict(1, _plain),
    "instance-property-holder": _WithProperty(),
    "dataclass-frozen": _Point(1, _plain),
    "dataclass-slots": _SlotPoint(1, _plain),
    "pydantic-model": _Config(factor=3),
    "enum-member": _Color.RED,
    "enum-member-tuple-value": _Color.GREEN,
    "enum-int": _Level.HIGH,
    "enum-str": _Mode.FAST,
    "namedtuple-instance": _Pair(1, _plain),
    "exception-library": ValueError("bad", 2),
    "exception-user": _UserError("x"),
    "loader-user": _TextLoader(),
    "loader-callable": _CallableLoader(),
    "loader-library": loaders.JSON[object](),
    "proxy-library": unittest.mock.NonCallableMock(),
    "opaque-random": random.Random(0),
    # Functions and callables
    "function-plain": _plain,
    "function-defaults": _with_defaults,
    "function-default-function": _default_holder,
    "function-extra-keyword-default": _extra_keyword_default,
    "function-same-name-holders": (_H0, _H1),
    "function-lambda": _LAMBDAS[0],
    "closure-scalar-cell": _make_cell(1),
    "closure-class-cell": _make_class_reader(_Cfg),
    "closure-sourceless-class-cell": _make_class_reader(_SOURCELESS),
    "closure-function-cell": _make_reader(_Cfg, _H0),
    "closures-with-defaults": (_make_default(1), _make_default(2)),
    "partial-keyword": functools.partial(_add, y=2),
    "partial-frozenset-holders": functools.partial(_collect, frozenset((_H0, _H1))),
    "partial-equal-cell-closures": functools.partial(
        _collect, frozenset((_make_cell(1), _make_cell(1)))
    ),
    "lru-cache-user": _cached_impl,
    "lru-cache-user-closure": functools.cache(_make_class_reader(_Cfg)),
    "lru-cache-library": vars(sys.modules["fnmatch"])["_compile_pattern"],
    "property": vars(_WithProperty)["x"],
    "singledispatchmethod": vars(_Fmt)["show"],
    "classmethod-object": vars(_Owner)["make"],
    "staticmethod-object": vars(_Owner)["helper"],
    "cached-property-object": vars(_Owner)["cached"],
    "bound-method-user-instance": _Box(v=2).method,
    "bound-method-library-to-user-enum": _Color._missing_,
    "bound-builtin-to-user-class": _UserDict.fromkeys,
    "library-builtin": math.floor,
    "library-builtin-len": len,
    "library-bound-to-scalar": ", ".join,
    "library-bound-to-state": random.Random(0).random,
    "library-method-descriptor": str.upper,
    # Modules
    "module-library": json,
    "module-library-c": zlib,
    "module-library-os": os,
    "module-user": sys.modules[__name__],
    # Classes and type expressions
    "class-with-source": _Cfg,
    "class-sourceless": _SOURCELESS,
    "classes-sourceless-same-name": (_SOURCELESS_A, _SOURCELESS_B),
    "class-sourceless-holds-itself": _SOURCELESS_SELF,
    "class-local": _make_local_class(1),
    "classes-local-same-name": (_make_local_class(1), _make_local_class(2)),
    "class-namedtuple": _Pair,
    "class-rebound-name": _FIRST,
    "class-current-name": _Owners,
    "class-library": int,
    "class-library-ordered-dict": collections.OrderedDict,
    "class-hooked": _Hooked,
    "class-enum": _Color,
    "class-pydantic": _Config,
    "class-dataclass": _Point,
    "class-registry": _register(_Registry, (_H_STR, _H_STR_2)),
    "class-settings": _Settings,
    "class-namespace-pairs": _NamespaceHolder,
    "alias-list-int": list[int],
    "alias-union": int | None,
    "alias-optional-user-class": _OPTIONAL_CFG,
    "alias-annotated-user-class": typing.Annotated[int, _Cfg],
    "alias-annotated-pairs": typing.Annotated[int, _copies("pairs", (_H0, _H1))],
    "alias-type-statement": _IntList,
    "typevar": _T,
    "pattern": re.compile("a+b", re.IGNORECASE),
    "pattern-user-str": re.compile(_Text("ab")),
    "tuplegetter": vars(_Pair)["x"],
    "tuplegetter-user-doc": vars(_Doc)["y"],
    # Cycles
    "cycle-list-holds-itself": _cycle_list(),
    "cycle-instance-holds-itself": _cycle_instance(),
    "cycle-dict-key-refers-back": _cyclic_keys(),
    "cycle-frozenset-member-refers-back": _cyclic_members(),
    "cycle-chain-3": _cyclic_chain(3),
    # Nests: past Python's recursion limit and still written, the probes' 1,500 beside holders,
    # too deep to write, and frozensets, each of which writes its member's text again
    "deep-tuple-10": _nest("tuple", 10),
    "deep-tuple-1200": _nest("tuple", 1200),
    "deep-tuple-1500-beside-holders": frozenset((_H0, _H1, _nest("tuple", 1500))),
    "deep-tuple-10000": _DEEP,
    "deep-list-10000": _nest("list", 10000),
    "deep-dict-10000": _nest("dict", 10000),
    "deep-frozenset-200": _nest("frozenset", 200),
    "deep-frozenset-beside-holders": frozenset((_H0, _H1, _DEEP)),
    "deep-tuple-beside-holders": (_H0, _H1, _DEEP),
    "deep-key-beside-holders": {_DEEP: 0, _H0: 1, _H1: 2},
    "deep-value-under-holder-key": {_H0: _DEEP, _H1: 0},
    "deep-label-keys": {(_DEEP, n): h for n, h in zip("AB", (_H0, _H1), strict=True)},
    "deep-label-triples": frozenset((_DEEP, n, h) for n, h in zip("AB", (_H0, _H1), strict=True)),
    "deep-metadata-reader": (frozenset((_H0, _H1)), _make_meta_reader(_H0, _H1, _DEEP)),
    "deep-pairs-beside-holders": frozenset((_default(h), h, _DEEP) for h in (_H0, _H1)),
    # The probes' copies of holder values in keys and members
    "copies-int-dict": _copies("dict", (_H0, _H1)),
    "copies-int-pairs": _copies("pairs", (_H0, _H1)),
    "copies-int-tuple-keys": _copies("tuple-keys", (_H0, _H1)),
    "copies-int-tuple-control": _copies("tuple-control", (_H0, _H1)),
    "copies-int-triples": _copies("triples", (_H0, _H1)),
    "copies-int-in-values": _copies("values", (_H0, _H1)),
    "copies-int-fs-of-fs": _copies("fs-of-fs", (_H0, _H1)),
    "copies-int-tuple-copies": _copies("tuple-copies", (_H0, _H1)),
    "copies-int-plus-literal": _copies("plus-literal", (_H0, _H1)),
    "copies-int-closure-keys": _copies("closure-keys", (_H0, _H1)),
    "copies-int-crossed": {_default(_H1): _H0, _default(_H0): _H1},
    "copies-repeated-three-holders": _copies("pairs", (_H0, _H1, _H2)),
    "copies-bytes-dict": _copies("dict", (_H_BYTES, _H_BYTES_2)),
    "copies-bytes-pairs": _copies("pairs", (_H_BYTES, _H_BYTES_2)),
    "copies-str-pairs": _copies("pairs", (_H_STR, _H_STR_2)),
    "copies-str-tuple-copies": _copies("tuple-copies", (_H_STR, _H_STR_2)),
    "copies-tuple-value-keys": _copies("dict", (_H_TUPLE, _H_TUPLE_2)),
    "copies-frozenset-dict": _copies("dict", (_H_FROZENSET, _H_FROZENSET_2)),
    "copies-str-comma": _copies("dict", (_H_COMMA, _H_STR_2)),
    "copies-str-quote": _copies("pairs", (_H_QUOTE, _H_STR_2)),
    "copies-str-bracket": _copies("dict", (_H_BRACKET, _H_STR_2)),
    "copies-str-apostrophe": _copies("pairs", (_H_APOSTROPHE, _H_STR_2)),
    "copies-negative": _copies("dict", (_H_NEGATIVE, _H1)),
    "copies-float": _copies("pairs", (_H_FLOAT, _H1)),
    "copies-inf": _copies("dict", (_H_INF, _H1)),
    "copies-bool": _copies("pairs", (_H_TRUE, _H1)),
    "copies-none": _copies("dict", (_H_NONE, _H1)),
    "copies-big-int": _copies("pairs", (_H_BIG, _H1)),
    "literal-keys-float-beside-int": {1.0: _H0, 22.0: _H1},
    "literal-keys-str-beside-int": {"1": _H0, "22": _H1},
    "literal-keys-int-beside-bool": {1: _H_TRUE, 0: _H1},
    "literal-keys-str-inside": {"a, bb": _H_STR, "[a]": _H_STR_2},
    # Metadata the probes' readers carry, and the readers
    "metadata-tuple-of-pairs": (_copies("pairs", (_H0, _H1)), 0),
    "metadata-list-of-dict-keys": [_copies("dict", (_H0, _H1))],
    "metadata-dict-value-pairs": {"items": _copies("pairs", (_H0, _H1))},
    "metadata-instance-attribute-pairs": _Box(items=_copies("pairs", (_H0, _H1))),
    "metadata-sourceless-instance": _sourceless_instance(),
    "metadata-nested-sourceless-classes": _nested_sourceless(),
    "metadata-sourceless-class-pairs": type(
        "Registry", (), {"ITEMS": _copies("pairs", (_H0, _H1))}
    ),
    "readers-class-with-source": frozenset((_make_reader(_Cfg, _H0), _make_reader(_Cfg, _H1))),
    "readers-sourceless-classes": frozenset(
        (_make_reader(_SOURCELESS_A, _H0), _make_reader(_SOURCELESS_B, _H1))
    ),
    "readers-dataclass-instances": frozenset(
        (_make_reader(_Point(1, 0), _H0), _make_reader(_Point(2, 0), _H1))
    ),
    "readers-scalars": frozenset((_make_reader(10, _H0), _make_reader(20, _H1))),
    # Wide values, kept small enough to commit their text
    "wide-table": {_H0: _TABLE, _H1: _TABLE[:10]},
    "wide-registry": {"REG": dict(_REG, h0=_H0, h1=_H1)},
    "wide-copies-list": {_H0: [1] * 50, _H1: 0},
    "wide-copies-frozensets": {_H0: [frozenset({1})] * 50, _H1: 0},
    "wide-copy-keys": {_H0: {(1, i): i for i in range(50)}, _H1: 0},
    # The c-r2 corpus's values
    "corpus-no-shared-key-partial": functools.partial(_add, y=2),
    "corpus-no-shared-key-model": _Config(),
    "corpus-no-shared-key-settings": _Settings(),
    "corpus-cached-helper": _cached_impl,
    "corpus-owner-two-sites": (_FIRST, _Owners),
    "corpus-singledispatch-owner": _Fmt,
    "corpus-property-owner": _WithProperty,
}


def _qualified(obj: type) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


def _describe(obj: object) -> str:
    """A report's object as text that names it the same way in every process: a string as it is
    (a module's name, a refusal), a module by its name, a class or a callable by its qualified
    name, anything else by its type's."""
    obj_type = type(obj)
    if obj_type is str:
        return typing.cast("str", obj)
    if issubclass(obj_type, types.ModuleType):
        return f"module:{typing.cast('types.ModuleType', obj).__name__}"
    if issubclass(obj_type, type):
        return f"class:{_qualified(typing.cast('type', obj))}"
    if obj_type is functools.partial:
        return f"partial:{_describe(typing.cast('functools.partial[object]', obj).func)}"
    if obj_type in (
        types.FunctionType,
        types.BuiltinFunctionType,
        types.MethodType,
        _LRU_CACHE_TYPE,
    ):
        named = typing.cast("Callable[..., object]", obj)
        return f"{obj_type.__name__}:{named.__module__}.{named.__qualname__}"
    return f"instance:{_qualified(obj_type)}"


def _outcome(value: object, *, recording: bool) -> dict[str, object]:
    try:
        form = fingerprint._form(value, recording=recording)
    except Exception as error:  # any refusal is an outcome the guard compares
        return {"error": [type(error).__name__, str(error)]}
    reports = [[list(path), kind.name, _describe(obj)] for path, kind, obj in form.reports]
    # A set's members are formed in its iteration order, which follows their hashes and so
    # differs between processes: the reports are compared as a sorted list.
    return {"text": form.text, "reports": sorted(reports, key=json.dumps)}


def observe(value: object) -> dict[str, object]:
    """`fingerprint._form`'s text and reports for `value`, replaying and recording, as JSON."""
    return {
        "plain": _outcome(value, recording=False),
        "recording": _outcome(value, recording=True),
    }


def write(output: pathlib.Path) -> None:
    """Write each shape's `observe` to `output`, sorted by shape name, under a project root
    outside this repository, as the test suite's default project root is: a function's form
    names its file only when the file is inside the project root."""
    with tempfile.TemporaryDirectory() as scratch:
        root = pathlib.Path(scratch)
        (root / ".pivot").mkdir()
        (root / ".git").mkdir()
        with api.project_scope(root):
            forms = {name: observe(SHAPES[name]) for name in sorted(SHAPES)}
    output.write_text(json.dumps(forms, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    # `python -m` runs this file as `__main__`; the test forms the shapes of the module imported
    # by its name, whose functions and classes carry that name.
    importlib.import_module("tests.fingerprint.r2_guard_forms").write(pathlib.Path(sys.argv[1]))
