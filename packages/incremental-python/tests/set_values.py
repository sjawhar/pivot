"""Values whose pickles hold sets, and their digests by `pickle_digests`, as a stage's process is sent them.

`main(library)` prints the digests of each of `values()` as JSON. The module has to be imported by its name, so that
cloudpickle sends `Color`, `Point`, `Pairs`, `Knot` and `Plain` by name, and `Shade`, `Spot` and `Loop` with their classes.
"""

from __future__ import annotations

import dataclasses
import enum
import gc
import importlib.util
import json
import os
import pathlib
import sys
import typing
from typing import Any

import cloudpickle
import loky
import loky.backend.reduction
import pydantic


class Color(enum.Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


@dataclasses.dataclass(frozen=True)
class Point:
    x: int
    name: str


class Pairs(pydantic.BaseModel):
    pairs: set[tuple[str, int]]
    tags: frozenset[str] = frozenset()


@dataclasses.dataclass(frozen=True)
class Knot:
    """A member of a set that can hold another member: `other` counts in neither its equality nor its hash."""

    tag: str
    other: Any = dataclasses.field(default=None, compare=False, hash=False)


def _by_value() -> tuple[type, type, type]:
    """An enum and two dataclasses that cloudpickle sends with their classes, since no module holds them."""

    class Shade(enum.Enum):
        DARK = 1
        LIGHT = 2
        PALE = 3

    @dataclasses.dataclass(frozen=True)
    class Spot:
        x: int
        name: str

    @dataclasses.dataclass(frozen=True)
    class Loop:
        tag: str
        other: Any = dataclasses.field(default=None, compare=False, hash=False)

    return Shade, Spot, Loop


Shade, Spot, Loop = _by_value()


def _held_by_value() -> set[Any]:
    """Two pairs of members of a class sent with its value; the two of each pair hold each other."""
    made = {tag: Loop(tag) for tag in ("la", "lb", "lc", "ld")}
    for one, other in (("la", "lb"), ("lb", "la"), ("lc", "ld"), ("ld", "lc")):
        object.__setattr__(made[one], "other", made[other])
    return set(made.values())


class Plain:
    """Two of these differ in what they hold and in which object they are, and in nothing else."""

    def __init__(self, held: Any = None) -> None:
        self.held = held


def function_of(held: Any) -> Any:
    """A function whose pickle has `held` only after it is made: all of these have the same code."""

    def gives() -> Any:
        return held

    return gives


def class_of(held: Any) -> type:
    """A class whose pickle has `held` only after it is made: all of these have the same name."""

    class Holds:
        its = held

    return Holds


def _that_hold_their_set() -> frozenset[Any]:
    """Functions of a frozenset that they hold themselves: its pickle begins it, and drops what it began."""
    held: list[Any] = [None]
    functions = [function_of((held, number)) for number in range(5)]
    held[0] = frozenset(functions)
    return held[0]


def _that_holds_itself_by_a_set() -> tuple[Any, ...]:
    """A tuple that an object holds in a frozenset, which the tuple holds: its pickle begins it, writes the frozenset and the
    whole tuple inside it, and drops what it began."""
    holds = Plain()
    made = (holds, holds, Plain())
    holds.held = [frozenset([Plain([made, "text", holds]), Plain()])]
    return made


def _ring(count: int) -> list[Plain]:
    """Each holds the next one, and the last one the first."""
    made = [Plain() for _ in range(count)]
    for one, other in zip(made, made[1:] + made[:1], strict=True):
        one.held = other
    return made


def alike() -> dict[str, Any]:
    """Sets of members that what the pickle makes them of does not tell apart. Each call makes new objects, whose addresses
    are in another order in each process."""
    shared, beside, twice = [1], Plain(), [Plain(), Plain(), Plain()]
    first, second = class_of(1), class_of(2)
    back = function_of(None)
    tree = Plain([])
    tree.held.extend(Plain([tree, number]) for number in range(6))
    values = {
        "functions of one code": {function_of(number) for number in range(6)},
        "classes of one name": frozenset(class_of(number) for number in range(6)),
        "objects of classes of one name": frozenset([first(), first(), second()]),
        "objects that hold one list, and one that holds another": {
            Plain(shared),
            Plain(shared),
            Plain([1]),
        },
        "an object that is held outside the set too": (
            {beside, Plain(), Plain()},
            beside,
        ),
        "the same objects in two sets": (set(twice), set(twice), twice[1]),
        "tuples of objects that two sets hold": (
            {(one, 1) for one in twice},
            {(one, 2) for one in twice},
        ),
        "functions of a frozenset that they hold": _that_hold_their_set(),
        **{
            f"a tuple that holds itself by a set, {number}": {_that_holds_itself_by_a_set()}
            for number in range(6)
        },
        "a ring of six": set(_ring(6)),
        "two rings of three": {*_ring(3), *_ring(3)},
        "children that hold the one that holds them": set(tree.held),
        "a function that holds itself, by another one": {
            back,
            function_of(back),
            function_of(2),
        },
    }
    back.__closure__[0].cell_contents = function_of(back)
    return values


def values() -> dict[str, Any]:
    """Each kind of set, by name. Each call makes new objects."""
    shared = tuple(["s", 1])
    nested = frozenset(
        {
            frozenset({("a", frozenset({"b", "c"}))}),
            frozenset({("d", frozenset({"e", "f"}))}),
        }
    )
    return {
        "texts": {f"t{i}" for i in range(40)},
        "frozenset of texts": frozenset(f"f{i}" for i in range(40)),
        "bytes": {f"b{i}".encode() for i in range(40)},
        "numbers": {1, 9, 17, -3, 2**70, 1.5, 0.25, 7.0},
        "None and bools": {None, True, False, "x", "y"},
        "names": {int, str, float, len, print, dict, list, tuple},
        "tuples": {(f"k{i}", i, b"v", None, True) for i in range(30)},
        "frozensets in a set": {frozenset({f"a{i}", f"b{i}", i}) for i in range(20)}
        | {frozenset()},
        "tuples with frozensets": {
            (frozenset({f"x{i}", f"y{i}"}), f"z{i}") for i in range(20)
        },
        "nested": nested,
        "dataclasses": {Point(i, f"p{i}") for i in range(20)},
        "enums": {Color.RED, Color.GREEN, Color.BLUE},
        "dataclasses sent by value": {Spot(i, f"q{i}") for i in range(20)},
        "enums sent by value": {Shade.DARK, Shade.LIGHT, Shade.PALE},
        "a mix": {
            "a",
            b"a",
            1,
            1.5,
            None,
            False,
            ("t", 1),
            frozenset({"x", "y"}),
            int,
            Color.RED,
            Point(3, "c"),
        },
        "members seen before, inside and after": (
            shared,
            {shared, (shared, 3), ("q", 4), ("r", shared)},
            shared,
        ),
        "a member that holds another": {
            shared,
            (shared, "u"),
            ((shared, "u"), "v"),
            ("w", "x"),
        },
        "dataclasses sent by value that hold each other": _held_by_value(),
        "members in batches": {f"m{i}" for i in range(2500)},
        "tuples in batches": {(f"m{i}", i) for i in range(2500)},
        "dictionary with tuple and frozenset keys": {
            ("a", 1): frozenset({"x", "y"}),
            frozenset({"p", "q"}): {"r", "s"},
            "k": [frozenset({"u", "v"}), {("g", 1), ("h", 2)}],
        },
        "pydantic model": Pairs(
            pairs={(f"n{i}", i) for i in range(12)},
            tags=frozenset({"one", "two", "three"}),
        ),
        "pydantic models in a list": [
            Pairs(pairs={(f"n{i}", j) for i in range(4)}) for j in range(5)
        ],
        **alike(),
    }


def is_named_here(name: str, address: int) -> bool:
    """Whether a class or a type alias of that name lies at that address of this process."""
    for one in gc.get_objects():
        if id(one) == address and isinstance(one, type):
            return f"{one.__module__}.{one.__qualname__}" == name
        if id(one) == address and isinstance(one, typing.TypeAliasType):
            return f"{one.__module__}.{one.__name__}" == name
    return False


def engine(library: str) -> Any:
    """The module `incremental_python` from the shared object at `library`."""
    name = "incremental_python"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, library)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def by_loky(value: object) -> bytes:
    """As a stage's process is sent `value`: by loky's pickler."""
    loky.set_loky_pickler()
    return bytes(loky.backend.reduction.dumps(value))


def library() -> str:
    """The built module: `INCREMENTAL_PYTHON_LIB`, else `libincremental_python.so` in `release` of `CARGO_TARGET_DIR`, or
    of the crate's `target`."""
    given = os.environ.get("INCREMENTAL_PYTHON_LIB")
    if given:
        return given
    target = pathlib.Path(
        os.environ.get("CARGO_TARGET_DIR")
        or pathlib.Path(__file__).resolve().parents[1] / "target"
    )
    return str(target / "release" / "libincremental_python.so")


def digests(module: Any, pickle: bytes) -> list[str]:
    """`pickle_digests` of `pickle`, as a stage's process would be sent it."""
    random = set(
        typing.cast(
            "Any", cloudpickle.cloudpickle
        )._DYNAMIC_CLASS_TRACKER_BY_CLASS.values()
    )
    return list(
        module.pickle_digests(pickle, random=random, is_named=is_named_here, places=[])
    )


def both(module: Any, value: object) -> list[list[str]]:
    """The digests of `value` as cloudpickle and as loky's pickler write it."""
    return [digests(module, cloudpickle.dumps(value)), digests(module, by_loky(value))]


def main(library: str) -> None:
    """Prints the hash of a text in this process, and the digests of each of `values()`."""
    module = engine(library)
    found = {
        name: dict(zip(["cloudpickle", "loky"], both(module, value), strict=True))
        for name, value in values().items()
    }
    json.dump({"hash": hash("text"), "digests": found}, sys.stdout)
