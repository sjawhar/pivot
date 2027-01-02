"""The digest of what a stage is sent is the same for equal sets in each process, and another one for other values.

The module under test is `set_values.library()`.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from typing import Any

import cloudpickle
import pytest

import set_values
from set_values import Color, Knot, Pairs, Plain, Point, class_of, function_of

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = ["0", "1", "2", "3", "42", "1234"]


@pytest.fixture(scope="module")
def module() -> Any:
    return set_values.engine(set_values.library())


def test_each_process_gives_the_same_digest() -> None:
    code = "import sys; sys.path.insert(0, sys.argv[1]); import set_values; set_values.main(sys.argv[2])"
    runs = []
    for seed in SEEDS:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, "-P", "-c", code, str(HERE), set_values.library()],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        runs.append(json.loads(done.stdout))
    assert len({run["hash"] for run in runs}) == len(SEEDS), (
        "the processes did not hash texts in other ways"
    )
    first = runs[0]["digests"]
    assert set(first) == set(set_values.values())
    unsteady = sorted(
        {
            f"{name} ({how})"
            for run in runs[1:]
            for name, by in run["digests"].items()
            for how, digest in by.items()
            if digest != first[name][how]
        }
    )
    assert not unsteady, f"another digest in another process: {unsteady}"


def _in_two_orders(firsts: list[Any], seconds: list[Any]) -> tuple[Any, Any]:
    """A value of each list, which a set of both holds in the order in which they came in."""
    for first in firsts:
        for second in seconds:
            if first != second and list(set([first, second])) != list(
                set([second, first])
            ):
                return first, second
    raise AssertionError("no two values that a set holds in either order")


def _holding_each_other(kind: type, count: int) -> dict[str, tuple[Any, Any]]:
    """`count` sets of two members of `kind` that hold each other, each beside an equal one that came in the other
    order. The pickle writes the member that comes first whole, with the other inside it, and the other as a
    reference: which one holds the other is the order of the set."""
    sets = {}
    for number in range(count):
        first, second = _in_two_orders(
            [kind(f"k{number}a{one}") for one in range(60)],
            [kind(f"k{number}b{one}") for one in range(60)],
        )
        object.__setattr__(first, "other", second)
        object.__setattr__(second, "other", first)
        sets[f"{kind.__name__}s that hold each other, {number}"] = (
            set([first, second]),
            set([second, first]),
        )
    return sets


def test_equal_sets_built_in_other_orders(module: Any) -> None:
    shared = tuple(["s", 1])
    numbers = range(60)
    a, b = _in_two_orders(
        [f"t{number}" for number in numbers], [f"t{number}" for number in numbers]
    )
    c, d = _in_two_orders(
        [(f"u{number}", number) for number in numbers],
        [(f"u{number}", 0) for number in numbers],
    )
    e, f = _in_two_orders(
        [frozenset({f"v{number}", number}) for number in numbers],
        [frozenset({f"v{number}"}) for number in numbers],
    )
    g, h = _in_two_orders(
        [(shared, f"w{number}") for number in numbers],
        [(shared, number) for number in numbers],
    )
    # One first value and 60 second ones leave about one hash seed in 60 with no pair, and the
    # test then ended before its first assertion (PYTHONHASHSEED=92 at 79069b2b865).
    _, holder = _in_two_orders([shared], [(shared, number) for number in range(400)])
    pairs = {
        "numbers": (set([1, 9]), set([9, 1])),
        "texts": (set([a, b]), set([b, a])),
        "tuples": (set([c, d]), set([d, c])),
        "frozensets": (frozenset([e, f]), frozenset([f, e])),
        "nested": (
            frozenset([frozenset([a, b]), (c, frozenset([1, 9]))]),
            frozenset([(c, frozenset([9, 1])), frozenset([b, a])]),
        ),
        "a member seen before": ([shared, set([g, h])], [shared, set([h, g])]),
        "a member that holds another": (set([shared, holder]), set([holder, shared])),
        # Each set's digest stood on which of the two came first, and so one of each two sets had another one. Those of a
        # class sent with its value are in `set_values.values()`: a pickle here would leave the class with cloudpickle for
        # the tests after these.
        **_holding_each_other(Knot, 8),
    }
    for name, (one, other) in pairs.items():
        assert one == other, name
        assert cloudpickle.dumps(one) != cloudpickle.dumps(other), (
            f"{name}: both pickles are the same"
        )
    differ = [
        name
        for name, (one, other) in pairs.items()
        if set_values.both(module, one) != set_values.both(module, other)
    ]
    assert not differ, (
        f"equal sets that came in another order have other digests: {differ}"
    )


def _ring(order: str) -> set[Knot]:
    """A member for each letter of `order`, which holds the member of the next letter."""
    made = {tag: Knot(tag) for tag in sorted(order)}
    for one, other in zip(order, order[1:] + order[0], strict=True):
        object.__setattr__(made[one], "other", made[other])
    return set(made.values())


def _paired(*pairs: str) -> set[Knot]:
    """A member for each letter, and the two of each pair hold each other."""
    return set().union(*(_ring(pair) for pair in pairs))


def _plain(count: int) -> list[Plain]:
    return [Plain() for _ in range(count)]


def _linked(count: int, *links: tuple[int, int]) -> set[Plain]:
    """Objects, and for each of `links` the first one holds the second one."""
    made = _plain(count)
    for one, other in links:
        made[one].held = made[other]
    return set(made)


def _pairs_of_alike() -> dict[str, tuple[Any, Any]]:
    """Two values each that differ only in what their pickles give the members of a set after they made them, or in which of
    their objects are one."""
    a, b, c = _plain(3)
    shared, other = [1], [1]
    first, second = class_of(1), class_of(2)
    return {
        "two functions of one code, one with another value": (
            {function_of(1), function_of(2)},
            {function_of(1), function_of(3)},
        ),
        "the values of two functions, each in the other one's place": (
            ({(function_of(1), "a"), (function_of(2), "b")}),
            ({(function_of(2), "a"), (function_of(1), "b")}),
        ),
        "two classes of one name, one with another value": (
            {class_of(1), class_of(2)},
            {class_of(1), class_of(3)},
        ),
        "two objects of one class and one of the other, and the reverse": (
            {first(), first(), second()},
            {first(), second(), second()},
        ),
        "one list in two objects, and a list for each": (
            {Plain(shared), Plain(shared)},
            {Plain(shared), Plain(other)},
        ),
        "which of the objects are in both sets": (
            ({a, b}, {b, c}),
            ({a, b}, {a, b, c}),
        ),
        "an object of the set outside of it, and one beside": (
            ({a, b}, a),
            ({a, b}, c),
        ),
        "a ring of six and two of three": (
            _linked(6, (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)),
            _linked(6, (0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)),
        ),
        "a function whose set has a member more": (
            {function_of({1, 2}), function_of({1})},
            {function_of({1, 2}), function_of({1, 2, 3})},
        ),
    }


@pytest.mark.parametrize("name", _pairs_of_alike())
def test_members_that_are_alike_count_with_all_that_they_hold(
    module: Any, name: str
) -> None:
    first, second = _pairs_of_alike()[name]
    for one, other in zip(
        set_values.both(module, first), set_values.both(module, second), strict=True
    ):
        assert one[0] != other[0]


def test_values_that_differ_have_other_digests(module: Any) -> None:
    one = tuple(["a", 1])
    copy = tuple(["a", 1])
    assert one == copy and one is not copy
    many = {f"m{i}" for i in range(2500)}
    pairs = {
        "{(1, 2), 3} and {(1, 3), 2}": ({(1, 2), 3}, {(1, 3), 2}),
        "a text and bytes": ({"a"}, {b"a"}),
        "1 and True": ({1}, {True}),
        "1 and 1.0": ({1}, {1.0}),
        "0.0 and -0.0": ({0.0}, {-0.0}),
        "a set and a frozenset": ({1, 2}, frozenset({1, 2})),
        "a set and a list": ({1, 2}, [1, 2]),
        "one member more": ({"a", "b"}, {"a", "b", "c"}),
        "one other member in batches": (many, (many - {"m7"}) | {"other"}),
        "nested frozensets": (
            frozenset({frozenset({1, 2}), frozenset({3})}),
            frozenset({frozenset({1}), frozenset({2, 3})}),
        ),
        "enum members": ({Color.RED, Color.GREEN}, {Color.RED, Color.BLUE}),
        "dataclasses": ({Point(1, "a"), Point(2, "b")}, {Point(1, "b"), Point(2, "a")}),
        "pydantic models": (
            Pairs(pairs={("a", 1), ("b", 2)}),
            Pairs(pairs={("a", 2), ("b", 1)}),
        ),
        "one object in two places of a list, and two equal ones": (
            [one, one],
            [one, copy],
        ),
        "one object in two members, and two equal ones": (
            {(one, 1), (one, 2)},
            {(one, 1), (copy, 2)},
        ),
        "one object in a member and after the set, and two equal ones": (
            ({(one, 1), ("b", 2)}, one),
            ({(one, 1), ("b", 2)}, copy),
        ),
        "one object before the set and in a member, and two equal ones": (
            (one, {(one, 1), ("b", 2)}),
            (one, {(copy, 1), ("b", 2)}),
        ),
        "the order of a dictionary": ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        "the order of a dictionary with tuple keys": (
            {("a", 1): 1, ("b", 2): 2},
            {("b", 2): 2, ("a", 1): 1},
        ),
        "the order of a dictionary with frozenset keys": (
            {frozenset({"a"}): 1, frozenset({"b"}): 2},
            {frozenset({"b"}): 2, frozenset({"a"}): 1},
        ),
        # Equal sets whose members hold each other in other ways
        "three in a ring, one way and the other": (_ring("xyz"), _ring("xzy")),
        "two pairs that hold each other, paired another way": (
            _paired("ab", "cd"),
            _paired("ac", "bd"),
        ),
    }
    same = [
        name
        for name, (first, second) in pairs.items()
        if any(
            x[0] == y[0]
            for x, y in zip(
                set_values.both(module, first),
                set_values.both(module, second),
                strict=True,
            )
        )
    ]
    assert not same, f"values that differ have the same digest: {same}"


# A pickle, a second one of an equal value, and the digest of both.
HELD = {
    "a text that comes again": (
        b"\x80\x05]\x94(\x8c\x06shared\x94\x8c\x03own\x94h\x01(h\x01K\x01G@\x04\x00\x00\x00\x00\x00\x00N\x88t\x94e.",
        b"\x80\x05]\x94(\x8c\x06shared\x94\x8c\x03own\x94\x8c\x06shared\x94(h\x03K\x01G@\x04\x00\x00\x00\x00\x00\x00N\x88t\x94e.",
        "60d068a7e9f4788de581a01fee89c0ff4e621f636508882649c336aca0b1e13f",
    ),
    "a set in another order": (
        b"\x80\x05}\x94(\x8c\x04tags\x94\x8f\x94(\x8c\x01y\x94\x8c\x01z\x94\x8c\x01x\x94\x90\x8c\x03one\x94\x8f\x94(\x8c\x04only\x94\x90u.",
        b"\x80\x05}\x94(\x8c\x04tags\x94\x8f\x94(\x8c\x01x\x94\x8c\x01y\x94\x8c\x01z\x94\x90\x8c\x03one\x94\x8f\x94(\x8c\x04only\x94\x90u.",
        "9f71fe747cf26eba1655bd09ca16fde876cd9c173766352efd90712ae83d98f1",
    ),
    "sets in a set": (
        b"\x80\x05\x8f\x94((\x8c\x01p\x94\x8c\x01q\x94\x91\x94(\x8c\x01r\x94\x91\x94\x90.",
        b"\x80\x05\x8f\x94((\x8c\x01r\x94\x91\x94(\x8c\x01q\x94\x8c\x01p\x94\x91\x94\x90.",
        "3700e8db71ba4785babb5a4d521b8aa27361489651bc96c22e638e6ea79b1f00",
    ),
    "a set with two objects that are alike": (
        b"\x80\x05\x8f\x94(\x8c\x08builtins\x94\x8c\x06object\x94\x93\x94)\x81\x94h\x03)\x81\x94\x8c\x01x\x94\x90.",
        b"\x80\x05\x8f\x94(\x8c\x01x\x94\x8c\x08builtins\x94\x8c\x06object\x94\x93\x94)\x81\x94h\x04)\x81\x94\x90.",
        "470f6870d09fb2c353e1bcd30f7bf40d6425efce7d1e2d985554ea7cd0f8b789",
    ),
    "paths of the project": (
        b"\x80\x05]\x94(\x8c\x18/work/project/data/a.txt\x94\x8c\x14/work/projects/b.txt\x94e.",
        b"\x80\x05]\x94(\x8c\x18/temp/project/data/a.txt\x94\x8c\x14/work/projects/b.txt\x94e.",
        "2baccbeb0d07addddc17ac911e78c78515e5a9d860278f21325e88d703c2d79c",
    ),
}


@pytest.mark.parametrize("name", HELD)
def test_a_digest_is_the_one_that_results_were_kept_under(
    module: Any, name: str
) -> None:
    """Another digest for the same pickle lets each unit of each project run once more."""
    *pickles, digest = HELD[name]
    places = [b"/work/project", b"/temp/project"]
    found = [
        module.pickle_digests(
            pickle, random=set(), is_named=lambda *_: False, places=[place]
        )[0]
        for pickle, place in zip(pickles, places, strict=True)
    ]
    assert found == [digest, digest]
