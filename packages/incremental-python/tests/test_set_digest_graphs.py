"""Random graphs of objects with sets: a graph has one digest in whatever order its objects are made and its sets are filled, and another
graph has another one. Objects without a hash of their own have their place in a set from their address."""

from __future__ import annotations

import itertools
import random
from typing import Any

import cloudpickle
import pytest

import set_values
from set_values import Plain, class_of, function_of

type Link = int | str
"""The number of a node, or a text."""
type Graph = list[tuple[str, list[Link]]]
"""Of each node: its kind, and what it holds."""

_FROZEN = ("tuple", "frozenset")
_KINDS = [
    ("object", "function", "class", "list", "set", *_FROZEN),
    ("object", "set", *_FROZEN),
    ("function", "class", "frozenset", "list"),
    ("object", "list", "set"),
    ("object", "frozenset"),
    ("function", "class", "set", "tuple"),
]


def _graph(rng: random.Random) -> tuple[Graph, int]:
    """A graph and its root. What is made at once holds only what comes before it, and a set holds nothing that has no hash."""
    choice, copies = rng.choice(_KINDS), rng.choice([1, 1, 2, 3])
    kinds = [
        rng.choice(choice) for _ in range(rng.randrange(2, 9) if copies == 1 else 3)
    ]
    graph: Graph = []
    for at, kind in enumerate(kinds):
        many = kind not in ("function", "class")
        links = [_link(rng, kinds, at) for _ in range(rng.randrange(4) if many else 1)]
        graph.append((kind, list(dict.fromkeys(links)) if "set" in kind else links))
    hashed = [at for at, kind in enumerate(kinds) if kind not in ("list", "set")]
    if copies == 1 or not hashed:
        return graph, rng.choice(
            [at for at, kind in enumerate(kinds) if "set" in kind] or [0]
        )
    # Copies that are alike in all, and sets that hold a node of each: what is one copy's has one order in all of them
    graph = [
        (
            kind,
            [
                link if isinstance(link, str) else link + copy * len(kinds)
                for link in links
            ],
        )
        for copy in range(copies)
        for kind, links in graph
    ]
    for _ in range(2):
        at = rng.choice(hashed)
        graph.append(("set", [at + copy * len(kinds) for copy in range(copies)]))
    return [*graph, ("list", [len(graph) - 2, len(graph) - 1])], len(graph)


def _link(rng: random.Random, kinds: list[str], at: int) -> Link:
    hashed = "set" in kinds[at] or kinds[at] == "tuple"
    pool = [
        one
        for one in range(at if kinds[at] in _FROZEN else len(kinds))
        if not hashed or kinds[one] not in ("list", "set")
    ]
    return (
        rng.choice(pool) if pool and rng.random() < 0.85 else f"text {rng.randrange(3)}"
    )


def _built(graph: Graph, root: int, rng: random.Random) -> tuple[Any, list[Any]]:
    """The object of `root`, and all of them: cloudpickle forgets the random name of a class with the class. The objects are
    made in a random order, and so are the sets."""
    made: dict[int, Any] = {}
    others = []

    def value(link: Link) -> Any:
        return link if isinstance(link, str) else made[link]

    makes = {
        "object": lambda: Plain([]),
        "function": lambda: function_of(None),
        "class": lambda: class_of(None),
        "list": list,
        "set": set,
    }
    for at in rng.sample(range(len(graph)), len(graph)):
        others.append([Plain() for _ in range(rng.randrange(5))])
        if graph[at][0] not in _FROZEN:
            made[at] = makes[graph[at][0]]()
    for at, (kind, links) in enumerate(graph):
        # Each has an object of its own, so that no two of them are equal
        if kind == "tuple":
            made[at] = (*map(value, links), Plain())
        elif kind == "frozenset":
            made[at] = frozenset([*map(value, rng.sample(links, len(links))), Plain()])
    for at, (kind, links) in enumerate(graph):
        if kind == "object":
            made[at].held.extend(map(value, links))
        elif kind == "function":
            made[at].__closure__[0].cell_contents = value(links[0])
        elif kind == "class":
            made[at].its = value(links[0])
        elif kind == "list":
            made[at].extend(map(value, links))
        elif kind == "set":
            for link in rng.sample(links, len(links)):
                made[at].add(value(link))
    return made[root], [made, others]


def _are_one_graph(first: Graph, second: Graph, root: int) -> bool:
    """Whether some order of the members of each set makes the two the same, from `root` on."""

    def go(pairs: list[tuple[Link, Link]], there: dict[int, int]) -> bool:
        if not pairs:
            return True
        (one, other), *rest = pairs
        if isinstance(one, str) or isinstance(other, str):
            return one == other and go(rest, there)
        if one in there or other in there.values():
            return there.get(one) == other and go(rest, there)
        (kind, links), (its_kind, its_links) = first[one], second[other]
        if kind != its_kind or len(links) != len(its_links):
            return False
        orders = itertools.permutations(its_links) if "set" in kind else [its_links]
        return any(
            go([*zip(links, order, strict=True), *rest], {**there, one: other})
            for order in orders
        )

    return go([(root, root)], {})


def _changed(graph: Graph, rng: random.Random) -> Graph:
    """The graph with one link that leads elsewhere."""
    kinds = [kind for kind, _ in graph]
    at = rng.choice([at for at, (_, links) in enumerate(graph) if links] or [0])
    links = list(graph[at][1])
    if links:
        links[rng.randrange(len(links))] = _link(rng, kinds, at)
    if "set" in kinds[at]:
        links = list(dict.fromkeys(links))
    return [*graph[:at], (kinds[at], links), *graph[at + 1 :]]


@pytest.mark.parametrize("part", range(4))
def test_a_graph_has_one_digest_and_another_graph_has_another_one(part: int) -> None:
    module = set_values.engine(set_values.library())
    moved, alike, others = [], [], 0

    def digest(graph: Graph, root: int, rng: random.Random) -> str:
        value, _held = _built(graph, root, rng)
        return set_values.digests(module, cloudpickle.dumps(value))[0]

    for seed in range(part, 1200, 4):
        rng = random.Random(seed)
        graph, root = _graph(rng)
        found = {digest(graph, root, rng) for _ in range(6)}
        if len(found) > 1:
            moved.append(seed)
        changed = _changed(graph, rng)
        is_one = _are_one_graph(graph, changed, root)
        others += not is_one
        if (digest(changed, root, rng) in found) != is_one:
            alike.append((seed, is_one))
    assert others > 50, "the graphs were not changed"
    assert not moved, f"graphs with several digests: {moved}"
    assert not alike, f"changed graphs, and whether they are the same one: {alike}"
