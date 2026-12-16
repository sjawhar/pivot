"""The merge of interchangeable vertices before the canonical search (`_relation_reduced`) keeps
every isomorphism class and every holder's orbit.

Each test draws small labelled multigraphs whose vertices come in classes of copies: copies with
one label, one set of out-edges and one set of sources, which the reduction may merge. For a
graph and a second one, the reduced graphs' certificates, pinned (each holder labelled by its
owner) and unpinned, must agree with the unreduced graphs' on whether the two are isomorphic; and
two holders of one graph must share an orbit in its reduction exactly when they share one in the
graph itself. The second graph is the first with its vertices renumbered, with one class one copy
larger, with each edge into one class doubled, with one edge drawn from another class, or another
drawn graph.

The tests read private `fingerprint` functions, against `docs/contributing/testing.md`, because
no public surface shows the relation graphs the reduction reads.
"""

from __future__ import annotations

import dataclasses
import json
import random

import hypothesis
from hypothesis import strategies as st

from pivot import fingerprint

_SETTINGS = hypothesis.settings(max_examples=200, deadline=None, derandomize=True, database=None)
_LABELS = ("a", "b")
_EDGE_LABELS = ("x", "y")


@dataclasses.dataclass(frozen=True)
class _Template:
    """A graph before its copies are made: each class's label, its count of copies and whether
    it is a holder (holders are never copies of one another, so a holder class has one vertex),
    and each edge by its source class, its label, its target class and its count."""

    labels: tuple[str, ...]
    sizes: tuple[int, ...]
    holders: frozenset[int]
    edges: tuple[tuple[int, str, int, int], ...]


@st.composite
def _templates(draw: st.DrawFn) -> _Template:
    count = draw(st.integers(2, 6))
    labels = tuple(draw(st.sampled_from(_LABELS)) for _ in range(count))
    holders = frozenset(draw(st.sets(st.integers(1, count - 1), max_size=3)))
    sizes = tuple(
        1 if index == 0 or index in holders else draw(st.integers(1, 3)) for index in range(count)
    )
    edges = draw(
        st.lists(
            st.tuples(
                st.integers(0, count - 1),
                st.sampled_from(_EDGE_LABELS),
                st.integers(0, count - 1),
                st.integers(1, 2),
            ),
            max_size=8,
        )
    )
    return _Template(labels, sizes, holders, tuple(edges))


def _helper_graph(template: _Template) -> fingerprint._RelationGraph:
    """The graph `template` makes: each class's copies, and each template edge from every copy
    of its source to every copy of its target, as many times as its count. A holder's owner id
    is its class index, and its label says it is a holder, as a relation graph's does."""
    vertices = list[list[int]]()
    local = list[str]()
    for index, (label, size) in enumerate(zip(template.labels, template.sizes, strict=True)):
        vertices.append(list(range(len(local), len(local) + size)))
        local.extend([json.dumps(["holder", label]) if index in template.holders else label] * size)
    edges = [list[tuple[str, int]]() for _ in local]
    for source, label, target, count in template.edges:
        for start in vertices[source]:
            for end in vertices[target]:
                edges[start].extend([(label, end)] * count)
    holders = {index: vertices[index][0] for index in sorted(template.holders)}
    return fingerprint._RelationGraph(local, edges, holders)


def _helper_renumbered(graph: fingerprint._RelationGraph, seed: int) -> fingerprint._RelationGraph:
    """`graph` with every vertex but the root renumbered and every row of edges shuffled."""
    order = list(range(1, len(graph.local)))
    random.Random(seed).shuffle(order)
    places = {0: 0, **{vertex: place for place, vertex in enumerate(order, 1)}}
    local = [""] * len(graph.local)
    edges = [list[tuple[str, int]]() for _ in graph.local]
    for vertex, label in enumerate(graph.local):
        local[places[vertex]] = label
        row = [(edge, places[target]) for edge, target in graph.edges[vertex]]
        random.Random(seed + vertex).shuffle(row)
        edges[places[vertex]] = row
    holders = {identity: places[vertex] for identity, vertex in graph.holders.items()}
    return fingerprint._RelationGraph(local, edges, holders)


def _helper_certificates(graph: fingerprint._RelationGraph) -> tuple[str, str]:
    """The graph's certificate unpinned, and pinned: each holder labelled by its owner too."""
    pinned = list(graph.local)
    for identity, vertex in graph.holders.items():
        pinned[vertex] = json.dumps([pinned[vertex], identity])
    return (
        fingerprint._canonical_relation_digest(graph.local, graph.edges),
        fingerprint._canonical_relation_digest(pinned, graph.edges),
    )


def _helper_orbits(graph: fingerprint._RelationGraph) -> dict[int, str]:
    """Each holder's certificate with it alone marked: two holders share an orbit exactly when
    these are equal."""
    marked = dict[int, str]()
    for identity, vertex in graph.holders.items():
        local = list(graph.local)
        local[vertex] = json.dumps(["marked", local[vertex]])
        marked[identity] = fingerprint._canonical_relation_digest(local, graph.edges)
    return marked


def _helper_assert_reduction_agrees(
    first: fingerprint._RelationGraph, second: fingerprint._RelationGraph
) -> None:
    before = (_helper_certificates(first), _helper_certificates(second))
    reduced = (fingerprint._relation_reduced(first), fingerprint._relation_reduced(second))
    after = (_helper_certificates(reduced[0]), _helper_certificates(reduced[1]))
    for kind in (0, 1):
        same = before[0][kind] == before[1][kind]
        assert (after[0][kind] == after[1][kind]) is same, ("unpinned", "pinned")[kind]
    for graph, smaller in zip((first, second), reduced, strict=True):
        orbits, kept = _helper_orbits(graph), _helper_orbits(smaller)
        for one in orbits:
            for other in orbits:
                assert (kept[one] == kept[other]) is (orbits[one] == orbits[other]), (one, other)


def _helper_grown(template: _Template, place: int) -> _Template:
    """`template` with its `place`-th class of copies, root and holders aside, one copy larger."""
    classes = [index for index in range(1, len(template.sizes)) if index not in template.holders]
    if not classes:
        return template
    grown = classes[place % len(classes)]
    sizes = tuple(size + (index == grown) for index, size in enumerate(template.sizes))
    return dataclasses.replace(template, sizes=sizes)


def _helper_doubled(template: _Template, place: int) -> _Template:
    """`template` with the count of each edge into its `place`-th class doubled."""
    target = place % len(template.sizes)
    edges = tuple(
        (source, label, end, count * 2 if end == target else count)
        for source, label, end, count in template.edges
    )
    return dataclasses.replace(template, edges=edges)


def _helper_moved(template: _Template, place: int, source: int) -> _Template:
    """`template` with its `place`-th edge drawn from class `source` instead."""
    if not template.edges:
        return template
    index = place % len(template.edges)
    _, label, target, count = template.edges[index]
    moved = (source % len(template.sizes), label, target, count)
    return dataclasses.replace(
        template, edges=(*template.edges[:index], moved, *template.edges[index + 1 :])
    )


@_SETTINGS
@hypothesis.given(template=_templates(), seed=st.integers(0, 2**16))
def test_a_renumbered_graph_reduces_to_an_isomorphic_one(template: _Template, seed: int) -> None:
    graph = _helper_graph(template)
    _helper_assert_reduction_agrees(graph, _helper_renumbered(graph, seed))


@_SETTINGS
@hypothesis.given(template=_templates(), place=st.integers(0, 5))
def test_graphs_differing_in_one_class_size_stay_apart_reduced(
    template: _Template, place: int
) -> None:
    _helper_assert_reduction_agrees(
        _helper_graph(template), _helper_graph(_helper_grown(template, place))
    )


@_SETTINGS
@hypothesis.given(template=_templates(), place=st.integers(0, 5))
def test_graphs_differing_in_edge_multiplicity_into_a_class_stay_apart_reduced(
    template: _Template, place: int
) -> None:
    _helper_assert_reduction_agrees(
        _helper_graph(template), _helper_graph(_helper_doubled(template, place))
    )


@_SETTINGS
@hypothesis.given(template=_templates(), place=st.integers(0, 7), source=st.integers(0, 5))
# Two vertices each reached by an `x` edge from its own source, against both reached from one.
@hypothesis.example(
    template=_Template(
        ("a", "b", "b", "a", "a"), (1, 1, 1, 1, 1), frozenset(), ((1, "x", 3, 1), (2, "x", 4, 1))
    ),
    place=1,
    source=1,
)
def test_graphs_differing_in_one_edge_source_stay_apart_reduced(
    template: _Template, place: int, source: int
) -> None:
    """Vertices with one label and one set of out-edges whose in-edges carry one label from
    different sources are not interchangeable: moving the source of one such edge changes the
    graph, and must change its reduction."""
    _helper_assert_reduction_agrees(
        _helper_graph(template), _helper_graph(_helper_moved(template, place, source))
    )


@_SETTINGS
@hypothesis.given(first=_templates(), second=_templates())
def test_two_drawn_graphs_are_isomorphic_reduced_exactly_when_they_are(
    first: _Template, second: _Template
) -> None:
    _helper_assert_reduction_agrees(_helper_graph(first), _helper_graph(second))


def test_equal_copies_merge_into_one_vertex() -> None:
    """A root with five equal copies under it, each reaching one leaf, reduces to three
    vertices: the root, one for the copies and the leaf. So the canonical search meets the
    copies once, where it would meet each of them one at a time."""
    template = _Template(("a", "b", "a"), (1, 5, 1), frozenset(), ((0, "x", 1, 1), (1, "y", 2, 1)))
    reduced = fingerprint._relation_reduced(_helper_graph(template))
    assert len(reduced.local) == 3, reduced.local
