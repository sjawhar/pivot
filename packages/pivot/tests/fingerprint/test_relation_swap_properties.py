"""Property-based tests of the relation graphs under moves of eligible values.

Each generated stage reaches two to four holders of one code, whose values share one value key
(a second key too, at times), through a container that holds a copy of each holder's value beside
the holder. A move gives the holders other values: a permutation of them, or values drawn again.
The module is loaded again and the stage fingerprinted again. For every shape and every move:

- P1: the value-blind graph's certificate, with each holder pinned to its place, is the same
  before and after a move that leaves the same keys eligible, as nothing it labels may follow
  the values.
- P2: where the move is a permutation and the fallback fires, the exact graph's certificate is
  the same before and after it, so the fallback fires only where the exact graph cannot see the
  swap. A literal equal to an observation is masked as a copy would be, and no shape here writes
  one.
- P3: fingerprinting raises nothing, and the values its form builders visit and the characters
  `json.dumps` writes stay within bounds linear in the parts of the stage's container and in
  the text the stage's own walk writes for it.
- P4: a second fingerprint of the same source in this process, with the code hashes cached, gives
  the same certificates as the first.

The tests read private `fingerprint` functions, against `docs/contributing/testing.md`, because no
public surface shows the relation graphs, the orbit check or the form builders they bound.
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import json
import sys
import types
import typing

import hypothesis
import pytest
from hypothesis import strategies as st
from tests.fingerprint import source_races

from pivot import api, fingerprint

if typing.TYPE_CHECKING:
    import pathlib

    import pytest_mock

_SETTINGS = hypothesis.settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
)
_NAMES = "ABCD"
_WIDTH = 200

# Each kind of eligible value, as four distinct expressions of it: a tuple's is a call, as a
# literal tuple default is part of its holder's code, not an observation. An absence is a default
# each holder's source writes alike, `(1,)`, which records an explicit absence; a `present`
# holder gets another default at run time, so that move edits no source.
_KINDS: dict[str, tuple[str, ...]] = {
    "int": ("1", "2", "3", "7"),
    "str": ('"it\'s"', '"b\'x"', '"a\'b"', '"c\'d"'),
    "escaped": ('"a\\nb"', '"\\u00e9"', '"tab\\t"', '"\\u2603"'),
    "bytes": ('b"ab"', 'b"cd"', 'b"ef"', 'b"gh"'),
    "bool": ("True", "False"),
    "bool-int": ("True", "1", "False", "0"),
    "none": ("None", "1"),
    "float": ('float("nan")', 'float("inf")', '-float("inf")', "-0.0"),
    "tuple": ("tuple((1, 2))", "tuple((3,))", "tuple((4, 5))", "tuple((6,))"),
    "frozenset": ("frozenset({1})", "frozenset({2})", "frozenset({3})", "frozenset({4})"),
    "digits16": ("1234567890123456", "2345678901234567", "3456789012345678", "4567890123456789"),
    "intenum": ("Number.ONE", "Number.TWO", "Number.THREE", "Number.FOUR"),
    "strenum": ("Word.ONE", "Word.TWO", "Word.THREE", "Word.FOUR"),
    "library": ("math.floor", "math.ceil", "math.trunc", "math.fabs"),
    "absence": ("absent", "present"),
}

# Where each holder's value is written, as one holder's source and how `_copy` reads the value
# back. `{x}` is the value's expression and `{y}` the second key's parameter, where there is one.
_PRODUCERS: dict[str, tuple[str, str]] = {
    "default": (
        "\n\ndef _helper(x={x}{y}):\n    return x\n\n\n_H{index} = _helper\n",
        "holder.__defaults__[0]",
    ),
    "cell": ("\n_H{index} = _make({x})\n", "holder.__closure__[0].cell_contents"),
    "cache-parameters": (
        "\n\n@functools.lru_cache(maxsize={x})\ndef _helper():\n    return 0\n\n\n"
        + "_H{index} = _helper\n",
        'holder.cache_parameters()["maxsize"]',
    ),
    # A loader whose class a module name holds, each reading `X` of a base `_make_pick` makes.
    "loader": (
        "\n\nclass _Pick{index}(_make_pick({x})):\n    pass\n\n\n_H{index} = _Pick{index}()\n",
        "type(holder).X",
    ),
}
# The producers whose holder is a load of `held` (`held_loads.LOADS`, one per holder, each loaded
# as a project module is, so its source is read), which takes its value from `order`, the next
# one at each load: `held.read` reads the holder by its name in `held`, so every load's holder is
# reached by one name and writes one key, as two holders of one name would. Each is `held`'s
# definition of the holder after `VALUE`, and how `_copy` reads the value from `read`.
_HELD_PRODUCERS: dict[str, tuple[str, str]] = {
    "module": ("\n\ndef read():\n    return VALUE\n", 'holder.__globals__["VALUE"]'),
    "class-attribute": (
        "\n\nclass Holder:\n    VALUE = VALUE\n\n\ndef read():\n    return Holder.VALUE\n",
        'holder.__globals__["Holder"].VALUE',
    ),
    "dataclass-field": (
        "\n\n@dataclasses.dataclass\nclass Holder:\n    value: object = VALUE\n\n\n"
        + "def read():\n    return Holder.value\n",
        'holder.__globals__["Holder"].value',
    ),
    "partial": (
        "\n\ndef _leaf(value):\n    return value\n\n\nHOLDER = functools.partial(_leaf, VALUE)\n\n\n"
        + "def read():\n    return HOLDER()\n",
        'holder.__globals__["HOLDER"].args[0]',
    ),
    "model-config": (
        "\n\nclass Holder(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(title=VALUE)"
        + '\n\n    def title(self):\n        return self.model_config["title"]\n\n\n'
        + "def read():\n    return Holder().title()\n",
        'holder.__globals__["Holder"].model_config["title"]',
    ),
    "schema": (
        "\n\nclass Holder(pydantic.BaseModel):\n    value: object = VALUE\n\n\n"
        + "def read():\n    return Holder().value\n",
        'holder.__globals__["Holder"].model_fields["value"].default',
    ),
}
_PRODUCERS.update(
    (name, ("\nimport held_loads\n\n_H{index} = held_loads.LOADS[{index}].read\n", copy))
    for name, (_, copy) in _HELD_PRODUCERS.items()
)
# The kinds `order` writes on its own, for a `held` holder: neither enum, as those are the
# pipeline's classes.
_HELD_KINDS = (
    "int",
    "str",
    "escaped",
    "bytes",
    "bool",
    "bool-int",
    "none",
    "float",
    "tuple",
    "frozenset",
    "digits16",
    "library",
)
# The kinds a model's JSON schema writes.
_JSON_KINDS = ("int", "str", "escaped", "bool", "bool-int", "none", "digits16")
# The kinds each producer takes: a cache's size is an int, a model's title a string, a schema's
# default one that its JSON schema writes, and only a function's default is moved at run time.
_PRODUCER_KINDS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(_HELD_PRODUCERS, _HELD_KINDS),
    "cache-parameters": ("int",),
    "model-config": ("str", "escaped"),
    "schema": _JSON_KINDS,
    "default": tuple(_KINDS),
}
_HELD = """import dataclasses
import functools

import pydantic

import order
from pivot import loaders

VALUE = order.VALUES.pop(0)
"""

# Where each holder's copy sits, beside the holder, in the container `LABELLED`; `{item}` is
# what else the entry holds: a name, which tells the holders apart; `_DEEP`; `_BOX` or `Ns`,
# which refer back to the container through an instance attribute or a class namespace; a new
# `Box()`, distinct from every other entry's and written alike; or an empty tuple.
_PLACEMENTS: dict[str, str] = {
    "dict-key": "{{(_copy(h), {item}): h for h, name in zip(_HS, NAMES)}}",
    "dict-value": "{{h: (_copy(h), {item}) for h, name in zip(_HS, NAMES)}}",
    "name-key": "{{name: (_copy(h), {item}, h) for h, name in zip(_HS, NAMES)}}",
    "set-member": "frozenset((_copy(h), {item}, h) for h, name in zip(_HS, NAMES))",
    "tuple-in-member": "frozenset(((_copy(h), {item}), h) for h, name in zip(_HS, NAMES))",
    "nested-set": "frozenset(frozenset((h, {item})) for h, name in zip(_HS, NAMES))",
    "instance": "frozenset(Pair(_copy(h), {item}, h) for h, name in zip(_HS, NAMES))",
    "slots": "frozenset(SlotPair(_copy(h), {item}, h) for h, name in zip(_HS, NAMES))",
}
_MAPPINGS = ("dict-key", "dict-value", "name-key")
# The type that holds the entries: each wraps the placement's dict or frozenset.
_WRAPPERS: dict[str, str] = {
    "plain": "{container}",
    "ordered": "collections.OrderedDict({container})",
    "default": "collections.defaultdict(int, {container})",
    "proxy": "types.MappingProxyType({container})",
    "dict-subclass": "DictSub({container})",
    "counter": "collections.Counter({container})",
    "set": "set({container})",
    "frozenset-subclass": "FrozenSub({container})",
    "set-subclass": "SetSub({container})",
}
_MAPPING_WRAPPERS = ("plain", "ordered", "default", "proxy", "dict-subclass", "counter")
_SET_WRAPPERS = ("plain", "set", "frozenset-subclass", "set-subclass")

# How the stage reaches `LABELLED`, as extra source, what its partial binds and the return hint
# of `read`: through the partial itself; in `Annotated` metadata, directly or through a type
# alias, a generic alias, a `TypeVar`'s bound or default, a `NewType`, `Literal` or `Callable`
# arguments; in a pydantic field's `json_schema_extra` or a dataclass field's metadata; in the
# namespace of a class from source or of one with no source; or each holder as the attribute its
# value names, which only a `str` value can. A name computed from a value but not equal to it,
# such as `repr(v)` or `str(1)`, is a named limit of decision 3
# (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21,
# `test_shared_key_named_limits.py`), held as an expected failure below.
_ANNOTATED = "typing.Annotated[int, LABELLED]"
_ROUTES: dict[str, tuple[str, str, str]] = {
    "walk": ("", "LABELLED", "int"),
    "metadata": ("", "_HS", _ANNOTATED),
    "alias": (f"\ntype Meta = {_ANNOTATED}\n", "_HS", "Meta"),
    "generic-alias": ("", "_HS", f"list[{_ANNOTATED}]"),
    "typevar-bound": (f'\nT = typing.TypeVar("T", bound={_ANNOTATED})\n', "_HS", "T"),
    "typevar-default": (f'\nT = typing.TypeVar("T", default={_ANNOTATED})\n', "_HS", "T"),
    "newtype": (f'\nN = typing.NewType("N", {_ANNOTATED})\n', "_HS", "N"),
    "literal": ("", "_HS", "typing.Literal[LABELLED]"),
    "callable": ("", "_HS", f"typing.Callable[[{_ANNOTATED}], int]"),
    "pydantic-extra": (
        "\n\nclass Model(pydantic.BaseModel):\n"
        + '    field: int = pydantic.Field(0, json_schema_extra={"items": [_copy(h) for h in _HS]})\n',
        "_HS",
        "Model",
    ),
    "dataclass-metadata": (
        "\n\n@dataclasses.dataclass\nclass Config:\n"
        + '    field: int = dataclasses.field(default=0, metadata={"items": LABELLED})\n',
        "_HS",
        "Config",
    ),
    "class-source": ("\n\nclass Registry:\n    ITEMS = LABELLED\n", "_HS", "Registry"),
    "class-sourceless": (
        '\nRegistry = type("Registry", (), {"ITEMS": LABELLED})\n',
        "_HS",
        "Registry",
    ),
    "setattr-name": (
        "\n\nclass Names:\n    pass\n\n\n_NAMES = Names()\n"
        + "for h in _HS:\n    setattr(_NAMES, _copy(h), h)\n",
        "_NAMES",
        "int",
    ),
}

_HEAD = """import collections
import dataclasses
import enum
import functools
import math
import sys
import types
import typing

import pydantic

from pivot import Pipeline, loaders, stage

NAMES = {names!r}
_DEEP = 0
for _ in range({depth}):
    _DEEP = (_DEEP,)
{constants}

class Box:
    pass


class Ns:
    pass


class Pair:
    def __init__(self, *parts):
        self.parts = parts


class SlotPair:
    __slots__ = ("parts",)

    def __init__(self, *parts):
        self.parts = parts


class DictSub(dict):
    pass


class FrozenSub(frozenset):
    pass


class SetSub(set):
    pass


class Number(enum.IntEnum):
    ONE = 1
    TWO = 2
    THREE = 3
    FOUR = 4


class Word(enum.StrEnum):
    ONE = "one"
    TWO = "two"
    THREE = "three"
    FOUR = "four"


def _leaf(value):
    return value


def _make(value):
    def _helper():
        return value

    # Named as the function a decorator wraps, so each closure shares one key.
    _helper.__qualname__ = "_helper"
    return _helper


def _make_pick(value):
    class Pick(loaders.Reader[object]):
        X = value

        def load(self, path):
            return self.X

    return Pick


_BOX = Box()
"""
_TAIL = """
_HS = ({holders},)


def _copy(holder):
    return {copy}


LABELLED = {container}
_BOX.ref = LABELLED
Ns.ref = LABELLED
{selfref}WIDE = {wide}
{route}


def _helper_collect(*parts):
    return repr(parts)


_BOUND = functools.partial(_helper_collect, {bound}, WIDE)


def read() -> {annotation}:
    return 0


@stage
def result() -> str:
    return str((_BOUND(), read()))


with Pipeline("probe") as pipeline:
    result()
"""

type _Values = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _Shape:
    producer: str
    kind: str
    values: _Values
    second: _Values | None
    names: bool
    placement: str
    wrapper: str
    route: str
    item: str
    depth: int
    selfref: bool
    wide: bool
    moves: tuple[tuple[_Values, _Values | None], ...]

    def literal(self, value: str) -> str:
        """The expression a holder's source writes: the value's own, or the module constant that
        names it."""
        if not self.names:
            return value
        return f"_N{_KINDS[self.kind].index(value)}"

    def source(self, values: _Values, second: _Values | None) -> str:
        template, copy = _PRODUCERS[self.producer]
        holders = "".join(
            template.format(
                index=index,
                x="(1,)" if self.kind == "absence" else self.literal(value),
                y="" if second is None else f", y={self.literal(second[index])}",
            )
            for index, value in enumerate(values)
        )
        constants = "".join(
            f"_N{index} = {value}\n" for index, value in enumerate(_KINDS[self.kind])
        )
        extra, bound, annotation = _ROUTES[self.route]
        container = _WRAPPERS[self.wrapper].format(
            container=_PLACEMENTS[self.placement].format(item=self.item)
        )
        return (
            _HEAD.format(
                names=_NAMES[: len(values)],
                depth=self.depth,
                constants=constants if self.names else "",
            )
            + holders
            + _TAIL.format(
                holders=", ".join(f"_H{index}" for index in range(len(values))),
                copy=copy,
                container=container,
                selfref='LABELLED["self"] = LABELLED\n' if self.selfref else "",
                wide=f"{{(_BOX, i): i for i in range({_WIDTH})}}" if self.wide else "None",
                route=extra,
                bound=bound,
                annotation=annotation,
            )
        )

    def held(self) -> str:
        """The `held` module whose loads a `_HELD_PRODUCERS` holder is a name of."""
        return _HELD + _HELD_PRODUCERS.get(self.producer, _HELD_PRODUCERS["module"])[0]

    def order(self, values: _Values) -> str:
        """The `order` module a `held` holder's loads take their values from, in turn."""
        return f"import math\n\nVALUES = [{', '.join(values)}]\n"

    def parts(self) -> int:
        return 8 * len(self.values) + self.depth + (_WIDTH if self.wide else 0) + 16


@st.composite
def _shapes(draw: st.DrawFn) -> _Shape:
    producer = draw(st.sampled_from(sorted(_PRODUCERS)))
    kinds = _PRODUCER_KINDS.get(producer, tuple(kind for kind in _KINDS if kind != "absence"))
    kind = draw(st.sampled_from(sorted(kinds)))
    literals = _KINDS[kind]
    count = draw(st.integers(min_value=2, max_value=4))

    def values() -> _Values:
        return tuple(draw(st.sampled_from(literals)) for _ in range(count))

    first = values()
    hypothesis.assume(len(set(first)) > 1)
    two_keys = producer == "default" and kind != "absence" and draw(st.booleans())
    second = values() if two_keys else None
    names = kind != "absence" and producer not in _HELD_PRODUCERS and draw(st.booleans())
    placement = draw(st.sampled_from(sorted(_PLACEMENTS)))
    wrapper = draw(st.sampled_from(_MAPPING_WRAPPERS if placement in _MAPPINGS else _SET_WRAPPERS))
    # Pivot reads an `OrderedDict` only with keys whose order it can write.
    hypothesis.assume(wrapper != "ordered" or placement == "name-key")
    routes = [route for route in _ROUTES if route != "setattr-name" or kind in ("str", "escaped")]
    route = draw(st.sampled_from(routes))
    # A model's JSON schema writes its fields' extra, which holds the copies alone there.
    hypothesis.assume(route != "pydantic-extra" or kind in _JSON_KINDS)
    hypothesis.assume(route != "literal" or wrapper in ("plain", "frozenset-subclass"))
    hypothesis.assume(route != "literal" or placement not in _MAPPINGS)
    depth = draw(st.sampled_from((0, 2, 999, 1500, 4000)))
    item = draw(st.sampled_from(("name", "()", "_BOX", "Ns", "Box()", "_DEEP" if depth else "()")))
    # Equal copies beside equal items would be one dict key, and equal names one attribute, so
    # which holders the stage reaches would follow the values: a change of structure, which the
    # value-blind graph must see (`conftest.rewired_relations`), not a move. Every absence's copy
    # is taken at import, before the run-time defaults, so its copies are all equal.
    collapsing = route == "setattr-name" or (
        placement == "dict-key" and item not in ("name", "Box()")
    )
    selfref = (
        placement in _MAPPINGS
        and wrapper in ("plain", "ordered", "default", "dict-subclass")
        and draw(st.booleans())
    )
    moves = list[tuple[_Values, _Values | None]]()
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        if draw(st.booleans()):
            permutation = draw(st.permutations(range(count)))
            moved = tuple(first[index] for index in permutation)
            moved_second = None if second is None else tuple(second[i] for i in permutation)
        else:
            moved, moved_second = values(), values() if two_keys else None
        moves.append((moved, moved_second))
    for moved, _ in [(first, second), *moves]:
        distinct = len(set(moved)) == len(moved) and kind != "absence"
        hypothesis.assume(distinct or not collapsing)
    return _Shape(
        producer,
        kind,
        first,
        second,
        names,
        placement,
        wrapper,
        route,
        item,
        depth,
        selfref,
        draw(st.booleans()),
        tuple(moves),
    )


@dataclasses.dataclass
class _Fingerprint:
    blind: list[str]
    exact: list[str]
    fallback: bool
    visits: int
    written: int
    eligible: frozenset[str]
    text: int


@dataclasses.dataclass
class _GraphRecorder:
    """Each relation graph `fingerprint._relation_graph` builds, as the relation digest hashes it
    (`fingerprint._relation_reduced`), copied before the fallback's token relabels the exact
    graph's holders: whether it is the value-blind one, its labels, its edges and each holder's
    vertex by its owner's id."""

    build: typing.Callable[..., typing.Any]
    graphs: list[tuple[bool, list[str], list[list[tuple[str, int]]], dict[int, int]]] = (
        dataclasses.field(default_factory=list)
    )

    def __call__(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        graph = self.build(*args, **kwargs)
        arguments = inspect.signature(self.build).bind(*args, **kwargs).arguments
        reduced = fingerprint._relation_reduced(graph)
        self.graphs.append(
            (
                arguments["texts"].blind,
                list(reduced.local),
                [list(row) for row in reduced.edges],
                dict(reduced.holders),
            )
        )
        return graph


def _helper_fingerprint(
    route: source_races.Route,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
    values: _Values,
    second: _Values | None,
) -> _Fingerprint:
    """The stage's certificates after loading `shape`'s source for `values` and giving each
    `present` holder its default at run time: the value-blind graph's with each holder pinned to
    its place in `_HS`, by identity, which no move changes where two loads of one source would
    share a name and a line; the exact graph's; whether the orbit check found a symmetry; how many
    values its form builders visited; how many characters `json.dumps` wrote, which every text of
    a form takes, whoever writes it; the manifest's `values:` keys; and the length of the text the
    walk writes for the partial that binds the container."""
    project = route.path.parent
    (project / "order.py").write_text(shape.order(values))
    monkeypatch.delitem(sys.modules, "order", raising=False)
    held = source_races.Route(project, "held", "project")
    held.write(shape.held().encode())
    loads = types.ModuleType("held_loads")
    vars(loads)["LOADS"] = [
        held.load(monkeypatch) for _ in values if shape.producer in _HELD_PRODUCERS
    ]
    monkeypatch.setitem(sys.modules, "held_loads", loads)
    route.write(shape.source(values, second).encode())
    module = route.load(monkeypatch)
    pins = dict[int, int]()
    for place, (holder, value) in enumerate(zip(module._HS, values, strict=True)):
        pins[id(holder)] = place
        # A `held` reader's holder is the name it reads in its load of `held`, and a loader's the
        # base its class reads `X` from.
        for name in ("Holder", "HOLDER"):
            owner = getattr(holder, "__globals__", {}).get(name)
            if owner is not None:
                pins[id(owner)] = place
        if shape.producer == "loader":
            pins[id(type(holder).__bases__[0])] = place
        if value == "present":
            holder.__defaults__ = (2,)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    text = len(fingerprint._partial_forms(module._BOUND)[0].text)
    recorder = _GraphRecorder(fingerprint._relation_graph)
    patched = mocker.patch.object(fingerprint, "_relation_graph", recorder)
    orbits = mocker.spy(fingerprint, "_relation_orbit_fallback")
    visits = mocker.spy(fingerprint._FormBuilder, "enter")
    written = mocker.spy(json, "dumps")
    try:
        manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    finally:
        for mock in (patched, orbits, visits, written):
            mocker.stop(mock)
    counts = (visits.call_count, sum(len(text) for text in written.spy_return_list))
    certificates = dict[bool, list[str]]({True: [], False: []})
    for blind, local, edges, holders in recorder.graphs:
        if blind:
            for identity, index in holders.items():
                local[index] = json.dumps([local[index], pins.get(identity)])
        certificates[blind].append(fingerprint._canonical_relation_digest(local, edges))
    return _Fingerprint(
        sorted(certificates[True]),
        sorted(certificates[False]),
        any(found is not None for found in orbits.spy_return_list),
        *counts,
        frozenset(key for key in manifest if key.startswith("values:")),
        text,
    )


def _helper_moves_keep_the_value_blind_graph(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
) -> None:
    """P1 to P4 of the module docstring, for one shape and each of its moves."""
    monkeypatch.syspath_prepend(str(root))
    route = source_races.Route(root, "pipeline", "project")
    before = _helper_fingerprint(route, monkeypatch, mocker, shape, shape.values, shape.second)
    assert before.blind, "A stage with a shared eligible key builds a value-blind graph"
    again = _helper_fingerprint(route, monkeypatch, mocker, shape, shape.values, shape.second)
    assert (again.blind, again.exact) == (before.blind, before.exact), "P4: warm differs from cold"
    visits = 64 * shape.parts() + 4096
    # A deep value's text grows with its depth, and a key that refers back to the container
    # holds the container's text, so a bound linear in the parts and in the text the stage's own
    # walk writes for its partial admits each text written a bounded number of times, and no
    # text written once per level.
    characters = 2048 * shape.parts() + 64 * before.text + 65536
    for result in (before, again):
        assert result.visits <= visits, f"P3: {result.visits} values visited, bound {visits}"
        assert result.written <= characters, f"P3: {result.written} characters, bound {characters}"
    for moved, moved_second in shape.moves:
        after = _helper_fingerprint(route, monkeypatch, mocker, shape, moved, moved_second)
        # A move that leaves a key one value takes it out of the graph and out of the manifest,
        # so the manifest changes whatever the graph does.
        if after.eligible == before.eligible:
            assert after.blind == before.blind, f"P1: the value-blind graph followed {moved}"
        permuted = sorted(zip(moved, moved_second or moved, strict=True)) == sorted(
            zip(shape.values, shape.second or shape.values, strict=True)
        )
        if permuted and (before.fallback or after.fallback):
            assert after.exact == before.exact, f"P2: a needless fallback for {moved}"
        assert after.visits <= visits, f"P3: {after.visits} values visited, bound {visits}"
        assert after.written <= characters, f"P3: {after.written} characters, bound {characters}"


_PLAIN = _Shape(
    producer="default",
    kind="int",
    values=("1", "2"),
    second=None,
    names=False,
    placement="dict-key",
    wrapper="plain",
    route="walk",
    item="()",
    depth=0,
    selfref=False,
    wide=False,
    moves=(),
)


def _helper_shape(kind: str, values: _Values, moved: _Values, **axes: typing.Any) -> _Shape:
    """A shape with the plainest axes but those named."""
    return dataclasses.replace(_PLAIN, kind=kind, values=values, moves=((moved, None),), **axes)


# One shape of each class the value-blind graph can follow, run on every run so a sample that
# draws none of them still checks it: entries ordered by their copies inside a form the graph
# labels as text; holders reached through sibling sets that tie; and copies of an enum member or a
# library function, whose observation text is no form's text.
_CLASSES = (
    _helper_shape("bool", ("True", "False"), ("False", "True"), route="metadata", item="name"),
    _helper_shape("int", ("1", "1", "2"), ("1", "2", "1"), placement="nested-set"),
    _helper_shape("intenum", ("Number.ONE", "Number.TWO"), ("Number.TWO", "Number.ONE")),
    _helper_shape(
        "strenum",
        ("Word.ONE", "Word.TWO"),
        ("Word.TWO", "Word.ONE"),
        placement="set-member",
        route="metadata",
    ),
    _helper_shape(
        "library",
        ("math.floor", "math.ceil"),
        ("math.ceil", "math.floor"),
        placement="dict-value",
        item="name",
    ),
)


@_SETTINGS
@hypothesis.given(shape=_shapes())
@hypothesis.example(shape=_CLASSES[0])
@hypothesis.example(shape=_CLASSES[1])
@hypothesis.example(shape=_CLASSES[2])
@hypothesis.example(shape=_CLASSES[3])
@hypothesis.example(shape=_CLASSES[4])
def test_a_move_of_eligible_values_keeps_the_value_blind_graph_and_fires_no_needless_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
) -> None:
    """P1 to P4 of the module docstring, for one generated shape and each of its moves."""
    _helper_moves_keep_the_value_blind_graph(same_stat_project, monkeypatch, mocker, shape)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="A name computed from a value is a named limit of decision 3",
)
def test_keys_computed_from_values_are_a_named_limit(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A dict key computed from a holder's value, `str(v) + "!"`, equals no observation, so the
    value-blind graph does not mask it, and it moves with the value: P1 fails by design
    (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21)."""
    shape = _helper_shape("int", ("1", "2"), ("2", "1"))
    computed = dataclasses.replace(shape, item="str(_copy(h)) + '!'")
    _helper_moves_keep_the_value_blind_graph(same_stat_project, monkeypatch, mocker, computed)


def test_each_producer_and_route_builds_a_value_blind_graph(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Each producer gives its holders a shared eligible key, and each route keeps it, so no
    axis of the generator tests only stages with no value-blind graph."""
    monkeypatch.syspath_prepend(str(same_stat_project))
    route = source_races.Route(same_stat_project, "pipeline", "project")
    for producer, way in itertools.chain(
        ((producer, "metadata") for producer in _PRODUCERS),
        (("default", way) for way in _ROUTES if way != "setattr-name"),
    ):
        kind = _PRODUCER_KINDS.get(producer, ("int",))[0]
        values = _KINDS[kind][:2]
        shape = _helper_shape(kind, values, values[::-1], producer=producer, route=way)
        found = _helper_fingerprint(route, monkeypatch, mocker, shape, values, None)
        assert found.blind, f"{producer} through {way} builds no value-blind graph"
