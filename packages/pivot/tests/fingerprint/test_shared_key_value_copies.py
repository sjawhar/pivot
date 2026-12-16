from __future__ import annotations

import gc
import logging
import sys
import typing

import pytest
from tests.fingerprint import source_races
from tests.fingerprint import test_shared_key_hint_routes as routes

from pivot import api, fingerprint, loaded_source

if typing.TYPE_CHECKING:
    import pathlib
    import types

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

# Each load of `held` runs this one source and takes its tag and value from `order`, so a source
# edit of `order` moves the values between the loads. Only the tag, which the alias hides, tells
# their namespaces apart; `read` weights its amount by it, so the stage's output shows the
# pairing.
_HELD_TEMPLATE = """import sys
import typing

import order

META, {name} = order.METAS.pop(0)

type Alias = typing.Annotated[int, META]


def hinted() -> Alias:
    return 0


def read({parameters}):
    meta = typing.get_type_hints(hinted, include_extras=True)["return"].__value__.__metadata__[0]
    return {amount} * (1 if meta == "left" else 2)


order.LOADS.append(sys.modules[__name__])
"""
_VALUE_HELD_SOURCE = _HELD_TEMPLATE.format(name="VALUE", parameters="", amount="VALUE").encode()
_SUM_HELD_SOURCE = _HELD_TEMPLATE.format(name="VALUE", parameters="", amount="sum(VALUE)").encode()
# `read` weighs the length of its load's value's repr, so any scalar type can be the value.
_LENGTH_HELD_SOURCE = _HELD_TEMPLATE.format(
    name="VALUE", parameters="", amount="len(repr(VALUE))"
).encode()
_NAME_HELD_SOURCE = _HELD_TEMPLATE.format(name="NAME", parameters="", amount="len(NAME)").encode()
# `read` holds its load's value as its default, so the value sits in `read`'s own form.
_DEFAULT_HELD_SOURCE = _HELD_TEMPLATE.format(
    name="VALUE", parameters="value=VALUE", amount="value"
).encode()
# The tag of each load, in the order `order` gives the loads their values.
_TAGS = ("left", "right", "mid")
_PIPELINE_HEAD = """import functools

import order
from pivot import Pipeline, stage

H0, H1 = order.LOADS
"""
_PIPELINE_TAIL = """

@stage
def result() -> str:
    return str({output})


with Pipeline("probe") as pipeline:
    result()
"""
_ENTRIES_PIPELINE_TEMPLATE = (
    _PIPELINE_HEAD
    + """

def _helper_collect(entries):
    pairs = entries.items() if type(entries) is dict else entries
    return sum(reader() for _, reader in pairs)


_BOUND = functools.partial(_helper_collect, {container})
"""
    + _PIPELINE_TAIL.replace("{output}", "_BOUND()")
)
_REGISTRY_PIPELINE_SOURCE = (
    _PIPELINE_HEAD
    + """

class Registry:
    pass


setattr(Registry, H0.NAME, H0.read)
setattr(Registry, H1.NAME, H1.read)
"""
    + _PIPELINE_TAIL.format(output="Registry.a() + 10 * Registry.b()")
)
_GLOBALS_PIPELINE_SOURCE = (
    _PIPELINE_HEAD
    + """
globals()[H0.NAME] = H0.read
globals()[H1.NAME] = H1.read
"""
    + _PIPELINE_TAIL.format(output="a() + 10 * b()")
)
_CROSSED_NAMES_PIPELINE_SOURCE = (
    _PIPELINE_HEAD
    + """

class Registry:
    pass


setattr(Registry, H1.NAME, H0.read)
setattr(Registry, H0.NAME, H1.read)
"""
    + _PIPELINE_TAIL.format(output="Registry.a() + 10 * Registry.b()")
)
_POSITIONS_PIPELINE_SOURCE = (
    _PIPELINE_HEAD
    + """

def _helper_pick(readers):
    return readers[0]() + 10 * readers[1]()


_BOUND = functools.partial(_helper_pick, (H0.read, H1.read))
"""
    + _PIPELINE_TAIL.format(output="_BOUND()")
)
_CROSSED_COPIES_SOURCE = _ENTRIES_PIPELINE_TEMPLATE.format(
    container="{H1.VALUE: H0.read, H0.VALUE: H1.read}"
)
_WEIGHTED_PIPELINE_TEMPLATE = (
    _PIPELINE_HEAD
    + """

def _helper_weighted(pairs):
    return sum(weight * reader() for weight, reader in pairs)


_BOUND = functools.partial(_helper_weighted, {container})
"""
    + _PIPELINE_TAIL.replace("{output}", "_BOUND()")
)
_TRIPLES_PIPELINE_TEMPLATE = (
    _PIPELINE_HEAD
    + """

def _helper_triples(triples):
    return sum(value * reader() * weight for value, reader, weight in triples)


_BOUND = functools.partial(_helper_triples, {container})
"""
    + _PIPELINE_TAIL.replace("{output}", "_BOUND()")
)
# `make_key` gives a new function of one code on each call, so keys it makes write one form.
_NESTED_PIPELINE_TEMPLATE = (
    _PIPELINE_HEAD
    + """

def make_key():
    def _key():
        return 0

    return _key


def _helper_nested(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(value * reader() for _, (value, reader) in items)


_BOUND = functools.partial(_helper_nested, {container})
"""
    + _PIPELINE_TAIL.replace("{output}", "_BOUND()")
)
# One factory makes both classes, so a member that holds one writes it by the name they share,
# its identity digest masked in the value-blind graph: the key of the dict each class's `d` holds
# sits in the class's namespace, outside the members' forms. Pivot refuses a class attribute
# that is a dict, so `d` binds the dict in a partial, whose arguments the walk reads.
_CLASS_DICTS_PIPELINE_TEMPLATE = (
    _PIPELINE_HEAD
    + """

def _helper_keyed(entries):
    return sum(key * reader() for key, reader in entries.items())


def _helper_class(reader):
    class R:
        d = functools.partial(_helper_keyed, {{1: reader}})

        @classmethod
        def total(cls):
            return cls.d()

    return R


R1 = _helper_class(H0.read)
R2 = _helper_class(H1.read)


def _helper_totals(totals):
    return sum(total() for total in totals)


_BOUND = functools.partial(_helper_totals, {container})
"""
    + _PIPELINE_TAIL.replace("{output}", "_BOUND()")
)
_VALUE_KEY = "values:const:held.VALUE"
_NAME_KEY = "values:const:held.NAME"
_DEFAULT_KEY = "values:default:held.read.value"
# The values 2 and 3 equal no index on the walk's path (`args[0]`, a tuple's 0 and 1), so no
# index equals a holder's value by chance.
_SCALAR_MOVES = [
    pytest.param((2, 3), (3, 2), ("8", "7"), id="forward"),
    pytest.param((3, 2), (2, 3), ("7", "8"), id="reverse"),
]
_MOVE_NAMES = ("before", "after", "outputs")
# Two values of each scalar type but `int` (`_SCALAR_MOVES`) whose reprs differ in length, and
# the stage's output for the first pair and for it reversed: the left load weighs its length by
# 1, the right by 2.
_TYPED_MOVES = [
    pytest.param(values, values[::-1], outputs, id=f"{name}-{direction}")
    for name, pair, pair_outputs in (
        ("str", ("ab", "abc"), ("14", "13")),
        ("bytes", (b"ab", b"abc"), ("17", "16")),
        ("float", (2.5, 13.5), ("11", "10")),
        ("bool", (True, False), ("14", "13")),
        ("none", (None, 23), ("8", "10")),
    )
    for direction, values, outputs in (
        ("forward", pair, pair_outputs),
        ("reverse", pair[::-1], pair_outputs[::-1]),
    )
]


def _helper_import(route: source_races.Route) -> types.ModuleType:
    """A new module object of `route`'s file, in `sys.modules` in place of the last, which no
    monkeypatch keeps for its undo."""
    return source_races.import_with(route.name, route.loader(), str(route.path))


def _helper_routes(root: pathlib.Path) -> tuple[source_races.Route, ...]:
    return tuple(
        source_races.Route(root, name, "project") for name in ("order", "held", "pipeline")
    )


def _helper_write_order(root: pathlib.Path, values: tuple[object, ...]) -> None:
    metas = list(zip(_TAGS, values, strict=False))
    source_races.Route(root, "order", "project").write(f"METAS = {metas!r}\nLOADS = []\n".encode())


def _helper_load_held(held: source_races.Route, loads: int) -> None:
    for _ in range(loads):
        _helper_import(held)


def _helper_reimport(root: pathlib.Path, loads: int) -> types.ModuleType:
    """Re-import `order`, the `loads` loads of `held` and the pipeline as watch mode does: the
    session drops the old modules (`sys.modules`, then `loaded_source.prune`), and new module
    objects run the files."""
    order, held, pipeline = _helper_routes(root)
    for route in (pipeline, held, order):
        del sys.modules[route.name]
    loaded_source.prune()
    # This cache keeps the old stage function, and through its globals the old modules, alive
    # after a re-import, a retention outside the fallback's labels that BET-36 files
    # (dispatch://BET-36/comment/65565314-b595-4081-a639-b7f0a54a0ee9).
    fingerprint._getclosurevars_cache.clear()
    gc.collect()
    _helper_import(order)
    _helper_load_held(held, loads)
    return _helper_import(pipeline)


def _helper_step(
    module: types.ModuleType,
    caplog: pytest.LogCaptureFixture,
    fallbacks: int,
    value_key: str | None,
) -> tuple[str, dict[str, str]]:
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    return info["func"](), routes._helper_metadata_manifest(info, caplog, fallbacks, value_key)


def _helper_steps(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sources: tuple[bytes, bytes],
    values: tuple[tuple[object, ...], tuple[object, ...]],
    fallbacks: int,
    value_key: str | None,
) -> list[tuple[str, dict[str, str]]]:
    """The output and manifest of the stage `sources` (held, pipeline) define, after `order` gives
    the loads `values`' first tuple, one load of `held` per value, after an unchanged re-import,
    and after a source edit of `order` that gives them its second tuple, each fingerprint warning
    of the fallback `fallbacks` times."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    loads = len(values[0])
    order, held, pipeline = _helper_routes(root)
    held.write(sources[0])
    pipeline.write(sources[1])
    _helper_write_order(root, values[0])
    order.load(monkeypatch)
    held.load(monkeypatch)
    _helper_load_held(held, loads - 1)
    steps = [_helper_step(pipeline.load(monkeypatch), caplog, fallbacks, value_key)]
    steps.append(_helper_step(_helper_reimport(root, loads), caplog, fallbacks, value_key))
    _helper_write_order(root, values[1])
    steps.append(_helper_step(_helper_reimport(root, loads), caplog, fallbacks, value_key))
    return steps


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("{H0.VALUE: H0.read, H1.VALUE: H1.read}", 1, id="dict-keys"),
        pytest.param("{(H0.VALUE,): H0.read, (H1.VALUE,): H1.read}", 1, id="tuple-keys"),
        # A tuple key whose first item is "bytes" is written as `["bytes", [...]]`, as a
        # `bytes` scalar's form is, with a list where a scalar's repr would be.
        pytest.param(
            '{("bytes", (H0.VALUE,)): H0.read, ("bytes", (H1.VALUE,)): H1.read}',
            1,
            id="bytes-tag-keys",
        ),
        pytest.param(
            "frozenset(((H0.VALUE, H0.read), (H1.VALUE, H1.read)))", 1, id="frozenset-pairs"
        ),
        pytest.param("((H0.VALUE, H0.read), (H1.VALUE, H1.read))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(_MOVE_NAMES, _SCALAR_MOVES)
def test_module_scalars_copied_into_keys_or_members_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[int, int],
    after: tuple[int, int],
    outputs: tuple[str, str],
) -> None:
    """A dict key, a tuple key or a set member that copies the module scalar of the holder its
    entry reaches moves with the value, also in a tuple whose first item is "bytes", which its
    form writes as a `bytes` scalar's is, so it cannot tell the two namespaces apart: a source edit
    of `order` that moves the values takes the fallback, which reruns the stage on every
    re-import. In a tuple each holder keeps its position, so the move changes the manifest
    with no fallback, and an unchanged re-import keeps it."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_VALUE_HELD_SOURCE, _ENTRIES_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _VALUE_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("{H0.VALUE: H0.read, H1.VALUE: H1.read}", 1, id="dict-keys"),
        pytest.param("{(H0.VALUE,): H0.read, (H1.VALUE,): H1.read}", 1, id="tuple-keys"),
        pytest.param(
            "frozenset(((H0.VALUE, H0.read), (H1.VALUE, H1.read)))", 1, id="frozenset-pairs"
        ),
        pytest.param("((H0.VALUE, H0.read), (H1.VALUE, H1.read))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(_MOVE_NAMES, _TYPED_MOVES)
def test_scalars_of_each_type_copied_into_keys_or_members_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[object, object],
    after: tuple[object, object],
    outputs: tuple[str, str],
) -> None:
    """A copy of a holder's value is a copy whatever its scalar type: a `bytes` value, which a
    form writes as `["bytes", <repr>]` and the manifest as its repr, is masked as a `str`, `float`,
    `bool` or `None` value is, so a move of the values takes the fallback. The tuple control
    changes the manifest with no fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_LENGTH_HELD_SOURCE, _ENTRIES_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _VALUE_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("{H0.VALUE: H0.read, H1.VALUE: H1.read}", 1, id="dict-keys"),
        pytest.param("((H0.VALUE, H0.read), (H1.VALUE, H1.read))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(
    _MOVE_NAMES,
    [
        pytest.param(((1, 2), (3, 4)), ((3, 4), (1, 2)), ("17", "13"), id="forward"),
        pytest.param(((3, 4), (1, 2)), ((1, 2), (3, 4)), ("13", "17"), id="reverse"),
    ],
)
def test_a_tuple_value_used_as_a_key_reruns_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[tuple[int, int], tuple[int, int]],
    after: tuple[tuple[int, int], tuple[int, int]],
    outputs: tuple[str, str],
) -> None:
    """A key that is a holder's whole tuple value, though no scalar in it equals that value, is a
    copy too: a source edit of `order` that moves the tuples takes the fallback, which reruns the
    stage on every re-import. The tuple control changes the manifest with no fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_SUM_HELD_SOURCE, _ENTRIES_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _VALUE_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param(
            "{H0.VALUE: (H0.VALUE, H0.read), H1.VALUE: (H1.VALUE, H1.read)}", 1, id="dict"
        ),
        pytest.param(
            "((H0.VALUE, (H0.VALUE, H0.read)), (H1.VALUE, (H1.VALUE, H1.read)))",
            0,
            id="tuple-control",
        ),
        pytest.param(
            "{make_key(): (H0.VALUE, H0.read), make_key(): (H1.VALUE, H1.read)}",
            1,
            id="tied-keys",
        ),
        pytest.param(
            "((make_key(), (H0.VALUE, H0.read)), (make_key(), (H1.VALUE, H1.read)))",
            0,
            id="tied-keys-tuple-control",
        ),
    ],
)
@pytest.mark.parametrize(
    _MOVE_NAMES,
    [
        pytest.param((2, 3), (3, 2), ("22", "17"), id="forward"),
        pytest.param((3, 2), (2, 3), ("17", "22"), id="reverse"),
    ],
)
def test_copies_inside_dict_values_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[int, int],
    after: tuple[int, int],
    outputs: tuple[str, str],
) -> None:
    """In `{h0.VALUE: (h0.VALUE, h0.read), h1.VALUE: (h1.VALUE, h1.read)}` each key and the first
    item of each dict value copy the value of the holder the entry reaches. The value-blind graph
    masks every part of a form that equals an observation of the shared key, in a dict value as
    in a key, so the entries tie: a source edit of `order` that swaps the values takes the
    fallback, which reruns the stage on every re-import. In
    `{make_key(): (h0.VALUE, h0.read), make_key(): (h1.VALUE, h1.read)}` the keys, two functions
    of one code, tie exactly, so the graph writes each entry's value form, where only the masked
    copies keep the entries tied. The tuple controls keep their indices and change the manifest
    with no fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_VALUE_HELD_SOURCE, _NESTED_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _VALUE_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("pipeline_source", "fallbacks", "before", "after", "outputs"),
    [
        pytest.param(
            _REGISTRY_PIPELINE_SOURCE,
            1,
            ("a", "b"),
            ("b", "a"),
            ("21", "12"),
            id="setattr-registry-forward",
        ),
        pytest.param(
            _REGISTRY_PIPELINE_SOURCE,
            1,
            ("b", "a"),
            ("a", "b"),
            ("12", "21"),
            id="setattr-registry-reverse",
        ),
        pytest.param(
            _GLOBALS_PIPELINE_SOURCE, 1, ("a", "b"), ("b", "a"), ("21", "12"), id="globals-forward"
        ),
        pytest.param(
            _GLOBALS_PIPELINE_SOURCE, 1, ("b", "a"), ("a", "b"), ("12", "21"), id="globals-reverse"
        ),
        pytest.param(
            _POSITIONS_PIPELINE_SOURCE,
            0,
            ("a", "b"),
            ("b", "a"),
            ("21", "21"),
            id="tuple-control-forward",
        ),
        pytest.param(
            _POSITIONS_PIPELINE_SOURCE,
            0,
            ("b", "a"),
            ("a", "b"),
            ("21", "21"),
            id="tuple-control-reverse",
        ),
    ],
)
def test_names_set_from_holder_values_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    pipeline_source: str,
    fallbacks: int,
    before: tuple[str, str],
    after: tuple[str, str],
    outputs: tuple[str, str],
) -> None:
    """A class attribute or a global named by a holder's `NAME` (`setattr(Registry, h.NAME, ...)`,
    `globals()[h.NAME] = ...`) is a step label that copies the value, so a source edit of `order`
    that moves the names takes the fallback, which reruns the stage on every re-import. The
    control reads the same holders by position and changes the manifest with no fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_NAME_HELD_SOURCE, pipeline_source.encode()),
        (before, after),
        fallbacks,
        _NAME_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the names must change the manifest"


_CROSSED_NAMES = ("sources", "value_key", "fallbacks", "before", "after", "outputs")
_CROSSED_COPIES_CASE = (_VALUE_HELD_SOURCE, _CROSSED_COPIES_SOURCE.encode())
_CROSSED_COPIES_CONTROL = (
    _VALUE_HELD_SOURCE,
    _ENTRIES_PIPELINE_TEMPLATE.format(
        container="((H1.VALUE, H0.read), (H0.VALUE, H1.read))"
    ).encode(),
)
_CROSSED_NAMES_CASE = (_NAME_HELD_SOURCE, _CROSSED_NAMES_PIPELINE_SOURCE.encode())
_CROSSED_NAMES_CONTROL = (
    _NAME_HELD_SOURCE,
    _ENTRIES_PIPELINE_TEMPLATE.format(
        container="((H1.NAME, H0.read), (H0.NAME, H1.read))"
    ).encode(),
)


@pytest.mark.parametrize(
    _CROSSED_NAMES,
    [
        pytest.param(
            _CROSSED_COPIES_CASE,
            _VALUE_KEY,
            1,
            (2, 3),
            (3, 2),
            ("8", "7"),
            id="crossed-copies-forward",
        ),
        pytest.param(
            _CROSSED_COPIES_CASE,
            _VALUE_KEY,
            1,
            (3, 2),
            (2, 3),
            ("7", "8"),
            id="crossed-copies-reverse",
        ),
        pytest.param(
            _CROSSED_COPIES_CONTROL,
            _VALUE_KEY,
            0,
            (2, 3),
            (3, 2),
            ("8", "7"),
            id="copies-tuple-control-forward",
        ),
        pytest.param(
            _CROSSED_COPIES_CONTROL,
            _VALUE_KEY,
            0,
            (3, 2),
            (2, 3),
            ("7", "8"),
            id="copies-tuple-control-reverse",
        ),
        pytest.param(
            _CROSSED_NAMES_CASE,
            _NAME_KEY,
            1,
            ("a", "b"),
            ("b", "a"),
            ("12", "21"),
            id="crossed-names-forward",
        ),
        pytest.param(
            _CROSSED_NAMES_CASE,
            _NAME_KEY,
            1,
            ("b", "a"),
            ("a", "b"),
            ("21", "12"),
            id="crossed-names-reverse",
        ),
        pytest.param(
            _CROSSED_NAMES_CONTROL,
            _NAME_KEY,
            0,
            ("a", "b"),
            ("b", "a"),
            ("3", "3"),
            id="names-tuple-control-forward",
        ),
        pytest.param(
            _CROSSED_NAMES_CONTROL,
            _NAME_KEY,
            0,
            ("b", "a"),
            ("a", "b"),
            ("3", "3"),
            id="names-tuple-control-reverse",
        ),
    ],
)
def test_labels_copied_crosswise_from_holder_values_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sources: tuple[bytes, bytes],
    value_key: str,
    fallbacks: int,
    before: tuple[object, object],
    after: tuple[object, object],
    outputs: tuple[str, str],
) -> None:
    """A dict key or a class attribute name that copies the value of the other holder, not of
    the one its entry reaches (`{h1.VALUE: h0.read, h0.VALUE: h1.read}`,
    `setattr(Registry, h1.NAME, h0.read)`), still equals an observation of the shared key, so the
    value-blind graph masks it whichever holder it reaches: a source edit of `order` that moves
    the values takes the fallback, which reruns the stage on every re-import. The tuple controls
    hold the same crossed copies by position and change the manifest with no fallback."""
    steps = _helper_steps(
        same_stat_project, monkeypatch, caplog, sources, (before, after), fallbacks, value_key
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("frozenset(((2, H0.read), (2, H1.read)))", 1, id="frozenset-pairs"),
        pytest.param("((2, H0.read), (2, H1.read))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(
    _MOVE_NAMES,
    [
        pytest.param((2, 3), (3, 2), ("16", "14"), id="forward"),
        pytest.param((3, 2), (2, 3), ("14", "16"), id="reverse"),
    ],
)
def test_tied_members_mask_a_copy_in_every_member(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[int, int],
    after: tuple[int, int],
    outputs: tuple[str, str],
) -> None:
    """In `frozenset(((2, h0.read), (2, h1.read)))` the literal 2 equals one holder's value, an
    observation of the shared key, so the value-blind graph masks it in both members alike and
    they stay tied: a source edit of `order` that moves the values takes the fallback, which
    reruns the stage on every re-import. The tuple control keeps its indices and changes the
    manifest with no fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_VALUE_HELD_SOURCE, _WEIGHTED_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _VALUE_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("frozenset(((1, H0.read), (1, H1.read)))", 1, id="frozenset-pairs"),
        pytest.param("((1, H0.read), (1, H1.read))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(
    _MOVE_NAMES,
    [
        pytest.param((1, 2), (2, 1), ("5", "4"), id="forward"),
        pytest.param((2, 1), (1, 2), ("4", "5"), id="reverse"),
    ],
)
def test_a_literal_beside_readers_that_hold_their_values_reruns_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[int, int],
    after: tuple[int, int],
    outputs: tuple[str, str],
) -> None:
    """Each `read` holds its load's value as its default, which makes `read` the holder, written
    in a member's form without its state; the literal 1 of the members `(1, h0.read)` and
    `(1, h1.read)` equals one holder's value, so the value-blind graph masks it in both members,
    whichever holder each reaches, and they tie: a source edit of `order` that moves the values
    takes the fallback, which reruns the stage on every re-import. The tuple control changes the
    manifest with no fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_DEFAULT_HELD_SOURCE, _WEIGHTED_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _DEFAULT_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param(
            "frozenset(((H0.VALUE, H0.read, 2), (H1.VALUE, H1.read, 2)))", 1, id="frozenset"
        ),
        pytest.param("((H0.VALUE, H0.read, 2), (H1.VALUE, H1.read, 2))", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(
    _MOVE_NAMES,
    [
        pytest.param((1, 2), (2, 1), ("18", "12"), id="forward"),
        pytest.param((2, 1), (1, 2), ("12", "18"), id="reverse"),
    ],
)
def test_a_literal_equal_to_the_other_holders_value_reruns_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[int, int],
    after: tuple[int, int],
    outputs: tuple[str, str],
) -> None:
    """In `(h.VALUE, h.read, 2)` the first item copies each holder's value and the trailing 2
    equals the value of only one holder, so the two members differ exactly, and still differ
    where each masks only its own holder's value. The value-blind graph masks the 2 in both, as
    it equals an observation of the shared key, and they tie: a source edit of `order` that moves
    the values takes the fallback, which reruns the stage on every re-import. The tuple control
    changes the manifest with no fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_VALUE_HELD_SOURCE, _TRIPLES_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _VALUE_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"


@pytest.mark.parametrize(
    ("container", "fallbacks"),
    [
        pytest.param("frozenset((R1.total, R2.total))", 1, id="frozenset"),
        pytest.param("(R1.total, R2.total)", 0, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(
    _MOVE_NAMES,
    [
        pytest.param((1, 2), (2, 1), ("5", "4"), id="forward"),
        pytest.param((2, 1), (1, 2), ("4", "5"), id="reverse"),
    ],
)
def test_dicts_in_two_classes_keyed_by_one_holders_value_rerun_with_the_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    fallbacks: int,
    before: tuple[int, int],
    after: tuple[int, int],
    outputs: tuple[str, str],
) -> None:
    """Two classes one factory makes, whose `d` holds `{1: h0.read}` in `R1` and `{1: h1.read}`
    in `R2`, reached as the members `R1.total` and `R2.total` of a frozenset. The classes share
    a name, so the members' forms write them alike and the key 1 sits outside those forms, in
    each class's namespace; it equals the value of only one holder. The value-blind graph masks
    it under both classes, as it equals an observation of the shared key, so the classes tie: a
    source edit of `order` that swaps the values takes the fallback, which reruns the stage on
    every re-import. The tuple control keeps its indices and changes the manifest with no
    fallback."""
    steps = _helper_steps(
        same_stat_project,
        monkeypatch,
        caplog,
        (_VALUE_HELD_SOURCE, _CLASS_DICTS_PIPELINE_TEMPLATE.format(container=container).encode()),
        (before, after),
        fallbacks,
        _VALUE_KEY,
    )
    assert [output for output, _ in steps] == [outputs[0], outputs[0], outputs[1]]
    first, reloaded, moved = (manifest for _, manifest in steps)
    assert (reloaded == first) is (fallbacks == 0), "Only the fallback reruns an unchanged stage"
    assert moved != first, "A move of the values must change the manifest"
