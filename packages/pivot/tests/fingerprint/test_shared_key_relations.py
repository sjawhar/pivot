from __future__ import annotations

import cmath
import functools
import logging
import math
import os
import pathlib
import subprocess
import sys
import typing
from typing import TYPE_CHECKING, cast

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint
from pivot.storage import state as state_mod

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterable, Sequence

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record", "fallback_warnings")

_FALLBACK = "Using non-deterministic fallback"
_CONTAINERS = [
    pytest.param("set", id="set"),
    pytest.param("frozenset", id="frozenset"),
    pytest.param("tuple", id="tuple-control"),
]
_DIRECTIONS = [
    pytest.param((1, 2, 3), (1, 3, 2), id="forward"),
    pytest.param((1, 3, 2), (1, 2, 3), id="reverse"),
]
_PAIR_DIRECTIONS = [
    pytest.param((1, 2), (2, 1), id="forward"),
    pytest.param((2, 1), (1, 2), id="reverse"),
]
# A tuple's VALUE entry is its first member's, which a swap between two members changes; tied
# set members keep the least VALUE, which the swap does not.
_CFG_PAIR_CONTAINERS = [
    pytest.param("set", (), id="set"),
    pytest.param("frozenset", (), id="frozenset"),
    pytest.param("tuple", ("const:cfg.VALUE",), id="tuple-control"),
]
_HELD_VALUE_PAIR_CONTAINERS = [
    pytest.param("set", (), id="set"),
    pytest.param("frozenset", (), id="frozenset"),
    pytest.param("tuple", ("const:held_value.VALUE",), id="tuple-control"),
]
_CROSS_KEYS = ("values:const:held.LABEL", "values:const:cfg.VALUE")
_SPLIT_KEYS = ("values:const:held_label.LABEL", "values:const:held_value.VALUE")
_MAPPING_KEYS = ("values:const:held_key.LABEL", "values:const:cfg.VALUE")
_CONFIG_SOURCE = b"VALUE = 1\n"
_HELD_SOURCE = b"""LABEL = "a"
CFG = None


def helper():
    return LABEL, CFG.VALUE
"""
_LABEL_SOURCE = b"""LABEL = "a"


def helper():
    return LABEL
"""
_LIBRARY_LABEL_SOURCE = b"""LIB = None


def helper():
    return repr(LIB.sqrt(4))
"""
_LIBRARY_BINDING_LABEL_SOURCE = b"""A = None
B = None


def helper():
    return repr(A.sqrt(4)), repr(B.sqrt(4))
"""
_CALLEE_LABEL_SOURCE = b"""def label():
    return "x"


X = label


def label():
    return "y"


Y = label


def label():
    return "z"


Z = label
"""
_CALLEE_BINDING_LABEL_SOURCE = b"""A = None
B = None
C = None


def helper():
    return A(), B(), C()
"""
_ALIAS_FREE_CALLEE_BINDING_SOURCE = b"""def _x():
    return "x"


def _y():
    return "y"


if REVERSED:
    A, B = (_y, _x)
else:
    A, B = (_x, _y)
del _x, _y


def helper():
    return A(), B()
"""
_KEY_SOURCE = (
    _LABEL_SOURCE
    + b"""

def key_a():
    return LABEL


def key_b():
    return LABEL


def key_c():
    return LABEL
"""
)
_VALUE_SOURCE = b"""VALUE = 1


def helper():
    return VALUE
"""
_ORDERED_VALUE_SOURCE = b"""VALUE = 1


def read():
    return VALUE
"""
_ORDERED_LIBRARY_SOURCE = b"""LIB = None


def read():
    return repr(LIB.sqrt(4))
"""
_CALLED_VALUE_SOURCE = b"""CFG = None


def helper():
    return CFG.VALUE
"""
_FORWARDED_VALUE_SOURCE = b"""VALUE_FN = None


def helper():
    return VALUE_FN()
"""
_DIRECT_LABEL_SOURCE = b"""LABEL = "a"
VALUE_FN = None


def helper():
    return LABEL, VALUE_FN()
"""
_INTERMEDIATE_SOURCE = b"""LABEL_FN = None
VALUE_FN = None


def helper():
    return LABEL_FN(), VALUE_FN()
"""
_TAGGED_LABEL_SOURCE = b"""LABEL = "a"


def helper():
    return "L", LABEL
"""
_TAGGED_VALUE_SOURCE = b"""VALUE = 1


def helper():
    return "V", VALUE
"""
_RING_SOURCE = b"""VALUE = 0
NEXT = None
BOUND = None


def walk(depth):
    if depth == 0:
        return ()
    return ((VALUE, len(BOUND.args[0])),) + NEXT(depth - 1)
"""
_MARKER_SOURCE = b"""MARKER = "x"


def helper():
    return MARKER
"""
_PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

_BOUND = None


class _Box:
    def __init__(self, mapping):
        self.m = mapping


class _NodeBox:
    def __init__(self, fn, group):
        self.fn = fn
        self.group = group


def _helper_pair(label_fn, value_fn):
    return label_fn(), value_fn()


def _helper_collect(items):
    return sorted(item() for item in items)


def _helper_collect_nested(groups):
    pairs = list[tuple[str, int]]()
    for group in groups:
        observations = dict(fn() for fn in group)
        pairs.append((observations["L"], observations["V"]))
    return sorted(pairs)


def _helper_collect_dict(mapping):
    return sorted((key(), value()) for key, value in mapping.items())


def _helper_collect_boxes(boxes):
    return sorted(pair for box in boxes for pair in _helper_collect_dict(box.m))


def _helper_collect_dict_sets(mapping):
    return sorted((key(), next(iter(values))()) for key, values in mapping.items())


def _helper_collect_scalars(mapping):
    return sorted((key(), value) for key, value in mapping.items())


def _helper_collect_nodes(items):
    assert all(len(item.group[0]) == len(items) for item in items)
    return sorted(item.fn() for item in items)


def _helper_collect_ring(items):
    return sorted(fn(3) for fn in items)


def _helper_collect_repeated(items):
    return sorted((marker(), sorted(member() for member in shared)) for shared, marker in items)


def _helper_collect_pairs(pairs):
    return sorted((label(), value()) for label, value in pairs)


def _helper_collect_anchored(_ANCHORS, _BOUND):
    for anchor in _ANCHORS:
        anchor()
    return _BOUND()


def _helper_collect_ordered(first, second):
    return [tuple(read() for read in first), tuple(read() for read in second)]


def _helper_collect_value_and_orders(values, first, second):
    return [tuple(read() for read in values), *_helper_collect_ordered(first, second)]


@stage
def result() -> list[object]:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""
_RING_BEFORE_OUTPUT = [
    ((0, 6), (0, 6), (0, 6)),
    ((0, 6), (0, 6), (1, 6)),
    ((0, 6), (1, 6), (0, 6)),
    ((0, 6), (1, 6), (0, 6)),
    ((1, 6), (0, 6), (0, 6)),
    ((1, 6), (0, 6), (1, 6)),
]
_RING_AFTER_OUTPUT = [
    ((0, 6), (0, 6), (1, 6)),
    ((0, 6), (0, 6), (1, 6)),
    ((0, 6), (1, 6), (0, 6)),
    ((0, 6), (1, 6), (0, 6)),
    ((1, 6), (0, 6), (0, 6)),
    ((1, 6), (0, 6), (0, 6)),
]
_RING_DIRECTIONS = [
    pytest.param(
        (0, 0, 0, 1, 0, 1),
        (0, 0, 1, 0, 0, 1),
        _RING_BEFORE_OUTPUT,
        _RING_AFTER_OUTPUT,
        id="forward",
    ),
    pytest.param(
        (0, 0, 1, 0, 0, 1),
        (0, 0, 0, 1, 0, 1),
        _RING_AFTER_OUTPUT,
        _RING_BEFORE_OUTPUT,
        id="reverse",
    ),
]
_PROCESS_MANIFEST = """import functools
import json
import pathlib
import sys
import typing

import pytest
from tests.fingerprint import source_races

from pivot import api


root = pathlib.Path(sys.argv[1])
container = {"set": set, "frozenset": frozenset}[sys.argv[2]]
order = sys.argv[3]
padding_count = int(sys.argv[4])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    label_route = source_races.Route(root, "held_label", "project")
    value_route = source_races.Route(root, "held_value", "project")
    labels = [label_route.load(patch) for _ in range(3)]
    values = [value_route.load(patch) for _ in range(3)]
    # Return metadata the relation digest reads, outside every holder's form text, tells the
    # holders apart without breaking their tie; with nothing readable apart from their eligible
    # values, they take the non-deterministic fallback.
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        patch.setattr(label, "LABEL", "abc"[index])
        patch.setattr(value, "VALUE", index + 1)
        tag = typing.Annotated[str, "label-" + "abc"[index]]
        patch.setattr(label.helper, "__annotations__", {"return": tag})
    module = source_races.Route(root, "pipeline", "project").load(patch)
    shared = frozenset(
        functools.partial(module._helper_pair, label.helper, value.helper)
        for label, value in zip(labels, values, strict=True)
    )
    marker_route = source_races.Route(root, "held_marker", "project")
    padding = [marker_route.load(patch) for _ in range(padding_count)]
    marker_modules = [marker_route.load(patch) for _ in order]
    outer = container((shared, loaded.helper) for loaded in marker_modules)
    by_helper = {loaded.helper: loaded for loaded in marker_modules}
    for marker, (_, helper) in zip(order, outer, strict=True):
        patch.setattr(by_helper[helper], "MARKER", marker)
        tag = typing.Annotated[str, "marker-" + marker]
        patch.setattr(helper, "__annotations__", {"return": tag})
    first_formed = next(iter(outer))[1]()
    assert first_formed == order[0]
    patch.setattr(module, "_BOUND", functools.partial(module._helper_collect_repeated, outer))
    info = module.pipeline.get_stage("probe/result")
    output = info["func"]()
    assert output == [
        ("x", [("a", 1), ("b", 2), ("c", 3)]),
        ("y", [("a", 1), ("b", 2), ("c", 3)]),
    ]
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in manifest)
    assert "values:const:held_label.LABEL" in manifest
    assert "values:const:held_value.VALUE" in manifest
    assert "values:const:held_marker.MARKER" in manifest
    print(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    print("first-formed:" + first_formed, file=sys.stderr)
    print("executed-output:" + json.dumps(output, separators=(",", ":")), file=sys.stderr)
"""

_NAMESPACE_PROCESS_MANIFEST = """import functools
import json
import pathlib
import sys
import typing

import pytest
from tests.fingerprint import source_races

from pivot import api


root = pathlib.Path(sys.argv[1])
container = {"set": set, "frozenset": frozenset}[sys.argv[2]]
namespace_count = int(sys.argv[3])
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    config_route = source_races.Route(root, "cfg", "project")
    configs = [config_route.load(patch) for _ in range(namespace_count)]
    helper_route = source_races.Route(root, "held", "project")
    helpers = []
    for label in sys.argv[4]:
        helper = helper_route.load(patch)
        patch.setattr(helper, "LABEL", label)
        patch.setattr(helper, "CFG", configs["abc".index(label) % namespace_count])
        # Return metadata outside the helpers' form texts tells apart holders that otherwise
        # differ only in eligible values, which take the non-deterministic fallback.
        tag = typing.Annotated[tuple[str, int], "held-" + label]
        patch.setattr(helper.helper, "__annotations__", {"return": tag})
        helpers.append(helper.helper)
    module = source_races.Route(root, "pipeline", "project").load(patch)
    patch.setattr(module, "_BOUND", functools.partial(module._helper_collect, container(helpers)))
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == [("a", 1), ("b", 1), ("c", 1)]
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in manifest), manifest
    assert "values:const:held.LABEL" in manifest
    assert "values:const:cfg.VALUE" not in manifest
    assert manifest["const:cfg.VALUE"] == "1"
    print(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
"""


@pytest.fixture
def fallback_warnings(caplog: pytest.LogCaptureFixture) -> None:
    """Captures the fingerprint warnings that `_helper_fallback_count` counts."""
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")


def _helper_fallback_count(caplog: pytest.LogCaptureFixture) -> int:
    count = sum(_FALLBACK in record.getMessage() for record in caplog.records)
    caplog.clear()
    return count


def _helper_tag_labels(
    functions: Iterable[Callable[..., object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gives each label function its own return metadata (`label-x`, `label-y`, `label-z`), which
    the relation graph reads and no observation equals: it tells the label holders apart, so only
    the relation under test tells apart the value holders paired with them."""
    for index, function in enumerate(functions):
        tag = typing.Annotated[object, "label-" + "xyz"[index]]
        monkeypatch.setattr(function, "__annotations__", {"return": tag})


def _helper_container[T](name: str, members: Iterable[T]) -> set[T] | frozenset[T] | tuple[T, ...]:
    match name:
        case "set":
            return set(members)
        case "frozenset":
            return frozenset(members)
        case "tuple":
            return tuple(members)
        case _:
            raise AssertionError(name)


def _helper_modules(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    source: bytes,
    count: int = 3,
) -> list[types.ModuleType]:
    route = source_races.Route(root, name, "project")
    route.write(source)
    return [route.load(monkeypatch) for _ in range(count)]


def _helper_pipeline(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[types.ModuleType, api.RegistryStageInfo]:
    module = _helper_modules(root, monkeypatch, "pipeline", _PIPELINE_SOURCE, 1)[0]
    return module, cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))


def _helper_values(
    modules: Sequence[types.ModuleType], values: Sequence[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    for module, value in zip(modules, values, strict=True):
        monkeypatch.setattr(module, "VALUE", value)


def _helper_anchor_native_members[T](
    members: Iterable[T],
    original_members: Sequence[T],
    labels: Sequence[types.ModuleType],
    values: Sequence[types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> list[types.ModuleType]:
    holders = {
        member: (label, value)
        for member, label, value in zip(original_members, labels, values, strict=True)
    }
    ordered = [holders[member] for member in members]
    for index, (label, value) in enumerate(ordered):
        monkeypatch.setattr(label, "LABEL", "ab"[index])
        monkeypatch.setattr(value, "VALUE", index + 1)
    _helper_tag_labels([label.helper for label, _ in ordered], monkeypatch)
    return [value for _, value in ordered]


def _helper_cross_owner(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[types.ModuleType], list[types.ModuleType]]:
    configs = _helper_modules(root, monkeypatch, "cfg", _CONFIG_SOURCE, 2)
    helpers = _helper_modules(root, monkeypatch, "held", _HELD_SOURCE, 2)
    for label, helper, config in zip("ab", helpers, configs, strict=True):
        monkeypatch.setattr(helper, "LABEL", label)
        monkeypatch.setattr(helper, "CFG", config)
    _helper_tag_labels([helper.helper for helper in helpers], monkeypatch)
    return helpers, configs


def _helper_split_holders(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, labels_text: str = "abc"
) -> tuple[list[types.ModuleType], list[types.ModuleType]]:
    count = len(labels_text)
    labels = _helper_modules(root, monkeypatch, "held_label", _LABEL_SOURCE, count)
    values = _helper_modules(root, monkeypatch, "held_value", _VALUE_SOURCE, count)
    for label, module in zip(labels_text, labels, strict=True):
        monkeypatch.setattr(module, "LABEL", label)
    return labels, values


def _helper_bind_members(
    module: types.ModuleType,
    labels: Sequence[types.ModuleType],
    values: Sequence[types.ModuleType],
    container: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    members = (
        functools.partial(module._helper_pair, label.helper, value.helper)
        for label, value in zip(labels, values, strict=True)
    )
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, _helper_container(container, members)),
    )


def _helper_key_functions(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    distinct_keys: bool,
    labels_text: str = "abc",
) -> list[Callable[[], str]]:
    keys = _helper_modules(root, monkeypatch, "held_key", _KEY_SOURCE, len(labels_text))
    for label, key in zip(labels_text, keys, strict=True):
        monkeypatch.setattr(key, "LABEL", label)
    return [
        cast("Callable[[], str]", getattr(key, f"key_{label}") if distinct_keys else key.helper)
        for label, key in zip(labels_text, keys, strict=True)
    ]


def _helper_transitive(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    source: bytes,
    label_binding: str,
) -> tuple[list[types.ModuleType], list[types.ModuleType]]:
    configs = _helper_modules(root, monkeypatch, "cfg", _CONFIG_SOURCE, 2)
    values = _helper_modules(root, monkeypatch, "held_value", _CALLED_VALUE_SOURCE, 2)
    labels = _helper_modules(root, monkeypatch, "held_label", _LABEL_SOURCE, 2)
    helpers = _helper_modules(root, monkeypatch, "held", source, 2)
    for label, outer, label_module, value_module, config in zip(
        "ab", helpers, labels, values, configs, strict=True
    ):
        monkeypatch.setattr(label_module, "LABEL", label)
        monkeypatch.setattr(value_module, "CFG", config)
        monkeypatch.setattr(outer, "VALUE_FN", value_module.helper)
        if label_binding == "held.LABEL":
            monkeypatch.setattr(outer, "LABEL", label)
        else:
            monkeypatch.setattr(outer, "LABEL_FN", label_module.helper)
    label_holders = helpers if label_binding == "held.LABEL" else labels
    _helper_tag_labels([module.helper for module in label_holders], monkeypatch)
    return helpers, configs


def _helper_mapping(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    context: str,
    distinct_keys: bool,
) -> tuple[api.RegistryStageInfo, list[types.ModuleType]]:
    key_functions = _helper_key_functions(root, monkeypatch, distinct_keys, "ab")
    _helper_tag_labels(key_functions, monkeypatch)
    configs = _helper_modules(root, monkeypatch, "cfg", _CONFIG_SOURCE, 2)
    values = _helper_modules(root, monkeypatch, "held_value", _CALLED_VALUE_SOURCE, 2)
    for value, config in zip(values, configs, strict=True):
        monkeypatch.setattr(value, "CFG", config)
    mapping = {key: value.helper for key, value in zip(key_functions, values, strict=True)}
    module, info = _helper_pipeline(root, monkeypatch)
    match context:
        case "plain-dict":
            bound = functools.partial(module._helper_collect_dict, mapping)
        case "dict-inside-set":
            bound = functools.partial(module._helper_collect_boxes, {module._Box(mapping)})
        case "dict-holding-set":
            bound = functools.partial(
                module._helper_collect_dict_sets,
                {key: frozenset({value}) for key, value in mapping.items()},
            )
        case _:
            raise AssertionError(context)
    monkeypatch.setattr(module, "_BOUND", bound)
    return info, configs


def _helper_ring(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, container: str
) -> tuple[api.RegistryStageInfo, list[types.ModuleType]]:
    nodes = _helper_modules(root, monkeypatch, "held_ring", _RING_SOURCE, 6)
    for index, node in enumerate(nodes):
        monkeypatch.setattr(node, "NEXT", nodes[(index + 1) % len(nodes)].walk)
    module, info = _helper_pipeline(root, monkeypatch)
    bound = functools.partial(
        module._helper_collect_ring, _helper_container(container, (node.walk for node in nodes))
    )
    monkeypatch.setattr(module, "_BOUND", bound)
    for node in nodes:
        monkeypatch.setattr(node, "BOUND", bound)
    _helper_tag_labels([nodes[0].walk], monkeypatch)
    return info, nodes


def _helper_assert_swap(
    caplog: pytest.LogCaptureFixture,
    before_output: object,
    after_output: object,
    before: dict[str, str],
    after: dict[str, str],
    values_keys: tuple[str, ...],
    changed_ordinary: tuple[str, ...] = (),
) -> None:
    assert _helper_fallback_count(caplog) == 0, (
        "No fingerprint may take the fallback: the relation under test tells the holders apart"
    )
    assert after_output != before_output, "The pairing swap must change the executed output"
    for manifest in (before, after):
        assert not any(key.startswith("unreadable-source:") for key in manifest), manifest
        for key in values_keys:
            assert key in manifest, manifest
    assert {
        key: value
        for key, value in before.items()
        if not key.startswith("values:") and key not in changed_ordinary
    } == {
        key: value
        for key, value in after.items()
        if not key.startswith("values:") and key not in changed_ordinary
    }, "The swap must not be detected by an incidental ordinary entry or code change"
    for key in changed_ordinary:
        assert before[key] != after[key], key
    assert before != after, "The complete manifest must preserve the changed pairing"
    if not changed_ordinary:
        assert any(before[key] != after[key] for key in values_keys), (
            "A values digest must detect the pairing with unchanged ordinary entries"
        )


@pytest.mark.parametrize(("container", "changed_ordinary"), _CFG_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
@pytest.mark.parametrize(
    ("source", "label_binding"),
    [
        pytest.param(_DIRECT_LABEL_SOURCE, "held.LABEL", id="direct-label-called-value"),
        pytest.param(_INTERMEDIATE_SOURCE, "held_label.LABEL", id="code-only-intermediate"),
    ],
)
def test_transitive_cross_owner_tied_members_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
    source: bytes,
    label_binding: str,
) -> None:
    """Two tied members each read a label and, through called helpers, a VALUE in a namespace of
    their own. Label metadata tells the label holders apart; only the cross-owner relation tells
    the VALUE holders apart, so a VALUE swap changes the manifest with no fallback."""
    helpers, configs = _helper_transitive(same_stat_project, monkeypatch, source, label_binding)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect,
            _helper_container(container, (helper.helper for helper in helpers)),
        ),
    )
    _helper_values(configs, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == list(zip("ab", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(configs, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == list(zip("ab", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog,
        before_output,
        after_output,
        before,
        after,
        (f"values:const:{label_binding}", "values:const:cfg.VALUE"),
        changed_ordinary,
    )


@pytest.mark.parametrize(("container", "changed_ordinary"), _CFG_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_depth_three_tied_members_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two tied members reach their VALUEs through two same-code forwarding helpers. Label
    metadata tells the members apart; only the depth-three chain tells the VALUE holders apart,
    so a VALUE swap changes the manifest with no fallback."""
    configs = _helper_modules(same_stat_project, monkeypatch, "cfg", _CONFIG_SOURCE, 2)
    leaves = _helper_modules(same_stat_project, monkeypatch, "held_p", _CALLED_VALUE_SOURCE, 2)
    intermediates = _helper_modules(
        same_stat_project, monkeypatch, "held_g", _FORWARDED_VALUE_SOURCE, 2
    )
    helpers = _helper_modules(same_stat_project, monkeypatch, "held", _DIRECT_LABEL_SOURCE, 2)
    for helper, intermediate, leaf, config in zip(
        helpers, intermediates, leaves, configs, strict=True
    ):
        monkeypatch.setattr(helper, "VALUE_FN", intermediate.helper)
        monkeypatch.setattr(intermediate, "VALUE_FN", leaf.helper)
        monkeypatch.setattr(leaf, "CFG", config)
    functions = [helper.helper for helper in helpers]
    members = _helper_container(container, functions)
    configs = _helper_anchor_native_members(members, functions, helpers, configs, monkeypatch)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(module, "_BOUND", functools.partial(module._helper_collect, members))
    _helper_values(configs, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == list(zip("ab", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(configs, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == list(zip("ab", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog, before_output, after_output, before, after, _CROSS_KEYS, changed_ordinary
    )


@pytest.mark.parametrize(("container", "changed_ordinary"), _HELD_VALUE_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_multi_report_unordered_members_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two equal-form partials each pair a label function with a VALUE function. Label metadata
    tells the label holders apart; only the member occurrence that pairs each label with its
    VALUE tells the VALUE holders apart, so a VALUE swap changes the manifest with no fallback."""
    labels, values = _helper_split_holders(same_stat_project, monkeypatch, "ab")
    _helper_tag_labels([label.helper for label in labels], monkeypatch)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    _helper_bind_members(module, labels, values, container, monkeypatch)
    _helper_values(values, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == list(zip("ab", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(values, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == list(zip("ab", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog, before_output, after_output, before, after, _SPLIT_KEYS, changed_ordinary
    )


@pytest.mark.parametrize(("container", "changed_ordinary"), _HELD_VALUE_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_library_module_context_preserves_value_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two members' label branches differ only by the library module (`math`, `cmath`) each reads
    as a global. Only that `byname:` label tells the VALUE holders apart, so a VALUE swap changes
    the manifest with no fallback."""
    info, labels, values = _helper_label_context(
        same_stat_project, monkeypatch, container, _LIBRARY_LABEL_SOURCE
    )
    for library, label in zip((math, cmath), labels, strict=True):
        monkeypatch.setattr(label, "LIB", library)
    _helper_values(values, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == [("(2+0j)", before_values[1]), ("2.0", before_values[0])]
    _helper_assert_library_context(info)
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(values, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == [("(2+0j)", after_values[1]), ("2.0", after_values[0])]
    _helper_assert_library_context(info)
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog,
        before_output,
        after_output,
        before,
        after,
        ("values:const:held_value.VALUE",),
        changed_ordinary,
    )


@pytest.mark.parametrize(("container", "changed_ordinary"), _HELD_VALUE_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_nested_unordered_groups_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two inner sets each group a label function with a VALUE function. Label metadata tells the
    label holders apart; only the nested occurrence that groups each label with its VALUE tells
    the VALUE holders apart, so a VALUE swap changes the manifest with no fallback."""
    labels = _helper_modules(same_stat_project, monkeypatch, "held_label", _TAGGED_LABEL_SOURCE, 2)
    values = _helper_modules(same_stat_project, monkeypatch, "held_value", _TAGGED_VALUE_SOURCE, 2)
    groups = [
        frozenset({label.helper, value.helper}) for label, value in zip(labels, values, strict=True)
    ]
    assert all(len(group) == 2 for group in groups)
    members = _helper_container(container, groups)
    values = _helper_anchor_native_members(members, groups, labels, values, monkeypatch)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect_nested, members),
    )
    _helper_values(values, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == list(zip("ab", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(values, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == list(zip("ab", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog, before_output, after_output, before, after, _SPLIT_KEYS, changed_ordinary
    )


@pytest.mark.parametrize(
    "context",
    [
        pytest.param("plain-dict", id="plain-dict"),
        pytest.param("dict-inside-set", id="dict-inside-set"),
        pytest.param("dict-holding-set", id="dict-holding-set"),
    ],
)
@pytest.mark.parametrize(
    ("distinct_keys", "changed_ordinary"),
    [
        pytest.param(False, (), id="equal-keys"),
        pytest.param(True, ("const:cfg.VALUE",), id="distinct-key-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_equal_form_dict_callable_values_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    context: str,
    distinct_keys: bool,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two equal-form callable keys each map to a function reading a VALUE. Key metadata tells the
    key holders apart; only the mapping entry that pairs each key with its value tells the VALUE
    holders apart, so a VALUE swap changes the manifest with no fallback."""
    info, configs = _helper_mapping(same_stat_project, monkeypatch, context, distinct_keys)
    _helper_values(configs, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == list(zip("ab", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(configs, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == list(zip("ab", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog, before_output, after_output, before, after, _MAPPING_KEYS, changed_ordinary
    )


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    "changed_ordinary",
    [
        pytest.param((), id="equal-keys"),
        pytest.param(("partial:pipeline._BOUND.args",), id="distinct-key-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _DIRECTIONS)
def test_equal_form_dict_scalar_values_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    functions = _helper_key_functions(same_stat_project, monkeypatch, bool(changed_ordinary))
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect_scalars, dict(zip(functions, before_values, strict=True))
        ),
    )
    before_output = info["func"]()
    assert before_output == list(zip("abc", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect_scalars, dict(zip(functions, after_values, strict=True))
        ),
    )
    after_output = info["func"]()
    assert after_output == list(zip("abc", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert before["const:held_key.LABEL"] == after["const:held_key.LABEL"]
    _helper_assert_swap(
        caplog,
        before_output,
        after_output,
        before,
        after,
        ("values:const:held_key.LABEL",),
        changed_ordinary,
    )


def _helper_rebuild_shared_members(
    module: types.ModuleType,
    labels: Sequence[types.ModuleType],
    values: Sequence[types.ModuleType],
    container: str,
    monkeypatch: pytest.MonkeyPatch,
    indices: tuple[int, ...],
) -> None:
    _helper_bind_members(
        module, labels, [values[index] for index in indices], container, monkeypatch
    )


def _helper_rebind_shared_functions(
    helpers: Sequence[types.ModuleType],
    values: Sequence[types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    indices: tuple[int, ...],
) -> None:
    for helper, index in zip(helpers, indices, strict=True):
        monkeypatch.setattr(helper, "VALUE_FN", values[index].helper)


def _helper_shared_member_binder(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    module: types.ModuleType,
    labels: Sequence[types.ModuleType],
    values: Sequence[types.ModuleType],
    container: str,
    shape: str,
) -> Callable[[tuple[int, ...]], None]:
    match shape:
        case "rebuilt-partial-wrappers":
            return functools.partial(
                _helper_rebuild_shared_members, module, labels, values, container, monkeypatch
            )
        case "retained-source-functions":
            helpers = _helper_modules(root, monkeypatch, "held", _INTERMEDIATE_SOURCE)
            for helper, label in zip(helpers, labels, strict=True):
                monkeypatch.setattr(helper, "LABEL_FN", label.helper)
            monkeypatch.setattr(
                module,
                "_BOUND",
                functools.partial(
                    module._helper_collect,
                    _helper_container(container, (helper.helper for helper in helpers)),
                ),
            )
            return functools.partial(_helper_rebind_shared_functions, helpers, values, monkeypatch)
        case _:
            raise AssertionError(shape)


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize("shape", ["rebuilt-partial-wrappers", "retained-source-functions"])
@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize(
    ("before_indices", "after_indices", "before_values", "after_values"),
    [
        pytest.param((0, 0, 1), (0, 1, 0), (1, 1, 2), (1, 2, 1), id="forward"),
        pytest.param((0, 1, 0), (0, 0, 1), (1, 2, 1), (1, 1, 2), id="reverse"),
    ],
)
def test_shared_descendant_unordered_members_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    shape: str,
    before_indices: tuple[int, ...],
    after_indices: tuple[int, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Three members, two of which share one VALUE function, are rebuilt so another labelled
    member shares it. Label metadata tells the three label holders apart, and only which labels
    reach each VALUE function tells the two VALUE holders apart, so the rebuild changes the
    manifest with no fallback."""
    labels = _helper_modules(same_stat_project, monkeypatch, "held_label", _LABEL_SOURCE)
    values = _helper_modules(same_stat_project, monkeypatch, "held_value", _VALUE_SOURCE, 2)
    for label, module in zip("abc", labels, strict=True):
        monkeypatch.setattr(module, "LABEL", label)
    _helper_tag_labels([label.helper for label in labels], monkeypatch)
    _helper_values(values, (1, 2), monkeypatch)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    bind_members = _helper_shared_member_binder(
        same_stat_project, monkeypatch, module, labels, values, container, shape
    )
    bind_members(before_indices)
    before_output = info["func"]()
    assert before_output == list(zip("abc", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    bind_members(after_indices)
    after_output = info["func"]()
    assert after_output == list(zip("abc", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(caplog, before_output, after_output, before, after, _SPLIT_KEYS)


@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"), _RING_DIRECTIONS
)
def test_cyclic_six_ring_tied_members_preserve_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
    expected_before: list[tuple[tuple[int, int], ...]],
    expected_after: list[tuple[tuple[int, int], ...]],
) -> None:
    """Six tied members form a directed dependency ring, and a VALUE swap changes their
    depth-three results. Metadata on one ring node breaks the ring's rotations; only each node's
    distance from it along the ring tells the other VALUE holders apart, so the swap changes the
    manifest with no fallback."""
    info, nodes = _helper_ring(same_stat_project, monkeypatch, container)
    _helper_values(nodes, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(nodes, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == expected_after
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog, before_output, after_output, before, after, ("values:const:held_ring.VALUE",)
    )


@pytest.mark.parametrize(("container", "changed_ordinary"), _CFG_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_value_form_cycle_back_to_set_preserves_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two boxed members each hold a helper and a list that holds their enclosing set again.
    Label metadata tells the helpers apart; only the cross-owner relation beneath that cycle
    tells the VALUE holders apart, so a VALUE swap changes the manifest with no fallback."""
    helpers, configs = _helper_cross_owner(same_stat_project, monkeypatch)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    back_reference = list[object]()
    boxes = [module._NodeBox(helper.helper, back_reference) for helper in helpers]
    group = _helper_container(container, boxes)
    back_reference.append(group)
    assert all(box.group[0] is group for box in boxes)
    monkeypatch.setattr(module, "_BOUND", functools.partial(module._helper_collect_nodes, group))
    _helper_values(configs, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == list(zip("ab", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(configs, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == list(zip("ab", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog, before_output, after_output, before, after, _CROSS_KEYS, changed_ordinary
    )


@pytest.mark.parametrize("container", ["set", "frozenset"])
def test_repeated_subtree_holding_tied_set_is_process_deterministic(
    same_stat_project: pathlib.Path, container: str
) -> None:
    for name, source in (
        ("held_label", _LABEL_SOURCE),
        ("held_value", _VALUE_SOURCE),
        ("held_marker", _MARKER_SOURCE),
        ("pipeline", _PIPELINE_SOURCE),
    ):
        source_races.Route(same_stat_project, name, "project").write(source)
    manifests = list[bytes]()
    first_formed = set[str]()
    outputs = list[str]()
    tests_path = str(pathlib.Path(source_races.__file__).resolve().parents[2])
    for padding in range(4):
        for order in ("xy", "yx"):
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _PROCESS_MANIFEST,
                    str(same_stat_project),
                    container,
                    order,
                    str(padding),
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
            assert result.returncode == 0, result.stderr.decode()
            witnesses = [
                line.removeprefix("first-formed:")
                for line in result.stderr.decode().splitlines()
                if line.startswith("first-formed:")
            ]
            executed = [
                line.removeprefix("executed-output:")
                for line in result.stderr.decode().splitlines()
                if line.startswith("executed-output:")
            ]
            assert len(witnesses) == len(executed) == 1, result.stderr.decode()
            first_formed.update(witnesses)
            outputs.extend(executed)
            manifests.append(result.stdout)

    assert first_formed == {"x", "y"}, (
        "The processes must actually form both outer tuples first to exercise memo replay"
    )
    assert outputs[1:] == [outputs[0]] * (len(outputs) - 1)
    assert manifests[1:] == [manifests[0]] * (len(manifests) - 1), (
        "Repeated tied subtrees must preserve complete manifest bytes across formation orders"
    )


@pytest.mark.parametrize("container", ["set", "frozenset"])
@pytest.mark.parametrize(
    "namespace_count",
    [pytest.param(1, id="shared"), pytest.param(3, id="copied")],
)
def test_equal_namespace_layout_is_process_deterministic(
    same_stat_project: pathlib.Path, container: str, namespace_count: int
) -> None:
    for name, source in (
        ("cfg", _CONFIG_SOURCE),
        ("held", _HELD_SOURCE),
        ("pipeline", _PIPELINE_SOURCE),
    ):
        source_races.Route(same_stat_project, name, "project").write(source)
    manifests = list[bytes]()
    tests_path = str(pathlib.Path(source_races.__file__).resolve().parents[2])
    for order, seed in (("abc", "1"), ("cba", "2")):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _NAMESPACE_PROCESS_MANIFEST,
                str(same_stat_project),
                container,
                str(namespace_count),
                order,
            ],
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
        manifests.append(result.stdout)
    assert manifests[0] == manifests[1], (
        "Each namespace-sharing layout must keep complete manifest bytes across processes"
    )


def _helper_replay_graph(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    relation: str,
    container: str,
    direction: str,
) -> tuple[
    api.RegistryStageInfo,
    list[types.ModuleType],
    tuple[int, ...],
    tuple[int, ...],
    object,
    object,
    tuple[str, ...],
]:
    before_values: tuple[int, ...] = (1, 2)
    after_values: tuple[int, ...] = (2, 1)
    expected_before: object = [("a", 1), ("b", 2)]
    expected_after: object = [("a", 2), ("b", 1)]
    match relation:
        case "cross-owner":
            helpers, targets = _helper_cross_owner(root, monkeypatch)
            module, info = _helper_pipeline(root, monkeypatch)
            monkeypatch.setattr(
                module,
                "_BOUND",
                functools.partial(
                    module._helper_collect,
                    _helper_container(container, (helper.helper for helper in helpers)),
                ),
            )
            keys = _CROSS_KEYS
        case "multi-report":
            labels, targets = _helper_split_holders(root, monkeypatch, "ab")
            _helper_tag_labels([label.helper for label in labels], monkeypatch)
            module, info = _helper_pipeline(root, monkeypatch)
            _helper_bind_members(module, labels, targets, container, monkeypatch)
            keys = _SPLIT_KEYS
        case "callable-dict":
            info, targets = _helper_mapping(root, monkeypatch, "plain-dict", False)
            keys = _MAPPING_KEYS
        case "six-ring":
            info, targets = _helper_ring(root, monkeypatch, container)
            before_values = (0, 0, 0, 1, 0, 1)
            after_values = (0, 0, 1, 0, 0, 1)
            expected_before = _RING_BEFORE_OUTPUT
            expected_after = _RING_AFTER_OUTPUT
            keys = ("values:const:held_ring.VALUE",)
        case _:
            raise AssertionError(relation)
    if direction == "reverse":
        before_values, after_values = after_values, before_values
        expected_before, expected_after = expected_after, expected_before
    return (
        info,
        targets,
        before_values,
        after_values,
        expected_before,
        expected_after,
        keys,
    )


@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize(
    ("relation", "container"),
    [
        pytest.param("cross-owner", "set", id="cross-owner-set"),
        pytest.param("cross-owner", "frozenset", id="cross-owner-frozenset"),
        pytest.param("multi-report", "set", id="multi-report-set"),
        pytest.param("multi-report", "frozenset", id="multi-report-frozenset"),
        pytest.param("callable-dict", "dict", id="callable-dict"),
        pytest.param("six-ring", "set", id="six-ring-set"),
        pytest.param("six-ring", "frozenset", id="six-ring-frozenset"),
    ],
)
def test_tied_relation_cached_replay_matches_fresh_walk(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    relation: str,
    container: str,
    direction: str,
) -> None:
    """The rebuilt relation fixtures, fingerprinted through the manifest cache before and after a
    VALUE swap, take no fallback, and each cache-enabled manifest equals the fresh one."""
    info, targets, before_values, after_values, expected_before, expected_after, keys = (
        _helper_replay_graph(same_stat_project, monkeypatch, relation, container, direction)
    )
    _helper_values(targets, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == expected_before
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    replayed_before = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh_before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert replayed_before == fresh_before == before

    _helper_values(targets, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == expected_after
    replayed_after = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh_after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert replayed_after == fresh_after
    _helper_assert_swap(caplog, before_output, after_output, before, fresh_after, keys)


def _helper_label_context(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: str,
    label_source: bytes,
) -> tuple[api.RegistryStageInfo, list[types.ModuleType], list[types.ModuleType]]:
    labels = _helper_modules(root, monkeypatch, "held_label", label_source, 2)
    values = _helper_modules(root, monkeypatch, "held_value", _VALUE_SOURCE, 2)
    members = _helper_modules(root, monkeypatch, "held", _INTERMEDIATE_SOURCE, 2)
    for label, value, member in zip(labels, values, members, strict=True):
        monkeypatch.setattr(member, "LABEL_FN", label.helper)
        monkeypatch.setattr(member, "VALUE_FN", value.helper)
    module, info = _helper_pipeline(root, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect,
            _helper_container(container, (member.helper for member in members)),
        ),
    )
    return info, labels, values


def _helper_assert_library_context(info: api.RegistryStageInfo) -> None:
    manifest = fingerprint.get_stage_fingerprint(info["func"])
    assert {"math", "cmath"} <= fingerprint.by_name_modules(manifest, ()), manifest
    assert not any(key.startswith(("ext:", "values:ext:")) for key in manifest), (
        "Library context must be a byname node label, not an external callable holder"
    )


def _helper_bind_anchored_pairing(
    module: types.ModuleType,
    labels: Sequence[types.ModuleType],
    values: Sequence[types.ModuleType],
    anchors: tuple[Callable[[], object], ...],
    indices: tuple[int, ...],
    container: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paired_values = [values[index - 1] for index in indices]
    match container:
        case "set" | "frozenset" | "tuple":
            _helper_bind_members(module, labels, paired_values, container, monkeypatch)
            bound = module._BOUND
        case "dict":
            bound = functools.partial(
                module._helper_collect_dict,
                {
                    label.helper: value.helper
                    for label, value in zip(labels, paired_values, strict=True)
                },
            )
        case "ordered-pairs":
            bound = functools.partial(
                module._helper_collect_pairs,
                tuple(
                    (label.helper, value.helper)
                    for label, value in zip(labels, paired_values, strict=True)
                ),
            )
        case _:
            raise AssertionError(container)
    monkeypatch.setattr(
        module, "_BOUND", functools.partial(module._helper_collect_anchored, anchors, bound)
    )


@pytest.mark.parametrize(("container", "changed_ordinary"), _HELD_VALUE_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_library_module_bindings_preserve_value_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two members' label branches bind the same two library modules to globals `A` and `B`, in
    opposite order. Only those `byname:` binding steps tell the VALUE holders apart, so a VALUE
    swap changes the manifest with no fallback."""
    info, labels, values = _helper_label_context(
        same_stat_project, monkeypatch, container, _LIBRARY_BINDING_LABEL_SOURCE
    )
    for label, (first, second) in zip(labels, ((math, cmath), (cmath, math)), strict=True):
        monkeypatch.setattr(label, "A", first)
        monkeypatch.setattr(label, "B", second)
    _helper_values(values, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == [
        (("(2+0j)", "2.0"), before_values[1]),
        (("2.0", "(2+0j)"), before_values[0]),
    ]
    _helper_assert_library_context(info)
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(values, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == [
        (("(2+0j)", "2.0"), after_values[1]),
        (("2.0", "(2+0j)"), after_values[0]),
    ]
    _helper_assert_library_context(info)
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog,
        before_output,
        after_output,
        before,
        after,
        ("values:const:held_value.VALUE",),
        changed_ordinary,
    )


@pytest.mark.parametrize(("container", "changed_ordinary"), _HELD_VALUE_PAIR_CONTAINERS)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_callee_code_bindings_preserve_value_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    changed_ordinary: tuple[str, ...],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two members' label branches bind the same two same-qualified-name callees to globals `A`
    and `B`, in opposite order. Only those binding steps to the callees' own code tell the VALUE
    holders apart, so a VALUE swap changes the manifest with no fallback."""
    leaves = _helper_modules(same_stat_project, monkeypatch, "labels", _CALLEE_LABEL_SOURCE, 1)[0]
    info, labels, values = _helper_label_context(
        same_stat_project, monkeypatch, container, _CALLEE_BINDING_LABEL_SOURCE
    )
    for label, (first, second) in zip(
        labels, ((leaves.X, leaves.Y), (leaves.Y, leaves.X)), strict=True
    ):
        monkeypatch.setattr(label, "A", first)
        monkeypatch.setattr(label, "B", second)
        monkeypatch.setattr(label, "C", leaves.Z)
    _helper_values(values, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == [
        (("x", "y", "z"), before_values[0]),
        (("y", "x", "z"), before_values[1]),
    ]
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_values(values, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == [
        (("x", "y", "z"), after_values[0]),
        (("y", "x", "z"), after_values[1]),
    ]
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog,
        before_output,
        after_output,
        before,
        after,
        ("values:const:held_value.VALUE",),
        changed_ordinary,
    )


@pytest.mark.parametrize(
    ("container", "ordinary_values"),
    [
        pytest.param("set", {"1"}, id="set"),
        pytest.param("frozenset", {"1"}, id="frozenset"),
        pytest.param("tuple", {"1", "2"}, id="tuple-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _PAIR_DIRECTIONS)
def test_alias_free_callee_code_bindings_preserve_value_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    ordinary_values: set[str],
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    """Two members' label branches bind alias-free callees `_x` and `_y`, chosen before import, to
    `A` and `B` in opposite order. Only the callees' own code under those bindings tells the
    VALUE holders apart, so a VALUE swap changes the manifest with no fallback, and each
    cache-enabled manifest equals the fresh one."""
    route = source_races.Route(same_stat_project, "held_label", "project")
    route.write(_ALIAS_FREE_CALLEE_BINDING_SOURCE)
    labels = [route.create() for _ in range(2)]
    for label, reversed_bindings in zip(labels, (False, True), strict=True):
        monkeypatch.setattr(label, "REVERSED", reversed_bindings, raising=False)
        monkeypatch.setitem(sys.modules, route.name, label)
        route.execute(label)
        assert label.REVERSED is reversed_bindings
        assert "_x" not in vars(label) and "_y" not in vars(label)
        assert {name for name, value in vars(label).items() if value is label.A} == {"A"}
        assert {name for name, value in vars(label).items() if value is label.B} == {"B"}
        assert all(
            "REVERSED" not in function.__code__.co_names
            for function in (label.A, label.B, label.helper)
        ), "The import-time flag must not be read by a reached function"
    assert len({id(function) for label in labels for function in (label.A, label.B)}) == 4, (
        "Each A/B binding must reach its own function object, with no cross-module aliases"
    )
    values = _helper_modules(same_stat_project, monkeypatch, "held_value", _VALUE_SOURCE, 2)
    members = _helper_modules(same_stat_project, monkeypatch, "held", _INTERMEDIATE_SOURCE, 2)
    for label, value, member in zip(labels, values, members, strict=True):
        monkeypatch.setattr(member, "LABEL_FN", label.helper)
        monkeypatch.setattr(member, "VALUE_FN", value.helper)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect,
            _helper_container(container, (member.helper for member in members)),
        ),
    )
    _helper_values(values, before_values, monkeypatch)
    before_output = info["func"]()
    assert before_output == [(("x", "y"), before_values[0]), (("y", "x"), before_values[1])]
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh_before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert before == fresh_before, "Cache-enabled and fresh manifests must agree before the swap"

    _helper_values(values, after_values, monkeypatch)
    after_output = info["func"]()
    assert after_output == [(("x", "y"), after_values[0]), (("y", "x"), after_values[1])]
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh_after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == 0, "No fingerprint may take the fallback"
    assert after == fresh_after, "Cache-enabled and fresh manifests must agree after the swap"
    assert before_output != after_output, "Only the VALUE pairing must change the executed output"
    value_key = "values:const:held_value.VALUE"
    for manifest in (before, after):
        assert not any(key.startswith("unreadable-source:") for key in manifest), manifest
        assert not any(key.endswith(".REVERSED") for key in manifest), (
            "The import-time flag must stay outside the manifest walk"
        )
        assert value_key in manifest, (
            "Distinct VALUE holders must exercise the eligible values path"
        )
        assert manifest["func:held_label._x"] != manifest["func:held_label._y"], (
            "Both distinct callee code entries must survive ordinary entry selection"
        )
    ordinary_key = "const:held_value.VALUE"
    assert {before[ordinary_key], after[ordinary_key]} == ordinary_values, (
        "Tied VALUE holders keep the least VALUE; a tuple's first member's VALUE follows the swap"
    )
    assert {
        key: value
        for key, value in before.items()
        if not key.startswith("values:") and key != ordinary_key
    } == {
        key: value
        for key, value in after.items()
        if not key.startswith("values:") and key != ordinary_key
    }, "The swap must not be detected by an incidental ordinary entry or code change"
    assert before != after, "Alias-free callee code must preserve the changed VALUE pairing"
    assert before[value_key] != after[value_key], (
        "The eligible VALUE digest must distinguish alias-free callee code placement"
    )


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    "container",
    [
        *_CONTAINERS,
        pytest.param("dict", id="equal-form-mapping"),
        pytest.param("ordered-pairs", id="ordered-pairs-control"),
    ],
)
@pytest.mark.parametrize(("before_values", "after_values"), _DIRECTIONS)
def test_outside_anchors_preserve_secondary_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    before_values: tuple[int, ...],
    after_values: tuple[int, ...],
) -> None:
    labels, values = _helper_split_holders(same_stat_project, monkeypatch)
    _helper_values(values, (1, 2, 3), monkeypatch)
    anchors = tuple(
        function
        for label, value in zip(labels, values, strict=True)
        for function in (label.helper, value.helper)
    )
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    _helper_bind_anchored_pairing(
        module, labels, values, anchors, before_values, container, monkeypatch
    )
    before_output = info["func"]()
    assert before_output == list(zip("abc", before_values, strict=True))
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    _helper_bind_anchored_pairing(
        module, labels, values, anchors, after_values, container, monkeypatch
    )
    after_output = info["func"]()
    assert after_output == list(zip("abc", after_values, strict=True))
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(caplog, before_output, after_output, before, after, _SPLIT_KEYS)


def _helper_manifest_cache_rows(root: pathlib.Path) -> list[tuple[bytes, bytes]]:
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    with state_mod.StateDB(root / ".pivot", readonly=True) as db:
        assert db.iter_prefix(b"fp:"), "The walk must flush real AST rows to the fixture's database"
        return db.iter_prefix(b"sm:probe/result\x00")


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    "second_indices",
    [
        pytest.param((0, 1), id="repeated-functions"),
        pytest.param((2, 3), id="separate-functions-control"),
    ],
)
@pytest.mark.parametrize(
    ("before_order", "after_order", "before_second", "after_second"),
    [
        pytest.param((0, 1), (1, 0), (1, 2), (2, 1), id="forward"),
        pytest.param((1, 0), (0, 1), (2, 1), (1, 2), id="reverse"),
    ],
)
def test_ordered_duplicate_functions_preserve_value_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    second_indices: tuple[int, ...],
    before_order: tuple[int, ...],
    after_order: tuple[int, ...],
    before_second: tuple[int, ...],
    after_second: tuple[int, ...],
) -> None:
    readers = _helper_modules(
        same_stat_project, monkeypatch, "held", _ORDERED_VALUE_SOURCE, max(second_indices) + 1
    )
    _helper_values(readers, (1, 2, 1, 2)[: len(readers)], monkeypatch)
    first = tuple(reader.read for reader in readers[:2])
    second = tuple(readers[index].read for index in second_indices)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect_ordered, first, tuple(second[index] for index in before_order)
        ),
    )
    before_output = info["func"]()
    assert before_output == [(1, 2), before_second]
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest

    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect_ordered, first, tuple(second[index] for index in after_order)
        ),
    )
    after_output = info["func"]()
    assert after_output == [(1, 2), after_second]
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    _helper_assert_swap(
        caplog, before_output, after_output, before, after, ("values:const:held.VALUE",)
    )


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("before_order", "after_order", "before_second", "after_second"),
    [
        pytest.param((0, 1), (1, 0), ("2.0", "(2+0j)"), ("(2+0j)", "2.0"), id="forward"),
        pytest.param((1, 0), (0, 1), ("(2+0j)", "2.0"), ("2.0", "(2+0j)"), id="reverse"),
    ],
)
def test_values_manifest_is_not_cached_after_code_branch_reordering(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    before_order: tuple[int, ...],
    after_order: tuple[int, ...],
    before_second: tuple[str, ...],
    after_second: tuple[str, ...],
) -> None:
    values = _helper_modules(same_stat_project, monkeypatch, "held_value", _ORDERED_VALUE_SOURCE, 2)
    _helper_values(values, (1, 2), monkeypatch)
    labels = _helper_modules(
        same_stat_project, monkeypatch, "held_label", _ORDERED_LIBRARY_SOURCE, 2
    )
    for label, library in zip(labels, (math, cmath), strict=True):
        monkeypatch.setattr(label, "LIB", library)
    value_functions = tuple(value.read for value in values)
    label_functions = tuple(label.read for label in labels)
    module, info = _helper_pipeline(same_stat_project, monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect_value_and_orders,
            value_functions,
            label_functions,
            tuple(label_functions[index] for index in before_order),
        ),
    )
    before_output = info["func"]()
    assert before_output == [(1, 2), ("2.0", "(2+0j)"), before_second]
    _helper_assert_library_context(info)
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh_before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert before == fresh_before
    assert "values:const:held_value.VALUE" in before
    cold_rows = _helper_manifest_cache_rows(same_stat_project)

    second = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert second == fresh_before, "A second values-bearing call must equal a fresh walk"
    unchanged_rows = _helper_manifest_cache_rows(same_stat_project)

    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(
            module._helper_collect_value_and_orders,
            value_functions,
            label_functions,
            tuple(label_functions[index] for index in after_order),
        ),
    )
    after_output = info["func"]()
    assert after_output == [(1, 2), ("2.0", "(2+0j)"), after_second]
    _helper_assert_library_context(info)
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh_after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert after == fresh_after, (
        "A reordered code-only branch must not reuse a stale values manifest"
    )
    reordered_rows = _helper_manifest_cache_rows(same_stat_project)
    _helper_assert_swap(
        caplog,
        before_output,
        after_output,
        before,
        fresh_after,
        ("values:const:held_value.VALUE",),
    )
    assert cold_rows == unchanged_rows == reordered_rows == [], (
        "Values-bearing calls must not store manifest-cache rows"
    )
