from __future__ import annotations

import functools
import json
import os
import pathlib
import subprocess
import sys
import types
from typing import TypedDict, cast

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_STAGE_NAME = "canonical/result"
_VALUE_KEY = "values:default:component.marker.value"
_NOISE_KEY = "values:default:noise.marker.value"
type _Edges = frozenset[frozenset[types.FunctionType]]
type _RelationGraph = tuple[list[str], list[list[tuple[str, int]]], int]

_ENDPOINT_SOURCE = b"""PRISM_EDGES = (
    (0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3),
    (0, 3), (1, 4), (2, 5),
)
K33_EDGES = (
    (0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5),
    (2, 3), (2, 4), (2, 5),
)


def make_endpoint():
    def endpoint() -> int:
        return 0
    return endpoint


def build(edges):
    endpoints = tuple(make_endpoint() for _ in range(6))
    incidences = frozenset(frozenset((endpoints[left], endpoints[right])) for left, right in edges)
    return endpoints, incidences
"""

_COMPONENT_SOURCE = b"""import itertools

_BOUND = None


def marker(value: int = 0) -> int:
    return value


def triangles(edges):
    adjacency = {}
    for edge in edges:
        first, second = edge
        adjacency.setdefault(first, set()).add(second)
        adjacency.setdefault(second, set()).add(first)
    return sum(
        1
        for first, second, third in itertools.combinations(adjacency, 3)
        if second in adjacency[first]
        and third in adjacency[first]
        and third in adjacency[second]
    )


def read() -> int:
    return _BOUND() * marker()
"""

_NOISE_SOURCE = b"""def marker(value: int = 0) -> int:
    return value


def read() -> int:
    return marker()
"""

_PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

_BOUND = None


def _helper_collect(components):
    return sum(component() for component in components)


def _helper_collect_with_noise(components, noise):
    return _helper_collect(components) + sum(read() for read in noise)


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("canonical") as pipeline:
    result()
"""

_CLI_SETUP_SOURCE = b"""
import functools
import importlib
import pathlib
import sys

import endpoints

_values = tuple(
    int(value)
    for value in pathlib.Path(__file__).with_name("marker-defaults.txt").read_text().split()
)
_readers = []
for _ in range(2):
    sys.modules.pop("component", None)
    _readers.append(importlib.import_module("component"))
_components = frozenset(reader.read for reader in _readers)
_by_call = {reader.read: reader for reader in _readers}
for _call, _edges, _value in zip(
    _components, (endpoints.PRISM_EDGES, endpoints.K33_EDGES), _values, strict=True
):
    _reader = _by_call[_call]
    _vertices, _incidences = endpoints.build(_edges)
    _reader._BOUND = functools.partial(_reader.triangles, _incidences)
    _reader.marker.__defaults__ = (_value,)
_BOUND = functools.partial(_helper_collect, _components)
"""

_PROCESS_MANIFEST = """import json
import pathlib
import sys

import pytest
from tests.fingerprint import test_shared_key_canonical_relations as cases

from pivot import api


root = pathlib.Path(sys.argv[1])
order = tuple(json.loads(sys.argv[2]))
mode = sys.argv[3]
with api.project_scope(root), pytest.MonkeyPatch.context() as patch:
    witness = cases._helper_load_project(root, patch, order, mode)
    info = witness["info"]
    cases._helper_assert_endpoints(witness)
    outputs = [info["func"]()]
    before = cases._helper_manifest(info, cases._helper_value_key(mode))
    manifests = [before]
    if mode == "weighted":
        assert outputs == ["2"]
        cases._helper_defaults(witness, patch, (2, 1))
        outputs.append(info["func"]())
        assert outputs == ["2", "4"]
        after = cases._helper_manifest(info, cases._VALUE_KEY)
        cases._helper_assert_transition(before, after)
        manifests.append(after)
    else:
        assert outputs == ["5"]
        assert cases._VALUE_KEY not in before
    cases._helper_assert_sources(root, cli=False)
    print(json.dumps(manifests, sort_keys=True, separators=(",", ":")))
    print(json.dumps({
        "outputs": outputs,
        "created_triangles": witness["created_triangles"],
        "first_native_triangles": witness["first_native_triangles"],
    }, separators=(",", ":")), file=sys.stderr)
"""


class _Witness(TypedDict):
    module: types.ModuleType
    info: api.RegistryStageInfo
    readers: dict[str, types.ModuleType]
    endpoints: tuple[types.FunctionType, ...]
    edges: tuple[_Edges, ...]
    components: frozenset[types.FunctionType]
    created_triangles: list[int]
    first_native_triangles: int


def _helper_write_project(root: pathlib.Path, values: tuple[int, int] = (1, 2)) -> None:
    source_races.Route(root, "endpoints", "project").write(_ENDPOINT_SOURCE)
    source_races.Route(root, "component", "project").write(_COMPONENT_SOURCE)
    source_races.Route(root, "noise", "project").write(_NOISE_SOURCE)
    source_races.Route(root, "pipeline", "project").write(_PIPELINE_SOURCE + _CLI_SETUP_SOURCE)
    (root / "marker-defaults.txt").write_text(f"{values[0]} {values[1]}\n")


def _helper_load_project(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    order: tuple[str, ...] = ("prism", "k33"),
    mode: str = "weighted",
) -> _Witness:
    _helper_write_project(root)
    pipeline_route = source_races.Route(root, "pipeline", "project")
    pipeline_route.write(_PIPELINE_SOURCE)
    endpoint_factory = source_races.Route(root, "endpoints", "project").load(monkeypatch)
    reader_route = source_races.Route(root, "component", "project")
    copies = [reader_route.load(monkeypatch) for _ in range(2)]
    components = frozenset(cast("types.FunctionType", reader.read) for reader in copies)
    by_call = {cast("types.FunctionType", reader.read): reader for reader in copies}
    readers = dict[str, types.ModuleType]()
    endpoints = list[types.FunctionType]()
    graphs = list[_Edges]()
    created_triangles = list[int]()
    graph_literals = {"prism": endpoint_factory.PRISM_EDGES, "k33": endpoint_factory.K33_EDGES}
    values = {"prism": 1, "k33": 2} if mode == "weighted" else {"prism": 1, "k33": 1}
    # Assign the requested shapes to the actual native wrapper order, not allocation addresses.
    for call, shape in zip(components, order, strict=True):
        reader = by_call[call]
        vertices, edges = cast(
            "tuple[tuple[types.FunctionType, ...], _Edges]",
            endpoint_factory.build(graph_literals[shape]),
        )
        monkeypatch.setattr(reader, "_BOUND", functools.partial(reader.triangles, edges))
        monkeypatch.setattr(reader.marker, "__defaults__", (values[shape],))
        readers[shape] = reader
        endpoints.extend(vertices)
        graphs.append(edges)
        created_triangles.append(cast("int", reader.triangles(edges)))
    first_reader = by_call[next(iter(components))]
    first_native_triangles = cast("int", first_reader.triangles(first_reader._BOUND.args[0]))
    module = pipeline_route.load(monkeypatch)
    bound = functools.partial(module._helper_collect, components)
    if mode == "unweighted":
        noise_route = source_races.Route(root, "noise", "project")
        noise = [noise_route.load(monkeypatch) for _ in range(2)]
        for reader, value in zip(noise, (1, 2), strict=True):
            monkeypatch.setattr(reader.marker, "__defaults__", (value,))
        bound = functools.partial(
            module._helper_collect_with_noise,
            components,
            frozenset(reader.read for reader in noise),
        )
    monkeypatch.setattr(module, "_BOUND", bound)
    return _Witness(
        module=module,
        info=cast("api.RegistryStageInfo", module.pipeline.get_stage(_STAGE_NAME)),
        readers=readers,
        endpoints=tuple(endpoints),
        edges=tuple(graphs),
        components=components,
        created_triangles=created_triangles,
        first_native_triangles=first_native_triangles,
    )


def _helper_defaults(
    witness: _Witness, monkeypatch: pytest.MonkeyPatch, values: tuple[int, int]
) -> None:
    for shape, value in zip(("prism", "k33"), values, strict=True):
        monkeypatch.setattr(witness["readers"][shape].marker, "__defaults__", (value,))


def _helper_assert_endpoints(witness: _Witness) -> None:
    endpoints = witness["endpoints"]
    assert len(endpoints) == len({id(endpoint) for endpoint in endpoints}) == 12
    assert all(endpoint.__code__ is endpoints[0].__code__ for endpoint in endpoints)
    assert all(endpoint.__closure__ is None for endpoint in endpoints)
    assert all(endpoint.__defaults__ is None for endpoint in endpoints)
    assert all(endpoint.__kwdefaults__ is None for endpoint in endpoints)
    assert all(type(edges) is frozenset and len(edges) == 9 for edges in witness["edges"])
    assert all(
        type(edge) is frozenset and len(edge) == 2 for edges in witness["edges"] for edge in edges
    )
    markers = [witness["readers"][shape].marker for shape in ("prism", "k33")]
    assert markers[0] is not markers[1]
    assert all(marker.__qualname__ == "marker" for marker in markers)
    assert all(
        read.__closure__ is None and read.__defaults__ is None for read in witness["components"]
    )


def _helper_assert_sources(root: pathlib.Path, *, cli: bool) -> None:
    assert (root / "endpoints.py").read_bytes() == _ENDPOINT_SOURCE
    assert (root / "component.py").read_bytes() == _COMPONENT_SOURCE
    assert (root / "noise.py").read_bytes() == _NOISE_SOURCE
    expected = _PIPELINE_SOURCE + _CLI_SETUP_SOURCE if cli else _PIPELINE_SOURCE
    assert (root / "pipeline.py").read_bytes() == expected, "Only live marker defaults may change"


def _helper_value_key(mode: str) -> str:
    return {"weighted": _VALUE_KEY, "unweighted": _NOISE_KEY}[mode]


def _helper_manifest(info: api.RegistryStageInfo, value_key: str) -> dict[str, str]:
    cached = api.stage_fingerprint(_STAGE_NAME, info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint(_STAGE_NAME, info, use_manifest_cache=False).manifest
    assert cached == fresh, "Cache-enabled and fresh calls must return the same complete manifest"
    assert value_key in fresh, (
        "Differing eligible top-level marker defaults must force relation hashing"
    )
    assert not any(key.startswith("unreadable-source:") for key in fresh), fresh
    return fresh


def _helper_assert_transition(before: dict[str, str], after: dict[str, str]) -> None:
    assert {key: value for key, value in before.items() if not key.startswith("values:")} == {
        key: value for key, value in after.items() if not key.startswith("values:")
    }, "Only the shared relation digest may distinguish the marker swap"
    assert before != after, "The complete manifest must distinguish the structural marker pairings"
    assert before[_VALUE_KEY] != after[_VALUE_KEY], (
        "The shared marker key must retain its association with the undirected incidence structure"
    )


def _helper_process(
    root: pathlib.Path, order: tuple[str, ...], mode: str
) -> tuple[bytes, dict[str, object]]:
    tests_path = str(pathlib.Path(source_races.__file__).resolve().parents[2])
    result = subprocess.run(
        [sys.executable, "-c", _PROCESS_MANIFEST, str(root), json.dumps(order), mode],
        cwd=root,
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
    manifests = cast("list[dict[str, str]]", json.loads(result.stdout))
    assert (
        result.stdout
        == (json.dumps(manifests, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ), "Compare every manifest byte, not a projection or a digest"
    metadata_lines = [line for line in result.stderr.splitlines() if line.startswith(b"{")]
    assert len(metadata_lines) == 1, result.stderr.decode()
    observed = cast("dict[str, object]", json.loads(metadata_lines[0]))
    return result.stdout, observed


def _helper_capture_relation_graph(
    graphs: list[_RelationGraph], frame: types.FrameType, event: str, _arg: object
) -> None:
    if event == "call" and frame.f_code is fingerprint._canonical_relation_digest.__code__:
        graphs.append(
            (
                cast("list[str]", frame.f_locals["local"]),
                cast("list[list[tuple[str, int]]]", frame.f_locals["edges"]),
                cast("int", frame.f_locals["root"]),
            )
        )


def test_relation_graph_connects_function_globals_without_value_families(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader_route = source_races.Route(same_stat_project, "noise", "project")
    reader_route.write(_NOISE_SOURCE)
    readers = [reader_route.load(monkeypatch) for _ in range(2)]
    for reader, value in zip(readers, (1, 2), strict=True):
        monkeypatch.setattr(reader.marker, "__defaults__", (value,))
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, frozenset(reader.read for reader in readers)),
    )
    info = cast("api.RegistryStageInfo", module.pipeline.get_stage(_STAGE_NAME))
    assert info["func"]() == "3"
    graphs = list[_RelationGraph]()
    result = source_races._profiled(
        functools.partial(_helper_capture_relation_graph, graphs),
        functools.partial(api.stage_fingerprint, _STAGE_NAME, info, use_manifest_cache=False),
    )
    assert _NOISE_KEY in result.manifest, "Different defaults must force actual relation hashing"
    assert not any(key.startswith("unreadable-source:") for key in result.manifest)
    assert graphs, "The public API must construct a relation graph"
    for local, edges, root in graphs:
        neighbors = [set[int]() for _ in local]
        for source, row in enumerate(edges):
            for _, target in row:
                neighbors[source].add(target)
                neighbors[target].add(source)
        reached = {root}
        pending = [root]
        while pending:
            for neighbor in neighbors[pending.pop()]:
                if neighbor not in reached:
                    reached.add(neighbor)
                    pending.append(neighbor)
        assert reached == set(range(len(local))), {
            vertex: label for vertex, label in enumerate(local) if vertex not in reached
        }


@pytest.mark.parametrize(
    ("before_values", "after_values", "expected_before", "expected_after"),
    [
        pytest.param((1, 2), (2, 1), "2", "4", id="forward"),
        pytest.param((2, 1), (1, 2), "4", "2", id="reverse"),
    ],
)
def test_undirected_regular_components_preserve_marker_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before_values: tuple[int, int],
    after_values: tuple[int, int],
    expected_before: str,
    expected_after: str,
) -> None:
    witness = _helper_load_project(same_stat_project, monkeypatch)
    _helper_assert_endpoints(witness)
    _helper_defaults(witness, monkeypatch, before_values)
    module = witness["module"]
    bound = module._BOUND
    graphs = witness["edges"]
    assert witness["info"]["func"]() == expected_before
    before = _helper_manifest(witness["info"], _VALUE_KEY)

    _helper_defaults(witness, monkeypatch, after_values)
    assert witness["info"]["func"]() == expected_after
    after = _helper_manifest(witness["info"], _VALUE_KEY)

    assert module._BOUND is bound, "The stage must retain the same unordered wrappers"
    assert all(
        witness["readers"][shape]._BOUND.args[0] is graph
        for shape, graph in zip(("prism", "k33"), graphs, strict=True)
    ), "The marker swap must retain the same nine undirected edges per structure"
    _helper_assert_endpoints(witness)
    _helper_assert_sources(same_stat_project, cli=False)
    _helper_assert_transition(before, after)


def test_undirected_regular_graph_complete_manifests_are_process_deterministic(
    same_stat_project: pathlib.Path,
) -> None:
    forward, first = _helper_process(same_stat_project, ("prism", "k33"), "weighted")
    reverse, second = _helper_process(same_stat_project, ("k33", "prism"), "weighted")
    assert first["created_triangles"] == [2, 0]
    assert second["created_triangles"] == [0, 2]
    assert first["outputs"] == second["outputs"] == ["2", "4"]
    assert forward == reverse, (
        "Both complete manifests must agree across opposite graph creation orders"
    )


def test_nonorbit_equitable_cell_keeps_manifest_bytes_across_opposite_first_vertices(
    same_stat_project: pathlib.Path,
) -> None:
    forward, first = _helper_process(same_stat_project, ("prism", "k33"), "unweighted")
    reverse, second = _helper_process(same_stat_project, ("k33", "prism"), "unweighted")
    assert first["created_triangles"] == [2, 0]
    assert second["created_triangles"] == [0, 2]
    assert first["first_native_triangles"] == 2
    assert second["first_native_triangles"] == 0
    assert first["outputs"] == second["outputs"] == ["5"]
    assert forward == reverse, (
        "The same unweighted prism/K3,3 set must keep complete manifest bytes when its first "
        "native component changes between inequivalent regular structures"
    )
