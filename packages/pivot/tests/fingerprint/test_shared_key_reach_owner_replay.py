from __future__ import annotations

import json
import types
from typing import TYPE_CHECKING, cast

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint
from pivot.storage import state

if TYPE_CHECKING:
    import pathlib

    import pytest_mock

_CONFIG_SOURCE = b"""X = 1


def first():
    return X
"""

_PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

A = None
B = None
C = None


@stage
def result() -> str:
    return str(A()) + ":" + str(B()) + ":" + str(C())


with Pipeline("probe") as pipeline:
    result()
"""

_CYCLIC_VIEWS_SOURCE = b"""import functools
import pathlib
from pivot import Pipeline, loaders, stage


class Reader(loaders.Reader[str]):
    X = 1

    def load(self, path: pathlib.Path) -> str:
        return str(self.X)


def _read(reader):
    return reader.load(pathlib.Path("unused"))


def _cycle(n=1):
    return _cycle(n - 1) if n else 1


_BOUND = functools.partial(_read, Reader())


@stage
def result() -> str:
    return str(Reader.X) + ":" + _BOUND() + ":" + str(_cycle())


with Pipeline("probe") as pipeline:
    result()
"""

_MINIMUM_TAG_CONFIG_SOURCE = (
    _CONFIG_SOURCE
    + b"""

FIRST = first


def via():
    return FIRST()
"""
)


def _helper_namespaces(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[source_races.Route, source_races.Route, list[types.ModuleType], types.ModuleType]:
    config_route = source_races.Route(root, "cfg", "project")
    config_route.write(_CONFIG_SOURCE)
    generations = [config_route.load(monkeypatch) for _ in range(3)]
    monkeypatch.setattr(generations[1], "X", 2)
    route = source_races.Route(root, "pipeline", "project")
    route.write(_PIPELINE_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "A", generations[0].first)
    monkeypatch.setattr(module, "B", generations[1].first)
    monkeypatch.setattr(module, "C", generations[0].first)
    return config_route, route, generations, module


@pytest.mark.parametrize(
    ("initial", "replacement"),
    [
        pytest.param(0, 2, id="split-two-holders-into-three"),
        pytest.param(2, 0, id="merge-three-holders-into-two"),
    ],
)
def test_repeated_function_paths_preserve_their_globals_holder_partition(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial: int,
    replacement: int,
) -> None:
    config_route, route, generations, module = _helper_namespaces(same_stat_project, monkeypatch)
    monkeypatch.setattr(module, "C", generations[initial].first)
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    values_key = "values:const:cfg.X"
    assert values_key in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold
    assert info["func"]() == "1:2:1"

    monkeypatch.setattr(module, "C", generations[replacement].first)
    assert config_route.path.read_bytes() == _CONFIG_SOURCE
    assert route.path.read_bytes() == _PIPELINE_SOURCE
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert cold[values_key] != fresh[values_key], "The namespace-holder partition must change"
    assert {key: value for key, value in cold.items() if not key.startswith("values:")} == {
        key: value for key, value in fresh.items() if not key.startswith("values:")
    }, "This changes no ordinary entry or code hash"
    assert replayed == fresh, "Every repeated function path must observe its globals holder"


@pytest.mark.usefixtures("rewired_relations")
def test_an_intermediate_alias_split_with_the_same_holders_declines_and_rebuilds(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route, route, generations, module = _helper_namespaces(same_stat_project, monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert "values:const:cfg.X" in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold

    original = generations[0].first
    separate = types.FunctionType(original.__code__, original.__globals__, original.__name__)
    monkeypatch.setattr(module, "C", separate)
    assert module.A is not module.C
    assert module.A.__globals__ is module.C.__globals__, "Terminal holders must stay identical"
    assert config_route.path.read_bytes() == _CONFIG_SOURCE
    assert route.path.read_bytes() == _PIPELINE_SOURCE
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert {key: value for key, value in fresh.items() if not key.startswith("values:")} == {
        key: value for key, value in cold.items() if not key.startswith("values:")
    }, "Ordinary non-values entries must remain unchanged when an intermediate alias splits"
    assert fresh["values:const:cfg.X"] != cold["values:const:cfg.X"], (
        "Two-way relation refinement makes intermediate function sharing visible on values: stages"
    )
    assert (
        json.dumps(replayed, sort_keys=True).encode() == json.dumps(fresh, sort_keys=True).encode()
    )

    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    rebuilt = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, (
        "A values-bearing rebuilt manifest must miss the manifest cache"
    )
    assert rebuilt == fresh
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )


def test_holder_cycles_and_both_views_of_one_loader_class_replay_a_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_CYCLIC_VIEWS_SOURCE)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert cold["const:pipeline.Reader.X"] == "1"
    assert cold["default:pipeline._cycle.n"] == "1"
    assert info["func"]() == "1:1:1"
    assert not any(key.startswith("values:") for key in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "Both views and the holder-bearing cycle must really hit"
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert unchanged == cold == fresh


def test_a_persisted_holder_program_with_an_oversized_integer_misses_and_rebuilds(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    _, _, generations, module = _helper_namespaces(same_stat_project, monkeypatch)
    monkeypatch.setattr(generations[1], "X", 1)
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(key.startswith("values:") for key in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The unchanged control must replay a real stored row"
    assert unchanged == cold

    fingerprint._close_state_db()
    key = fingerprint._make_manifest_cache_key("probe/result", info["func"])
    with state.StateDB(same_stat_project / ".pivot") as db:
        stored = db.get_raw(key)
        assert stored is not None, "The malformed candidate must come from a real persisted row"
        row = cast("dict[str, object]", json.loads(stored))
        reads = cast("list[list[object]]", row["r"])
        programs = [entry for entry in reads if entry[0] == ["holder-program"]]
        assert len(programs) == 1, "The persisted row must contain its holder program"
        programs[0][1] = "[" + "9" * 5000 + "]"
        stored_manifest = cast("dict[str, str]", row["m"])
        stored_manifest["const:cfg.X"] = "corrupted"
        db.put_raw(key, json.dumps(row, separators=(",", ":")).encode())

    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "An invalid holder program must decline the cached manifest"
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert replayed == fresh == cold, "The declined candidate must produce the fully fresh manifest"
    assert info["func"]() == "1:1:1"


@pytest.mark.usefixtures("rewired_relations")
@pytest.mark.parametrize(
    ("initial", "replacement"),
    [
        pytest.param(0, 1, id="split-two-holders-into-three"),
        pytest.param(1, 0, id="merge-three-holders-into-two"),
    ],
)
def test_an_alias_change_that_moves_a_holder_tag_preserves_replay(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial: int,
    replacement: int,
) -> None:
    config_route = source_races.Route(same_stat_project, "cfg", "project")
    config_route.write(_MINIMUM_TAG_CONFIG_SOURCE)
    generations = [config_route.load(monkeypatch) for _ in range(2)]
    monkeypatch.setattr(generations[1], "X", 2)
    original = generations[0].first
    separate = types.FunctionType(original.__code__, original.__globals__, original.__name__)
    helpers = (original, separate)
    monkeypatch.setattr(generations[0], "FIRST", helpers[initial])
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_PIPELINE_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "A", generations[0].via)
    monkeypatch.setattr(module, "B", generations[1].first)
    monkeypatch.setattr(module, "C", original)
    first_holder = original.__globals__
    second_holder = generations[1].first.__globals__
    assert first_holder is not second_holder
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    values_key = "values:const:cfg.X"
    assert values_key in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold
    assert info["func"]() == "1:2:1"

    # The split adds (g:A, g:FIRST, g:X), smaller than the direct C path's (g:C, g:X).
    monkeypatch.setattr(generations[0], "FIRST", helpers[replacement])
    assert module.A.__globals__["FIRST"].__globals__ is first_holder
    assert module.B.__globals__ is second_holder
    assert module.C.__globals__ is first_holder, "Terminal holders must stay identical"
    assert config_route.path.read_bytes() == _MINIMUM_TAG_CONFIG_SOURCE
    assert route.path.read_bytes() == _PIPELINE_SOURCE
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert cold[values_key] != fresh[values_key], "The holder's minimum render tag must change"
    assert {key: value for key, value in cold.items() if key != values_key} == {
        key: value for key, value in fresh.items() if key != values_key
    }, "This changes no other value, ordinary entry or code hash"
    assert replayed == fresh, "Moving a holder's render tag must preserve replay parity"
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"


_NO_VALUES_PARTIAL_SOURCE = b"""import functools
from pivot import Pipeline, stage


def _join(a, b):
    return str(a()) + ":" + str(b())


_BOUND = None


@stage
def result() -> str:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""

_NO_VALUES_REPEATED_SOURCE = b"""from pivot import Pipeline, stage

A = None
B = None


@stage
def result() -> str:
    return str(A()) + ":" + str(B())


with Pipeline("probe") as pipeline:
    result()
"""


def test_no_values_repeated_partial_argument_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "cfg", "project")
    config_route.write(_CONFIG_SOURCE)
    first = config_route.load(monkeypatch)
    second = config_route.load(monkeypatch)
    monkeypatch.setattr(second, "X", 2)
    assert fingerprint.function_identity(first.first) == fingerprint.function_identity(second.first)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_PARTIAL_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(
        module, "_BOUND", module.functools.partial(module._join, first.first, first.first)
    )
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(
        module, "_BOUND", module.functools.partial(module._join, first.first, second.first)
    )
    assert config_route.path.read_bytes() == _CONFIG_SOURCE
    assert route.path.read_bytes() == _NO_VALUES_PARTIAL_SOURCE
    assert info["func"]() == "1:2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:const:cfg.X"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the repeated partial-argument holder split may change the manifest"
    assert replayed == fresh


def test_no_values_repeated_function_path_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "cfg", "project")
    config_route.write(_CONFIG_SOURCE)
    first = config_route.load(monkeypatch)
    second = config_route.load(monkeypatch)
    monkeypatch.setattr(second, "X", 2)
    assert fingerprint.function_identity(first.first) == fingerprint.function_identity(second.first)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_REPEATED_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "A", first.first)
    monkeypatch.setattr(module, "B", first.first)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(module, "B", second.first)
    assert config_route.path.read_bytes() == _CONFIG_SOURCE
    assert route.path.read_bytes() == _NO_VALUES_REPEATED_SOURCE
    assert info["func"]() == "1:2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:const:cfg.X"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the repeated function-path holder split may change the manifest"
    assert replayed == fresh
