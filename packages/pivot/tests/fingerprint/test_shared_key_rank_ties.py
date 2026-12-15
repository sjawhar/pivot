from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import pytest
from tests.fingerprint import source_races

from pivot import api

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Iterable

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_LOADER_SOURCE = b"""import functools
import pathlib

from pivot import Pipeline, loaders, stage


def _helper_make_reader():
    class Reader(loaders.Reader[str]):
        X = 1

        def load(self, path: pathlib.Path) -> str:
            return str(self.X)

    class Reader(Reader):
        pass

    return Reader()


def _helper_read(reader: loaders.Reader[str]) -> str:
    return reader.load(pathlib.Path("unused"))


_BOUND = functools.partial(_helper_read, _helper_make_reader())


@stage
def result() -> str:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""

_HOLDERS_SOURCE = b"""import functools
import os
import types

from pivot import Pipeline, stage


def _helper():
    return LABEL, VALUE


def _helper_collect(items):
    return sorted(item() for item in items)


def _helper_bind(container, order):
    holders = [
        types.FunctionType(
            _helper.__code__,
            {
                "__name__": __name__,
                "__file__": __file__,
                "LABEL": label,
                "VALUE": "abc".index(label) + 1,
            },
        )
        for label in order
    ]
    return functools.partial(_helper_collect, container(holders))


_BOUND = _helper_bind(
    {"set": set, "frozenset": frozenset, "tuple": tuple}[os.environ["SHARED_KEY_CONTAINER"]],
    os.environ["SHARED_KEY_CREATION_ORDER"],
)


@stage
def result() -> list[tuple[str, int]]:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""

_PROCESS_MANIFEST = """import importlib.util
import json
import pathlib
import sys
import typing

from pivot import api, discovery


root = pathlib.Path(sys.argv[1])
path = str(root / "pipeline.py")
with api.project_scope(root):
    loader = discovery._ProjectSourceLoader("pipeline", path)
    spec = importlib.util.spec_from_file_location("pipeline", path, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["pipeline"] = module
    loader.exec_module(module)
    # Return metadata the relation digest reads, outside every holder's form text, tells the
    # holders apart without breaking their tie; with nothing readable apart from their eligible
    # values, they take the non-deterministic fallback.
    for holder in module._BOUND.args[0]:
        label = holder.__globals__["LABEL"]
        holder.__annotations__ = {"return": typing.Annotated[tuple[str, int], "holder-" + label]}
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == [("a", 1), ("b", 2), ("c", 3)]
    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert "values:const:pipeline.LABEL" in manifest
    assert "values:const:pipeline.VALUE" in manifest
    print(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    print("native-first:" + next(iter(module._BOUND.args[0]))()[0], file=sys.stderr)
"""


def _helper_load_holders(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, container: str
) -> tuple[api.RegistryStageInfo, tuple[types.FunctionType, ...]]:
    monkeypatch.setenv("SHARED_KEY_CONTAINER", container)
    monkeypatch.setenv("SHARED_KEY_CREATION_ORDER", "abc")
    route = source_races.Route(root, "pipeline", "project")
    route.write(_HOLDERS_SOURCE)
    module = route.load(monkeypatch)
    info = cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    holders = tuple(cast("Iterable[types.FunctionType]", module._BOUND.args[0]))
    assert len(holders) == 3
    assert len({id(holder.__code__) for holder in holders}) == 1
    assert len({id(holder.__globals__) for holder in holders}) == 3
    assert info["func"]() == [("a", 1), ("b", 2), ("c", 3)]
    return info, holders


def _helper_fallback_count(caplog: pytest.LogCaptureFixture) -> int:
    count = sum(
        "Using non-deterministic fallback" in record.getMessage() for record in caplog.records
    )
    caplog.clear()
    return count


def _helper_assert_holder_swap(
    info: api.RegistryStageInfo,
    holders: tuple[types.FunctionType, ...],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    swap: tuple[tuple[int, int], tuple[int, int]],
    fallbacks: int,
) -> tuple[dict[str, str], dict[str, str]]:
    """Swap two holders' VALUEs; each fingerprint of the swap warns of the fallback
    `fallbacks` times."""
    before_order, after_order = swap
    caplog.set_level(logging.WARNING, logger="pivot.fingerprint")
    original = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    first = next(
        holder
        for holder in holders
        if repr(holder.__globals__["LABEL"]) == original["const:pipeline.LABEL"]
    )
    assert repr(first.__globals__["VALUE"]) == original["const:pipeline.VALUE"]
    others = tuple(holder for holder in holders if holder is not first)
    values = tuple(holder.__globals__["VALUE"] for holder in others)
    for holder, index in zip(others, before_order, strict=True):
        monkeypatch.setitem(holder.__globals__, "VALUE", values[index])
    before_output = info["func"]()
    caplog.clear()
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == fallbacks

    for holder, index in zip(others, after_order, strict=True):
        monkeypatch.setitem(holder.__globals__, "VALUE", values[index])
    after_output = info["func"]()
    caplog.clear()
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert _helper_fallback_count(caplog) == fallbacks

    assert after_output != before_output, "Swapping VALUE must change the executed stage's output"
    assert {key: value for key, value in before.items() if not key.startswith("values:")} == {
        key: value for key, value in after.items() if not key.startswith("values:")
    }, "The value multiset is unchanged; only correlated values entries can detect this swap"
    assert before != after, "The complete manifest must detect the changed LABEL/VALUE pairing"
    assert before["values:const:pipeline.VALUE"] != after["values:const:pipeline.VALUE"], (
        "The values digest must preserve each holder's LABEL/VALUE pairing"
    )
    return before, after


def test_same_named_held_loader_inheritance_keeps_ordinary_keys(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_LOADER_SOURCE)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1"

    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    load_keys = [
        key
        for key in manifest
        if key.startswith("loader:pipeline._helper_make_reader.<locals>.Reader@")
        and key.endswith(":load")
    ]
    assert len(load_keys) == 1, manifest
    load_key = load_keys[0]
    assert re.fullmatch(
        r"loader:pipeline\._helper_make_reader\.<locals>\.Reader@[0-9a-f]{8}:load", load_key
    ), load_key
    node_key = load_key.removeprefix("loader:").removesuffix(":load")
    constant_key = f"const:{node_key}.X"
    assert {
        key: value
        for key, value in manifest.items()
        if key.startswith("const:") and key.endswith(".X")
    } == {constant_key: "1"}, manifest
    assert not any(key.startswith("values:") for key in manifest), manifest


@pytest.mark.parametrize(
    "container",
    [pytest.param("set", id="set"), pytest.param("frozenset", id="frozenset")],
)
@pytest.mark.parametrize(
    ("before_order", "after_order"),
    [
        pytest.param((0, 1), (1, 0), id="forward"),
        pytest.param((1, 0), (0, 1), id="reverse"),
    ],
)
def test_unordered_holder_swaps_change_the_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    container: str,
    before_order: tuple[int, int],
    after_order: tuple[int, int],
) -> None:
    """Holders that only their values tell apart take the fallback: one warning per
    fingerprint."""
    info, holders = _helper_load_holders(same_stat_project, monkeypatch, container)
    _helper_assert_holder_swap(
        info, holders, monkeypatch, caplog, (before_order, after_order), fallbacks=1
    )


@pytest.mark.parametrize(
    ("before_order", "after_order"),
    [
        pytest.param((0, 1), (1, 0), id="forward"),
        pytest.param((1, 0), (0, 1), id="reverse"),
    ],
)
def test_tuple_holder_swaps_change_the_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    before_order: tuple[int, int],
    after_order: tuple[int, int],
) -> None:
    info, holders = _helper_load_holders(same_stat_project, monkeypatch, "tuple")
    for holder, value in zip(holders, (3, 1, 2), strict=True):
        monkeypatch.setitem(holder.__globals__, "VALUE", value)
    assert info["func"]() == [("a", 3), ("b", 1), ("c", 2)]

    before, after = _helper_assert_holder_swap(
        info, holders, monkeypatch, caplog, (before_order, after_order), fallbacks=0
    )
    assert before["const:pipeline.VALUE"] == after["const:pipeline.VALUE"] == "3", (
        "Untied tuple holders must retain their non-minimal first ordinary value"
    )


@pytest.mark.parametrize(
    "container",
    [pytest.param("set", id="set"), pytest.param("frozenset", id="frozenset")],
)
def test_tied_holder_equal_observations_add_no_value_entry(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, container: str
) -> None:
    info, holders = _helper_load_holders(same_stat_project, monkeypatch, container)
    for holder in holders:
        monkeypatch.setitem(holder.__globals__, "VALUE", 1)
    assert info["func"]() == [("a", 1), ("b", 1), ("c", 1)]

    manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert manifest["const:pipeline.VALUE"] == "1"
    assert "values:const:pipeline.LABEL" in manifest
    assert "values:const:pipeline.VALUE" not in manifest, (
        "A differing LABEL must not add a values entry for the holders' equal VALUE observations"
    )


@pytest.mark.parametrize(
    "container",
    [pytest.param("set", id="set"), pytest.param("frozenset", id="frozenset")],
)
def test_tied_holder_manifests_are_process_deterministic(
    same_stat_project: pathlib.Path, container: str
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_HOLDERS_SOURCE)
    manifests = list[bytes]()
    native_firsts = set[str]()
    for order in ("abc", "acb", "bac", "bca", "cab", "cba"):
        result = subprocess.run(
            [sys.executable, "-c", _PROCESS_MANIFEST, str(same_stat_project)],
            cwd=same_stat_project,
            env={
                **os.environ,
                "SHARED_KEY_CONTAINER": container,
                "SHARED_KEY_CREATION_ORDER": order,
                "PYTHONHASHSEED": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr.decode()
        first_labels = [
            line.removeprefix("native-first:")
            for line in result.stderr.decode().splitlines()
            if line.startswith("native-first:")
        ]
        assert len(first_labels) == 1, result.stderr.decode()
        native_firsts.update(first_labels)
        manifests.append(result.stdout)

    assert len(native_firsts) > 1, (
        "The creation orders must expose different native first holders, not an accidental tie"
    )
    assert manifests[1:] == [manifests[0]] * (len(manifests) - 1), (
        "The same tied-holder graph must give byte-identical complete manifests in separate "
        "processes, regardless of function creation order"
    )
