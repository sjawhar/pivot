from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterable

_CONFIG_SOURCE = b"VALUE = 1\n"
_HELPER_SOURCE = b"""LABEL = "a"
CFG = None


def helper():
    return LABEL, CFG.VALUE
"""
_PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

_BOUND = None


def _helper_collect(items):
    return sorted(item() for item in items)


@stage
def result() -> list[tuple[str, int]]:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    "container",
    [
        pytest.param(set, id="set"),
        pytest.param(frozenset, id="frozenset"),
        pytest.param(tuple, id="tuple-control"),
    ],
)
def test_cross_owner_value_swaps_change_the_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    container: Callable[
        [Iterable[Callable[[], tuple[str, int]]]], Iterable[Callable[[], tuple[str, int]]]
    ],
) -> None:
    config_route = source_races.Route(same_stat_project, "cfg", "project")
    config_route.write(_CONFIG_SOURCE)
    configs = [config_route.load(monkeypatch) for _ in range(3)]
    helper_route = source_races.Route(same_stat_project, "held", "project")
    helper_route.write(_HELPER_SOURCE)
    helpers = [helper_route.load(monkeypatch) for _ in range(3)]
    for index, module in enumerate(helpers):
        monkeypatch.setattr(module, "LABEL", "abc"[index])
        monkeypatch.setattr(module, "CFG", configs[index])
        monkeypatch.setattr(configs[index], "VALUE", index + 1)
    pipeline_route = source_races.Route(same_stat_project, "pipeline", "project")
    pipeline_route.write(_PIPELINE_SOURCE)
    module = pipeline_route.load(monkeypatch)
    monkeypatch.setattr(
        module,
        "_BOUND",
        functools.partial(module._helper_collect, container(helper.helper for helper in helpers)),
    )
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == [("a", 1), ("b", 2), ("c", 3)]
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert not any(key.startswith("unreadable-source:") for key in before)
    assert "values:const:held.LABEL" in before
    assert "values:const:cfg.VALUE" in before

    monkeypatch.setattr(configs[1], "VALUE", 3)
    monkeypatch.setattr(configs[2], "VALUE", 2)
    assert info["func"]() == [("a", 1), ("b", 3), ("c", 2)]
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert before != after, "Changed cross-owner LABEL/VALUE pairing must change the manifest"
