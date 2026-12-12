from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint

if TYPE_CHECKING:
    import pathlib

    import pytest_mock

_MODULE_SOURCE = """import types

from pivot import Pipeline, stage


A = types.ModuleType("cfg")
A.X = 1
B = types.ModuleType("cfg")
B.X = 2
_THIRD = types.ModuleType("cfg")
_THIRD.X = 1
C = {initial_binding}


@stage
def result() -> str:
    return str(A.X) + ":" + str(B.X) + ":" + str(C.X)


with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    ("initial_binding", "replacement_binding"),
    [
        pytest.param("_THIRD", "A", id="merge-three-holders-into-two"),
        pytest.param("A", "_THIRD", id="split-two-holders-into-three"),
    ],
)
def test_equal_module_values_keep_replay_equal_to_a_fresh_walk_when_namespace_sharing_changes(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial_binding: str,
    replacement_binding: str,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _MODULE_SOURCE.format(initial_binding=initial_binding).encode()
    route.write(source)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    assert module.A is not module.B
    assert module.A is not module._THIRD
    assert module.B is not module._THIRD
    assert module.C is getattr(module, initial_binding)
    assert info["func"]() == "1:2:1"

    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The unchanged control must replay a real stored row"
    assert unchanged == cold
    assert "values:const:cfg.X" in cold, "The cold walk must record the distinct namespaces"

    monkeypatch.setattr(module, "C", getattr(module, replacement_binding))
    assert module.C is getattr(module, replacement_binding)
    assert route.path.read_bytes() == source, "Only live namespace sharing may change"
    assert info["func"]() == "1:2:1"

    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert replayed == fresh, "Equal module values do not preserve namespace-holder sharing"
