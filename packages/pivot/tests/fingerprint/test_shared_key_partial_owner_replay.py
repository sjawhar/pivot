from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint

if TYPE_CHECKING:
    import pathlib

    import pytest_mock

_SOURCE = """import functools
import types
from pivot import Pipeline, stage


def _helper(x=0):
    return x


_A = types.FunctionType(_helper.__code__, globals(), "_helper", (1,))
_B = types.FunctionType(_helper.__code__, globals(), "_helper", (2,))
_THIRD = types.FunctionType(_helper.__code__, globals(), "_helper", (1,))


def _join(a, b, c):
    return str(a()) + ":" + str(b()) + ":" + str(c())


_BOUND = functools.partial(_join, _A, _B, {initial})


@stage
def result() -> str:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    ("initial", "replacement"),
    [
        pytest.param("_A", "_THIRD", id="split-two-holders-into-three"),
        pytest.param("_THIRD", "_A", id="merge-three-holders-into-two"),
    ],
)
def test_a_partial_function_holder_alias_keeps_replay_equal_to_a_fresh_walk(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial: str,
    replacement: str,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _SOURCE.format(initial=initial).encode()
    route.write(source)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    values_key = "values:default:pipeline._helper.x"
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

    monkeypatch.setattr(
        module,
        "_BOUND",
        module.functools.partial(module._join, module._A, module._B, getattr(module, replacement)),
    )
    assert route.path.read_bytes() == source, "Only live partial-argument sharing may change"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert cold[values_key] != fresh[values_key], "The value-holder partition must change"
    assert {key: value for key, value in cold.items() if not key.startswith("values:")} == {
        key: value for key, value in fresh.items() if not key.startswith("values:")
    }, "This case changes no ordinary entry or code hash"
    assert replayed == fresh, "Partial argument aliasing must preserve the value-holder partition"
