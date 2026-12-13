from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint

if TYPE_CHECKING:
    import pathlib

    import pytest_mock

_SOURCE = """from pivot import Pipeline, stage


class C:
    X = 1


_FIRST = C


class C:
    X = 2


_SECOND = C


class C(_FIRST):
    pass


{shadow}


@stage
def result() -> str:
    return str(_FIRST.X) + ":" + str(_SECOND.X) + ":" + str(C.X)


with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize("starts_shadowed", [False, True], ids=["add-own", "remove-own"])
def test_equal_class_attribute_owner_change_keeps_replay_equal_to_a_fresh_walk(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    starts_shadowed: bool,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_SOURCE.format(shadow="C.X = 1" if starts_shadowed else "").encode())
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert "values:const:pipeline.C.X" in cold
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

    if starts_shadowed:
        del module.C.X
    else:
        module.C.X = 1
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert replayed == fresh, "An equal-valued attribute override changes the defining holder"
