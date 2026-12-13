from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api

if TYPE_CHECKING:
    import pathlib

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_SOURCE = """import functools
from pivot import Pipeline, stage

class Token:
    pass
A = Token
class {second_type}:
    pass
B = {second_type}

def impl(self, item, value=0):
    return value
FIRST = impl
def impl(self, item, value=0):
    return value
SECOND = impl
FIRST.__defaults__ = (1,)
SECOND.__defaults__ = (2,)

class Router:
    @functools.singledispatchmethod
    def run(self, item):
        return 0

Router.run.register(A, FIRST)
Router.run.register(B, SECOND)

@stage
def result() -> str:
    return str(Router().run(A())) + ":" + str(Router().run(B()))

with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    "second_type",
    [
        pytest.param("Token", id="same-qualified-dispatch-types"),
        pytest.param("OtherToken", id="distinct-type-control"),
    ],
)
def test_dispatch_type_bindings_preserve_scalar_default_pairing(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    second_type: str,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _SOURCE.format(second_type=second_type).encode()
    route.write(source)
    module = route.load(monkeypatch)
    assert module.A is not module.B
    assert module.FIRST is not module.SECOND
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:2"
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    cached_before = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert cached_before == before
    assert "values:default:pipeline.impl.value" in before
    assert not any(key.startswith("unreadable-source:") for key in before)

    monkeypatch.setattr(module.FIRST, "__defaults__", (2,))
    monkeypatch.setattr(module.SECOND, "__defaults__", (1,))
    assert info["func"]() == "2:1"
    assert route.path.read_bytes() == source, (
        "Only scalar defaults change, not registrations or code"
    )
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    cached_after = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert cached_after == after
    assert before != after, "Dispatch types must retain their implementation/value association"
