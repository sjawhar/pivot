from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from tests.fingerprint import source_races

from pivot import api, loaded_source

if TYPE_CHECKING:
    import pathlib
    import types

    from pivot import compose

# These tests load fresh projects rather than borrowing the test-package source bootstrap.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_PIPELINE_SOURCE = (
    b"from pivot import compose\n"
    + b"from registry_default_helper import helper\n\n\n"
    + b"def stage() -> str:\n    return helper()\n\n\n"
    + b"with compose.Pipeline('defaults') as pipeline:\n    compose.stage(stage)()\n"
)
_LIST_HELPER = b"def helper(values: list[str] = ['a']) -> str:\n    return ','.join(values)\n"


@pytest.mark.parametrize(
    ("helper_source", "attribute", "assigned", "before_output", "after_output"),
    [
        pytest.param(
            b"def helper(value: int = 1) -> str:\n    return repr(value)\n",
            "__defaults__",
            (2,),
            "1",
            "2",
            id="positional-scalar",
        ),
        pytest.param(
            b"def helper(*, value: int = 1) -> str:\n    return repr(value)\n",
            "__kwdefaults__",
            {"value": 2},
            "1",
            "2",
            id="keyword-only-scalar",
        ),
        pytest.param(
            b"def helper(value: tuple[float, ...] = (1, 2)) -> str:\n    return repr(value)\n",
            "__defaults__",
            ((1.0, 2),),
            "(1, 2)",
            "(1.0, 2)",
            id="equal-value-other-type",
        ),
    ],
)
def test_registered_manifest_changes_when_reached_helper_defaults_are_reassigned(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper_source: bytes,
    attribute: str,
    assigned: object,
    before_output: str,
    after_output: str,
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(helper_source)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)

    assert stage() == before_output
    before = dict(pipeline.ensure_fingerprint(name))
    assert "func:registry_default_helper.helper" in before
    assert not source_races.native_unreadable(before), before
    revision = loaded_source.source_revision()

    monkeypatch.setattr(helper, attribute, assigned)

    assert stage() == after_output
    assert after_output != before_output
    assert loaded_source.source_revision() is revision
    after = pipeline.ensure_fingerprint(name)
    fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
    assert loaded_source.source_revision() is revision
    assert fresh != before, "An uncached walk must detect the helper's changed default"
    assert after != before, "The registered manifest must detect the helper's changed default"
    assert after == fresh


def test_registered_manifest_changes_when_reached_helper_literal_default_mutates_in_place(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(_LIST_HELPER)
    module = route.load(monkeypatch)
    helper = cast("types.FunctionType", module.helper)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)
    defaults = helper.__defaults__
    assert defaults is not None
    values = cast("list[str]", defaults[0])

    assert stage() == "a"
    previous = dict(pipeline.ensure_fingerprint(name))
    assert "func:registry_default_helper.helper" in previous
    assert not source_races.native_unreadable(previous), previous
    key = "default:registry_default_helper.helper.values"
    assert key not in previous, "The unchanged literal is covered by the helper's AST"
    revision = loaded_source.source_revision()
    previous_output = "a"

    for appended, expected_output in (("b", "a,b"), ("c", "a,b,c")):
        values.append(appended)

        assert helper.__defaults__ is defaults
        assert defaults[0] is values
        assert stage() == expected_output
        assert expected_output != previous_output
        assert loaded_source.source_revision() is revision
        current = pipeline.ensure_fingerprint(name)
        fresh = api.stage_fingerprint(name, info, use_manifest_cache=False).manifest
        assert loaded_source.source_revision() is revision
        assert fresh != previous, "An uncached walk must detect each in-place default mutation"
        assert current != previous, "The registered manifest must detect each default mutation"
        assert current == fresh
        assert key in current, "The mutated literal default must be recorded by value"
        previous = dict(current)
        previous_output = expected_output


def test_registered_manifest_reuses_unchanged_reached_helper_defaults(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "registry_default_helper", "project")
    route.write(_LIST_HELPER)
    route.load(monkeypatch)
    stage = source_races.load_stage(same_stat_project, monkeypatch, _PIPELINE_SOURCE)
    pipeline = cast("compose.Pipeline", stage.__globals__["pipeline"])
    name = "defaults/stage"
    info = pipeline.get_stage(name)

    assert stage() == "a"
    memo = pipeline.ensure_fingerprint(name)
    assert "func:registry_default_helper.helper" in memo
    assert not source_races.native_unreadable(memo), memo
    revision = loaded_source.source_revision()

    assert stage() == "a"
    assert pipeline.ensure_fingerprint(name) is memo
    assert api.stage_fingerprint(name, info, use_manifest_cache=False).manifest == memo
    assert pipeline.ensure_fingerprint(name) is memo
    assert loaded_source.source_revision() is revision
