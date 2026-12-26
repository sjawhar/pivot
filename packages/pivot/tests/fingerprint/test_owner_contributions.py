from __future__ import annotations

import itertools
import json
import sys
import types
from typing import TYPE_CHECKING

import pytest
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, fingerprint, loaded_source, skip
from pivot import types as pivot_types
from pivot.types import LockData

if TYPE_CHECKING:
    import pathlib

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


_FACADE_SOURCE = b"def fn():\n    return target()\n"
_OWNER_HELPERS = (
    b'a = lambda: "A"\n'
    + b'b = lambda: "B"\n'
    + b'c = lambda: "C"\n'
    + b'\nclass facade:\n    @staticmethod\n    def fn():\n        return "static"\n'
)


def _helper_facades(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, helpers_module: types.ModuleType
) -> tuple[types.ModuleType, ...]:
    route = source_races.Route(root, "facade", "project")
    route.write(_FACADE_SOURCE)
    result = list[types.ModuleType]()
    for name in ("a", "b", "c"):
        module = route.load(monkeypatch)
        vars(module)["target"] = getattr(helpers_module, name)
        result.append(module)
    return tuple(result)


def _helper_owner_stage(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, facades: tuple[types.ModuleType, ...]
) -> types.FunctionType:
    bridge = source_races.bridge(monkeypatch)
    vars(bridge).update(zip(("LEFT", "RIGHT", "EXTRA"), facades, strict=True))
    return source_races.load_stage(
        root,
        monkeypatch,
        b"from reload_bridge import LEFT, RIGHT, EXTRA\n\n\n"
        + b"def stage():\n    return LEFT.fn() + RIGHT.fn() + EXTRA.fn()\n",
    )


def _helper_owner_entries(manifest: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in manifest.items() if key.startswith("owner:")}


@pytest.mark.parametrize("contributors", [2, 3])
def test_owner_contributions_preserve_every_body_through_facade_collisions_and_replay(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, contributors: int
) -> None:
    helpers_route = source_races.Route(same_stat_project, "helpers", "project")
    helpers_route.write(_OWNER_HELPERS)
    helpers_module = helpers_route.load(monkeypatch)
    facades = _helper_facades(same_stat_project, monkeypatch, helpers_module)
    selected = facades[:contributors]
    expected: dict[str, str] | None = None
    first_manifest: dict[str, str] | None = None
    for order in itertools.permutations(selected):
        reached = (*order, order[0]) if contributors == 2 else order
        stage = _helper_owner_stage(same_stat_project, monkeypatch, reached)
        info = helpers.registry_stage_info(stage)
        first = api.stage_fingerprint(info["name"], info)
        first_manifest = first.manifest
        owners = _helper_owner_entries(first.manifest)
        assert owners
        key = 'owner:["helpers","func:facade.target"]'
        assert key in owners
        if expected is None:
            expected = owners
        assert owners == expected
        fingerprint.flush_manifest_cache()
        with fingerprint.stage_fingerprint_scope(info["name"], None) as replay:
            assert fingerprint._try_manifest_cache_hit(info["name"], stage) is not None
        assert replay["source_evidence"].contributions["func:facade.target"]["helpers"] == {
            fingerprint.hash_function_ast(getattr(helpers_module, name))
            for name in ("a", "b", "c")[:contributors]
        }
        fingerprint._hash_function_ast_cache.clear()
        second = api.stage_fingerprint(info["name"], info)
        assert second.manifest == first.manifest
        assert (
            api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
            == first.manifest
        )
        with pytest.raises(ValueError, match="owner"):
            api.manifest_value(key, helpers_module.a)
    # The only helper body change is the second contributor, not the ordinary first winner.
    helpers_route.write(_OWNER_HELPERS.replace(b'"B"', b'"changed B"'))
    changed = helpers_route.load(monkeypatch)
    new_facades = _helper_facades(same_stat_project, monkeypatch, changed)
    reached = (new_facades[0], new_facades[1], new_facades[contributors - 1])
    stage = _helper_owner_stage(same_stat_project, monkeypatch, reached)
    current = api.stage_fingerprint("api/use", helpers.registry_stage_info(stage)).manifest
    assert _helper_owner_entries(current) != expected
    assert "changed B" in stage()
    assert first_manifest is not None
    decision = skip.check_stage(
        LockData(code_manifest=first_manifest, params={}, dep_hashes={}, output_hashes={}),
        current,
        {},
        {},
        [],
    )
    assert decision["changed"] is True


def test_natural_staticmethod_lambda_collision_and_ordinary_owner_suffix_keys(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = source_races.Route(same_stat_project, "helpers", "project")
    helper.write(_OWNER_HELPERS + b'\ndef ordinary():\n    return "ordinary"\n')
    module = helper.load(monkeypatch)
    module.ordinary.__qualname__ = "facade.fn.<owner>"
    bridge = types.ModuleType("helpers.facade")
    monkeypatch.setitem(sys.modules, "reload_bridge", bridge)
    # Same natural spelling as the staticmethod's definition, but a different reached lambda.
    vars(bridge)["fn"] = module.a
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import helpers\nimport reload_bridge as facade\n\n\n"
        + b"def stage():\n    return helpers.facade.fn() + facade.fn() + helpers.ordinary()\n",
    )
    found = api.stage_fingerprint("api/use", helpers.registry_stage_info(stage)).manifest
    ordinary = "func:helpers.facade.fn.<owner>"
    assert ordinary in found
    assert api.manifest_value(ordinary, module.ordinary) == found[ordinary]
    assert _helper_owner_entries(found)


@pytest.mark.parametrize("owner", ["bet2467:owner", 'quotes"and:delimiters'])
def test_owner_module_names_decode_losslessly_and_null_claims_no_module(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    helper = source_races.Route(same_stat_project, owner, "project")
    helper.write(source_races.NEW)
    module = helper.load(monkeypatch)
    bridge = source_races.bridge(monkeypatch)
    vars(bridge)["value"] = module.value
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_bridge import value\n\n\ndef stage():\n    return value()\n",
    )
    computed = api.stage_fingerprint("api/use", helpers.registry_stage_info(stage)).manifest
    generated = "owner:" + json.dumps([owner, f"func:{owner}.value"], separators=(",", ":"))
    assert generated in computed
    binding = 'dep:owner:func:facade."quoted:fn.<owner>'
    encoded = "owner:" + json.dumps([owner, binding], separators=(",", ":"))
    no_owner = "owner:" + json.dumps([None, binding], separators=(",", ":"))
    records = loaded_source.digests()
    loaded_source.set_coordinator(records)
    edited = {owner: source_races.text(helper.path, source_races.OLD)}
    assert loaded_source.check_stage(
        {encoded: fingerprint.hash_function_ast(module.value)},
        (),
        (),
        loaded_source._token_of(edited),
        edited,
    ) == ([owner], [])
    assert loaded_source.check_stage(
        {no_owner: "hash"},
        (),
        (),
        loaded_source._token_of(edited),
        edited,
    ) == ([], [])
    assert loaded_source.digests() == records
    assert list(fingerprint.manifest_entries({encoded: "hash"}, ())) == [encoded]
    with pytest.raises(ValueError, match="owner"):
        api.manifest_value(encoded, module.value)


_NESTED_OWNER_LOADERS = (
    b"from collections.abc import Callable\n"
    + b"import dataclasses\nfrom pivot import loaders\n\n"
    + b"@dataclasses.dataclass(frozen=True)\n"
    + b"class Callback(loaders.Loader[str]):\n"
    + b"    callback: Callable[[], str]\n"
    + b"    def load(self, path):\n        return self.callback()\n"
    + b"    def save(self, value, path):\n        path.write_text(value)\n\n"
    + b"@dataclasses.dataclass(frozen=True)\n"
    + b"class Nested(loaders.Loader[str]):\n"
    + b"    inner: Callback\n"
    + b"    def load(self, path):\n        return self.inner.load(path)\n"
    + b"    def save(self, value, path):\n        self.inner.save(value, path)\n"
)


@pytest.mark.parametrize("no_fingerprint", [False, True])
def test_nested_loader_owner_contributions_and_kind_named_fields_keep_their_keys(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, no_fingerprint: bool
) -> None:
    helpers_route = source_races.Route(same_stat_project, "helpers", "project")
    helpers_route.write(_OWNER_HELPERS)
    helper_module = helpers_route.load(monkeypatch)
    callback = _helper_owner_stage(
        same_stat_project,
        monkeypatch,
        _helper_facades(same_stat_project, monkeypatch, helper_module),
    )
    loader_route = source_races.Route(same_stat_project, "owner_loaders", "project")
    loader_route.write(_NESTED_OWNER_LOADERS)
    loader_module = loader_route.load(monkeypatch)
    root_route = source_races.Route(same_stat_project, "owner_root", "project")
    root_route.write(b'def stage():\n    return "root"\n')
    stage = root_route.load(monkeypatch).stage
    info = helpers.registry_stage_info(stage)
    info["no_fingerprint"] = no_fingerprint
    dep = info["deps"].pop("data")
    dep.format = loader_module.Nested(loader_module.Callback(callback))
    info["deps"]["owner"] = dep
    output = pivot_types.ArtifactRef(
        identity=pivot_types.ArtifactIdentity(info["name"], "owner"),
        format=dep.format,
        python_type=str,
        tag=pivot_types.ArtifactTag.DATA,
    )
    info["outs"] = [output]
    first = api.stage_fingerprint(info["name"], info).manifest
    dep_key = 'owner:["helpers","dep:owner:func:facade.target"]'
    out_key = 'owner:["helpers","out:api/use:owner:func:facade.target"]'
    assert dep_key in first and out_key in first
    assert first[dep_key] == first[out_key]
    assert not source_races.native_unreadable(first)
    assert "func:facade.target" in fingerprint.manifest_entries(first, ("api/use:owner",))
    fingerprint.flush_manifest_cache()
    second = api.stage_fingerprint(info["name"], info).manifest
    assert second == first
    assert api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest == first
    for kind in ("dep:owner", "out:api/use:owner"):
        method_key = f"{kind}:loader:owner_loaders.Nested:load"
        assert api.manifest_value(method_key, loader_module.Nested.load) == first[method_key]
