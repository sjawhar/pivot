from __future__ import annotations

import importlib
import importlib.machinery
import json
import operator
import pathlib
import subprocess
import sys
from typing import TYPE_CHECKING, Any, cast

import pytest
from tests import test_api
from tests.execution import test_worker_contracts, test_worker_skip_tiers
from tests.fingerprint import source_races

from pivot import api, discovery, fingerprint, loaded_source, project, skip
from pivot import registry as pivot_registry
from pivot import types as pivot_types
from pivot.executor import worker
from pivot.storage import state
from pivot.types import LockData, OutputMessage, StageResult, StageStatus

if TYPE_CHECKING:
    import multiprocessing as mp
    import types

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


def _helper_trust(stage: source_races.Fingerprinted) -> tuple[list[str], list[str]]:
    token, carried = source_races.stage_records(stage)
    return loaded_source.check_stage(stage.manifest, (), (), token, carried)


def _helper_cache_process(root: str, route: str, phase: str, case_name: str) -> None:
    case = source_races.CACHE_CASES[case_name]
    directory = pathlib.Path(root)
    state_dir = directory / ".pivot"
    state_dir.mkdir(exist_ok=True)
    with state.StateDB(state_dir):
        pass
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(project, "_project_root_cache", directory)
        monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
        monkeypatch.setattr(sys, "dont_write_bytecode", True)
        helper = source_races.Route(directory, "reload_helper", route)
        stage: types.FunctionType | None = None
        if phase == "fresh":
            module = helper.load(monkeypatch)
            stage_module = source_races.Route(directory, "reload_stage", "project").load(
                monkeypatch
            )
            stage = cast("types.FunctionType", stage_module.stage)
        else:
            helper.write(case.before)
            module = helper.load(monkeypatch)
            if phase == "hybrid" and case.bind_before_reload:
                stage = source_races.load_stage(directory, monkeypatch, case.stage)
            if phase != "once":
                helper.write(case.after)
                helper.reload(module)
            if phase == "redefined":
                assert loaded_source.digests()[helper.name] == source_races.text(
                    helper.path, case.after
                )
                for target, expected in case.readable_after:
                    assert loaded_source.getsource(operator.attrgetter(target)(module)) == expected
        if case_name in source_races.NO_FIRSTLINE_SOURCES:
            assert "__firstlineno__" not in vars(module.Worker)
        if stage is None:
            stage = source_races.load_stage(directory, monkeypatch, case.stage)
        value = stage()
        with fingerprint.stage_fingerprint_scope("reload/stage") as scope:
            cached = fingerprint.get_stage_fingerprint_cached("reload/stage", stage)
        reused = not any(fingerprint._pending_manifest_writes.values())
        trust = _helper_trust(source_races.Fingerprinted(cached, scope))
        fingerprint.flush_ast_hash_cache()
        fingerprint.flush_manifest_cache()
        fingerprint._close_state_db()
        with state.StateDB(state_dir, readonly=True) as database:
            stored = database.get_raw(fingerprint._make_manifest_cache_key("reload/stage", stage))
        hit = fingerprint._try_manifest_cache_hit("reload/stage", stage)
        # A fresh walk must not read the persistent AST rows the cache hit just used: an old
        # AST hash filed under B's latest digest would otherwise make both sides equally wrong.
        fingerprint._close_state_db()
        fingerprint._hash_function_ast_cache.clear()
        with monkeypatch.context() as uncached:
            uncached.setattr(fingerprint, "_get_state_db", lambda: None)
            complete = fingerprint.get_stage_fingerprint(stage)
        print(
            json.dumps(
                {
                    "value": value,
                    "manifest": cached,
                    "uncached": complete,
                    "hit": hit,
                    "trust": trust,
                    "stored": stored is not None,
                    "reused": reused,
                }
            )
        )
        fingerprint._pending_ast_writes.clear()
        fingerprint._pending_manifest_writes.clear()
        fingerprint._close_state_db()


def _helper_run_cache_process(
    root: pathlib.Path, route: str, phase: str, case: str
) -> dict[str, Any]:
    program = (
        "import sys\n"
        + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
        + "from tests.fingerprint import test_reload_reuse_tiers as tests\n"
        + f"tests._helper_cache_process({str(root)!r}, {route!r}, {phase!r}, {case!r})\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return cast("dict[str, Any]", json.loads(done.stdout))


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("case", ["function", "class"])
def test_fully_redefined_reload_matches_a_fresh_process_and_remains_reusable(
    tmp_path: pathlib.Path, route: str, case: str
) -> None:
    """Row 12: new bytes redefine every function, class and method the stage reaches."""
    reloaded = _helper_run_cache_process(tmp_path, route, "redefined", case)
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", case)

    assert reloaded["value"] == fresh["value"] == "new"
    assert reloaded["stored"], "the reloaded process must store the stage's manifest"
    assert fresh["reused"], "a fresh process must reuse the reloaded process's manifest"
    assert reloaded["manifest"] == reloaded["uncached"] == fresh["uncached"]
    assert fresh["manifest"] == fresh["uncached"] == fresh["hit"]
    assert reloaded["trust"] == fresh["trust"] == [[], []]


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("case", sorted(source_races.NO_FIRSTLINE_SOURCES))
def test_a_class_without_a_first_line_keeps_its_structural_hash_across_reload_and_processes(
    tmp_path: pathlib.Path, route: str, case: str
) -> None:
    once = _helper_run_cache_process(tmp_path, route, "once", case)
    reloaded = _helper_run_cache_process(tmp_path, route, "redefined", case)
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", case)

    assert once["value"] == "old"
    assert reloaded["value"] == fresh["value"] == "new"
    assert once["trust"] == reloaded["trust"] == fresh["trust"] == [[], []]
    assert once["manifest"] == once["uncached"]
    assert reloaded["manifest"] == reloaded["uncached"] == fresh["uncached"]
    assert fresh["manifest"] == fresh["uncached"] == fresh["hit"]
    assert fresh["reused"], "a fresh process must reuse the structural class manifest"


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_a_fresh_process_reads_a_shared_slot_class_that_an_earlier_reload_could_not(
    tmp_path: pathlib.Path, route: str
) -> None:
    once = _helper_run_cache_process(tmp_path, route, "once", "shared-slot")
    reloaded = _helper_run_cache_process(tmp_path, route, "redefined", "shared-slot")
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", "shared-slot")

    assert once["value"] == "old"
    assert reloaded["value"] == fresh["value"] == "new"
    assert once["trust"] == fresh["trust"] == [[], []]
    assert reloaded["trust"] == [[], ["reload_helper"]]
    assert "reload_helper" not in source_races.native_unreadable(once["manifest"])
    assert "reload_helper" in source_races.native_unreadable(reloaded["manifest"])
    assert "reload_helper" not in source_races.native_unreadable(fresh["manifest"])
    assert fresh["manifest"] == fresh["uncached"]


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_persistent_hybrid_manifest_matches_the_readers_uncached_computation(
    tmp_path: pathlib.Path, route: str
) -> None:
    hybrid = _helper_run_cache_process(tmp_path, route, "hybrid", "function")
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", "function")

    assert hybrid["value"] == "old"
    assert hybrid["stored"], "the writer must store the hybrid stage's manifest"
    assert hybrid["manifest"] != fresh["uncached"], (
        "the writer must store a manifest that differs from the reader's fresh computation"
    )
    assert fresh["value"] == "new"
    assert fresh["manifest"] == fresh["uncached"], (
        "a persistent cache hit must describe this process, not the writer's retained code"
    )


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_persistent_manifest_of_a_kept_class_behind_a_partial_matches_the_readers_computation(
    tmp_path: pathlib.Path, route: str
) -> None:
    """Every replay guard passes here: only the cache's source validation can tell the writer's
    kept class from the reader's new one."""
    hybrid = _helper_run_cache_process(tmp_path, route, "hybrid", "partial-class")
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", "partial-class")

    assert hybrid["value"] == "fresh:old"
    assert hybrid["stored"], "the writer must store the kept-class stage's manifest"
    assert hybrid["manifest"] != fresh["uncached"], (
        "the writer must store a manifest that differs from the reader's fresh computation"
    )
    assert fresh["value"] == "fresh:new"
    assert fresh["manifest"] == fresh["uncached"], (
        "a persistent cache hit must describe this process, not the writer's kept class"
    )


_REUSE_FINGERPRINTS = (
    pytest.param({"self:consume": "0123456789abcdef"}, True, id="clean-control"),
    pytest.param(
        {"self:consume": "0123456789abcdef", source_races.NATIVE_MARK: ""},
        False,
        id="native-unreadable",
    ),
)


@pytest.mark.parametrize(("current", "reusable"), _REUSE_FINGERPRINTS)
def test_the_generation_tier_never_reuses_an_identical_native_unreadable_fingerprint(
    tmp_path: pathlib.Path, current: dict[str, str], reusable: bool
) -> None:
    """The lock already holds the same marked manifest, and every generation and input is
    unchanged: only the mark itself can refuse reuse."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    with state.StateDB(tmp_path / ".pivot") as database:
        case = test_worker_skip_tiers._GenerationCase(tmp_path, database)
        case.lock_data["code_manifest"] = dict(current)

        assert case.can_skip(fingerprint=dict(current)) is reusable


@pytest.mark.parametrize(("current", "reusable"), _REUSE_FINGERPRINTS)
def test_the_lock_tier_never_reuses_an_identical_native_unreadable_fingerprint(
    current: dict[str, str], reusable: bool
) -> None:
    source_races.assert_reuse(dict(current), reusable=reusable)


_LATE_MODULE = "late_helper"
_LATE_REASON = "its loader could not supply the source it executed"
_TIER_REUSE_REASON = {
    "generation": "unchanged (generation)",
    "lock": "unchanged",
    "run-cache": "unchanged (run cache)",
}


def _helper_late_records(root: pathlib.Path, *, readable: bool) -> dict[str, str]:
    path = root / f"{_LATE_MODULE}.py"
    record = (
        source_races.text(path, source_races.OLD)
        if readable
        else f"{path.resolve()}\0\0{_LATE_REASON}"
    )
    return {_LATE_MODULE: record}


def _helper_late_info(
    root: pathlib.Path, worker_env: pathlib.Path, records: dict[str, str]
) -> worker.WorkerStageInfo:
    """The worker contract tests' stage, whose unmarked fingerprint uses `late_helper`, sent with
    `records` as the source the stage carries."""
    info = test_worker_contracts._stage_info(
        test_worker_contracts._upper, root, worker_env, no_commit=False
    )
    info["fingerprint"] = {**info["fingerprint"], f"func:{_LATE_MODULE}.value": "fedcba9876543210"}
    info["loaded_sources_token"] = loaded_source._token_of(records)
    info["loaded_sources"] = records
    return info


def _helper_reuse_after(
    tier: str,
    root: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    *,
    readable: bool,
) -> StageResult:
    """Run the stage once with readable carried source, leave it where only `tier` would reuse
    it, then send the same unmarked fingerprint again, its carried source readable or turned
    unreadable after the fingerprint was computed."""
    raw = root / "raw.txt"
    raw.write_text("v1")
    clean = _helper_late_records(root, readable=True)
    loaded_source.set_coordinator(clean)
    first = test_worker_contracts._run_and_apply(
        _helper_late_info(root, worker_env, clean), worker_env, output_queue
    )
    assert first["status"] == StageStatus.RAN, first["reason"]
    match tier:
        case "generation":
            test_worker_contracts._record_dep_generation(root)
        case "run-cache":
            raw.write_text("v2")
            other = test_worker_contracts._run_and_apply(
                _helper_late_info(root, worker_env, clean), worker_env, output_queue
            )
            assert other["status"] == StageStatus.RAN, other["reason"]
            raw.write_text("v1")
        case _:
            assert tier == "lock", tier
    sent = _helper_late_records(root, readable=readable)
    return test_worker_contracts._run_and_apply(
        _helper_late_info(root, worker_env, sent), worker_env, output_queue
    )


@pytest.mark.parametrize("tier", sorted(_TIER_REUSE_REASON))
def test_each_reuse_tier_reuses_a_stage_whose_carried_source_stays_readable(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tier: str,
) -> None:
    result = _helper_reuse_after(tier, tmp_path, worker_env, output_queue, readable=True)

    assert (result["status"], result["reason"]) == (StageStatus.CACHED, _TIER_REUSE_REASON[tier])


@pytest.mark.parametrize("tier", sorted(_TIER_REUSE_REASON))
def test_no_reuse_tier_reuses_a_stage_whose_carried_source_turned_unreadable_after_fingerprinting(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tier: str,
) -> None:
    """The fingerprint carries no mark and still equals the lock; only the stage's carried
    source projection became unreadable after it was computed."""
    result = _helper_reuse_after(tier, tmp_path, worker_env, output_queue, readable=False)

    assert result["status"] == StageStatus.RAN, result["reason"]


@pytest.mark.parametrize("tier", sorted(_TIER_REUSE_REASON))
@pytest.mark.parametrize("target", ["method-module", "owner-module"])
@pytest.mark.parametrize("trust", ["clean", "unreadable", "edited"])
def test_no_fingerprint_loader_source_trust_precedes_every_reuse_tier(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tier: str,
    target: str,
    trust: str,
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    callback_route = source_races.Route(tmp_path, _LATE_MODULE, "project")
    callback_route.write(b"read = lambda path: path.read_text()\n")
    callback_module = callback_route.load(monkeypatch)
    loader_route = source_races.Route(tmp_path, "late_loaders", "project")
    loader_source = (
        b"from pivot import loaders\n"
        + b"from late_helper import read as callback\n\n\n"
        + b"class Text(loaders.Text):\n"
        + b"    def load(self, path):\n"
        + b"        return callback(path)\n"
    )
    loader_route.write(loader_source)
    loader_module = loader_route.load(monkeypatch)
    stage = source_races.load_stage(
        tmp_path, monkeypatch, b"def stage(data: str) -> str:\n    return data.upper()\n"
    )
    dependency = test_worker_contracts._ref(
        "raw", tag=pivot_types.ArtifactTag.INPUT, loader=loader_module.Text()
    )
    info = test_worker_contracts._stage_info(
        stage, tmp_path, worker_env, deps={"data": dependency}, no_commit=False
    )
    info["no_fingerprint"] = True
    definition = test_api._stage_info(stage)
    definition["name"] = test_worker_contracts._STAGE
    definition["no_fingerprint"] = True
    info["declared_code_files"] = tuple(
        str(code_file.spelled.absolute())
        for code_file in pivot_registry.code_files(
            stage, definition["code_deps"], tmp_path, definition["name"]
        )
    )
    definition["deps"] = info["deps"]
    definition["outs"] = info["outs"]
    manifest = api.stage_fingerprint(
        definition["name"], definition, use_manifest_cache=False
    ).manifest
    assert 'owner:["late_helper","dep:data:func:late_loaders.callback"]' in manifest
    assert "dep:data:loader:late_loaders.Text:load" in manifest
    assert not source_races.native_unreadable(manifest), manifest
    info["fingerprint"] = manifest
    clean = loaded_source.digests_for_workers()
    loaded_source.set_coordinator(clean)
    info["loaded_sources_token"] = loaded_source._token_of(clean)
    info["loaded_sources"] = clean
    raw = tmp_path / "raw.txt"
    raw.write_text("v1")
    first = test_worker_contracts._run_and_apply(info, worker_env, output_queue)
    assert first["status"] == StageStatus.RAN, first["reason"]
    match tier:
        case "generation":
            test_worker_contracts._record_dep_generation(tmp_path)
        case "run-cache":
            raw.write_text("v2")
            other = test_worker_contracts._run_and_apply(info, worker_env, output_queue)
            assert other["status"] == StageStatus.RAN, other["reason"]
            raw.write_text("v1")
        case _:
            assert tier == "lock", tier
    route, module = {
        "method-module": (loader_route, loader_module),
        "owner-module": (callback_route, callback_module),
    }[target]
    if trust == "unreadable":
        opaque = discovery._RecordingLoader(
            source_races.ProxyLoader(
                importlib.machinery.SourceFileLoader(route.name, str(route.path))
            )
        )
        finder = source_races.ServingFinder(route.name, opaque, str(route.path))
        with monkeypatch.context() as patch:
            patch.setattr(sys, "meta_path", [finder, *sys.meta_path])
            assert importlib.reload(module) is module
        assert loaded_source.digest(str(route.path)) is None
    elif trust == "edited":
        route.write(route.path.read_bytes() + b"# source changed after fingerprinting\n")
        route.reload(module)
        assert loaded_source.digests()[route.name] != clean[route.name]
    else:
        assert trust == "clean", trust
    effective = worker._effective_source_fingerprint(info, manifest)
    if trust == "clean":
        assert effective == manifest
    else:
        assert effective != manifest
        source_races.assert_reuse(effective, reusable=False)
        if trust == "unreadable":
            assert source_races.native_unreadable(effective) == {route.name}
        else:
            assert skip.edited_source_modules(effective) == {route.name}
    result = test_worker_contracts._run_and_apply(info, worker_env, output_queue)
    if trust == "clean":
        assert (result["status"], result["reason"]) == (
            StageStatus.CACHED,
            _TIER_REUSE_REASON[tier],
        )
    else:
        assert result["status"] == StageStatus.RAN, result["reason"]
    assert test_worker_contracts._output_path(tmp_path).read_text() == "V1"


# Row 18 keeps the existing worker guards:
# test_code_edited_during_run.py::test_out_of_root_helper_imported_after_its_edit_is_not_reused
# test_loaded_source.py::test_check_stage_uses_digests_a_stage_carries
# test_loaded_source.py::test_check_stage_compares_by_module_name_and_file
# integration/test_warm_workers.py::
# test_server_runs_do_not_rerun_a_stage_that_never_used_an_edited_helper


def test_current_untrusted_source_keeps_explain_diffs_and_vetoes_pull_recovery() -> None:
    marked = {"self:stage": "aaa", f"{skip.UNREADABLE_SOURCE_KEY_PREFIX}helper": ""}
    no_lock = skip.check_stage(None, marked, {}, {}, [], explain=True)
    assert no_lock["changed"] is True
    assert source_races.run_cache_reached(marked, None) is False

    lock_data = LockData(
        code_manifest=dict(marked),
        params={"alpha": 1},
        dep_hashes={},
        output_hashes={pivot_types.ArtifactIdentity("s", "out"): pivot_types.FileHash(hash="111")},
    )
    explained = skip.check_stage(
        lock_data,
        marked,
        {"alpha": 2},
        {},
        [pivot_types.ArtifactIdentity("s", "other")],
        explain=True,
        unavailable_reads=pivot_types.UnavailableReads(reason="read object missing", pullable=True),
    )
    assert explained["changed"] is True
    assert source_races.run_cache_reached(marked, lock_data) is False
    assert "param_changes" in explained
    assert explained["param_changes"]

    same_state = skip.check_stage(
        lock_data,
        marked,
        {"alpha": 1},
        {},
        [pivot_types.ArtifactIdentity("s", "out")],
        explain=True,
        unavailable_reads=pivot_types.UnavailableReads(reason="read object missing", pullable=True),
    )
    assert same_state["changed"] is True
    assert "recovery" not in same_state, "a pull alone cannot make untrusted source current"
    assert "code_changes" in same_state
    assert same_state["code_changes"] == []
