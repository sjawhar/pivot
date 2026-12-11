"""Integration tests for skip detection pipeline end-to-end.

These tests exercise the full three-tier skip detection algorithm:
1. O(1) generation check
2. O(n) lock file comparison
3. Run cache lookup

Unlike unit tests that mock internals, these tests use the actual execute_stage()
function and simulate coordinator behavior (applying deferred writes) between runs.
"""

from __future__ import annotations

import inspect
import shutil
from typing import TYPE_CHECKING

import lmdb

from pivot import executor, loaders, stage_def
from pivot.executor import worker
from pivot.storage import cache, lock, state
from pivot.storage import store as store_mod
from pivot.types import ArtifactIdentity, ArtifactRef, ArtifactTag, identity_key
from tests import helpers

if TYPE_CHECKING:
    import multiprocessing as mp
    import pathlib
    from collections.abc import Callable

    from pytest_mock import MockerFixture

    from pivot.executor import WorkerStageInfo
    from pivot.registry import PipelineLike
    from pivot.types import OutputMessage, StageResult


# =============================================================================
# Module-level helpers (required for pickling in worker processes)
# =============================================================================


def _helper_noop() -> None:
    """No-op stage for skip detection tests."""


def _helper_write_output(path: pathlib.Path) -> None:
    """Write a marker file."""
    path.write_text("output")


def _input_ref(name: str) -> ArtifactRef:
    return ArtifactRef(
        identity=ArtifactIdentity(name, None),
        format=loaders.Text(),
        python_type=str,
        tag=ArtifactTag.INPUT,
    )


def _output_ref(stage_name: str) -> ArtifactRef:
    return ArtifactRef(
        identity=ArtifactIdentity(stage_name, None),
        format=loaders.Text(),
        python_type=str,
        tag=ArtifactTag.DATA,
    )


def _make_stage_info(
    func: Callable[..., object],
    tmp_path: pathlib.Path,
    *,
    fingerprint: dict[str, str] | None = None,
    deps: dict[str, ArtifactRef] | None = None,
    outs: list[ArtifactRef] | None = None,
    params: stage_def.StageParams | None = None,
    signature: inspect.Signature | None = None,
    checkout_modes: list[cache.CheckoutMode] | None = None,
    run_id: str = "test_run",
    force: bool = False,
    no_commit: bool = False,
    params_arg_name: str | None = None,
) -> WorkerStageInfo:
    """Create a WorkerStageInfo with sensible defaults for testing."""
    deps = deps or {}
    outs = outs or []
    return {
        "func": func,
        "fingerprint": fingerprint or {"self:test": "abc123"},
        "deps": deps,
        "signature": signature,
        "outs": outs,
        "store_spec": {
            "cache_dir": str(tmp_path / ".pivot" / "cache"),
            "project_root": str(tmp_path),
            "pipeline_name": "test",
            "input_bindings": {
                ref.identity.producer: ref.identity.producer for ref in deps.values()
            },
            "checkout_modes": checkout_modes
            or [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY],
        },
        "params": params,
        "variant": None,
        "overrides": {},
        "run_id": run_id,
        "force": force,
        "no_commit": no_commit,
        "params_arg_name": params_arg_name,
        "project_root": tmp_path,
        "state_dir": tmp_path / ".pivot",
        "state_dir_resolution": tmp_path / ".pivot",
        "collection_params": {},
        "incremental_inputs": {},
        "unsafe_fingerprint": False,
        "no_fingerprint": False,
        "declared_code_files": (),
        "loaded_sources_token": "",
        "remote_run_cache": None,
    }


def _apply_deferred_writes(
    stage_name: str,
    stage_info: WorkerStageInfo,
    result: StageResult,
) -> None:
    """Simulate coordinator behavior: apply deferred writes from worker result.

    In production, the coordinator (engine) calls apply_deferred_writes after
    each stage completes. We replicate this to test the full skip detection
    pipeline end-to-end.
    """
    if "deferred_writes" not in result:
        return
    deferred = result["deferred_writes"]
    state_dir = stage_info["state_dir"]

    out_paths = [identity_key(out.identity) for out in stage_info["outs"]]

    with state.StateDB(state_dir) as state_db:
        state_db.apply_deferred_writes(stage_name, out_paths, deferred)


# =============================================================================
# Test: Generation skip with Pivot-produced deps
# =============================================================================


def test_generation_skip_with_pivot_produced_deps(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """Stage with all Pivot-produced deps skips via generation (no hashing).

    Two-stage pipeline: step1 produces output, step2 consumes it.
    After both run and deferred writes are applied, step2's second run should
    skip via generation check (Tier 1) without hashing any files.
    """
    (tmp_path / "input.txt").write_text("data")

    def step1_func(_0: str) -> str:
        return _0.upper()

    def step2_func(_0: str) -> str:
        output = f"Final: {_0}"
        (tmp_path / "final.txt").write_text(output)
        return output

    step1_info = _make_stage_info(
        step1_func,
        tmp_path,
        fingerprint={"self:step1": "fp1"},
        deps={"_0": _input_ref("input.txt")},
        outs=[_output_ref("step1")],
    )
    step2_info = _make_stage_info(
        step2_func,
        tmp_path,
        fingerprint={"self:step2": "fp2"},
        deps={"_0": _output_ref("step1")},
        outs=[_output_ref("step2")],
    )

    # First run: both stages execute
    result1_step1 = executor.execute_stage("step1", step1_info, worker_env, output_queue)
    assert result1_step1["status"] == "ran"
    _apply_deferred_writes("step1", step1_info, result1_step1)

    result1_step2 = executor.execute_stage("step2", step2_info, worker_env, output_queue)
    assert result1_step2["status"] == "ran"
    _apply_deferred_writes("step2", step2_info, result1_step2)

    assert (tmp_path / "final.txt").read_text() == "Final: DATA"

    # Second run: step1 skips (external dep falls through to hash check)
    result2_step1 = executor.execute_stage("step1", step1_info, worker_env, output_queue)
    assert result2_step1["status"] == "cached"
    # No need to re-apply deferred writes for skipped stages (no deferred_writes in result)

    # Second run: step2 should skip via generation check (intermediate.txt is Pivot-produced)
    hash_spy = mocker.patch(
        "pivot.executor.worker.hash_dependencies",
        autospec=True,
        wraps=worker.hash_dependencies,
    )
    result2_step2 = executor.execute_stage("step2", step2_info, worker_env, output_queue)

    assert result2_step2["status"] == "cached", f"Expected skip, got: {result2_step2}"
    assert result2_step2["reason"] == "unchanged (generation)", (
        f"Expected generation skip, got: {result2_step2['reason']}"
    )
    hash_spy.assert_not_called()


# =============================================================================
# Test: External dep falls through to hash-based check
# =============================================================================


def test_external_dep_falls_through_to_hash_check(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """Stage with external dep (no generation counter) falls through to hash-based check.

    External files aren't produced by any Pivot stage, so they lack generation
    counters in StateDB. The generation check returns False and execution falls
    through to Tier 2 (lock file comparison with full hashing).
    """
    (tmp_path / "external_data.txt").write_text("external content")

    def stage_func(_0: str) -> str:
        data = (tmp_path / "external_data.txt").read_text()
        output = data.upper()
        (tmp_path / "output.txt").write_text(output)
        return output

    stage_info = _make_stage_info(
        stage_func,
        tmp_path,
        fingerprint={"self:stage": "fp1"},
        deps={"_0": _input_ref("external_data.txt")},
        outs=[_output_ref("test_stage")],
    )

    # First run
    result1 = executor.execute_stage("test_stage", stage_info, worker_env, output_queue)
    assert result1["status"] == "ran"
    _apply_deferred_writes("test_stage", stage_info, result1)

    # Second run: should skip via hash check (not generation)
    hash_spy = mocker.patch(
        "pivot.executor.worker.hash_dependencies",
        autospec=True,
        wraps=worker.hash_dependencies,
    )
    result2 = executor.execute_stage("test_stage", stage_info, worker_env, output_queue)

    assert result2["status"] == "cached"
    assert result2["reason"] == "unchanged", (
        f"Expected hash-based skip (not generation), got: {result2['reason']}"
    )
    hash_spy.assert_called_once()


# =============================================================================
# Test: Cleared StateDB degrades gracefully to lock comparison
# =============================================================================


def test_cleared_statedb_degrades_to_lock_comparison(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """After clearing StateDB, skip detection degrades to lock comparison.

    The generation check fails (no generations in cleared DB), but the lock
    file still has valid fingerprint + dep_hashes, so Tier 2 can still skip.
    """
    (tmp_path / "input.txt").write_text("data")

    def stage_func(_0: str) -> str:
        result = "result"
        (tmp_path / "output.txt").write_text(result)
        return result

    stage_info = _make_stage_info(
        stage_func,
        tmp_path,
        fingerprint={"self:stage": "fp1"},
        deps={"_0": _input_ref("input.txt")},
        outs=[_output_ref("test_stage")],
    )

    # First run
    result1 = executor.execute_stage("test_stage", stage_info, worker_env, output_queue)
    assert result1["status"] == "ran"
    _apply_deferred_writes("test_stage", stage_info, result1)

    # Clear StateDB (simulates DB corruption or manual reset)
    lmdb_dir = tmp_path / ".pivot" / "state.lmdb"
    if lmdb_dir.exists():
        shutil.rmtree(lmdb_dir)

    # Second run: lock file still exists, so hash comparison should detect unchanged
    result2 = executor.execute_stage("test_stage", stage_info, worker_env, output_queue)
    assert result2["status"] == "cached", f"Expected skip via lock comparison, got: {result2}"
    assert "unchanged" in result2["reason"], (
        f"Expected 'unchanged' reason, got: {result2['reason']}"
    )
    # Should NOT be generation-based (StateDB was cleared)
    assert "generation" not in result2["reason"], (
        "Should not use generation skip after StateDB clear"
    )


# =============================================================================
# Test: Missing lock file triggers full run
# =============================================================================


def test_missing_lock_file_triggers_full_run(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """When lock file doesn't exist, stage must do a full run.

    This is the cold start case — no previous execution recorded.
    """
    (tmp_path / "input.txt").write_text("data")

    counter_file = tmp_path / "run_counter.txt"
    counter_file.write_text("0")

    def stage_func(_0: str) -> str:
        count = int(counter_file.read_text())
        counter_file.write_text(str(count + 1))
        result = "done"
        (tmp_path / "output.txt").write_text(result)
        return result

    stage_info = _make_stage_info(
        stage_func,
        tmp_path,
        fingerprint={"self:stage": "fp1"},
        deps={"_0": _input_ref("input.txt")},
        outs=[_output_ref("test_stage")],
    )

    # Verify no lock file exists
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    stage_lock = lock.StageLock("test_stage", stages_dir)
    assert stage_lock.read() is None, "Lock file should not exist before first run"

    # First run: must execute (no lock file)
    result1 = executor.execute_stage("test_stage", stage_info, worker_env, output_queue)
    assert result1["status"] == "ran"
    assert result1["reason"] == "No previous run"
    assert counter_file.read_text() == "1", "Stage should have executed once"

    # Lock file should now exist
    assert stage_lock.read() is not None, "Lock file should exist after first run"

    # Apply deferred writes (coordinator behavior)
    _apply_deferred_writes("test_stage", stage_info, result1)

    # Second run: should skip
    result2 = executor.execute_stage("test_stage", stage_info, worker_env, output_queue)
    assert result2["status"] == "cached"
    assert counter_file.read_text() == "1", "Stage should not have re-executed"


# =============================================================================
# Test: Generation invalidation propagates through pipeline
# =============================================================================


def test_generation_invalidation_propagates(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """When upstream re-runs, downstream detects generation change and re-runs.

    step1: input.txt → intermediate.txt
    step2: intermediate.txt → final.txt

    After modifying input.txt, step1 re-runs and gets new output generation.
    step2 detects the generation mismatch and re-runs too.
    """
    (tmp_path / "input.txt").write_text("original")

    def step1_func(_0: str) -> str:
        data = (tmp_path / "input.txt").read_text()
        output = data.upper()
        (tmp_path / "intermediate.txt").write_text(output)
        return output

    def step2_func(_0: str) -> str:
        data = (tmp_path / "intermediate.txt").read_text()
        output = f"Final: {data}"
        (tmp_path / "final.txt").write_text(output)
        return output

    step1_info = _make_stage_info(
        step1_func,
        tmp_path,
        fingerprint={"self:step1": "fp1"},
        deps={"_0": _input_ref("input.txt")},
        outs=[_output_ref("step1")],
    )
    step2_info = _make_stage_info(
        step2_func,
        tmp_path,
        fingerprint={"self:step2": "fp2"},
        deps={"_0": _input_ref("intermediate.txt")},
        outs=[_output_ref("step2")],
    )

    # First run: both stages execute
    r1_s1 = executor.execute_stage("step1", step1_info, worker_env, output_queue)
    assert r1_s1["status"] == "ran"
    _apply_deferred_writes("step1", step1_info, r1_s1)

    r1_s2 = executor.execute_stage("step2", step2_info, worker_env, output_queue)
    assert r1_s2["status"] == "ran"
    _apply_deferred_writes("step2", step2_info, r1_s2)

    assert (tmp_path / "final.txt").read_text() == "Final: ORIGINAL"

    # Modify input → step1 must re-run
    (tmp_path / "input.txt").write_text("modified")

    r2_s1 = executor.execute_stage("step1", step1_info, worker_env, output_queue)
    assert r2_s1["status"] == "ran"
    _apply_deferred_writes("step1", step1_info, r2_s1)

    # step2: intermediate.txt generation changed → must re-run
    r2_s2 = executor.execute_stage("step2", step2_info, worker_env, output_queue)
    assert r2_s2["status"] == "ran", f"Expected re-run due to generation change, got: {r2_s2}"
    _apply_deferred_writes("step2", step2_info, r2_s2)

    assert (tmp_path / "final.txt").read_text() == "Final: MODIFIED"


# =============================================================================
# Test: Deferred file hash write-back populates StateDB
# =============================================================================


def test_deferred_file_hash_writeback(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """Workers collect file hash entries during dep hashing and write them back.

    After the coordinator applies deferred writes, the file hashes should be
    in StateDB, enabling O(1) cache lookups on subsequent runs.
    """
    (tmp_path / "input.txt").write_text("data")

    def stage_func(_0: str) -> str:
        result = "output"
        (tmp_path / "output.txt").write_text(result)
        return result

    stage_info = _make_stage_info(
        stage_func,
        tmp_path,
        fingerprint={"self:stage": "fp1"},
        deps={"_0": _input_ref("input.txt")},
        outs=[_output_ref("test_stage")],
    )

    result = executor.execute_stage("test_stage", stage_info, worker_env, output_queue)
    assert result["status"] == "ran", f"Expected ran, got {result['status']}: {result['reason']}"

    assert "deferred_writes" in result, "Result should have deferred_writes"
    deferred = result["deferred_writes"]
    assert "file_hash_entries" in deferred, "Deferred writes should include file_hash_entries"
    assert len(deferred["file_hash_entries"]) >= 1, "Should have at least 1 file hash entry"

    _apply_deferred_writes("test_stage", stage_info, result)

    input_path = tmp_path / "input.txt"
    with state.StateDB(stage_info["state_dir"], readonly=True) as state_db:
        stat = input_path.stat()
        cached = state_db.get_many([(input_path, stat)])
        assert cached.get(input_path) is not None, (
            "File hash should be in StateDB after deferred write-back"
        )


def test_generation_skip_rejects_modified_producer_output(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """A consumer run alone must not generation-skip a modified stage output."""
    (tmp_path / "input.txt").write_text("original")

    def producer_func(_0: str) -> str:
        return _0.upper()

    def consumer_func(_0: str) -> str:
        return f"Final: {_0}"

    producer_out = _output_ref("producer")
    producer_info = _make_stage_info(
        producer_func,
        tmp_path,
        fingerprint={"self:producer": "fp-producer"},
        deps={"_0": _input_ref("input.txt")},
        outs=[producer_out],
    )
    consumer_info = _make_stage_info(
        consumer_func,
        tmp_path,
        fingerprint={"self:consumer": "fp-consumer"},
        deps={"_0": producer_out},
        outs=[_output_ref("consumer")],
    )

    producer_result = executor.execute_stage("producer", producer_info, worker_env, output_queue)
    assert producer_result["status"] == "ran"
    _apply_deferred_writes("producer", producer_info, producer_result)

    consumer_result = executor.execute_stage("consumer", consumer_info, worker_env, output_queue)
    assert consumer_result["status"] == "ran"
    _apply_deferred_writes("consumer", consumer_info, consumer_result)

    workspace = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="test",
        input_bindings={},
    )
    producer_path = workspace.resolve_display_path(producer_out)
    # The output is a read-only hardlink into the cache; an edit replaces the file.
    producer_path.unlink()
    producer_path.write_text("TAMPERED")

    rerun = executor.execute_stage("consumer", consumer_info, worker_env, output_queue)

    assert rerun["status"] == "ran", rerun
    assert rerun["reason"] == "Input dependencies changed"


def test_hash_skip_restores_modified_output(
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """A lock-matching stage restores an output modified outside Pivot."""
    (tmp_path / "input.txt").write_text("original")

    def stage_func(_0: str) -> str:
        return _0.upper()

    output_ref = _output_ref("producer")
    stage_info = _make_stage_info(
        stage_func,
        tmp_path,
        fingerprint={"self:producer": "fp-producer"},
        deps={"_0": _input_ref("input.txt")},
        outs=[output_ref],
    )

    first = executor.execute_stage("producer", stage_info, worker_env, output_queue)
    assert first["status"] == "ran"
    _apply_deferred_writes("producer", stage_info, first)

    workspace = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="test",
        input_bindings={},
    )
    output_path = workspace.resolve_display_path(output_ref)
    # The output is a read-only hardlink into the cache; an edit replaces the file.
    output_path.unlink()
    output_path.write_text("TAMPERED")

    restored = executor.execute_stage("producer", stage_info, worker_env, output_queue)

    assert restored["status"] == "cached", restored
    assert output_path.read_text() == "ORIGINAL"


# =============================================================================
# No generation counter: a run writes none, and an older lock that names one still reads
# =============================================================================


def _helper_shout(text: str) -> str:
    return text.upper()


def _helper_quote(shouted: str) -> str:
    return f"Result: {shouted}"


def _helper_register_chain(pipeline: PipelineLike) -> None:
    """test/producer upper-cases input.txt ("abc"); test/consumer quotes what it wrote."""
    (pipeline.root / "input.txt").write_text("abc")
    produced = helpers.register_test_stage(
        _helper_shout, name="producer", deps={"text": "input.txt"}
    )
    helpers.register_test_stage(_helper_quote, name="consumer", deps={"shouted": produced})


def _helper_state_keys(root: pathlib.Path) -> list[bytes]:
    """Every key of the state database of the project at ``root``, read without its lock file,
    as a reader outside pivot reads it."""
    env = lmdb.open(str(root / ".pivot" / "state.lmdb"), readonly=True, lock=False)
    try:
        with env.begin() as txn:
            return [key for key, _ in txn.cursor()]
    finally:
        env.close()


def test_a_repro_writes_no_generation_and_reads_an_older_lock_that_holds_one(
    mock_discovery: PipelineLike, mocker: MockerFixture
) -> None:
    """A run of a producer and its consumer leaves no generation counter in the state database
    (no `gen:` or `dep:` key) and hands the coordinator none to apply (no `dep_generations` or
    `increment_outputs`). A lock an older pivot wrote with `dep_generations` still reads, and
    its stage is skipped."""
    _helper_register_chain(mock_discovery)
    signature = inspect.signature(state.StateDB.apply_deferred_writes)
    applied = mocker.spy(state.StateDB, "apply_deferred_writes")

    ran = executor.run(pipeline=mock_discovery)

    assert {name: result["status"] for name, result in ran.items()} == {
        "test/producer": "ran",
        "test/consumer": "ran",
    }
    keys = _helper_state_keys(mock_discovery.root)
    assert [key for key in keys if key.startswith((b"gen:", b"dep:"))] == []
    payloads = [
        signature.bind(*call.args, **call.kwargs).arguments["deferred"]
        for call in applied.call_args_list
    ]
    assert payloads, "the coordinator applied the run's deferred writes"
    named = [key for payload in payloads for key in payload]
    assert [key for key in named if key in ("dep_generations", "increment_outputs")] == []

    older = lock.StageLock("test/consumer", lock.get_stages_dir(mock_discovery.root / ".pivot"))
    older.path.write_text(older.path.read_text() + "dep_generations: {}\n")
    assert older.read() is not None, "a lock that holds dep_generations reads"
    again = executor.run(pipeline=mock_discovery)

    assert (again["test/consumer"]["status"], again["test/consumer"]["reason"]) == (
        "cached",
        "unchanged",
    )


def test_a_producer_rerun_that_keeps_its_output_size_reruns_its_consumer(
    mock_discovery: PipelineLike,
) -> None:
    """The producer's input changes, and its rerun writes an output of the same size with other
    bytes. The consumer reruns on them: the producer's output is a new file with its own stat, so
    the consumer's lock comparison sees the change, with no generation counter."""
    _helper_register_chain(mock_discovery)
    assert {result["status"] for result in executor.run(pipeline=mock_discovery).values()} == {
        "ran"
    }
    produced = helpers.get_output_path("producer")
    before = produced.read_text()
    (mock_discovery.root / "input.txt").write_text("abd")

    again = executor.run(pipeline=mock_discovery)

    after = produced.read_text()
    assert (len(after), after == before) == (len(before), False), (before, after)
    assert {name: result["status"] for name, result in again.items()} == {
        "test/producer": "ran",
        "test/consumer": "ran",
    }
    assert helpers.get_output_path("consumer").read_text() == "Result: ABD"
