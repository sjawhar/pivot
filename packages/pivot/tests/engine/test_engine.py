"""Tests for the Engine class."""

from __future__ import annotations

import concurrent.futures
import functools
import io
import logging
import multiprocessing
import pathlib
import pickle
import queue
import shutil
import sys
import threading
import time
from typing import TYPE_CHECKING, NamedTuple, cast, final, override
from unittest.mock import MagicMock

import anyio
import cloudpickle
import loky.process_executor
import networkx as nx
import pytest

from pivot import config, exceptions, fingerprint, loaders, parameters, project, state_dir, types
from pivot.compose import Pipeline, stage
from pivot.engine import engine as engine_mod
from pivot.engine import graph as engine_graph
from pivot.engine.engine import Engine
from pivot.engine.sinks import ResultCollectorSink
from pivot.engine.sources import FilesystemSource, OneShotSource
from pivot.engine.types import (
    CancelRequested,
    CodeOrConfigChanged,
    DataArtifactChanged,
    EngineDiagnostic,
    EngineState,
    InputEvent,
    NodeType,
    OutputEvent,
    RunRequested,
    StageExecutionState,
)
from pivot.engine.worker_pool import WorkerPool
from pivot.executor import core as executor_core
from pivot.executor import worker
from pivot.storage import cache, lock
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import FileHash, LockData, OnError, StageStatus, identity_key
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator

    from pytest_mock import MockerFixture

    from pivot.registry import RegistryStageInfo


@stage
def _helper_watch_scale(raw: dict[str, int]) -> dict[str, int]:
    return {key: value * 2 for key, value in raw.items()}


@stage
def _helper_watch_total(scaled: dict[str, int]) -> dict[str, int]:
    return {"total": sum(scaled.values())}


@stage
def _helper_watch_merge(
    first: dict[str, int],
    second: dict[str, int],
) -> dict[str, int]:
    return {**first, **second}


@stage
def _helper_cancel_first() -> str:
    return "first"


@stage
def _helper_cancel_second(value: str) -> str:
    return f"{value} second"


@stage
def _helper_cancel_third(value: str) -> str:
    return f"{value} third"


@stage
def _helper_cancel_other() -> str:
    return "other"


async def _helper_pool(pool: WorkerPool) -> WorkerPool:
    """`Engine._ensure_worker_pool` for a test that hands the engine its own pool."""
    return pool


_REFUSED_LOCK = threading.Lock()
_HELD_LOCK = list[threading.Lock]()
_FEEDER_ERROR = "Could not pickle the task to send it to the workers."
_LOCK_REFUSAL = (
    "Pivot cannot send '_REFUSED_LOCK' to the worker: it is a _thread.lock, which the worker "
    "cannot import as the same object and which its own type cannot pickle. "
    "Make it inside the stage's code."
)


@stage
def _helper_refused_stage() -> str:
    return str(_REFUSED_LOCK.locked())


@stage
def _helper_unrelated_pickle_failure() -> str:
    return str(_HELD_LOCK[0].locked())


@pytest.fixture
def _helper_pickled_stages(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1")
    monkeypatch.setitem(globals(), "_REFUSED_LOCK", threading.Lock())
    monkeypatch.setitem(globals(), "_HELD_LOCK", [threading.Lock()])
    module = sys.modules[__name__]
    cloudpickle.register_pickle_by_value(module)
    try:
        yield
    finally:
        cloudpickle.unregister_pickle_by_value(module)


class _HelperOutputQueue(queue.Queue[types.OutputMessage | None]):
    """An in-process output queue whose transport starts no manager."""

    @override
    def __reduce__(self) -> tuple[type[_HelperOutputQueue], tuple[()]]:
        return type(self), ()


class _HelperFeederFuture(concurrent.futures.Future[types.StageResult]):
    cancel_scope: anyio.CancelScope | None = None

    @override
    def result(self, timeout: float | None = None) -> types.StageResult:
        if self.cancel_scope is not None:
            self.cancel_scope.cancel()
        return super().result(timeout)


@final
class _HelperFeeder:
    """Run loky's sending pickle, then complete a future as its feeder or worker would."""

    def __init__(self) -> None:
        self.calls = dict[str, executor_core.StageCall]()
        self.failures = dict[str, tuple[type[Exception], str]]()
        self.future_errors = dict[str, Exception]()
        self.cancel_scope: anyio.CancelScope | None = None

    def submit(
        self,
        fn: Callable[..., types.StageResult],
        stage_name: str,
        info: worker.WorkerStageInfo,
        cache_dir: pathlib.Path,
        output_queue: object,
        *,
        prestart_target: int,
    ) -> concurrent.futures.Future[types.StageResult]:
        assert type(fn) is executor_core.StageCall, "each stage needs its own submission callable"
        self.calls[stage_name] = cast("executor_core.StageCall", fn)
        item = loky.process_executor._CallItem(
            len(self.calls), fn, (stage_name, info, cache_dir, output_queue), {}
        )
        future = _HelperFeederFuture()
        future.cancel_scope = self.cancel_scope
        try:
            executor_core.Pickler(io.BytesIO()).dump(item)
        except Exception as error:  # noqa: BLE001 - this is loky's feeder boundary
            self.failures[stage_name] = type(error), str(error)
            future.set_exception(
                self.future_errors.get(stage_name, pickle.PicklingError(_FEEDER_ERROR))
            )
        else:
            future.set_result(
                types.StageResult(
                    status=StageStatus.RAN,
                    reason="worker completed",
                    input_hash=None,
                    output_lines=[],
                )
            )
        return future


def _helper_feeder_pool(feeder: _HelperFeeder) -> MagicMock:
    pool = MagicMock(spec=WorkerPool)
    pool.in_run = True
    pool.remote_unreachable_event = None
    pool.output_queue.return_value = _HelperOutputQueue()
    pool.shutdown_event.return_value = threading.Event()
    pool.submit.side_effect = feeder.submit
    return pool


def _helper_submission_pipeline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, two_failures: bool = False
) -> Pipeline:
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with Pipeline("submission", root=tmp_path) as pipeline:
        refused = _helper_refused_stage()
        _helper_cancel_second(refused)
        _helper_cancel_other()
        if two_failures:
            _helper_unrelated_pickle_failure()
    return pipeline


async def _helper_orchestrate_submissions(
    engine: Engine,
    pool: WorkerPool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    *,
    on_error: OnError,
    max_workers: int,
) -> tuple[dict[str, executor_core.ExecutionSummary], list[OutputEvent]]:
    monkeypatch.setattr(engine, "_ensure_worker_pool", functools.partial(_helper_pool, pool))
    # The real pool owner assigns this when it starts the pool.
    engine._worker_pool = pool
    results = await engine._orchestrate_execution(
        stages=None,
        force=True,
        single_stage=False,
        parallel=True,
        max_workers=max_workers,
        resource_capacity={},
        no_commit=True,
        on_error=on_error,
        cache_dir=tmp_path / ".pivot" / "cache",
    )
    assert engine._output_send is not None, "the engine should own its output stream"
    assert engine._output_recv is not None, "the engine should own its output receiver"
    await engine._output_send.aclose()
    return results, [event async for event in engine._output_recv]


@pytest.mark.anyio
@pytest.mark.usefixtures("_helper_pickled_stages")
async def test_wrapper_refusals_do_not_cross_submissions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline = _helper_submission_pipeline(tmp_path, monkeypatch, two_failures=True)
    feeder = _HelperFeeder()
    pool = _helper_feeder_pool(feeder)
    refused = "submission/_helper_refused_stage"
    unrelated = "submission/_helper_unrelated_pickle_failure"
    async with Engine(pipeline=pipeline) as engine:
        with caplog.at_level(logging.DEBUG, logger=engine_mod.__name__):
            results, events = await _helper_orchestrate_submissions(
                engine, pool, monkeypatch, tmp_path, on_error=OnError.KEEP_GOING, max_workers=3
            )

    expected = {refused: _LOCK_REFUSAL, unrelated: _FEEDER_ERROR}
    assert {name: results[name]["reason"] for name in expected} == expected, (
        "only the matching failed submission should receive the refusal"
    )
    assert {
        event["stage"]: event["reason"]
        for event in events
        if event["type"] == "stage_completed" and event["status"] == StageStatus.FAILED
    } == expected, "completion events should retain each submission's own reason"
    assert sorted(
        record.getMessage() for record in caplog.records if record.levelno == logging.ERROR
    ) == sorted(
        [
            f"Stage {refused} failed: {_LOCK_REFUSAL}",
            f"Stage {unrelated} failed: Unexpected PicklingError: {_FEEDER_ERROR}",
        ]
    ), "the one-line errors should select the refusal only for its own stage"
    assert feeder.failures == {
        refused: (exceptions.UnsendableValueError, _LOCK_REFUSAL),
        unrelated: (TypeError, "cannot pickle '_thread.lock' object"),
    }, "the real sending pickle should produce two different failures"
    assert len({id(call) for call in feeder.calls.values()}) == len(feeder.calls), (
        "each submission should own a distinct callable"
    )
    tracebacks = [record.exc_info for record in caplog.records if record.exc_info is not None]
    assert [type(info[1]) for info in tracebacks] == [pickle.PicklingError] * 2, (
        "verbose logging should retain loky's original exceptions"
    )


@pytest.mark.anyio
@pytest.mark.usefixtures("_helper_pickled_stages")
async def test_unrelated_errors_keep_their_original_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline = _helper_submission_pipeline(tmp_path, monkeypatch, two_failures=True)
    feeder = _HelperFeeder()
    refused = "submission/_helper_refused_stage"
    unrelated = "submission/_helper_unrelated_pickle_failure"
    feeder.future_errors[refused] = RuntimeError("worker body failed")
    pool = _helper_feeder_pool(feeder)
    async with Engine(pipeline=pipeline) as engine:
        with caplog.at_level(logging.ERROR, logger=engine_mod.__name__):
            results, _ = await _helper_orchestrate_submissions(
                engine, pool, monkeypatch, tmp_path, on_error=OnError.KEEP_GOING, max_workers=3
            )

    assert {name: results[name]["reason"] for name in (refused, unrelated)} == {
        refused: "worker body failed",
        unrelated: _FEEDER_ERROR,
    }, "neither a non-pickling error nor a pickle without a refusal should be replaced"
    assert sorted(
        record.getMessage() for record in caplog.records if record.levelno == logging.ERROR
    ) == sorted(
        [
            f"Stage {refused} failed: Unexpected RuntimeError: worker body failed",
            f"Stage {unrelated} failed: Unexpected PicklingError: {_FEEDER_ERROR}",
        ]
    ), "unrelated failures should keep their existing display text"
    assert feeder.calls[refused].refusal == _LOCK_REFUSAL, (
        "the non-pickling exception should win even beside a real recorded refusal"
    )
    assert feeder.calls[unrelated].refusal is None, "the ordinary pickle should record no refusal"


@pytest.mark.anyio
@pytest.mark.usefixtures("_helper_pickled_stages")
@pytest.mark.parametrize(
    ("on_error", "other_status", "submitted"),
    [
        pytest.param(
            OnError.KEEP_GOING,
            StageStatus.RAN,
            ["submission/_helper_refused_stage", "submission/_helper_cancel_other"],
            id="keep-going",
        ),
        pytest.param(
            OnError.FAIL, StageStatus.BLOCKED, ["submission/_helper_refused_stage"], id="fail-fast"
        ),
    ],
)
async def test_wrapper_refusal_keeps_other_stages_runnable(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    on_error: OnError,
    other_status: StageStatus,
    submitted: list[str],
) -> None:
    pipeline = _helper_submission_pipeline(tmp_path, monkeypatch)
    feeder = _HelperFeeder()
    pool = _helper_feeder_pool(feeder)
    refused = "submission/_helper_refused_stage"
    dependent = "submission/_helper_cancel_second"
    other = "submission/_helper_cancel_other"
    async with Engine(pipeline=pipeline) as engine:
        results, events = await _helper_orchestrate_submissions(
            engine, pool, monkeypatch, tmp_path, on_error=on_error, max_workers=1
        )
        assert results[refused] == executor_core.ExecutionSummary(
            status=StageStatus.FAILED, reason=_LOCK_REFUSAL, input_hash=None
        ), "the refused stage should use ordinary failed completion with its diagnostic"
        assert results[dependent] == executor_core.ExecutionSummary(
            status=StageStatus.BLOCKED, reason=f"upstream '{refused}' failed", input_hash=None
        ), "a refused stage's dependent should remain blocked"
        assert results[other]["status"] == other_status, "the run should honor its error mode"
        assert list(feeder.calls) == submitted, "only scheduler-admitted stages should submit"
        assert sorted(
            event["stage"] for event in events if event["type"] == "stage_completed"
        ) == sorted([refused, dependent, other]), "every stage should complete exactly once"
        engine._scheduler.set_state(refused, StageExecutionState.READY)
        assert engine._scheduler.can_start(refused), "failed submission should release its permits"
        pool.release_consumers.assert_any_call(refused)


@pytest.mark.anyio
@pytest.mark.usefixtures("_helper_pickled_stages")
async def test_cancellation_wins_over_a_recorded_wrapper_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline = _helper_submission_pipeline(tmp_path, monkeypatch)
    feeder = _HelperFeeder()
    pool = _helper_feeder_pool(feeder)
    async with Engine(pipeline=pipeline) as engine:
        with anyio.CancelScope() as scope:
            feeder.cancel_scope = scope
            await _helper_orchestrate_submissions(
                engine, pool, monkeypatch, tmp_path, on_error=OnError.KEEP_GOING, max_workers=1
            )
        assert scope.cancelled_caught, "the pending cancellation should win at the failure boundary"
        assert feeder.calls["submission/_helper_refused_stage"].refusal == _LOCK_REFUSAL, (
            "the failure should have a real refusal before cancellation is checked"
        )
        assert [
            record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR
        ] == [], "deliberate cancellation should not log a stage failure"


def _helper_watch_pipeline(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Pipeline:
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    raw_path = tmp_path / "data" / "raw" / "raw.json"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text('{"a": 1, "b": 2}')
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    with Pipeline("watch", root=tmp_path) as pipeline:
        raw = pipeline.input(
            "raw.json",
            path="data/raw/raw.json",
            t=cast("type[dict[str, int]]", dict),
        )
        scaled = _helper_watch_scale(raw)
        _helper_watch_total(scaled)

    return pipeline


def _helper_prepare_coordinator_skip(
    tmp_path: pathlib.Path,
    pipeline: Pipeline,
    *,
    record_generations: bool,
) -> tuple[str, RegistryStageInfo]:
    """Create a valid stage lock and optional generation record for the scale stage."""
    from pivot.storage import store as store_mod

    stage_name = "watch/_helper_watch_scale"
    stage_info = pipeline.get_stage(stage_name)
    dep = stage_info["deps"]["raw"]
    out = stage_info["outs"][0]
    store = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )
    output_path = store.resolve_display_path(out)
    output_path.parent.mkdir(parents=True)
    output_path.write_text("a: 2\nb: 4\n")
    state_dir = stage_info["state_dir"] or tmp_path / ".pivot"
    lock.get_stages_dir(state_dir).mkdir(parents=True, exist_ok=True)
    params = parameters.get_effective_params(
        stage_info["params"],
        stage_name,
        parameters.ParamsOverrides(),
    )

    with state_mod.StateDB(state_dir) as state_db:
        dep_hash, _ = cache.hash_file(tmp_path / "data" / "raw" / "raw.json", state_db)
        output_hash, _ = cache.hash_file(output_path, state_db)
        lock.StageLock(stage_name, lock.get_stages_dir(state_dir)).write(
            LockData(
                code_manifest=pipeline.ensure_fingerprint(stage_name),
                params=params,
                dep_hashes={dep.identity: FileHash(hash=dep_hash, isexec=False)},
                output_hashes={out.identity: FileHash(hash=output_hash, isexec=False)},
            )
        )
        if record_generations:
            dep_key = identity_key(dep.identity)
            generation = state_db.increment_generation(dep_key)
            state_db.record_dep_generations(stage_name, {dep_key: generation})

    return stage_name, stage_info


class _MockAsyncSink:
    """Test sink for capturing events."""

    events: list[OutputEvent]
    closed: bool

    def __init__(self) -> None:
        self.events = list[OutputEvent]()
        self.closed = False

    async def handle(self, event: OutputEvent) -> None:
        self.events.append(event)

    async def close(self) -> None:
        self.closed = True


# Shared mutable state for deferred-event test helpers.
# Reset via the _reset_deferred_test_state fixture below.
_deferred_call_log: list[str] = []
_deferred_infinite_count: int = 0
_deferred_multi_count: int = 0


@pytest.fixture(autouse=False)
def _reset_deferred_test_state() -> None:
    """Reset shared state used by deferred-event test helpers."""
    global _deferred_infinite_count, _deferred_multi_count
    _deferred_call_log.clear()
    _deferred_infinite_count = 0
    _deferred_multi_count = 0


async def _helper_multi_level_defer(engine: Engine, event: InputEvent) -> None:
    """Module-level handler that defers for 3 levels then stops."""
    global _deferred_multi_count
    _deferred_multi_count += 1
    if _deferred_multi_count < 4:
        engine._defer_event_for_stage(
            "stage_a",
            DataArtifactChanged(
                type="data_artifact_changed",
                paths=[f"level{_deferred_multi_count}.csv"],
            ),
        )


@pytest.mark.anyio
async def test_engine_initial_state_is_idle() -> None:
    """Engine starts in IDLE state."""
    async with Engine() as engine:
        assert engine.state == EngineState.IDLE


@pytest.mark.anyio
async def test_engine_has_empty_sources_initially() -> None:
    """Engine has no sources until registered."""
    async with Engine() as engine:
        assert engine.sources == []


@pytest.mark.anyio
async def test_engine_has_empty_sinks_initially() -> None:
    """Engine has no sinks until registered."""
    async with Engine() as engine:
        assert engine.sinks == []


@pytest.mark.anyio
async def test_engine_add_source() -> None:
    """Engine can register async event sources."""
    async with Engine() as engine:
        source = OneShotSource(stages=None, force=False, reason="test")
        engine.add_source(source)

        assert len(engine.sources) == 1


@pytest.mark.anyio
async def test_engine_add_sink() -> None:
    """Engine can register async event sinks."""
    async with Engine() as engine:
        sink = ResultCollectorSink()
        engine.add_sink(sink)

        assert len(engine.sinks) == 1


@pytest.mark.anyio
async def test_engine_run_without_context_manager_raises() -> None:
    """Engine.run() raises RuntimeError if called outside async with."""
    engine = Engine()

    # Should raise because channels aren't initialized
    with pytest.raises(RuntimeError, match="context manager"):
        await engine.run(exit_on_completion=True)


@pytest.mark.anyio
async def test_engine_closes_sinks_even_when_one_fails() -> None:
    """Engine.__aexit__() continues closing sinks even if one raises."""

    class _FailingSink:
        closed: bool

        def __init__(self) -> None:
            self.closed = False

        async def handle(self, event: OutputEvent) -> None:
            pass

        async def close(self) -> None:
            raise RuntimeError("Sink close failed")

    class _GoodSink:
        closed: bool

        def __init__(self) -> None:
            self.closed = False

        async def handle(self, event: OutputEvent) -> None:
            pass

        async def close(self) -> None:
            self.closed = True

    failing_sink = _FailingSink()
    good_sink = _GoodSink()

    async with Engine() as engine:
        engine.add_sink(failing_sink)
        engine.add_sink(good_sink)

    # Good sink should still be closed despite failing sink
    assert good_sink.closed, "Good sink should be closed even when other sink fails"


# =============================================================================
# Event Handler Tests
# =============================================================================

# Note: test_engine_handle_cancel_requested_sets_event was removed because it tested
# private implementation details (_cancel_event, _handle_cancel_requested) rather than
# observable behavior. Cancellation should be tested via integration tests that send
# CancelRequested events and verify stages are properly marked as cancelled.


@pytest.mark.anyio
async def test_engine_handle_data_artifact_changed_filters_executing_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Watch defers an event for an output its producer is still writing."""
    from pivot.storage import store as store_mod

    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    scale_stage = "watch/_helper_watch_scale"
    total_stage = "watch/_helper_watch_total"
    scale_info = pipeline.get_stage(scale_stage)
    output_path = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    ).resolve_display_path(scale_info["outs"][0])

    async with Engine(pipeline=pipeline) as engine:
        engine._graph = engine_graph.build_graph(
            {
                scale_stage: scale_info,
                total_stage: pipeline.get_stage(total_stage),
            }
        )
        engine._scheduler.set_state(scale_stage, StageExecutionState.RUNNING)
        executed = list[list[str]]()

        async def _capture_execution(stages: list[str]) -> None:
            executed.append(stages)

        engine._execute_affected_stages = _capture_execution
        await engine._handle_data_artifact_changed(
            DataArtifactChanged(type="data_artifact_changed", paths=[str(output_path)])
        )

        assert list(engine._deferred_events[scale_stage]) == [
            DataArtifactChanged(type="data_artifact_changed", paths=[str(output_path)])
        ]
        assert executed == []


@pytest.mark.anyio
async def test_engine_handle_data_artifact_changed_runs_consumers_and_downstream(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watched raw input change executes its consumer and downstream stages."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    scale_stage = "watch/_helper_watch_scale"
    total_stage = "watch/_helper_watch_total"
    executed = list[list[str]]()

    async def _capture_execution(stages: list[str]) -> None:
        executed.append(stages)

    async with Engine(pipeline=pipeline) as engine:
        engine._execute_affected_stages = _capture_execution
        await engine._handle_data_artifact_changed(
            DataArtifactChanged(
                type="data_artifact_changed",
                paths=[str(tmp_path / "data" / "raw" / "raw.json")],
            )
        )

    assert executed == [[scale_stage, total_stage]]


@pytest.mark.anyio
async def test_engine_ignores_its_completed_output_write(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed event for an engine-written output must not restart consumers."""
    from pivot.engine.sources import FilesystemSource
    from pivot.storage import store as store_mod

    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    scale_stage = "watch/_helper_watch_scale"
    total_stage = "watch/_helper_watch_total"
    scale_info = pipeline.get_stage(scale_stage)
    output_path = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    ).resolve_display_path(scale_info["outs"][0])
    output_path.parent.mkdir(parents=True)
    output_path.write_text("a: 2\nb: 4\n")
    executed = list[list[str]]()

    async def _capture_execution(stages: list[str]) -> None:
        executed.append(stages)

    async with Engine(pipeline=pipeline) as engine:
        engine.add_source(FilesystemSource(watch_paths=[tmp_path]))
        engine._graph = engine_graph.build_graph(
            {
                scale_stage: scale_info,
                total_stage: pipeline.get_stage(total_stage),
            }
        )
        await engine._initialize_orchestration([scale_stage, total_stage], max_workers=1)
        await engine._set_stage_state(scale_stage, StageExecutionState.RUNNING)
        await engine._handle_stage_completion(
            scale_stage,
            {
                "status": StageStatus.RAN,
                "reason": "ran",
                "input_hash": "input",
                "output_lines": [],
            },
            time.perf_counter(),
            tmp_path / ".pivot",
        )
        engine._execute_affected_stages = _capture_execution
        await engine._handle_data_artifact_changed(
            DataArtifactChanged(type="data_artifact_changed", paths=[str(output_path)])
        )

    assert executed == []


@pytest.mark.anyio
async def test_engine_distinguishes_own_and_external_directory_output_writes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directory-output child writes are suppressed only when pivot wrote them."""
    from pivot.engine.sources import FilesystemSource
    from pivot.storage import store as store_mod

    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    scale_stage = "watch/_helper_watch_scale"
    total_stage = "watch/_helper_watch_total"
    scale_info = pipeline.get_stage(scale_stage)
    total_info = pipeline.get_stage(total_stage)
    directory_ref = types.ArtifactRef(
        identity=scale_info["outs"][0].identity,
        format=loaders.Text(),
        python_type=str,
        tag=types.ArtifactTag.DIRECTORY,
    )
    scale_info["outs"] = [directory_ref]
    total_info["deps"]["scaled"] = directory_ref
    output_dir = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    ).resolve_display_path(directory_ref)
    child_path = output_dir / "results" / "sub" / "child.txt"
    child_path.parent.mkdir(parents=True)
    child_path.write_text("pivot write")
    executed = list[list[str]]()

    async def _capture_execution(stages: list[str]) -> None:
        executed.append(stages)

    async with Engine(pipeline=pipeline) as engine:
        engine.add_source(FilesystemSource(watch_paths=[tmp_path]))
        engine._graph = engine_graph.build_graph(
            {
                scale_stage: scale_info,
                total_stage: total_info,
            }
        )
        await engine._initialize_orchestration([scale_stage, total_stage], max_workers=1)
        await engine._set_stage_state(scale_stage, StageExecutionState.RUNNING)
        await engine._handle_stage_completion(
            scale_stage,
            {
                "status": StageStatus.RAN,
                "reason": "ran",
                "input_hash": "input",
                "output_lines": [],
            },
            time.perf_counter(),
            tmp_path / ".pivot",
        )
        engine._execute_affected_stages = _capture_execution
        await engine._handle_data_artifact_changed(
            DataArtifactChanged(type="data_artifact_changed", paths=[str(child_path)])
        )
        assert executed == []

        new_external_path = output_dir / "results" / "sub" / "new.txt"
        new_external_path.write_text("external nested write")
        await engine._handle_data_artifact_changed(
            DataArtifactChanged(type="data_artifact_changed", paths=[str(new_external_path)])
        )

    assert executed == [[total_stage]]


@pytest.mark.anyio
async def test_engine_handle_data_artifact_changed_no_affected_stages(
    tmp_path: pathlib.Path,
) -> None:
    """_handle_data_artifact_changed() does nothing for paths with no consumers."""

    sink = _MockAsyncSink()

    async with Engine() as engine:
        engine.add_sink(sink)

        # Build graph with no stages consuming this path
        g: nx.DiGraph[str] = nx.DiGraph()
        g.add_node(engine_graph.stage_node("unrelated_stage"), type=NodeType.STAGE)
        engine._graph = g

        # Create event for unknown path
        event = DataArtifactChanged(
            type="data_artifact_changed",
            paths=[str(tmp_path / "unknown.csv")],
        )

        # Should not raise and no execution started
        await engine._handle_data_artifact_changed(event)

        # No state changes
        state_events = [e for e in sink.events if e["type"] == "engine_state_changed"]
        assert len(state_events) == 0


@pytest.mark.anyio
async def test_engine_process_deferred_events() -> None:
    """_process_deferred_events() processes deferred events for a stage."""
    async with Engine() as engine:
        # Manually add deferred events
        event1 = DataArtifactChanged(type="data_artifact_changed", paths=["file1.csv"])
        event2 = DataArtifactChanged(type="data_artifact_changed", paths=["file2.csv"])

        engine._deferred_events["stage_a"].append(event1)
        engine._deferred_events["stage_a"].append(event2)

        # Process deferred events - they should be removed from the dict
        await engine._process_deferred_events("stage_a")

        # Events should be removed
        assert "stage_a" not in engine._deferred_events


@pytest.mark.anyio
async def test_engine_process_deferred_events_empty_list() -> None:
    """_process_deferred_events() handles empty/missing stage gracefully."""
    async with Engine() as engine:
        # Process for non-existent stage should not raise
        await engine._process_deferred_events("nonexistent_stage")


@pytest.mark.anyio
async def test_engine_should_filter_path_returns_false_without_graph() -> None:
    """_should_filter_path() returns False when graph is None."""
    async with Engine() as engine:
        assert engine._graph is None
        assert engine._should_filter_path(pathlib.Path("any/path.csv")) is False


@pytest.mark.anyio
async def test_engine_should_filter_path_returns_false_for_input_artifacts(
    tmp_path: pathlib.Path,
) -> None:
    """_should_filter_path() returns False for input artifacts (no producer)."""

    async with Engine() as engine:
        input_path = tmp_path / "input.csv"

        g: nx.DiGraph[str] = nx.DiGraph()
        input_node = engine_graph.artifact_node(input_path)
        stage_node = engine_graph.stage_node("stage_a")

        g.add_node(input_node, type=NodeType.ARTIFACT)
        g.add_node(stage_node, type=NodeType.STAGE)
        g.add_edge(input_node, stage_node)  # input consumed by stage_a

        engine._graph = g
        engine._scheduler.set_state("stage_a", StageExecutionState.RUNNING)

        # Input artifact should not be filtered (no producer)
        assert engine._should_filter_path(input_path) is False


@pytest.mark.anyio
async def test_engine_get_affected_stages_for_paths_returns_empty_without_graph() -> None:
    """_get_affected_stages_for_paths() returns empty list when graph is None."""
    async with Engine() as engine:
        assert engine._graph is None
        assert engine._get_affected_stages_for_paths([pathlib.Path("any/path.csv")]) == []


@pytest.mark.anyio
async def test_engine_get_affected_stages_for_paths_deduplicates(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple changed inputs affecting one stage are returned once."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "first.json").write_text('{"first": 1}')
    (raw_dir / "second.json").write_text('{"second": 2}')
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    with Pipeline("watch", root=tmp_path) as pipeline:
        first = pipeline.input(
            "first.json",
            path="data/raw/first.json",
            t=cast("type[dict[str, int]]", dict),
        )
        second = pipeline.input(
            "second.json",
            path="data/raw/second.json",
            t=cast("type[dict[str, int]]", dict),
        )
        _helper_watch_merge(first, second)

    async with Engine(pipeline=pipeline) as engine:
        affected = engine._get_affected_stages_for_paths(
            [
                raw_dir / "first.json",
                raw_dir / "second.json",
            ]
        )

    assert affected == ["watch/_helper_watch_merge"]


@pytest.mark.anyio
async def test_engine_invalidate_caches_clears_graph() -> None:
    """_invalidate_caches() clears the graph."""

    async with Engine() as engine:
        # Set a graph
        engine._graph = nx.DiGraph()

        # Invalidate
        engine._invalidate_caches()

        # Graph should be None
        assert engine._graph is None


# =============================================================================
# Engine State Management Tests
# =============================================================================


@pytest.mark.anyio
async def test_engine_set_stage_state_updates_internal_state() -> None:
    """_set_stage_state() updates internal stage state tracking."""
    async with Engine() as engine:
        # Initially, stage should be PENDING
        assert engine._get_stage_state("test_stage") == StageExecutionState.PENDING

        # Set stage state
        await engine._set_stage_state("test_stage", StageExecutionState.RUNNING)

        # State should be updated
        assert engine._get_stage_state("test_stage") == StageExecutionState.RUNNING


@pytest.mark.anyio
async def test_engine_set_stage_state_tracks_multiple_stages() -> None:
    """_set_stage_state() independently tracks state for multiple stages."""
    async with Engine() as engine:
        # Set different states for different stages
        await engine._set_stage_state("stage_a", StageExecutionState.RUNNING)
        await engine._set_stage_state("stage_b", StageExecutionState.COMPLETED)

        # Each should maintain its own state
        assert engine._get_stage_state("stage_a") == StageExecutionState.RUNNING
        assert engine._get_stage_state("stage_b") == StageExecutionState.COMPLETED
        assert engine._get_stage_state("stage_c") == StageExecutionState.PENDING


@pytest.mark.anyio
async def test_engine_get_stage_state_returns_pending_by_default() -> None:
    """_get_stage_state() returns PENDING for unknown stages."""
    async with Engine() as engine:
        state = engine._get_stage_state("unknown_stage")
        assert state == StageExecutionState.PENDING


@pytest.mark.anyio
async def test_engine_is_idle_returns_true_initially() -> None:
    """_is_idle() returns True when engine is in IDLE state."""
    async with Engine() as engine:
        assert engine._is_idle() is True, "Engine should be idle initially"
        assert engine.state == EngineState.IDLE


# =============================================================================
# Engine Pipeline Requirement Tests
# =============================================================================


@pytest.mark.anyio
async def test_engine_list_stages_requires_pipeline() -> None:
    """_list_stages() raises RuntimeError when no pipeline configured."""
    async with Engine() as engine:
        with pytest.raises(RuntimeError, match="Engine requires a Pipeline"):
            engine._list_stages()


@pytest.mark.anyio
async def test_engine_get_stage_requires_pipeline() -> None:
    """_get_stage() raises RuntimeError when no pipeline configured."""
    async with Engine() as engine:
        with pytest.raises(RuntimeError, match="Engine requires a Pipeline"):
            engine._get_stage("any_stage")


@pytest.mark.anyio
async def test_engine_get_all_stages_requires_pipeline() -> None:
    """_get_all_stages() raises RuntimeError when no pipeline configured."""
    async with Engine() as engine:
        with pytest.raises(RuntimeError, match="Engine requires a Pipeline"):
            engine._get_all_stages()


# =============================================================================
# Engine Deferred Events Tests (Additional)
# =============================================================================


@pytest.mark.anyio
async def test_engine_deferred_events_empty_initially() -> None:
    """Engine starts with no deferred events."""
    async with Engine() as engine:
        assert len(engine._deferred_events) == 0


@pytest.mark.anyio
async def test_engine_process_deferred_events_with_multiple_events() -> None:
    """_process_deferred_events() processes multiple deferred events for a stage."""
    async with Engine() as engine:
        # Add multiple deferred events
        event1 = DataArtifactChanged(type="data_artifact_changed", paths=["file1.csv"])
        event2 = DataArtifactChanged(type="data_artifact_changed", paths=["file2.csv"])
        event3 = DataArtifactChanged(type="data_artifact_changed", paths=["file3.csv"])

        engine._deferred_events["stage_a"].extend([event1, event2, event3])
        assert len(engine._deferred_events["stage_a"]) == 3

        # Process deferred events
        await engine._process_deferred_events("stage_a")

        # All events should be removed
        assert "stage_a" not in engine._deferred_events


# =============================================================================
# Session Run Options Tests
# =============================================================================

_RUN_OPTION_KEYS = ("parallel", "max_workers", "resource_capacity", "no_commit", "on_error")


def _helper_capture_orchestration(engine: Engine) -> list[dict[str, object]]:
    """Replace the engine's orchestration with one that records each run's arguments."""
    calls = list[dict[str, object]]()

    async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {}

    engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
    engine._require_pipeline = lambda: None  # pyright: ignore[reportAttributeAccessIssue] - test mock
    return calls


@pytest.mark.anyio
@pytest.mark.parametrize(
    "parallel", [pytest.param(True, id="parallel"), pytest.param(False, id="serial")]
)
async def test_engine_execute_affected_stages_uses_the_session_options(parallel: bool) -> None:
    """A run the engine starts for a watched change takes the session's run options."""
    async with Engine(
        parallel=parallel,
        max_workers=4,
        resource_capacity={"gpu": 2},
        no_commit=True,
        on_error=OnError.KEEP_GOING,
    ) as engine:
        calls = _helper_capture_orchestration(engine)
        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._execute_affected_stages(["stage_a"])

    assert [{key: call[key] for key in _RUN_OPTION_KEYS} for call in calls] == [
        {
            "parallel": parallel,
            "max_workers": 4,
            "resource_capacity": {"gpu": 2},
            "no_commit": True,
            "on_error": OnError.KEEP_GOING,
        }
    ]


@pytest.mark.anyio
async def test_engine_run_request_leaves_the_session_options_unchanged() -> None:
    """A request with options of its own runs with them; the next run the engine starts for a
    watched change still takes the session's (`--no-commit --keep-going`)."""
    async with Engine(no_commit=True, on_error=OnError.KEEP_GOING) as engine:
        calls = _helper_capture_orchestration(engine)
        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_run_requested(_helper_run_request(["stage_b"]))
        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._execute_affected_stages(["stage_a"])

    assert [(call["stages"], call["no_commit"], call["on_error"]) for call in calls] == [
        (["stage_b"], False, OnError.FAIL),
        (["stage_a"], True, OnError.KEEP_GOING),
    ]


# =============================================================================
# Cancellation Tests
# =============================================================================


@pytest.mark.anyio
async def test_engine_cancel_during_active_execution() -> None:
    """CancelRequested stops pending stages from starting during active execution."""

    sink = _MockAsyncSink()

    async with Engine() as engine:
        engine.add_sink(sink)

        # Track stages that were skipped due to cancellation
        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            # Simulate long-running execution that checks cancel
            for _ in range(10):
                await anyio.sleep(0.01)
                if engine._cancel_event.is_set():
                    # Cancel was requested - this is the expected path
                    break
            return {}

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._require_pipeline = lambda: None  # pyright: ignore[reportAttributeAccessIssue] - test mock

        # Create run event
        run_event = RunRequested(
            type="run_requested",
            stages=None,
            force=False,
            reason="test",
            single_stage=False,
            parallel=True,
            max_workers=None,
            resource_capacity={},
            no_commit=False,
            on_error=OnError.FAIL,
            cache_dir=None,
            allow_uncached_incremental=False,
            checkout_missing=False,
            remote_run_cache=None,
            push=None,
            run_id=None,
            reply=None,
        )

        # Provide a task group for spawning execution tasks
        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_run_requested(run_event)

            # Give run time to start (execution task runs in background)
            await anyio.sleep(0.02)

            # Send cancel while running
            await engine._handle_cancel_requested()

            # Verify cancel event is set
            assert engine._cancel_event.is_set(), "Cancel event should be set"

            # Wait for run to complete (with timeout)
            with anyio.move_on_after(1.0):
                while engine.state != EngineState.IDLE:
                    await anyio.sleep(0.01)


@pytest.mark.anyio
async def test_engine_cancel_during_coordinator_skip_releases_resources_without_submit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation before first submission finalizes every remaining stage once."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with Pipeline("cancel", root=tmp_path) as pipeline:
        first = _helper_cancel_first()
        _helper_cancel_second(first)
        _helper_cancel_other()

    stage_names = {
        "cancel/_helper_cancel_first",
        "cancel/_helper_cancel_second",
        "cancel/_helper_cancel_other",
    }
    cache_dir = tmp_path / ".pivot" / "cache"
    cache_dir.mkdir()
    events = list[OutputEvent]()
    pool = MagicMock(spec=WorkerPool)
    pool.submit.side_effect = AssertionError("cancelled stage was submitted")
    results = dict[str, executor_core.ExecutionSummary]()

    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING

        async def _cancel_during_skip(*_args: object, **_kwargs: object) -> bool:
            await engine._handle_cancel_requested()
            return False

        monkeypatch.setattr(engine, "_try_skip_in_coordinator", _cancel_during_skip)
        monkeypatch.setattr(engine, "_ensure_worker_pool", functools.partial(_helper_pool, pool))
        output_recv = engine._output_recv
        output_send = engine._output_send
        assert output_recv is not None
        assert output_send is not None

        async def _capture_events() -> None:
            async for event in output_recv:
                events.append(event)

        async with anyio.create_task_group() as tg:
            tg.start_soon(_capture_events)
            results = await engine._orchestrate_execution(
                stages=None,
                force=False,
                single_stage=False,
                parallel=True,
                max_workers=1,
                resource_capacity={},
                no_commit=True,
                on_error=OnError.FAIL,
                cache_dir=cache_dir,
            )
            await output_send.aclose()

        assert set(results) == stage_names
        assert all(result["status"] == StageStatus.CANCELLED for result in results.values())
        assert all(
            engine._scheduler.get_state(stage_name) == StageExecutionState.COMPLETED
            for stage_name in stage_names
        )
        terminal_stages = [
            event["stage"]
            for event in events
            if event["type"] == "stage_completed" and event["status"] == StageStatus.CANCELLED
        ]
        assert sorted(terminal_stages) == sorted(stage_names)
        assert len(terminal_stages) == len(set(terminal_stages))
        pool.submit.assert_not_called()
        engine._scheduler.set_state("cancel/_helper_cancel_first", StageExecutionState.READY)
        assert engine._scheduler.can_start("cancel/_helper_cancel_first")


@pytest.mark.anyio
async def test_engine_cancel_after_worker_completion_finalizes_second_dispatch_wave(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation while the second stage prepares finalizes all later stages."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with Pipeline("cancel_late", root=tmp_path) as pipeline:
        first = _helper_cancel_first()
        second = _helper_cancel_second(first)
        _helper_cancel_third(second)
        _helper_cancel_other()

    first_stage = "cancel_late/_helper_cancel_first"
    cancelled_stages = {
        "cancel_late/_helper_cancel_second",
        "cancel_late/_helper_cancel_third",
        "cancel_late/_helper_cancel_other",
    }
    all_stages = {first_stage, *cancelled_stages}
    cache_dir = tmp_path / ".pivot" / "cache"
    cache_dir.mkdir()
    events = list[OutputEvent]()
    results = dict[str, executor_core.ExecutionSummary]()

    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        output_recv = engine._output_recv
        output_send = engine._output_send
        assert output_recv is not None
        assert output_send is not None

        async def _cancel_on_second_preparing() -> None:
            async for event in output_recv:
                events.append(event)
                if (
                    event["type"] == "stage_state_changed"
                    and event["stage"] == "cancel_late/_helper_cancel_second"
                    and event["state"] == StageExecutionState.PREPARING
                ):
                    await engine._handle_cancel_requested()

        async with anyio.create_task_group() as tg:
            tg.start_soon(_cancel_on_second_preparing)
            results = await engine._orchestrate_execution(
                stages=None,
                force=False,
                single_stage=False,
                parallel=True,
                max_workers=1,
                resource_capacity={},
                no_commit=True,
                on_error=OnError.FAIL,
                cache_dir=cache_dir,
            )
            await output_send.aclose()

        assert set(results) == all_stages
        assert results[first_stage]["status"] == StageStatus.RAN
        assert all(
            results[stage_name]["status"] == StageStatus.CANCELLED
            for stage_name in cancelled_stages
        )
        assert all(
            engine._scheduler.get_state(stage_name) == StageExecutionState.COMPLETED
            for stage_name in all_stages
        )
        terminal_stages = [event["stage"] for event in events if event["type"] == "stage_completed"]
        assert sorted(terminal_stages) == sorted(all_stages)
        assert len(terminal_stages) == len(set(terminal_stages))
        engine._scheduler.set_state(first_stage, StageExecutionState.READY)
        assert engine._scheduler.can_start(first_stage)


@pytest.mark.anyio
async def test_engine_cancel_requested_noop_when_idle() -> None:
    async with Engine() as engine:
        engine._run_state = engine_mod._RunState.IDLE
        engine._cancel_event = anyio.Event()

        await engine._handle_cancel_requested()

        assert engine._run_state == engine_mod._RunState.IDLE
        assert not engine._cancel_event.is_set(), "Cancel should not be set while idle"


@pytest.mark.anyio
async def test_engine_cancel_requested_transitions_to_cancelling() -> None:
    async with Engine() as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        engine._cancel_event = anyio.Event()
        pool = WorkerPool()
        engine._worker_pool = pool

        await engine._handle_cancel_requested()

        assert engine._run_state == engine_mod._RunState.CANCELLING
        assert engine._cancel_event.is_set(), "Cancel should be set for running engine"
        assert pool._accepting is False


@pytest.mark.anyio
async def test_engine_cancel_requested_noop_when_cancelling() -> None:
    async with Engine() as engine:
        engine._run_state = engine_mod._RunState.CANCELLING
        engine._cancel_event = anyio.Event()

        await engine._handle_cancel_requested()

        assert engine._run_state == engine_mod._RunState.CANCELLING
        assert not engine._cancel_event.is_set(), "Cancel should not be re-set"


def _helper_pipeline_of(*stages: str) -> MagicMock:
    """A pipeline stand-in that has ``stages`` and no mapped stages: the restart queue checks
    against it which stages a request it replays may still name."""
    pipeline = MagicMock()
    pipeline.list_stages.return_value = list(stages)
    pipeline.list_templates.return_value = []
    return pipeline


@pytest.mark.anyio
async def test_engine_concurrent_run_requests_coalesced() -> None:
    """A second RunRequested while running cancels current and restarts with latest event.

    With non-blocking run handling, a second request while running sets
    _restart_pending and cancels the current run. When the current run
    completes, _run_execution_task replays the pending restart.
    """
    execution_order = list[str]()

    async with Engine() as engine:
        run_count = 0

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            nonlocal run_count
            run_count += 1
            run_id = f"run_{run_count}"
            execution_order.append(f"{run_id}_start")
            # Simulate work, check cancel
            for _ in range(10):
                await anyio.sleep(0.01)
                if engine._cancel_event.is_set():
                    execution_order.append(f"{run_id}_cancelled")
                    return {}
            execution_order.append(f"{run_id}_end")
            return {}

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._require_pipeline = lambda: _helper_pipeline_of("stage_a", "stage_b")

        event1 = RunRequested(
            type="run_requested",
            stages=["stage_a"],
            force=False,
            reason="test1",
            single_stage=False,
            parallel=True,
            max_workers=None,
            resource_capacity={},
            no_commit=False,
            on_error=OnError.FAIL,
            cache_dir=None,
            allow_uncached_incremental=False,
            checkout_missing=False,
            remote_run_cache=None,
            push=None,
            run_id=None,
            reply=None,
        )
        event2 = RunRequested(
            type="run_requested",
            stages=["stage_b"],
            force=False,
            reason="test2",
            single_stage=False,
            parallel=True,
            max_workers=None,
            resource_capacity={},
            no_commit=False,
            on_error=OnError.FAIL,
            cache_dir=None,
            allow_uncached_incremental=False,
            checkout_missing=False,
            remote_run_cache=None,
            push=None,
            run_id=None,
            reply=None,
        )

        # Handle both events as the input loop would
        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg

            # First run starts immediately
            await engine._handle_run_requested(event1)
            # Give it time to start
            await anyio.sleep(0.02)

            # Second request while first is running → cancels first, queues restart
            await engine._handle_run_requested(event2)

        # First run was cancelled, second run completed
        assert "run_1_start" in execution_order, f"First run should have started: {execution_order}"
        assert "run_2_start" in execution_order, (
            f"Second run should have started: {execution_order}"
        )
        assert "run_2_end" in execution_order, (
            f"Second run should have completed: {execution_order}"
        )


def _helper_run_request(
    stages: list[str] | None,
    *,
    force: bool = False,
    no_commit: bool = False,
    on_error: OnError = OnError.FAIL,
) -> RunRequested:
    return RunRequested(
        type="run_requested",
        stages=stages,
        force=force,
        reason="test",
        single_stage=False,
        parallel=True,
        max_workers=None,
        resource_capacity={},
        no_commit=no_commit,
        on_error=on_error,
        cache_dir=None,
        allow_uncached_incremental=False,
        checkout_missing=False,
        remote_run_cache=None,
        push=None,
        run_id=None,
        reply=None,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first", "second", "replayed"),
    [
        pytest.param(
            (["stage_a"], False), (["stage_b"], False), (["stage_a", "stage_b"], False), id="union"
        ),
        pytest.param((None, False), (["stage_b"], False), (None, False), id="all-stays-all"),
        pytest.param(
            (["stage_a"], True),
            (["stage_b"], False),
            (["stage_a", "stage_b"], True),
            id="forced-stays-forced",
        ),
    ],
)
async def test_engine_restart_covers_the_cancelled_run_and_the_new_request(
    first: tuple[list[str] | None, bool],
    second: tuple[list[str] | None, bool],
    replayed: tuple[list[str] | None, bool],
) -> None:
    """A request that cancels a run replays both: a restart never narrows what was going to run."""
    calls = list[tuple[list[str] | None, bool]]()

    async with Engine() as engine:

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            calls.append(
                (cast("list[str] | None", kwargs["stages"]), cast("bool", kwargs["force"]))
            )
            if len(calls) == 1:
                with anyio.fail_after(5):
                    await engine._cancel_event.wait()
            return {}

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._require_pipeline = lambda: _helper_pipeline_of("stage_a", "stage_b")

        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_run_requested(_helper_run_request(first[0], force=first[1]))
            await anyio.wait_all_tasks_blocked()
            await engine._handle_run_requested(_helper_run_request(second[0], force=second[1]))

    assert calls == [first, replayed]


@pytest.mark.anyio
async def test_engine_restart_after_deferred_reload_skips_removed_stages() -> None:
    """A restart replayed after a deferred reload drops the stages that reload removed."""
    stage_list = ["stage_a", "stage_gone"]
    calls = list[list[str] | None]()

    async with Engine() as engine:
        pipeline = MagicMock()
        pipeline.list_stages.side_effect = lambda: list(stage_list)
        engine._pipeline = pipeline

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            stages = cast("list[str] | None", kwargs["stages"])
            unknown = [s for s in stages or [] if s not in stage_list]
            if unknown:
                raise exceptions.StageNotFoundError(unknown, available_stages=stage_list)
            calls.append(stages)
            if len(calls) == 1:
                with anyio.fail_after(5):
                    await engine._cancel_event.wait()
            return {}

        async def mock_code_changed(_event: CodeOrConfigChanged) -> None:
            stage_list.remove("stage_gone")
            await engine._execute_affected_stages(list(stage_list))
            # As the real reload ends: the requests still waiting lose the removed stages
            await engine._drop_removed_stages_from_queue()

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._handle_code_or_config_changed = mock_code_changed  # pyright: ignore[reportAttributeAccessIssue] - test mock

        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_run_requested(_helper_run_request(["stage_a", "stage_gone"]))
            await anyio.wait_all_tasks_blocked()
            engine._reload_pending = {"pipeline.py"}
            await engine._handle_run_requested(_helper_run_request(["stage_gone"]))

    assert calls[0] == ["stage_a", "stage_gone"]
    assert calls[-1] == ["stage_a"], "the replayed restart runs what still exists"


@pytest.mark.anyio
async def test_engine_code_change_while_running_handles_its_batch_data_at_once() -> None:
    """A code change made while a run is in progress waits for that run; its batch's data files
    are handled at once as a data change, as a batch with no code change would be."""
    handled = list[list[str]]()

    async with Engine() as engine:
        engine._run_state = engine_mod._RunState.RUNNING

        async def record_data_change(event: DataArtifactChanged) -> None:
            handled.append(event["paths"])

        engine._handle_data_artifact_changed = record_data_change
        await engine._handle_code_or_config_changed(
            CodeOrConfigChanged(
                type="code_or_config_changed", paths=["pipeline.py"], data_paths=["input.csv"]
            )
        )

        assert engine._reload_pending == {"pipeline.py"}, "the reload waits for the run"
        assert handled == [["input.csv"]], "the batch's data file is handled at once"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("steps", "replayed"),
    [
        pytest.param(["stage_b", "stage_c"], ["stage_a", "stage_b", "stage_c"], id="edits-only"),
        pytest.param(["cancel", "stage_c"], ["stage_c"], id="cancel-then-edit"),
        pytest.param(["stage_c", "cancel"], ["stage_c"], id="edit-then-cancel"),
    ],
)
async def test_engine_run_request_while_cancelling_waits_for_the_run_to_end(
    steps: list[str],
    replayed: list[str],
) -> None:
    """A request made while a run is cancelling starts no second run alongside it.

    Requests that cancel a run replay with its stages once it ends. An explicit cancel, made
    before or after those requests, stops the run's own stages from replaying; the requests
    still replay.
    """
    calls = list[list[str] | None]()
    in_flight = 0
    most_in_flight = 0
    release = anyio.Event()

    async with Engine() as engine:

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            nonlocal in_flight, most_in_flight
            in_flight += 1
            most_in_flight = max(most_in_flight, in_flight)
            calls.append(cast("list[str] | None", kwargs["stages"]))
            try:
                if len(calls) == 1:
                    # A stage still running keeps the cancelled run in CANCELLING
                    with anyio.fail_after(5):
                        await engine._cancel_event.wait()
                        await release.wait()
                return {}
            finally:
                in_flight -= 1

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._require_pipeline = lambda: _helper_pipeline_of("stage_a", "stage_b", "stage_c")

        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_input_event(_helper_run_request(["stage_a"]))
            await anyio.wait_all_tasks_blocked()
            for step in steps:
                if step == "cancel":
                    await engine._handle_input_event(CancelRequested(type="cancel_requested"))
                else:
                    await engine._handle_input_event(_helper_run_request([step]))
                assert engine._run_state == engine_mod._RunState.CANCELLING
            await anyio.wait_all_tasks_blocked()
            release.set()

    assert most_in_flight == 1, f"a second run started while the first was cancelling: {calls}"
    assert calls == [["stage_a"], replayed]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("steps", "replayed"),
    [
        pytest.param(
            [("stage_b", False), ("stage_c", True)],
            [(["stage_a", "stage_c"], True), (["stage_b"], False)],
            id="cancelled-run-first",
        ),
        pytest.param(
            [("stage_c", True), ("stage_b", False), ("cancel", True)],
            [(["stage_c"], True), (["stage_b"], False)],
            id="oldest-first-after-a-cancel",
        ),
    ],
)
async def test_engine_restart_runs_requests_whose_options_differ_one_after_another(
    steps: list[tuple[str, bool]],
    replayed: list[tuple[list[str], bool]],
) -> None:
    """Requests made while a `--no-commit` run of stage_a stops merge only with requests of
    the same options. The cancelled run replays first, with the requests of its options; each
    other set of options then runs alone, oldest first. An explicit cancel keeps the cancelled
    run's own stages out."""
    calls = list[tuple[list[str] | None, bool]]()
    release = anyio.Event()

    async with Engine() as engine:

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            calls.append((cast("list[str] | None", kwargs["stages"]), bool(kwargs["no_commit"])))
            if len(calls) == 1:
                with anyio.fail_after(5):
                    await engine._cancel_event.wait()
                    await release.wait()
            return {}

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._require_pipeline = lambda: _helper_pipeline_of("stage_a", "stage_b", "stage_c")

        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_input_event(_helper_run_request(["stage_a"], no_commit=True))
            await anyio.wait_all_tasks_blocked()
            for step, no_commit in steps:
                if step == "cancel":
                    await engine._handle_input_event(CancelRequested(type="cancel_requested"))
                else:
                    await engine._handle_input_event(
                        _helper_run_request([step], no_commit=no_commit)
                    )
            await anyio.wait_all_tasks_blocked()
            release.set()

    assert calls == [(["stage_a"], True), *replayed]


@pytest.mark.anyio
async def test_engine_restart_with_other_options_waits_out_a_missing_input_stop() -> None:
    """A request with other options waits while the replay of the run it cancelled is stopped
    on a missing input, and runs once the run that finds the input clears the stop."""
    calls = list[tuple[list[str] | None, object]]()

    async with Engine() as engine:

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            calls.append((cast("list[str] | None", kwargs["stages"]), kwargs["on_error"]))
            if len(calls) == 1:
                with anyio.fail_after(5):
                    await engine._cancel_event.wait()
            elif len(calls) == 2:
                # The replay finds an input missing, as orchestration does
                assert engine._running_request is not None
                missing = pathlib.Path("/project/data/raw/input.txt")
                engine._missing_dependency_run = engine_mod._MissingDependencyRun(
                    request=engine._running_request,
                    input_paths=frozenset({missing}),
                    resolved_input_paths=frozenset({missing}),
                )
                engine._pipeline_error = "input missing"
            else:
                # The run that finds the input clears the stop, as orchestration does
                engine._missing_dependency_run = None
                engine._pipeline_error = None
            return {}

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._require_pipeline = lambda: _helper_pipeline_of("p/a", "p/c")

        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_run_requested(_helper_run_request(["p/a"]))
            await anyio.wait_all_tasks_blocked()
            await engine._handle_run_requested(
                _helper_run_request(["p/c"], on_error=OnError.KEEP_GOING)
            )
            await anyio.wait_all_tasks_blocked()
            assert engine._is_idle(), "a session stopped on a missing input should report idle"
            missing_run = engine._missing_dependency_run
            assert missing_run is not None, "the replay should stop on the missing input"
            # The input arrives: the data change replays the stopped run
            await engine._handle_run_requested(missing_run.request, recover_missing=True)

    assert calls == [
        (["p/a"], OnError.FAIL),
        (["p/a"], OnError.FAIL),
        (["p/a"], OnError.FAIL),
        (["p/c"], OnError.KEEP_GOING),
    ], "the request with other options should run after the recovery, not be dropped"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first_no_commit", "rerun"),
    [
        pytest.param(False, True, id="queued-request-with-other-options"),
        pytest.param(True, False, id="cancelled-run-with-other-options-no-rerun"),
    ],
)
async def test_engine_deferred_reload_drops_removed_stages_from_every_queued_request(
    first_no_commit: bool, rerun: bool
) -> None:
    """A deferred reload that removes stage_gone takes it out of every request waiting to
    replay, whatever its options, whether or not the reload starts a re-run: no replay names a
    stage the pipeline no longer has, and a request left with none is dropped."""
    stage_list = ["stage_a", "stage_gone"]
    calls = list[tuple[list[str] | None, bool]]()

    async with Engine() as engine:
        pipeline = MagicMock()
        pipeline.list_stages.side_effect = lambda: list(stage_list)
        pipeline.list_templates.return_value = []
        engine._pipeline = pipeline

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            stages = cast("list[str] | None", kwargs["stages"])
            unknown = [s for s in stages or [] if s not in stage_list]
            if unknown:
                raise exceptions.StageNotFoundError(unknown, available_stages=stage_list)
            calls.append((stages, bool(kwargs["no_commit"])))
            if len(calls) == 1:
                with anyio.fail_after(5):
                    await engine._cancel_event.wait()
            return {}

        async def mock_code_changed(_event: CodeOrConfigChanged) -> None:
            stage_list.remove("stage_gone")
            if rerun:
                await engine._execute_affected_stages(list(stage_list))
            # As the real reload ends: the requests still waiting lose the removed stages
            await engine._drop_removed_stages_from_queue()

        engine._orchestrate_execution = mock_orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._handle_code_or_config_changed = mock_code_changed  # pyright: ignore[reportAttributeAccessIssue] - test mock

        async with anyio.create_task_group() as tg:
            engine._run_task_group = tg
            await engine._handle_run_requested(
                _helper_run_request(["stage_a", "stage_gone"], no_commit=first_no_commit)
            )
            await anyio.wait_all_tasks_blocked()
            engine._reload_pending = {"pipeline.py"}
            await engine._handle_run_requested(
                _helper_run_request(["stage_gone"], no_commit=not first_no_commit)
            )

    assert calls == [
        (["stage_a", "stage_gone"], first_no_commit),
        (["stage_a"], first_no_commit),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("on_error", "queued"),
    [
        pytest.param(OnError.KEEP_GOING, True, id="other-options-waits-to-replay"),
        pytest.param(OnError.FAIL, False, id="session-options-covered-by-the-re-run"),
    ],
)
async def test_engine_good_reload_keeps_a_stopped_request_with_other_options(
    on_error: OnError, queued: bool
) -> None:
    """A good reload re-runs every stage with the session's options. The run a missing input
    stopped replays after it when its options differ, and is covered by it when they match."""
    stopped = _helper_run_request(["p/c"], on_error=on_error)

    async with Engine() as engine:
        pipeline = MagicMock()
        engine._pipeline = pipeline
        engine._load_pipeline = lambda _root: (pipeline, [], set())  # pyright: ignore[reportAttributeAccessIssue] - test mock
        missing = pathlib.Path("/project/data/raw/other.txt")
        engine._missing_dependency_run = engine_mod._MissingDependencyRun(
            request=stopped,
            input_paths=frozenset({missing}),
            resolved_input_paths=frozenset({missing}),
        )
        engine._pipeline_error = "input missing"

        await engine._reload_registry()

        assert engine.pipeline_error is None, "the good reload should clear the stop"
        assert engine._restart_pending == ([engine_mod._WaitingRequest(stopped)] if queued else [])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "on_error",
    [
        pytest.param(OnError.FAIL, id="session-options"),
        pytest.param(OnError.KEEP_GOING, id="other-options"),
    ],
)
async def test_engine_good_reload_in_a_targeted_session_keeps_a_stopped_request(
    on_error: OnError,
) -> None:
    """A session started with targets re-runs only them after a reload, which does not cover
    the run a missing input stopped: that run waits to join the re-run or replay after it,
    whatever its options."""
    stopped = _helper_run_request(["p/c"], on_error=on_error)

    async with Engine(targets=["p/a"]) as engine:
        pipeline = MagicMock()
        engine._pipeline = pipeline
        engine._load_pipeline = lambda _root: (pipeline, [], set())  # pyright: ignore[reportAttributeAccessIssue] - test mock
        missing = pathlib.Path("/project/data/raw/other.txt")
        engine._missing_dependency_run = engine_mod._MissingDependencyRun(
            request=stopped,
            input_paths=frozenset({missing}),
            resolved_input_paths=frozenset({missing}),
        )
        engine._pipeline_error = "input missing"

        await engine._reload_registry()

        assert engine.pipeline_error is None, "the good reload should clear the stop"
        assert engine._restart_pending == [engine_mod._WaitingRequest(stopped)]


class _StopReloadError(Exception):
    """Stops a reload at its first await after the pipeline swap."""


@pytest.mark.anyio
@pytest.mark.usefixtures("set_project_root")
async def test_reload_prunes_the_queue_before_its_first_await() -> None:
    """A reload takes the stages it removed out of the queued requests before its first await
    after the pipeline swap, so a run that ends during the reload's later awaits replays none
    of them."""
    new = _helper_pipeline_of("stage_a")
    new.snapshot.return_value = {}
    async with Engine(pipeline=_helper_pipeline_of("stage_a", "stage_gone")) as engine:
        engine._load_pipeline = lambda _root: (new, [], set())  # pyright: ignore[reportAttributeAccessIssue] - test mock
        engine._restart_pending = [
            engine_mod._WaitingRequest(_helper_run_request(["stage_gone"], no_commit=True))
        ]
        seen = list[list[engine_mod._WaitingRequest]]()

        async def emit_reload(_old: object) -> None:
            seen.append(list(engine._restart_pending))
            raise _StopReloadError

        engine._emit_reload_event = emit_reload  # pyright: ignore[reportAttributeAccessIssue] - test mock
        with pytest.raises(_StopReloadError):
            await engine._reload_and_rerun(
                CodeOrConfigChanged(
                    type="code_or_config_changed", paths=["pipeline.py"], data_paths=[]
                )
            )

    assert seen == [[]], "the queue should be pruned before the reload's first await"


# =============================================================================
# Cleanup Tests
# =============================================================================


@pytest.mark.anyio
async def test_engine_aexit_closes_sinks_when_source_raises() -> None:
    """Engine.__aexit__() closes sinks even when a source raises an exception."""

    class _RaisingSink:
        closed: bool

        def __init__(self) -> None:
            self.closed = False

        async def handle(self, event: OutputEvent) -> None:
            pass

        async def close(self) -> None:
            self.closed = True

    class _RaisingSource:
        async def run(self, send: object) -> None:
            raise RuntimeError("Source error")

    sink = _RaisingSink()
    source = _RaisingSource()

    # The exception should propagate but sinks should still be closed
    with pytest.raises(ExceptionGroup):
        async with Engine() as engine:
            engine.add_sink(sink)
            engine.add_source(source)  # type: ignore[arg-type] - test mock
            await engine.run(exit_on_completion=True)

    assert sink.closed, "Sink should be closed even when source raises"


# =============================================================================
# Worker Restart on Code/Config Change Tests
# =============================================================================


async def _helper_reload_ok() -> dict[str, RegistryStageInfo]:
    """Stand-in for Engine._reload_registry: a reload that succeeded with no old stages."""
    return {}


async def _helper_reload_failed() -> str:
    """Stand-in for Engine._reload_registry: a reload that found the pipeline invalid."""
    return "Failed to load pipeline.py"


def _helper_bipartite_chain(names: list[str]) -> nx.DiGraph[str]:
    """Bipartite graph in which each stage consumes the output of the stage before it."""
    g: nx.DiGraph[str] = nx.DiGraph()
    for previous, name in zip([None, *names], names, strict=False):
        stage_node = engine_graph.stage_node(name)
        output = engine_graph.artifact_node(types.ArtifactIdentity(name, None))
        g.add_node(stage_node, type=NodeType.STAGE)
        g.add_node(output, type=NodeType.ARTIFACT)
        g.add_edge(stage_node, output)
        if previous is not None:
            g.add_edge(
                engine_graph.artifact_node(types.ArtifactIdentity(previous, None)), stage_node
            )
    return g


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("parallel", "max_workers", "expected_restart_calls"),
    [
        pytest.param(True, 4, [(1, 1, None)], id="parallel-restarts-worker"),
        pytest.param(False, None, [], id="non-parallel-skips-restart"),
    ],
)
async def test_engine_handle_code_or_config_changed_restart_behavior(
    monkeypatch: pytest.MonkeyPatch,
    parallel: bool,
    max_workers: int | None,
    expected_restart_calls: list[tuple[int, int, float | None]],
) -> None:
    """A parallel reload starts its run's width of fresh workers before the run."""
    restart_calls = list[tuple[int, int, float | None]]()

    def mock_restart_workers(
        max_workers: int, *, warm_workers: int, idle_timeout_s: float | None
    ) -> None:
        restart_calls.append((max_workers, warm_workers, idle_timeout_s))

    monkeypatch.setattr("pivot.executor.core.restart_workers", mock_restart_workers)

    async with Engine(parallel=parallel, max_workers=max_workers) as engine:
        mock_pipeline = MagicMock()
        mock_pipeline.list_stages.return_value = ["a", "b", "c"]
        mock_pipeline.snapshot.return_value = {}
        mock_pipeline._registry = None
        mock_pipeline.get.return_value = MagicMock()
        mock_pipeline.invalidate_dag_cache.return_value = None
        engine._pipeline = mock_pipeline
        engine._reload_registry = _helper_reload_ok  # type: ignore[assignment] - test mock

        async def mock_emit_reload(*_args: object) -> None:
            pass

        async def mock_execute_affected(_stages: list[str]) -> None:
            pass

        engine._emit_reload_event = mock_emit_reload  # pyright: ignore[reportAttributeAccessIssue] - test seam
        engine._execute_affected_stages = mock_execute_affected  # pyright: ignore[reportAttributeAccessIssue] - test seam

        def mock_build_graph(*_args: object) -> nx.DiGraph[str]:
            return _helper_bipartite_chain(["a", "b", "c"])

        monkeypatch.setattr("pivot.engine.engine.engine_graph.build_graph", mock_build_graph)
        await engine._handle_code_or_config_changed(
            CodeOrConfigChanged(type="code_or_config_changed", paths=["pipeline.py"], data_paths=[])
        )

    assert restart_calls == expected_restart_calls


@pytest.mark.anyio
async def test_engine_code_reload_restores_project_watch_root(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload keeps project Python files inside the filesystem watch scope."""
    from pivot.engine.sources import FilesystemSource

    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    source = FilesystemSource(watch_paths=[])

    async with Engine(pipeline=pipeline, parallel=False) as engine:
        engine.add_source(source)
        engine._reload_registry = _helper_reload_ok  # type: ignore[assignment] - test seam

        async def _ignore_reload(*_args: object) -> None:
            pass

        async def _ignore_execution(_stages: list[str]) -> None:
            pass

        engine._emit_reload_event = _ignore_reload  # pyright: ignore[reportAttributeAccessIssue] - test seam
        engine._execute_affected_stages = _ignore_execution  # pyright: ignore[reportAttributeAccessIssue] - test seam
        await engine._handle_code_or_config_changed(
            CodeOrConfigChanged(
                type="code_or_config_changed",
                paths=[str(tmp_path / "pipeline.py")],
                data_paths=[],
            )
        )

    assert source.watch_paths == [tmp_path]


@pytest.mark.anyio
async def test_engine_handle_code_or_config_changed_no_restart_on_failed_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_handle_code_or_config_changed does NOT restart workers when reload fails."""

    restart_calls = list[object]()

    def mock_restart_workers(*args: object, **kwargs: object) -> None:
        restart_calls.append(args)

    monkeypatch.setattr("pivot.executor.core.restart_workers", mock_restart_workers)

    async with Engine(parallel=True) as engine:
        # Mock reload to FAIL
        engine._reload_registry = _helper_reload_failed  # type: ignore[assignment] - test mock
        engine._invalidate_caches = lambda: None  # type: ignore[assignment] - test mock

        event = CodeOrConfigChanged(
            type="code_or_config_changed", paths=["pipeline.py"], data_paths=[]
        )
        await engine._handle_code_or_config_changed(event)

        assert len(restart_calls) == 0, "Should not restart workers on failed reload"


@pytest.mark.anyio
async def test_engine_handle_code_or_config_changed_continues_on_restart_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_handle_code_or_config_changed continues if restart_workers raises."""

    def mock_restart_workers(
        max_workers: int, *, warm_workers: int, idle_timeout_s: float | None
    ) -> None:
        del max_workers, warm_workers, idle_timeout_s
        raise RuntimeError("loky pool broken")

    monkeypatch.setattr("pivot.executor.core.restart_workers", mock_restart_workers)

    executed = list[list[str]]()

    async with Engine(parallel=True, max_workers=2) as engine:
        mock_pipeline = MagicMock()
        mock_pipeline.list_stages.return_value = ["a", "b"]
        mock_pipeline.snapshot.return_value = {}
        mock_pipeline._registry = None
        mock_pipeline.resolve_external_dependencies.return_value = None
        mock_pipeline.invalidate_dag_cache.return_value = None
        engine._pipeline = mock_pipeline

        engine._reload_registry = _helper_reload_ok  # type: ignore[assignment] - test mock

        async def mock_emit_reload(*_args: object) -> None:
            pass

        engine._emit_reload_event = mock_emit_reload  # pyright: ignore[reportAttributeAccessIssue]

        async def mock_execute_affected(stages: list[str]) -> None:
            executed.append(stages)

        engine._execute_affected_stages = mock_execute_affected  # type: ignore[assignment] - test mock

        def mock_build_graph(*_a: object) -> MagicMock:
            return MagicMock()

        event = CodeOrConfigChanged(
            type="code_or_config_changed", paths=["pipeline.py"], data_paths=[]
        )
        await engine._handle_code_or_config_changed(event)

        assert len(executed) == 1, "Execution should proceed despite restart failure"
        assert executed[0] == ["a", "b"]


@pytest.mark.anyio
async def test_engine_handle_data_artifact_changed_does_not_restart_workers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_handle_data_artifact_changed does NOT restart worker pool (data-only change)."""
    restart_calls = list[object]()

    def mock_restart_workers(*args: object, **kwargs: object) -> None:
        restart_calls.append(args)

    monkeypatch.setattr("pivot.executor.core.restart_workers", mock_restart_workers)

    async with Engine() as engine:
        # Build minimal graph: input.csv -> stage_a
        input_path = tmp_path / "input.csv"

        g: nx.DiGraph[str] = nx.DiGraph()
        input_node = engine_graph.artifact_node(input_path)
        stage_node_name = engine_graph.stage_node("stage_a")
        g.add_node(input_node, type=NodeType.ARTIFACT)
        g.add_node(stage_node_name, type=NodeType.STAGE)
        g.add_edge(input_node, stage_node_name)
        engine._graph = g

        # Mock _execute_affected_stages to avoid actual execution
        executed_stages = list[list[str]]()

        async def mock_execute(stages: list[str]) -> None:
            executed_stages.append(stages)

        engine._execute_affected_stages = mock_execute  # type: ignore[assignment] - test mock

        event = DataArtifactChanged(type="data_artifact_changed", paths=[str(input_path)])
        await engine._handle_data_artifact_changed(event)

        assert len(restart_calls) == 0, "Data changes should NOT restart workers"


async def _helper_tracking_handle_with_redeferral(engine: Engine, event: InputEvent) -> None:
    """Module-level handler that defers one additional event on first call."""
    _deferred_call_log.append(event["type"])
    if len(_deferred_call_log) == 1:
        engine._defer_event_for_stage(
            "stage_a",
            DataArtifactChanged(type="data_artifact_changed", paths=["nested.csv"]),
        )


@pytest.mark.anyio
@pytest.mark.usefixtures("_reset_deferred_test_state")
async def test_deferred_events_during_processing_are_not_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If handling a deferred event defers another for the same stage, both are processed."""
    async with Engine() as engine:
        monkeypatch.setattr(
            engine,
            "_handle_input_event",
            lambda event: _helper_tracking_handle_with_redeferral(engine, event),  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType] - monkeypatch lambda
        )

        # Seed one deferred event
        engine._defer_event_for_stage(
            "stage_a",
            DataArtifactChanged(type="data_artifact_changed", paths=["initial.csv"]),
        )

        await engine._process_deferred_events("stage_a")

        assert len(_deferred_call_log) == 2, (
            f"Expected 2 events processed, got {len(_deferred_call_log)}"
        )
        assert "stage_a" not in engine._deferred_events, "No leftover deferred events"


async def _helper_infinite_defer_handle(engine: Engine, event: InputEvent) -> None:
    """Module-level handler that always defers another event — simulates infinite loop."""
    global _deferred_infinite_count
    _deferred_infinite_count += 1
    engine._defer_event_for_stage(
        "stage_a",
        DataArtifactChanged(type="data_artifact_changed", paths=["loop.csv"]),
    )


@pytest.mark.anyio
@pytest.mark.usefixtures("_reset_deferred_test_state")
async def test_deferred_events_max_iterations_guard_emits_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Infinite deferral loop is caught by guard; diagnostic event emitted, events dropped."""
    emitted_events: list[OutputEvent] = []

    async def _capture_emit(event: OutputEvent) -> None:
        emitted_events.append(event)

    async with Engine() as engine:
        monkeypatch.setattr(engine, "emit", _capture_emit)

        monkeypatch.setattr(
            engine,
            "_handle_input_event",
            lambda event: _helper_infinite_defer_handle(engine, event),  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType] - monkeypatch lambda
        )

        # Seed one event
        engine._defer_event_for_stage(
            "stage_a",
            DataArtifactChanged(type="data_artifact_changed", paths=["seed.csv"]),
        )

        # Should not hang — guard trips
        await engine._process_deferred_events("stage_a")

        # Guard stopped iteration at max
        assert _deferred_infinite_count == engine._DEFERRED_MAX_ITERATIONS, (
            f"Expected {engine._DEFERRED_MAX_ITERATIONS} iterations, got {_deferred_infinite_count}"
        )

        # Diagnostic event emitted
        diagnostics = [e for e in emitted_events if e["type"] == "engine_diagnostic"]
        assert len(diagnostics) == 1, f"Expected 1 diagnostic event, got {len(diagnostics)}"
        diag: EngineDiagnostic = diagnostics[0]
        assert "stage_a" in diag["message"], "Diagnostic should name the stage"
        assert "stage_a" not in engine._deferred_events, "Remaining events should be dropped"


@pytest.mark.anyio
@pytest.mark.usefixtures("_reset_deferred_test_state")
async def test_deferred_events_multi_level_redeferral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify while-loop processes multiple levels of re-deferral (not just 1)."""
    async with Engine() as engine:
        monkeypatch.setattr(
            engine,
            "_handle_input_event",
            lambda event: _helper_multi_level_defer(engine, event),  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType] - monkeypatch lambda
        )

        engine._defer_event_for_stage(
            "stage_a",
            DataArtifactChanged(type="data_artifact_changed", paths=["seed.csv"]),
        )

        await engine._process_deferred_events("stage_a")

        assert _deferred_multi_count == 4, (  # type: ignore[comparison-overlap] - mutated by async handler
            f"Expected 4 events processed (seed + 3 levels), got {_deferred_multi_count}"
        )
        assert "stage_a" not in engine._deferred_events, "No leftover deferred events"


# =============================================================================
# Coordinator-Side Skip Detection Tests
# =============================================================================


def _helper_store_spec(cache_dir: pathlib.Path, project_root: pathlib.Path) -> store_mod.StoreSpec:
    return store_mod.StoreSpec(
        cache_dir=str(cache_dir / "files"),
        project_root=str(project_root),
        pipeline_name="watch",
        input_bindings={"raw.json": "data/raw/raw.json"},
        checkout_modes=cache.DEFAULT_CHECKOUT_MODE_ORDER.copy(),
    )


@pytest.mark.anyio
async def test_try_skip_returns_false_when_force(
    tmp_path: pathlib.Path,
) -> None:
    """_try_skip_in_coordinator returns False immediately when force=True."""
    async with Engine() as engine:
        results: dict[str, executor_core.ExecutionSummary] = {}
        stage_info = cast("RegistryStageInfo", MagicMock())
        skipped = await engine._try_skip_in_coordinator(
            stage_name="any_stage",
            stage_info=stage_info,
            overrides={},
            force=True,
            store_spec=_helper_store_spec(tmp_path, tmp_path),
            state_dir=tmp_path,
            project_root=tmp_path,
            results=results,
            run_id="test",
            no_commit=False,
        )
        assert skipped is False, "Should not skip when force=True"
        assert results == {}, "No results should be recorded"


@pytest.mark.anyio
async def test_try_skip_returns_false_when_no_lock(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    test_pipeline: Pipeline,
) -> None:
    """_try_skip_in_coordinator returns False when no lock file exists."""
    monkeypatch.setattr(
        "pivot.registry.get_stage_state_dir",
        lambda _info, _default: tmp_path,  # pyright: ignore[reportUnknownLambdaType,reportUnknownArgumentType]
    )

    async with Engine(pipeline=test_pipeline) as engine:
        results: dict[str, executor_core.ExecutionSummary] = {}
        stage_info = cast("RegistryStageInfo", MagicMock())
        skipped = await engine._try_skip_in_coordinator(
            stage_name="no_lock_stage",
            stage_info=stage_info,
            overrides={},
            force=False,
            store_spec=_helper_store_spec(tmp_path, tmp_path),
            state_dir=tmp_path,
            project_root=tmp_path,
            results=results,
            run_id="test",
            no_commit=False,
        )
        assert skipped is False, "Should not skip when no lock file"


@pytest.mark.anyio
async def test_coordinator_skip_avoids_worker_dispatch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generation-matched stages complete without submitting worker work."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(
        tmp_path,
        pipeline,
        record_generations=True,
    )
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)
    results: dict[str, executor_core.ExecutionSummary] = {}

    async with Engine(pipeline=pipeline) as engine:
        engine._graph = engine_graph.build_graph({stage_name: stage_info})
        await engine._initialize_orchestration([stage_name], max_workers=1)
        engine._scheduler.acquire_resources(stage_name)
        await engine._set_stage_state(stage_name, StageExecutionState.PREPARING)
        pool = MagicMock()
        engine._worker_pool = pool

        skipped = await engine._try_skip_in_coordinator(
            stage_name=stage_name,
            stage_info=stage_info,
            overrides=parameters.ParamsOverrides(),
            force=False,
            store_spec=_helper_store_spec(cache_dir, tmp_path),
            state_dir=tmp_path / ".pivot",
            project_root=tmp_path,
            results=results,
            run_id="run-test",
            no_commit=False,
        )

    assert skipped is True
    assert results[stage_name]["status"] == StageStatus.CACHED
    pool.submit.assert_not_called()


@pytest.mark.anyio
async def test_all_cached_pipeline_skips_without_workers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generation-matched pipeline completes without creating a worker pool."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(
        tmp_path,
        pipeline,
        record_generations=True,
    )
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)
    results: dict[str, executor_core.ExecutionSummary] = {}

    async with Engine(pipeline=pipeline) as engine:
        engine._graph = engine_graph.build_graph({stage_name: stage_info})
        await engine._initialize_orchestration([stage_name], max_workers=1)
        await engine._start_ready_stages(
            cache_dir=cache_dir,
            overrides=parameters.ParamsOverrides(),
            checkout_modes=cache.DEFAULT_CHECKOUT_MODE_ORDER.copy(),
            force=False,
            no_commit=False,
            stage_start_times={},
            run_id="run-test",
            project_root=tmp_path,
            state_dir=tmp_path / ".pivot",
            results=results,
            pickle_trials={},
        )

    assert engine._worker_pool is None
    assert results[stage_name]["status"] == StageStatus.CACHED


@pytest.mark.anyio
async def test_coordinator_tier2_skip_when_generation_unavailable(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lock comparison skips unchanged outputs when generations are unavailable."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(
        tmp_path,
        pipeline,
        record_generations=False,
    )
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)
    results: dict[str, executor_core.ExecutionSummary] = {}

    async with Engine(pipeline=pipeline) as engine:
        engine._graph = engine_graph.build_graph({stage_name: stage_info})
        await engine._initialize_orchestration([stage_name], max_workers=1)
        engine._scheduler.acquire_resources(stage_name)
        await engine._set_stage_state(stage_name, StageExecutionState.PREPARING)
        pool = MagicMock()
        engine._worker_pool = pool

        skipped = await engine._try_skip_in_coordinator(
            stage_name=stage_name,
            stage_info=stage_info,
            overrides=parameters.ParamsOverrides(),
            force=False,
            store_spec=_helper_store_spec(cache_dir, tmp_path),
            state_dir=tmp_path / ".pivot",
            project_root=tmp_path,
            results=results,
            run_id="run-tier2-test",
            no_commit=False,
        )

    assert skipped is True
    assert results[stage_name]["status"] == StageStatus.CACHED
    assert results[stage_name]["reason"] == "unchanged"
    pool.submit.assert_not_called()


@pytest.mark.anyio
async def test_coordinator_skip_check_gives_up_its_save_after_2_s_of_a_held_write_lock(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The skip check saves the hashes it read as every write-back does: while another process
    holds the state database's write lock, it gives up after 2 s with a debug log, where a
    pivot write would wait 30 s and fail the check, and the stage is still skipped."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(
        tmp_path,
        pipeline,
        record_generations=False,
    )
    raw = tmp_path / "data" / "raw" / "raw.json"
    # A copy of the input in its place: the same content, a new inode, so the check reads it.
    copy = raw.with_name("raw.copy")
    shutil.copy2(raw, copy)
    copy.replace(raw)
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)
    results: dict[str, executor_core.ExecutionSummary] = {}
    ctx = multiprocessing.get_context("spawn")
    held, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(
        target=helpers.hold_write_lock, args=(str(tmp_path / ".pivot"), held, release)
    )
    holder.start()
    try:
        assert held.wait(30), "The holder took the write lock"
        async with Engine(pipeline=pipeline) as engine:
            engine._graph = engine_graph.build_graph({stage_name: stage_info})
            await engine._initialize_orchestration([stage_name], max_workers=1)
            engine._scheduler.acquire_resources(stage_name)
            await engine._set_stage_state(stage_name, StageExecutionState.PREPARING)
            engine._worker_pool = MagicMock()
            started = time.monotonic()
            with caplog.at_level(logging.DEBUG, logger="pivot.storage.state"):
                skipped = await engine._try_skip_in_coordinator(
                    stage_name=stage_name,
                    stage_info=stage_info,
                    overrides=parameters.ParamsOverrides(),
                    force=False,
                    store_spec=_helper_store_spec(cache_dir, tmp_path),
                    state_dir=tmp_path / ".pivot",
                    project_root=tmp_path,
                    results=results,
                    run_id="run-held-lock",
                    no_commit=False,
                )
            elapsed = time.monotonic() - started
    finally:
        release.set()
        holder.join(30)

    assert skipped is True
    assert results[stage_name]["status"] == StageStatus.CACHED
    assert elapsed < 2.0 + 5, "The save waits 2 s for the lock, not a pivot write's 30 s"
    assert "Not saving 1 file hashes" in caplog.text
    with state_mod.StateDB(tmp_path / ".pivot", readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) is None, "Nothing was saved under the lock"


@pytest.mark.anyio
@pytest.mark.parametrize("no_commit", [False, True], ids=["commit", "no-commit"])
async def test_compute_explanation_saves_the_file_hashes_it_read(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    no_commit: bool,
) -> None:
    """The explanation the engine computes for a stage it starts saves the hash of each file
    it had to read, so the next explanation reads none of them. It makes one attempt, never
    waiting for the write lock while the run starts stages, and a `--no-commit` run saves them
    too: a hash entry is a cache its stat check validates, not part of the commit."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(
        tmp_path,
        pipeline,
        record_generations=False,
    )
    raw = tmp_path / "data" / "raw" / "raw.json"
    # A copy of the input in its place: the same content, a new inode, so no entry matches.
    copy = raw.with_name("raw.copy")
    shutil.copy2(raw, copy)
    copy.replace(raw)
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)
    overrides = parameters.ParamsOverrides()
    worker_info = executor_core.prepare_worker_info(
        stage_info,
        pipeline,
        overrides,
        "run-test",
        False,
        no_commit,
        tmp_path,
        default_state_dir=tmp_path / ".pivot",
        store_spec=_helper_store_spec(cache_dir, tmp_path),
        pickle_trials={},
    )
    write_back = mocker.spy(state_mod, "save_file_hashes")

    async with Engine(pipeline=pipeline) as engine:
        explanation = await engine._compute_explanation(
            stage_name, worker_info, stage_info, overrides, False
        )

    assert explanation is not None
    assert explanation["will_run"] is False, explanation["reason"]
    with state_mod.StateDB(tmp_path / ".pivot", readonly=True) as state_db:
        saved = state_db.get(raw, raw.stat())
    assert write_back.call_args.kwargs["timeout"] == 0
    assert write_back.call_args.kwargs["create"] is False
    assert saved == cache.hash_file(raw)[0]


# Stage count/s reads data/a.txt, data/b.txt and the directory data/dir; count/t reads
# data/a.txt; count/u reads count/s's output. .pivotignore names data/dir/ignored.txt
_COUNT_PIPELINE = """\
import pathlib

from pivot import Pipeline, stage


@stage
def s(a: str, b: str, folder: pathlib.Path) -> str:
    return a + b


@stage
def t(a: str) -> str:
    return a


@stage
def u(value: str) -> str:
    return value


with Pipeline("count") as pipeline:
    a = pipeline.input("a", path="data/a.txt", t=str)
    b = pipeline.input("b", path="data/b.txt", t=str)
    folder = pipeline.input("folder", path="data/dir", t=pathlib.Path)
    u(s(a, b, folder))
    t(a)
"""


_COUNT_FILES = {
    "data/a.txt": "a",
    "data/b.txt": "b",
    "data/dir/x.txt": "x",
    "data/dir/y.txt": "y",
    "data/dir/ignored.txt": "ignored",
    ".pivotignore": "/data/dir/ignored.txt\n",
    "watch.log": "watch output",
}


def _helper_count_running(engine: Engine, root: pathlib.Path) -> None:
    """count/s runs, so a change of its output waits for its end."""
    engine._scheduler.set_state("count/s", StageExecutionState.RUNNING)


def _helper_count_completed(engine: Engine, root: pathlib.Path) -> None:
    """count/s completed and wrote its output, as the engine records it."""
    engine._record_watch_output_stats("count/s")


def _helper_count_deleted(engine: Engine, root: pathlib.Path) -> None:
    """data/b.txt was deleted."""
    (root / "data" / "b.txt").unlink()


def _helper_count_unchanged(engine: Engine, root: pathlib.Path) -> None:
    """Nothing runs and no input is gone."""


class _CountCase(NamedTuple):
    """A batch of changed paths (each relative to the root, ``$output`` for count/s's output),
    the state ``prepare`` leaves, the ``Data changed`` lines the batch logs, the stages it runs,
    and the events it defers for count/s."""

    paths: list[str]
    prepare: Callable[[Engine, pathlib.Path], None]
    lines: list[str]
    stages: list[list[str]]
    deferred: list[str]


_S_AND_U = ["count/s", "count/u"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _CountCase(
                ["data/b.txt"],
                _helper_count_unchanged,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="one-input",
        ),
        pytest.param(
            _CountCase(
                ["data/b.txt", "data/b.txt"],
                _helper_count_unchanged,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="added-and-modified",
        ),
        pytest.param(
            _CountCase(
                ["data/b.txt", "watch.log"],
                _helper_count_unchanged,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="log-in-project",
        ),
        pytest.param(
            _CountCase(
                ["data/a.txt", "data/b.txt"],
                _helper_count_unchanged,
                ["Data changed: 2 file(s) affect 3 stage(s)"],
                [["count/s", "count/t", "count/u"]],
                [],
            ),
            id="two-inputs",
        ),
        pytest.param(
            _CountCase(
                ["data/dir/x.txt", "data/dir/y.txt"],
                _helper_count_unchanged,
                ["Data changed: 2 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="two-in-directory",
        ),
        pytest.param(
            _CountCase(
                ["data/dir/ignored.txt", "data/b.txt"],
                _helper_count_unchanged,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="ignored-and-input",
        ),
        pytest.param(_CountCase(["watch.log"], _helper_count_unchanged, [], [], []), id="only-log"),
        pytest.param(
            _CountCase(["data/dir/ignored.txt"], _helper_count_unchanged, [], [], []),
            id="only-ignored",
        ),
        pytest.param(
            _CountCase(
                ["$output", "data/b.txt"],
                _helper_count_running,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                ["$output"],
            ),
            id="executing-output-and-input",
        ),
        pytest.param(
            _CountCase(
                ["data/b.txt", "data/./b.txt"],
                _helper_count_unchanged,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="two-spellings",
        ),
        pytest.param(
            _CountCase(
                ["data/b.txt"],
                _helper_count_deleted,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="deleted-input",
        ),
        pytest.param(
            _CountCase(
                ["data/dir", "data/dir/x.txt"],
                _helper_count_unchanged,
                ["Data changed: 2 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="directory-and-member",
        ),
        pytest.param(
            _CountCase(
                ["$output", "data/b.txt"],
                _helper_count_completed,
                ["Data changed: 1 file(s) affect 2 stage(s)"],
                [_S_AND_U],
                [],
            ),
            id="own-output-write",
        ),
    ],
)
async def test_data_changed_line_counts_each_path_that_affects_a_stage_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: _CountCase,
) -> None:
    """The ``Data changed`` line counts each distinct changed path that affects a stage once,
    and the stages it runs are the batch's affected stages."""
    pipeline = helpers.discover_project(
        tmp_path.resolve(), monkeypatch, _COUNT_FILES, _COUNT_PIPELINE
    )
    root = project.get_project_root()
    output = store_mod.WorkspaceStore(
        project_root=root, pipeline_name=pipeline.name, input_bindings=pipeline.input_bindings
    ).resolve_display_path(pipeline.get_stage("count/s")["outs"][0])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("ab")
    spelled = {"$output": str(output)}
    executed = list[list[str]]()

    async def _capture_execution(stages: list[str]) -> None:
        executed.append(sorted(stages))

    caplog.set_level(logging.INFO, logger=engine_mod.__name__)
    async with Engine(pipeline=pipeline, parallel=False) as engine:
        engine.add_source(FilesystemSource(watch_paths=[root]))
        monkeypatch.setattr(engine, "_execute_affected_stages", _capture_execution)
        case.prepare(engine, root)
        await engine._handle_data_artifact_changed(
            DataArtifactChanged(
                type="data_artifact_changed",
                paths=[spelled.get(path, f"{root}/{path}") for path in case.paths],
            )
        )
        deferred = list(engine._deferred_events["count/s"])

    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == engine_mod.__name__ and record.getMessage().startswith("Data changed")
    ] == case.lines
    assert executed == case.stages
    assert deferred == [
        DataArtifactChanged(type="data_artifact_changed", paths=[spelled[path]])
        for path in case.deferred
    ]


def _helper_reload_registry(
    engine: Engine,
) -> Callable[[list[str]], Awaitable[dict[str, RegistryStageInfo] | str]]:
    """``engine._reload_registry``, which takes the paths of the edit that reloads."""
    return cast(
        "Callable[[list[str]], Awaitable[dict[str, RegistryStageInfo] | str]]",
        engine._reload_registry,
    )


_CONFIG_LOADER_FAILURE = RuntimeError("unexpected config loader failure")


def _helper_failed_config_read(root: pathlib.Path) -> object:
    raise _CONFIG_LOADER_FAILURE


@pytest.mark.anyio
async def test_reload_propagates_unexpected_config_loader_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error of the config read that is no config refusal ends the reload with that error:
    it is not turned into a rejected reload, and the last good config and pipeline stay."""
    pipeline = helpers.discover_project(
        tmp_path.resolve(), monkeypatch, _COUNT_FILES, _COUNT_PIPELINE
    )
    previous_config = config.get_merged_config()
    monkeypatch.setattr("pivot.config.io._load_merged_config", _helper_failed_config_read)

    async with Engine(pipeline=pipeline, parallel=False) as engine:
        with pytest.raises(RuntimeError) as caught:
            await _helper_reload_registry(engine)([])

        assert caught.value is _CONFIG_LOADER_FAILURE, f"the reload raised {caught.value!r}"
        assert engine._require_pipeline() is pipeline, "the reload replaced the pipeline"
        assert engine.pipeline_error is None, "the reload was rejected"
    assert config.get_merged_config() is previous_config, "the merged config changed"


def _helper_manifest_owner() -> str:
    """The function a seeded manifest entry is keyed by."""
    return "owner"


# A stored manifest of a helper the reload does not fingerprint again, which reads unused.py
_UNUSED_MANIFEST = b'{"m":{"self:unused":"hash"},"s":{"unused.py":"0123456789abcdef"}}'


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("candidate", "kept", "other", "rejected"),
    [
        pytest.param("core:\n  state_dir: new\n", "new", "old", False, id="moved-state-dir"),
        pytest.param("core: [\n", "old", "new", True, id="refused"),
    ],
)
async def test_reload_invalidates_manifests_in_the_state_dir_it_keeps(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate: str,
    kept: str,
    other: str,
    rejected: bool,
) -> None:
    """A reload of an edit of unused.py drops the stored manifests that read it in the state
    directory its config decision keeps: the edited config's directory when it is accepted, the
    last good one when it is refused. The other directory keeps its entry."""
    pipeline = helpers.discover_project(
        tmp_path.resolve(),
        monkeypatch,
        {
            ".pivot/config.yaml": "core:\n  state_dir: old\n",
            "unused.py": "def unused():\n    return 'old helper'\n",
        },
        "from pivot import Pipeline, stage\n\n\n"
        + "@stage\ndef kept() -> str:\n    return 'kept'\n\n\n"
        + "with Pipeline('p') as pipeline:\n    kept()\n",
    )
    root = project.get_project_root()
    key = fingerprint._make_manifest_cache_key("unused", _helper_manifest_owner)
    for name in ("old", "new"):
        (root / name).mkdir()
        with state_mod.StateDB(root / name) as db:
            db.put_raw(key, _UNUSED_MANIFEST)

    token = state_dir.begin_invocation(report=True)
    try:
        config.get_merged_config()
        assert state_dir.locate_state_dir(root) == root / "old"
        (root / ".pivot" / "config.yaml").write_text(candidate)
        (root / "unused.py").write_text("def unused():\n    return 'changed helper'\n")
        async with Engine(pipeline=pipeline, parallel=False) as engine:
            result = await _helper_reload_registry(engine)([str(root / "unused.py")])
        fingerprint.flush_and_close()

        assert isinstance(result, str) is rejected, f"the reload returned {result!r}"
        assert state_dir.locate_state_dir(root) == root / kept
        with state_mod.StateDB(root / kept, readonly=True) as db:
            assert db.get_raw(key) is None, f"{kept} kept the stale manifest"
        with state_mod.StateDB(root / other, readonly=True) as db:
            assert db.get_raw(key) == _UNUSED_MANIFEST, f"{other} lost its manifest"
    finally:
        state_dir.end_invocation(token)
