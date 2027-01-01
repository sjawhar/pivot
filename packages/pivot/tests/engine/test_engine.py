"""Tests for the Engine class."""

from __future__ import annotations

import collections
import concurrent.futures
import errno
import fcntl
import functools
import getpass
import hashlib
import io
import logging
import multiprocessing
import os
import pathlib
import pickle
import queue
import shutil
import signal
import sys
import threading
import time
import traceback
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple, cast, final, override
from unittest.mock import MagicMock

import aiobotocore.client
import aiobotocore.credentials
import anyio
import anyio.from_thread
import anyio.lowlevel
import anyio.to_thread
import cloudpickle
import loky.process_executor
import networkx as nx
import pytest

from pivot import (
    api,
    config,
    decision_inputs,
    discovery,
    exceptions,
    fingerprint,
    loaders,
    parameters,
    project,
    run_history,
    skip,
    stage_code,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.compose import Pipeline, directory, stage
from pivot.engine import engine as engine_mod
from pivot.engine import graph as engine_graph
from pivot.engine import worker_pool as worker_pool_mod
from pivot.engine.agent_rpc import AgentRpcHandler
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
from pivot.executor import admission, settle, worker
from pivot.executor import core as executor_core
from pivot.remote import prompts, run_cache
from pivot.storage import artifact_lock, cache, disk, listing, lock, stage_files
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import LockData, OnError, StageStatus
from tests import helpers
from tests.remote import moto_remote, pseudo_terminal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Generator, Iterable, Mapping

    from anyio.streams.memory import MemoryObjectSendStream
    from pytest_mock import MockerFixture

    from pivot import explain as explain_mod
    from pivot import undeclared
    from pivot.registry import RegistryStageInfo
    from pivot.types import StageExplanation

# A pseudo-terminal that stands for `/dev/tty`, whose reads still waiting at the row's bound get the
# end of input, so a prompt nothing answers fails its row instead of hanging the engine's exit
terminal = pseudo_terminal.terminal


@stage
def _helper_watch_scale(raw: dict[str, int]) -> dict[str, int]:
    return {key: value * 2 for key, value in raw.items()}


@stage
def _helper_watch_total(scaled: dict[str, int]) -> dict[str, int]:
    return {"total": sum(scaled.values())}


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


@stage
def _helper_cancel_late() -> str:
    return "late"


@stage
def _helper_ahead_spare() -> str:
    return "spare"


@stage
def _helper_ahead_extra() -> str:
    return "extra"


@stage
def _helper_ahead_reader(note: str) -> str:
    return note


@stage(resources={"gpu": 1})
def _helper_gpu_first() -> str:
    return "gpu first"


@stage(resources={"gpu": 1})
def _helper_gpu_second() -> str:
    return "gpu second"


@stage
def _helper_plan_files(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@stage
def _helper_cut_file(entry: dict[str, int]) -> dict[str, int]:
    return entry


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
    """Run loky's sending pickle, then complete a future as its feeder or worker would. Each
    stage's call and what the worker would get (``infos``) are kept."""

    def __init__(self) -> None:
        self.calls = dict[str, executor_core.StageCall]()
        self.infos = dict[str, worker.WorkerStageInfo]()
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
        self.infos[stage_name] = info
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
        with caplog.at_level(logging.DEBUG, logger=settle.__name__):
            results, events = await _helper_orchestrate_submissions(
                engine, pool, monkeypatch, tmp_path, on_error=OnError.KEEP_GOING, max_workers=3
            )

    feeder_reason = decision_inputs.failed_reason(pickle.PicklingError(_FEEDER_ERROR))
    expected = {refused: _LOCK_REFUSAL, unrelated: feeder_reason}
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
            f"Stage {unrelated} failed: {feeder_reason}",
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

    body_reason = decision_inputs.failed_reason(RuntimeError("worker body failed"))
    feeder_reason = decision_inputs.failed_reason(pickle.PicklingError(_FEEDER_ERROR))
    assert {name: results[name]["reason"] for name in (refused, unrelated)} == {
        refused: body_reason,
        unrelated: feeder_reason,
    }, "neither a non-pickling error nor a pickle without a refusal should be replaced"
    assert sorted(
        record.getMessage() for record in caplog.records if record.levelno == logging.ERROR
    ) == sorted(
        [f"Stage {refused} failed: {body_reason}", f"Stage {unrelated} failed: {feeder_reason}"]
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
        sent = feeder.infos[refused]
        assert "decided" in sent, "the refused stage went to the pool without its decision"
        assert sent["decided"]["run_key"] is not None, sent["decided"]
        assert results[refused] == executor_core.ExecutionSummary(
            status=StageStatus.FAILED,
            reason=_LOCK_REFUSAL,
            input_hash=None,
            outcome="run",
            run_key=sent["decided"]["run_key"],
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
    tmp_path: pathlib.Path, pipeline: Pipeline
) -> tuple[str, RegistryStageInfo]:
    """Create a valid stage lock for the scale stage, its output on disk."""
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
                dep_hashes={dep.identity: types.FileHash(hash=dep_hash, isexec=False)},
                output_hashes={out.identity: types.FileHash(hash=output_hash, isexec=False)},
            )
        )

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


def _helper_running(engine: Engine, stage_name: str) -> None:
    """``stage_name`` runs."""
    engine._scheduler.set_state(stage_name, StageExecutionState.RUNNING)


def _helper_settling_ahead(engine: Engine, stage_name: str) -> None:
    """``stage_name`` is ready, its settle ahead of its start under way, which can restore its
    outputs."""
    engine._scheduler.set_state(stage_name, StageExecutionState.READY)
    engine._ahead[stage_name] = engine_mod._Ahead(after="watch/_helper_watch_total")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "writing",
    [
        pytest.param(_helper_running, id="running"),
        pytest.param(_helper_settling_ahead, id="settling-ahead"),
    ],
)
async def test_engine_handle_data_artifact_changed_filters_executing_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    writing: Callable[[Engine, str], None],
) -> None:
    """Watch defers an event for an output its producer is still writing: one that runs, or
    one whose settle ahead of its start is under way, as a settle in its turn is."""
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
        writing(engine, scale_stage)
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
    """CancelRequested during a run's execution reaches that run, which then ends: the engine
    goes back to idle."""

    sink = _MockAsyncSink()

    async with Engine() as engine:
        engine.add_sink(sink)
        started = anyio.Event()
        saw_cancel = list[bool]()

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            # A run that goes on until it is cancelled
            started.set()
            await engine._cancel_event.wait()
            saw_cancel.append(True)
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

        # Provide a task group for spawning execution tasks; it ends once the run's task does
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                engine._run_task_group = tg
                await engine._handle_run_requested(run_event)
                await started.wait()
                await engine._handle_cancel_requested()
                assert engine._cancel_event.is_set(), "Cancel event should be set"

        assert saw_cancel == [True], "the run never saw its cancel"
        assert engine.state == EngineState.IDLE, "the engine did not go back to idle"


@pytest.mark.anyio
async def test_engine_cancel_during_coordinator_settle_releases_resources_without_submit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel that arrives while the first stage settles, before any submission, finalizes
    every remaining stage once: the settled stage, which must run, is cancelled unsubmitted."""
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

        def _cancel_during_settle(
            stage_name: str,
            request: settle.SettleRequest,
            cache_dir: pathlib.Path,
            *,
            remote: run_cache.RemoteRef | None,
            remote_unreachable: threading.Event,
            producers: decision_inputs.Producers | None = None,
            on_lock_status: artifact_lock.StatusCallback | None = None,
            remote_logs: list[str] | None = None,
            read_dbs: decision_inputs.StateDBs | None = None,
            stop: threading.Event | None = None,
            asker: undeclared.Asker | None = None,
        ) -> settle.Settled:
            anyio.from_thread.run(engine._handle_cancel_requested)
            return _helper_settled_run(stage_name)

        monkeypatch.setattr(settle, "settle_stage", _cancel_during_settle)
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
        first_started = anyio.Event()

        async def mock_orchestrate(**kwargs: object) -> dict[str, object]:
            # The first run goes on until it is cancelled; the second ends at once
            nonlocal run_count
            run_count += 1
            run_id = f"run_{run_count}"
            execution_order.append(f"{run_id}_start")
            if run_count == 1:
                first_started.set()
                await engine._cancel_event.wait()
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
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                engine._run_task_group = tg

                # First run starts immediately
                await engine._handle_run_requested(event1)
                await first_started.wait()

                # Second request while first is running → cancels first, queues restart
                await engine._handle_run_requested(event2)

        assert execution_order == ["run_1_start", "run_1_cancelled", "run_2_start", "run_2_end"]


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
            await engine._reload_and_rerun()

    assert seen == [[]], "the queue should be pruned before the reload's first await"


# p/make reads made.txt, p/use used.txt and p/more more.txt; no stage runs here
_RERUN_HEAD = """\
from pivot import Pipeline, stage


@stage
def make(text: str) -> str:
    raise AssertionError("no stage runs here")


@stage
def use(text: str) -> str:
    raise AssertionError("no stage runs here")


@stage
def more(text: str) -> str:
    raise AssertionError("no stage runs here")


with Pipeline("p") as pipeline:
"""
_RERUN_MAKE = '    make(pipeline.input("made", t=str, path="made.txt"))\n'
_RERUN_USE = '    use(pipeline.input("used", t=str, path="used.txt"))\n'
_RERUN_MORE = '    more(pipeline.input("more", t=str, path="more.txt"))\n'
_RERUN_PIPELINE = _RERUN_HEAD + _RERUN_MAKE + _RERUN_USE


class _RerunCase(NamedTuple):
    """A session over ``_RERUN_PIPELINE`` and the reload after it."""

    edited: str
    """The pipeline.py the reload loads."""
    present: tuple[str, ...]
    """The input files on disk."""
    tracked: tuple[str, ...]
    """The input files tracked and missing, each with its ``.pvt`` alone."""
    targets: list[str] | None
    pipeline_files: tuple[str, ...]
    """The pipeline.py files the session names as targets, as `pivot repro pipeline.py` does."""
    all_pipelines: bool
    on_error: OnError
    stages: list[str]
    """What the reload reruns."""
    gone: list[str]
    """Each target the reload names gone, where it reruns none."""
    reran: list[list[str]]
    """The stages of each run the reload starts."""


@pytest.mark.anyio
@pytest.mark.usefixtures("set_project_root")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _RerunCase(
                _RERUN_PIPELINE + _RERUN_MORE,
                (),
                (),
                ["p/make"],
                ("pipeline.py",),
                False,
                OnError.FAIL,
                ["p/make", "p/more", "p/use"],
                [],
                [["p/make", "p/more", "p/use"]],
            ),
            id="a-named-pipeline-file-as-it-holds-its-stages-now",
        ),
        pytest.param(
            _RerunCase(
                _RERUN_HEAD + _RERUN_MAKE,
                (),
                (),
                ["p/use"],
                (),
                False,
                OnError.FAIL,
                [],
                ["p/use"],
                [],
            ),
            id="every-target-gone",
        ),
        pytest.param(
            _RerunCase(
                _RERUN_PIPELINE,
                ("made.txt",),
                (),
                None,
                (),
                True,
                OnError.KEEP_GOING,
                ["p/make"],
                [],
                [["p/make"]],
            ),
            id="leave-out-a-stage-missing-an-input",
        ),
        pytest.param(
            _RerunCase(
                _RERUN_PIPELINE,
                (),
                (),
                None,
                (),
                True,
                OnError.KEEP_GOING,
                ["p/make", "p/use"],
                [],
                [["p/make", "p/use"]],
            ),
            id="leave-out-every-stage-reruns-them-all",
        ),
        pytest.param(
            _RerunCase(
                _RERUN_PIPELINE,
                ("made.txt",),
                ("used.txt",),
                None,
                (),
                True,
                OnError.KEEP_GOING,
                ["p/make"],
                [],
                [["p/make"]],
            ),
            id="leave-out-a-reader-of-a-missing-tracked-file",
        ),
        pytest.param(
            _RerunCase(
                _RERUN_PIPELINE,
                ("made.txt",),
                (),
                ["p/make", "p/use"],
                (),
                True,
                OnError.KEEP_GOING,
                ["p/make"],
                [],
                [["p/make"]],
            ),
            id="leave-out-a-target-reruns-the-others",
        ),
        pytest.param(
            _RerunCase(
                _RERUN_PIPELINE,
                ("made.txt",),
                (),
                ["p/use"],
                (),
                True,
                OnError.KEEP_GOING,
                [],
                ["p/use"],
                [],
            ),
            id="leave-out-every-target",
        ),
    ],
)
async def test_a_reload_reruns_the_stages_rerun_stages_names_and_explain_predicts_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _RerunCase
) -> None:
    """A reload of a watch session reruns the stages ``Engine.rerun_stages`` names: every stage,
    or a targeted session's targets with the stages a named pipeline.py holds after the edit,
    none where no target is left, and, across every pipeline with keep-going, the stages no
    missing input breaks, a tracked file's included, a targeted session's targets among them,
    or every stage where it breaks each one. The RPC `explain` predicts the run of those stages,
    as the reload's request names them, outside leave-out mode, as the rerun runs them
    (``Engine.run_prediction``)."""
    monkeypatch.chdir(tmp_path)
    pipeline_file = tmp_path / "pipeline.py"
    pipeline_file.write_text(_RERUN_PIPELINE)
    for name in case.present:
        (tmp_path / name).write_text("text\n")
    for name in case.tracked:
        helpers.track_without_data(tmp_path / name)
    pipeline = discovery.load_pipeline_from_path(pipeline_file, strict=True)
    assert pipeline is not None
    reran = list[list[str]]()

    async def record(stages: list[str]) -> None:
        reran.append(stages)

    async with Engine(
        pipeline=pipeline,
        all_pipelines=case.all_pipelines,
        pipeline_files=[tmp_path / name for name in case.pipeline_files],
        targets=case.targets,
        parallel=False,
        on_error=case.on_error,
    ) as engine:
        engine._execute_affected_stages = record
        pipeline_file.write_text(case.edited)
        started = await engine._reload_and_rerun()
        rerun = engine.rerun_stages()
        predicted = engine.run_prediction().predicted()

    assert rerun.stages == case.stages
    assert [line.partition(": ")[0] for line in rerun.gone] == case.gone, rerun.gone
    assert (started, reran) == (bool(case.stages), case.reran)
    assert (predicted.targets, predicted.request["stages"], predicted.options.leave_out) == (
        case.stages,
        case.stages,
        False,
    )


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
# Settling ready stages in the coordinator (settle.settle_stage)
# =============================================================================


def _helper_store_spec(cache_dir: pathlib.Path, project_root: pathlib.Path) -> store_mod.StoreSpec:
    return store_mod.StoreSpec(
        cache_dir=str(cache_dir / "files"),
        project_root=str(project_root),
        pipeline_name="watch",
        input_bindings={"raw.json": "data/raw/raw.json"},
        checkout_modes=cache.DEFAULT_CHECKOUT_MODE_ORDER.copy(),
    )


async def _helper_settle_ready(
    engine: Engine, tmp_path: pathlib.Path, cache_dir: pathlib.Path
) -> dict[str, executor_core.ExecutionSummary]:
    """Start the engine's ready stages as a run does (``Engine._start_ready_stages``), each
    settle a task of a task group of their own, and return the results once every settle has
    ended."""
    scopes = list[engine_mod._RunScope]()
    async with anyio.create_task_group() as tasks:
        scope = engine_mod._RunScope(
            tasks=tasks,
            cache_dir=cache_dir,
            overrides=parameters.ParamsOverrides(),
            store_spec=_helper_store_spec(cache_dir, tmp_path),
            force=False,
            no_commit=False,
            on_error=OnError.FAIL,
            run_id="run-test",
            project_root=tmp_path,
            state_dir=tmp_path / ".pivot",
            pickle_trials={},
            settle_limiter=anyio.CapacityLimiter(engine._effective_max_workers),
            asker=None,
        )
        scopes.append(scope)
        await engine._start_ready_stages(scope)
    (scope,) = scopes
    scope.close()
    return scope.results


@pytest.mark.anyio
async def test_coordinator_skip_avoids_worker_dispatch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stage whose lock matches is settled in the coordinator and cached there, as unchanged,
    with no work submitted to the pool."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(tmp_path, pipeline)
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)

    async with Engine(pipeline=pipeline) as engine:
        engine._graph = engine_graph.build_graph({stage_name: stage_info})
        await engine._initialize_orchestration([stage_name], max_workers=1)
        pool = MagicMock()
        engine._worker_pool = pool
        results = await _helper_settle_ready(engine, tmp_path, cache_dir)

    assert (results[stage_name]["status"], results[stage_name]["reason"]) == (
        StageStatus.CACHED,
        "unchanged",
    )
    pool.submit.assert_not_called()


@pytest.mark.anyio
async def test_all_cached_pipeline_skips_without_workers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pipeline whose every stage is current completes without creating a worker pool."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(tmp_path, pipeline)
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)

    async with Engine(pipeline=pipeline) as engine:
        engine._graph = engine_graph.build_graph({stage_name: stage_info})
        await engine._initialize_orchestration([stage_name], max_workers=1)
        results = await _helper_settle_ready(engine, tmp_path, cache_dir)

    assert engine._worker_pool is None
    assert results[stage_name]["status"] == StageStatus.CACHED


@pytest.mark.anyio
async def test_coordinator_skip_check_gives_up_its_save_after_2_s_of_a_held_write_lock(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stage the settle caches saves the hashes it read as every write-back does: while another
    process holds the state database's write lock, it gives up after 2 s with a debug log, saving
    nothing while that process still holds the lock, where a pivot write would wait 30 s; and the
    stage is still cached."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    stage_name, stage_info = _helper_prepare_coordinator_skip(tmp_path, pipeline)
    raw = tmp_path / "data" / "raw" / "raw.json"
    # A copy of the input in its place: the same content, a new inode, so the check reads it.
    copy = raw.with_name("raw.copy")
    shutil.copy2(raw, copy)
    copy.replace(raw)
    cache_dir = tmp_path / ".pivot" / "cache"
    (cache_dir / "files").mkdir(parents=True)
    ctx = multiprocessing.get_context("spawn")
    held, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(
        target=helpers.hold_write_lock, args=(str(tmp_path / ".pivot"), held, release)
    )
    released = threading.Event()
    # The holder lets go after 20 s at the latest, inside a pivot write's 30 s: a save that waited
    # that long would then take the lock and save, where one that gives up after 2 s saves nothing
    late_release = threading.Timer(20, functools.partial(_helper_noted, released, release.set))
    late_release.daemon = True
    ended_while_held = list[bool]()
    holder.start()
    late_release.start()
    try:
        assert held.wait(30), "The holder took the write lock"
        async with Engine(pipeline=pipeline) as engine:
            engine._graph = engine_graph.build_graph({stage_name: stage_info})
            await engine._initialize_orchestration([stage_name], max_workers=1)
            with caplog.at_level(logging.DEBUG, logger="pivot.storage.state"):
                results = await _helper_settle_ready(engine, tmp_path, cache_dir)
            ended_while_held.append(not released.is_set())
    finally:
        late_release.cancel()
        late_release.join()
        release.set()
        holder.join(30)

    assert results[stage_name]["status"] == StageStatus.CACHED
    assert ended_while_held == [True], "The save waited for the lock to be let go"
    assert "Not saving 1 file hashes" in caplog.text
    with state_mod.StateDB(tmp_path / ".pivot", readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) is None, "Nothing was saved under the lock"


@final
class _HelperNaming:
    """Equal to each text that names ``name``: an authored reason pinned by the stage it names,
    not by its whole wording."""

    def __init__(self, name: str) -> None:
        self.name = name

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and self.name in other

    @override
    def __hash__(self) -> int:
        return hash(self.name)

    @override
    def __repr__(self) -> str:
        return f"<a text naming {self.name!r}>"


_HELPER_RUN_KEY = "0123456789abcdef" * 4
_HELPER_FIRST = "settle/_helper_cancel_first"
_HELPER_SECOND = "settle/_helper_cancel_second"
_HELPER_THIRD = "settle/_helper_cancel_third"
_HELPER_OTHER = "settle/_helper_cancel_other"
_HELPER_LATE = "settle/_helper_cancel_late"
_HELPER_SPARE = "settle/_helper_ahead_spare"
_HELPER_EXTRA = "settle/_helper_ahead_extra"
_HELPER_READER = "settle/_helper_ahead_reader"
_HELPER_GPU_FIRST = "settle/_helper_gpu_first"
_HELPER_GPU_SECOND = "settle/_helper_gpu_second"
# What fail-fast gives each ready stage it blocks once first fails: a reason that names first
_HELPER_BLOCKED = (StageStatus.BLOCKED, _HelperNaming(_HELPER_FIRST))
_HELPER_HIDDEN = "A project module hides a module Pivot's child processes import"
_HELPER_PLAN = "map/_helper_plan_files"
_HELPER_CUT = "map/_helper_cut_file"


def _helper_settle_pipeline(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    chain: bool = False,
    consumers: bool = False,
    late: bool = False,
    spares: bool = False,
    reader: bool = False,
    late_consumers: bool = False,
) -> Pipeline:
    """Pipeline ``settle`` in a project at ``tmp_path``, whose stages first and other read
    nothing. With ``chain``, second reads first's output and third reads second's; with
    ``consumers``, second reads first's output and third reads other's; with ``late``, a third
    stage that reads nothing, late, is beside them; with ``spares``, two more that read nothing,
    spare and extra, follow; with ``reader``, a stage that reads the pipeline input note.txt,
    reader, is last; with ``late_consumers``, late, then second and third as with ``consumers``."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with Pipeline("settle", root=tmp_path) as pipeline:
        first = _helper_cancel_first()
        other = _helper_cancel_other()
        if chain:
            _helper_cancel_third(_helper_cancel_second(first))
        if consumers:
            _helper_cancel_second(first)
            _helper_cancel_third(other)
        if late:
            _helper_cancel_late()
        if spares:
            _helper_ahead_spare()
            _helper_ahead_extra()
        if reader:
            (tmp_path / "note.txt").write_text("note")
            _helper_ahead_reader(pipeline.input("note", t=str, path="note.txt"))
        if late_consumers:
            _helper_cancel_late()
            _helper_cancel_second(first)
            _helper_cancel_third(other)
    return pipeline


def _helper_gpu_pipeline(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Pipeline:
    """Pipeline ``settle`` in a project at ``tmp_path``, in this order: gpu_first, which asks for
    a gpu; first, which asks for none; gpu_second, which asks for a gpu; late, which asks for
    none. No stage reads another's output."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with Pipeline("settle", root=tmp_path) as pipeline:
        _helper_gpu_first()
        _helper_cancel_first()
        _helper_gpu_second()
        _helper_cancel_late()
    return pipeline


def _helper_mapped_pipeline(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Pipeline:
    """Pipeline ``map`` in a project at ``tmp_path``: plan writes a directory of one YAML file for
    each key of plan.yaml, and cut is mapped over that directory's files."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    plan = tmp_path / "data" / "raw" / "plan.yaml"
    plan.parent.mkdir(parents=True)
    plan.write_text("a: 1\n")
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with Pipeline("map", root=tmp_path) as pipeline:
        planned = _helper_plan_files(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut_file(pipeline.map(planned))
    return pipeline


def _helper_output_path(
    tmp_path: pathlib.Path, pipeline: Pipeline, stage_name: str
) -> pathlib.Path:
    """Where ``stage_name``'s one output is in the project at ``tmp_path``."""
    store = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )
    (out,) = pipeline.get_stage(stage_name)["outs"]
    return store.resolve_display_path(out)


def _helper_current_lock(tmp_path: pathlib.Path, pipeline: Pipeline, stage_name: str) -> None:
    """Write ``stage_name``'s output and the lock a run that wrote it leaves: its fingerprint and
    params, the hash of each dependency as it is on disk, and the output's hash."""
    stage_info = pipeline.get_stage(stage_name)
    store = store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )
    (out,) = stage_info["outs"]
    output_path = store.resolve_display_path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"{stage_name} output")
    state_dir = stage_info["state_dir"] or tmp_path / ".pivot"
    lock.get_stages_dir(state_dir).mkdir(parents=True, exist_ok=True)
    with state_mod.StateDB(state_dir) as state_db:
        lock.StageLock(stage_name, lock.get_stages_dir(state_dir)).write(
            LockData(
                code_manifest=pipeline.ensure_fingerprint(stage_name),
                params=parameters.get_effective_params(
                    stage_info["params"], stage_name, parameters.ParamsOverrides()
                ),
                dep_hashes={
                    dep.identity: store.hash_artifact(dep, state_db, published=None, view=disk.DISK)
                    for dep in stage_info["deps"].values()
                },
                output_hashes={
                    out.identity: stage_files.hash_output(
                        output_path,
                        state_db,
                        published=cache.Published(store.cache_dir),
                        view=disk.DISK,
                    )[0]
                },
            )
        )


def _helper_out_key(pipeline: Pipeline, stage_name: str) -> str:
    """The artifact lock key of ``stage_name``'s one output."""
    (out,) = pipeline.get_stage(stage_name)["outs"]
    return types.identity_key(out.identity)


def _helper_take_write(tmp_path: pathlib.Path, key: str) -> artifact_lock.LockHandle:
    """WRITE on artifact ``key`` in the project at ``tmp_path``, as a stage that writes it holds."""
    service = artifact_lock.LocalFlockLockService(tmp_path / ".pivot" / "locks")
    return service.acquire_many(
        [artifact_lock.LockRequest(key=key, mode=artifact_lock.LockMode.WRITE)]
    )


def _helper_write_free(tmp_path: pathlib.Path, key: str) -> bool:
    """Whether WRITE on artifact ``key`` can be taken at once, without waiting: no artifact lock
    on it is held. It opens the lock file ``artifact_lock.LocalFlockLockService`` uses for the
    key, and closing it gives back what it took."""
    path = tmp_path / ".pivot" / "locks" / hashlib.sha256(key.encode()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def _helper_decision(
    stage_name: str, outcome: types.DecisionOutcome, reason: str, run_key: str | None
) -> skip.Decision:
    """A decision of ``stage_name`` that read nothing, as ``skip.decide`` builds it."""
    return helpers.decision_of(
        types.StageExplanation(
            stage_name=stage_name,
            will_run=outcome in ("run", "cannot_run", "waits"),
            is_forced=False,
            reason=reason,
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=[],
            outcome=outcome,
            run_key=run_key,
            waits_on=[],
        )
    )


# The code a stand-in settle says its stage's decision compared
_HELPER_CODE = stage_code.StageCode(
    manifest={},
    effective={},
    sources_token="",
    sources=None,
    declared_code_files=(),
    unsafe_fingerprint=False,
    read_submodules=(),
)


# The line of a library warning a settle's row read logged (``settle.settle_stage``'s
# ``remote_logs``), and the line naming that read's miss (``settle.Settled.remote_miss``)
_HELPER_ROW_WARNING = "WARNING: Refreshing temporary credentials failed during advisory refresh"
_HELPER_ROW_MISS = "late: remote run cache miss at origin: the remote holds no row at the key"


def _helper_settled_run(
    stage_name: str, held: artifact_lock.LockHandle | None = None
) -> settle.Settled:
    """A settle that sends ``stage_name`` to run, holding ``held`` (by default nothing) for it."""
    return settle.Settled(
        decision=_helper_decision(stage_name, "run", "No previous run", _HELPER_RUN_KEY),
        result=None,
        held=artifact_lock.LockHandle([]) if held is None else held,
        remote_miss=None,
        remote_unreachable=False,
        file_hash_entries=[],
        code=_HELPER_CODE,
        produced=None,
    )


def _helper_settled_cached(
    stage_name: str, deferred_writes: types.DeferredWrites | None = None
) -> settle.Settled:
    """A settle that caches ``stage_name`` on its matching lock, with ``deferred_writes``."""
    result = types.StageResult(
        status=StageStatus.CACHED,
        reason="unchanged",
        outcome="skip",
        run_key=_HELPER_RUN_KEY,
        input_hash=run_history.local_run_cache_key(_HELPER_RUN_KEY),
        output_lines=[],
    )
    if deferred_writes is not None:
        result["deferred_writes"] = deferred_writes
    return settle.Settled(
        decision=_helper_decision(stage_name, "skip", "unchanged", _HELPER_RUN_KEY),
        result=result,
        held=None,
        remote_miss=None,
        remote_unreachable=False,
        file_hash_entries=[],
        code=_HELPER_CODE,
        produced=None,
    )


def _helper_settled_failed(stage_name: str, reason: str) -> settle.Settled:
    """A settle that fails ``stage_name``, which cannot run, with ``reason``."""
    return settle.Settled(
        decision=_helper_decision(stage_name, "cannot_run", reason, None),
        result=types.StageResult(
            status=StageStatus.FAILED,
            reason=reason,
            outcome="cannot_run",
            run_key=None,
            input_hash=None,
            output_lines=[],
        ),
        held=None,
        remote_miss=None,
        remote_unreachable=False,
        file_hash_entries=[],
        code=_HELPER_CODE,
        produced=None,
    )


def _helper_row_writes(stage_name: str) -> types.DeferredWrites:
    """The deferred writes of a cached stage that files a run-cache row of ``stage_name``."""
    return types.DeferredWrites(
        run_cache_input_hash=run_history.local_run_cache_key(_HELPER_RUN_KEY),
        run_cache_entry=run_history.RunCacheEntry(
            run_id="settled",
            output_hashes=[
                run_history.OutputHashEntry(path=stage_name, hash="feedfacefeedface", isexec=False)
            ],
        ),
    )


def _helper_row_filed(tmp_path: pathlib.Path, stage_name: str) -> bool:
    """Whether the run cache holds the row ``_helper_row_writes`` files for ``stage_name``."""
    with state_mod.StateDB(tmp_path / ".pivot", readonly=True) as state_db:
        found = state_db.lookup_run_cache(
            stage_name, run_history.local_run_cache_key(_HELPER_RUN_KEY)
        )
    return found is not None


def _helper_together(
    barrier: threading.Barrier, settled: Callable[[], settle.Settled]
) -> Callable[[], settle.Settled]:
    """A settle that returns what ``settled`` gives once every settle of ``barrier`` reached it."""

    def _settle() -> settle.Settled:
        barrier.wait()
        return settled()

    return _settle


def _helper_held_until(
    entered: threading.Event, release: threading.Event, settled: Callable[[], settle.Settled]
) -> Callable[[], settle.Settled]:
    """A settle that sets ``entered``, waits for ``release``, then returns what ``settled``
    gives."""

    def _settle() -> settle.Settled:
        entered.set()
        assert release.wait(10), "the test let the settle return"
        return settled()

    return _settle


@final
class _HelperSettles:
    """Stands for ``settle.settle_stage``: each stage's settle is the function the test gives
    for it, run on the settle's thread, after its row reads logged the lines ``logged`` gives
    for it and, where it is in ``locked``, it told that an artifact lock is not free, and each
    call is recorded."""

    def __init__(
        self,
        settles: dict[str, Callable[[], settle.Settled]],
        logged: dict[str, list[str]] | None = None,
        locked: Collection[str] = (),
    ) -> None:
        self.settles = settles
        self.logged = {} if logged is None else logged
        self.locked = locked
        self.calls = list[str]()
        self._lock = threading.Lock()

    def __call__(
        self,
        stage_name: str,
        request: settle.SettleRequest,
        cache_dir: pathlib.Path,
        *,
        remote: run_cache.RemoteRef | None,
        remote_unreachable: threading.Event,
        producers: decision_inputs.Producers | None = None,
        on_lock_status: artifact_lock.StatusCallback | None = None,
        remote_logs: list[str] | None = None,
        read_dbs: decision_inputs.StateDBs | None = None,
        stop: threading.Event | None = None,
        asker: undeclared.Asker | None = None,
    ) -> settle.Settled:
        with self._lock:
            self.calls.append(stage_name)
        if remote_logs is not None:
            remote_logs.extend(self.logged.get(stage_name, []))
        if stage_name in self.locked and on_lock_status is not None:
            on_lock_status(stage_name, artifact_lock.LockMode.WRITE, 0.0)
        settled = self.settles[stage_name]()
        return settled


@final
class _HelperReturnedSettles:
    """Stands for ``settle.settle_stage``: every stage settles as ``real`` settles it, and each
    stage whose settle returned its decision is recorded."""

    def __init__(self, real: Callable[..., settle.Settled]) -> None:
        self.real = real
        self.decided = list[str]()

    def __call__(self, stage_name: str, *args: object, **kwargs: object) -> settle.Settled:
        settled = self.real(stage_name, *args, **kwargs)
        self.decided.append(stage_name)
        return settled


@final
class _HelperHeldSettle:
    """Stands for ``settle.settle_stage``: ``held``'s settle sets ``entered`` and waits for
    ``release``; then every stage settles as ``real`` settles it."""

    def __init__(
        self,
        real: Callable[..., settle.Settled],
        held: str,
        entered: threading.Event,
        release: threading.Event,
    ) -> None:
        self.real = real
        self.held = held
        self.entered = entered
        self.release = release

    def __call__(
        self,
        stage_name: str,
        request: settle.SettleRequest,
        cache_dir: pathlib.Path,
        *,
        remote: run_cache.RemoteRef | None,
        remote_unreachable: threading.Event,
        producers: decision_inputs.Producers | None = None,
        on_lock_status: artifact_lock.StatusCallback | None = None,
        remote_logs: list[str] | None = None,
        read_dbs: decision_inputs.StateDBs | None = None,
        stop: threading.Event | None = None,
        asker: undeclared.Asker | None = None,
    ) -> settle.Settled:
        if stage_name == self.held:
            self.entered.set()
            assert self.release.wait(10), "the test let the settle go on"
        return self.real(
            stage_name,
            request,
            cache_dir,
            remote=remote,
            remote_unreachable=remote_unreachable,
            producers=producers,
            on_lock_status=on_lock_status,
            remote_logs=remote_logs,
            read_dbs=read_dbs,
            stop=stop,
            asker=asker,
        )


@final
class _HelperHeldHash:
    """Stands for ``decision_inputs.Observer.dependency_hashes``: once ``armed`` is set, its
    first call sets ``walking`` and waits for ``release``; every call hashes as ``real``
    hashes."""

    def __init__(self, real: Callable[..., explain_mod.DependencyHashes]) -> None:
        self.real = real
        self.armed = threading.Event()
        self.walking = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self._held = False

    def __get__(
        self, observer: decision_inputs.Observer, owner: type | None = None
    ) -> Callable[..., explain_mod.DependencyHashes]:
        return functools.partial(self.hash, observer)

    def hash(
        self,
        observer: decision_inputs.Observer,
        stage: skip.DecisionStage,
        lock_data: LockData | None,
        *,
        waiting: bool,
    ) -> explain_mod.DependencyHashes:
        with self._lock:
            hold = self.armed.is_set() and not self._held
            self._held = self._held or hold
        if hold:
            self.walking.set()
            assert self.release.wait(30), "the test let the hash go on"
        return self.real(observer, stage, lock_data, waiting=waiting)


@final
class _HelperUnpolledAnyio:
    """Stands for ``anyio`` in ``pivot.engine.engine``: the main loop's poll for settle progress
    (``Engine._wait_for_progress`` with no future in flight, ``engine._PROGRESS_POLL_S``) has no
    deadline, so only a settle task's notification (``Engine._notify_progress``) ends that wait.
    Every other name is anyio's own."""

    def move_on_after(self, delay: float | None, *, shield: bool = False) -> anyio.CancelScope:
        polled = delay == engine_mod._PROGRESS_POLL_S
        return anyio.move_on_after(None if polled else delay, shield=shield)

    def __getattr__(self, name: str) -> object:
        return getattr(anyio, name)


@final
class _HelperRefusal:
    """Stands for ``admission.refuse_hidden_dependencies``: each call is counted and refused."""

    def __init__(self) -> None:
        self.raised = list[exceptions.HiddenDependencyError]()
        self.refused = threading.Event()
        self._lock = threading.Lock()

    def __call__(
        self,
        root: pathlib.Path | None,
        loader_modules: Collection[str],
        children: Mapping[str, admission.ChildModules],
        foresee: lock.ForeseenStores | None,
    ) -> None:
        error = exceptions.HiddenDependencyError(_HELPER_HIDDEN)
        with self._lock:
            self.raised.append(error)
        self.refused.set()
        raise error


@final
class _HelperRunPool:
    """Stands for ``WorkerPool``: ``start`` counts each start and awaits ``on_start``; a
    submission puts the stage's ``lines`` on the output queue and returns the future
    ``futures`` gives for the stage, or one done with a RAN result. With ``broken``, which a test
    may also set while the run goes on, each submission raises a RuntimeError of that text
    instead, as one to a broken pool does."""

    def __init__(
        self,
        *,
        futures: dict[str, concurrent.futures.Future[types.StageResult]] | None = None,
        lines: dict[str, list[str]] | None = None,
        on_start: Callable[[], Awaitable[object]] | None = None,
        broken: str | None = None,
    ) -> None:
        self.in_run = False
        self.starts = 0
        self.submitted = list[str]()
        self._futures = futures or {}
        self._lines = lines or {}
        self._on_start = on_start
        self.broken = broken
        self._queue = _HelperOutputQueue()
        self._shutdown = threading.Event()

    async def start(
        self,
        *,
        max_workers: int,
        loader_modules: Collection[str],
        idle_timeout_s: float | None = None,
    ) -> None:
        self.starts += 1
        if self._on_start is not None:
            await self._on_start()
        self.in_run = True

    def output_queue(self) -> _HelperOutputQueue:
        if not self.in_run:
            raise RuntimeError("WorkerPool not started")
        return self._queue

    def shutdown_event(self) -> threading.Event:
        if not self.in_run:
            raise RuntimeError("WorkerPool not started")
        return self._shutdown

    def submit(
        self,
        fn: Callable[..., types.StageResult],
        stage_name: str,
        info: worker.WorkerStageInfo,
        cache_dir: pathlib.Path,
        output_queue: queue.Queue[types.OutputMessage | None],
        *,
        prestart_target: int,
    ) -> concurrent.futures.Future[types.StageResult]:
        self.submitted.append(stage_name)
        if self.broken is not None:
            raise RuntimeError(self.broken)
        for line in self._lines.get(stage_name, []):
            output_queue.put(
                types.LogMessage(
                    kind=types.OutputMessageKind.LOG, stage=stage_name, line=line, is_stderr=False
                )
            )
        if stage_name in self._futures:
            return self._futures[stage_name]
        future = concurrent.futures.Future[types.StageResult]()
        future.set_result(_helper_ran())
        return future

    def keep_consumers_warm(self, stage_name: str, count: int) -> None:
        pass

    def release_consumers(self, stage_name: str) -> None:
        pass

    def run_due_keepalives(self) -> None:
        pass

    def record_user_code_files(self, paths: list[str]) -> None:
        pass

    def mark_workers_unverified(self) -> None:
        pass

    def stop_accepting(self) -> None:
        pass

    def end_run(self) -> None:
        self.in_run = False

    def shutdown(self) -> None:
        self.in_run = False

    def hard_cancel(self) -> None:
        self.in_run = False


def _helper_ran() -> types.StageResult:
    """What a worker that ran its stage returns."""
    return types.StageResult(
        status=StageStatus.RAN, reason="worker completed", input_hash=None, output_lines=[]
    )


@final
class _HelperEvents:
    """The events an engine emits during a test, and a wait for a state of them."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.events = list[OutputEvent]()
        self._changed = anyio.Event()

    async def capture(self, hold: Callable[[OutputEvent], Awaitable[None]] | None = None) -> None:
        """Take each event the engine sends, and after each one await ``hold``, if given, before
        taking the next: with an output stream that buffers nothing, the engine's next send waits
        for it."""
        receive = self.engine._output_recv
        assert receive is not None, "the engine owns its output receiver"
        async for event in receive:
            self.events.append(event)
            changed, self._changed = self._changed, anyio.Event()
            changed.set()
            if hold is not None:
                await hold(event)

    async def close(self) -> None:
        send = self.engine._output_send
        assert send is not None, "the engine owns its output stream"
        await send.aclose()

    async def wait_for(self, seen: Callable[[], bool]) -> None:
        while True:
            changed = self._changed
            if seen():
                return
            await changed.wait()

    def completed(self) -> list[tuple[str, types.CompletionType]]:
        """Each ``stage_completed`` event's stage and status, in order."""
        return [
            (event["stage"], event["status"])
            for event in self.events
            if event["type"] == "stage_completed"
        ]

    def reasons(self) -> dict[str, str]:
        """Each ``stage_completed`` event's reason, by stage."""
        return {
            event["stage"]: event["reason"]
            for event in self.events
            if event["type"] == "stage_completed"
        }

    def entered(self, stage_name: str, state: StageExecutionState) -> bool:
        return any(
            event["type"] == "stage_state_changed"
            and event["stage"] == stage_name
            and event["state"] == state
            for event in self.events
        )

    def started(self, stage_name: str) -> bool:
        return any(
            event["type"] == "stage_started" and event["stage"] == stage_name
            for event in self.events
        )

    def lifecycle(self, stage_name: str) -> list[str]:
        """The type of each ``stage_started`` and ``stage_completed`` event of ``stage_name``, in
        order."""
        return [
            event["type"]
            for event in self.events
            if (event["type"] == "stage_started" or event["type"] == "stage_completed")
            and event["stage"] == stage_name
        ]


async def _helper_orchestrate(
    engine: Engine,
    tmp_path: pathlib.Path,
    *,
    on_error: OnError = OnError.KEEP_GOING,
    max_workers: int = 2,
    resource_capacity: dict[str, int] | None = None,
    no_commit: bool = False,
    remote: run_cache.RemoteRef | None = None,
) -> dict[str, executor_core.ExecutionSummary]:
    """A run of every stage of the engine's pipeline, committing unless ``no_commit``, whose
    settles read their rows on ``remote`` (None: none)."""
    return await engine._orchestrate_execution(
        stages=None,
        force=False,
        single_stage=False,
        parallel=True,
        max_workers=max_workers,
        resource_capacity={} if resource_capacity is None else resource_capacity,
        no_commit=no_commit,
        on_error=on_error,
        cache_dir=tmp_path / ".pivot" / "cache",
        remote_run_cache=remote,
    )


def _helper_statuses(
    results: dict[str, executor_core.ExecutionSummary],
) -> dict[str, tuple[StageStatus, str]]:
    return {name: (result["status"], result["reason"]) for name, result in results.items()}


def _helper_resources_free(engine: Engine) -> bool:
    """Whether the run's scheduler holds no resource for any stage."""
    return all(count == 0 for count in engine._scheduler._resource_counts.values())


async def _helper_settled(engine: Engine, settling: set[str]) -> None:
    """Wait until the stages still settling are ``settling``."""
    while engine._settling != settling:
        await anyio.lowlevel.checkpoint()


@pytest.mark.anyio
async def test_a_cached_chain_settles_every_stage_without_a_worker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A chain whose every lock matches, each output on disk: each stage is settled in the
    coordinator once its producer is cached, and cached there; no worker pool is made."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, chain=True)
    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD]
    for stage_name in names:
        _helper_current_lock(tmp_path, pipeline, stage_name)
    settles = mocker.spy(settle, "settle_stage")

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                await events.close()
        pool = engine._worker_pool

    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.CACHED, "unchanged"))
    assert sorted(events.completed()) == sorted((name, StageStatus.CACHED) for name in names)
    assert sorted(call.args[0] for call in settles.call_args_list) == sorted(names)
    assert pool is None, "a cached chain made a worker pool"


@pytest.mark.anyio
async def test_a_runs_settles_read_their_mfa_prompts_off_the_runs_loop_under_the_runs_stop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A run on the main thread's loop settles each stage on a thread of its own, where a
    credential prompt that thread's requests ask (``prompts.Asker``, as a remote's asker asks
    it) reads on a prompt thread of its own, neither the loop's nor the settle's
    (``prompts.on_the_main_loop``), here with no terminal through ``getpass``, under the stop
    the run gives its settles, which is set as the run ends. Every stage is cached, so no worker
    starts."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    names = [_HELPER_FIRST, _HELPER_OTHER]
    for stage_name in names:
        _helper_current_lock(tmp_path, pipeline, stage_name)
    asked_on = list[str]()

    def prompter(_prompt: str) -> str:
        asked_on.append(threading.current_thread().name)
        return "123456"

    pseudo_terminal.without_terminal(monkeypatch)
    monkeypatch.setattr(getpass, "getpass", prompter)
    routes = mocker.spy(prompts, "on_the_main_loop")
    real = settle.settle_stage
    stops = list[object]()

    def asking(stage_name: str, *args: Any, **kwargs: Any) -> settle.Settled:
        stops.append(kwargs["stop"])
        show = prompts.where_shown()
        if show is not None:
            prompts.Asker(show).ask("MFA code: ")
        return real(stage_name, *args, **kwargs)

    monkeypatch.setattr(settle, "settle_stage", asking)

    async with Engine(pipeline=pipeline) as engine:
        with anyio.fail_after(30):
            results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)

    (stop,) = set(stops)
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.CACHED, "unchanged"))
    assert asked_on == ["pivot-credential-prompt", "pivot-credential-prompt"], (
        "a settle's MFA prompt read on the run's loop or on the settle's thread"
    )
    assert [call.args for call in routes.call_args_list] == [(stop,), (stop,)], (
        "a settle's prompts showed under another stop than the one its settle was given"
    )
    assert isinstance(stop, threading.Event) and stop.is_set(), "the run did not set that stop"


@pytest.mark.anyio
async def test_a_settles_held_mfa_prompt_holds_back_no_other_stages_completion(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, terminal: pseudo_terminal.Terminal
) -> None:
    """first's settle asks an MFA code (``prompts.Asker`` under ``prompts.on_the_main_loop``, as
    a remote's row read asks it) at a pseudo-terminal that stands for ``/dev/tty``. other asks
    no code and settles only once that prompt shows; the prompt's user types the code only once
    the run reported other's completion, or after 5 s. The run reports other's completion while
    first's prompt reads, and the code then lets first settle, its completion reported after
    other's. Every stage is cached, so no worker starts. The prompt's wait for its answer is
    bounded (``pseudo_terminal.answers_bounded``), so a code that never reaches it fails the row."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pseudo_terminal.answers_bounded(monkeypatch)
    names = [_HELPER_FIRST, _HELPER_OTHER]
    for stage_name in names:
        _helper_current_lock(tmp_path, pipeline, stage_name)
    real = settle.settle_stage
    codes = list[str]()
    shown = threading.Event()

    def asking(stage_name: str, *args: Any, **kwargs: Any) -> settle.Settled:
        if stage_name == _HELPER_FIRST:
            show = prompts.where_shown()
            assert show is not None, "a run's settle on the main loop has no prompt route"
            asker = prompts.Asker(show)
            try:
                codes.append(asker.ask("MFA code: "))
            finally:
                asker.end()
        else:
            shown.wait(5)
        return real(stage_name, *args, **kwargs)

    monkeypatch.setattr(settle, "settle_stage", asking)
    at_code = list[list[tuple[str, types.CompletionType]]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        def types_the_code_once_other_completed() -> None:
            terminal.until(b"MFA code: ")
            shown.set()
            waited = time.monotonic() + 5
            while (_HELPER_OTHER, StageStatus.CACHED) not in events.completed() and (
                time.monotonic() < waited
            ):
                time.sleep(0.01)
            at_code.append(events.completed())
            terminal.type(b"123456\n")

        user = threading.Thread(target=types_the_code_once_other_completed, daemon=True)
        user.start()
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                await events.close()
        user.join(10)
    echo = terminal.echo()

    assert at_code == [[(_HELPER_OTHER, StageStatus.CACHED)]], (
        "the run reported other's completion only once first's MFA prompt had its code"
    )
    assert (codes, echo) == (["123456"], "echo on")
    assert events.completed() == [
        (_HELPER_OTHER, StageStatus.CACHED),
        (_HELPER_FIRST, StageStatus.CACHED),
    ]
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.CACHED, "unchanged"))


@pytest.mark.anyio
async def test_one_ctrl_c_at_a_settles_mfa_prompt_ends_it_with_echo_restored_and_stops_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, terminal: pseudo_terminal.Terminal
) -> None:
    """first's settle asks an MFA code (``prompts.Asker`` under the route the engine enters,
    ``prompts.on_the_main_loop``) at a pseudo-terminal that stands for ``/dev/tty``, and its user
    presses Ctrl-C once, a SIGINT to the main thread, after the run reported other's completion.
    The prompt ends with the terminal echoing again; the run's stop is set before first's answer
    fails, so first's read ends as a row read that the stop ends (``exceptions.RunStopped``) and
    first ends cancelled; the program's own SIGINT handler takes the Ctrl-C once and stands
    again after the run. Every stage's lock matches, so no worker starts, which the row checks
    first. The prompt's wait for its answer is bounded (``pseudo_terminal.answers_bounded``), so
    a Ctrl-C that never ends it fails the row."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pseudo_terminal.answers_bounded(monkeypatch)
    names = [_HELPER_FIRST, _HELPER_OTHER]
    for stage_name in names:
        _helper_current_lock(tmp_path, pipeline, stage_name)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    real = settle.settle_stage
    stopped_at_failure, taken, at_ctrl_c = list[bool](), list[int](), list[str]()

    def asking(stage_name: str, *args: Any, **kwargs: Any) -> settle.Settled:
        if stage_name == _HELPER_FIRST:
            show = prompts.where_shown()
            assert show is not None, "a run's settle on the main loop has no prompt route"
            asker = prompts.Asker(show)
            try:
                asker.ask("MFA code: ")
            except EOFError:
                stopped_at_failure.append(kwargs["stop"].is_set())
                # As a row read whose request the run's stop ended (`run_cache.fetch_row`)
                raise exceptions.RunStopped from None
            finally:
                asker.end()
        return real(stage_name, *args, **kwargs)

    def program(signum: int, _frame: object) -> None:
        taken.append(signum)

    monkeypatch.setattr(settle, "settle_stage", asking)
    main = threading.get_ident()
    before = signal.signal(signal.SIGINT, program)
    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)

            def presses_ctrl_c_once_other_completed() -> None:
                terminal.until(b"MFA code: ")
                waited = time.monotonic() + 5
                while (_HELPER_OTHER, StageStatus.CACHED) not in events.completed() and (
                    time.monotonic() < waited
                ):
                    time.sleep(0.01)
                at_ctrl_c.append(terminal.echo())
                signal.pthread_kill(main, signal.SIGINT)
                pressed = time.monotonic()
                while terminal.echo() == "echo off" and time.monotonic() - pressed < 5:
                    time.sleep(0.01)
                at_ctrl_c.append(terminal.echo())
                if at_ctrl_c[-1] == "echo off":
                    terminal.type(b"123456\n")

            user = threading.Thread(target=presses_ctrl_c_once_other_completed, daemon=True)
            user.start()
            results = dict[str, executor_core.ExecutionSummary]()
            with anyio.fail_after(30):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                    await events.close()
            user.join(10)
        after = signal.getsignal(signal.SIGINT)
    finally:
        signal.signal(signal.SIGINT, before)

    assert (pool.starts, pool.submitted) == (0, []), "a worker started"
    assert _helper_statuses(results) == {
        _HELPER_FIRST: (StageStatus.CANCELLED, "cancelled"),
        _HELPER_OTHER: (StageStatus.CACHED, "unchanged"),
    }
    assert at_ctrl_c == ["echo off", "echo on"], "the prompt went on reading after the Ctrl-C"
    assert (stopped_at_failure, taken, after) == ([True], [signal.SIGINT], program)
    assert terminal.opened_on == ["pivot-credential-prompt"]


def _helper_pivots_filter(_monkeypatch: pytest.MonkeyPatch) -> None:
    """aiobotocore's credentials logger as Pivot sets it up, with its filter (``s3_loop._kept``)."""


def _helper_no_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """aiobotocore's credentials logger without Pivot's filter, so its record of a refresh that a
    prompt's Ctrl-C ended reaches the root logger."""
    monkeypatch.setattr(logging.getLogger("aiobotocore.credentials"), "filters", [])


def _helper_ignored_signal(_signum: int, _frame: object) -> None:
    """The program's own SIGINT handler, which does nothing."""


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("filtered", "shown"),
    [
        pytest.param(_helper_pivots_filter, [], id="pivots-filter"),
        pytest.param(
            _helper_no_filter,
            ["WARNING: Refreshing temporary credentials failed during mandatory refresh period."],
            id="filter-taken-out",
        ),
    ],
)
async def test_one_ctrl_c_at_a_settle_reads_mfa_prompt_gives_its_stage_no_line_of_the_refresh(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    moto_services: Mapping[str, str],
    terminal: pseudo_terminal.Terminal,
    filtered: Callable[[pytest.MonkeyPatch], None],
    shown: list[str],
) -> None:
    """first's settle reads its row on the run's S3 remote through a profile that assumes its
    role with an MFA code, so aiobotocore's refresh of its credentials asks the code at the
    run's prompt (``prompts.on_the_main_loop``), at a pseudo-terminal that stands for
    ``/dev/tty``; other's lock matches, so it reads no row. Its user presses Ctrl-C once, a
    SIGINT to the main thread, while the prompt reads: the prompt ends with echo back on and the
    run stops, so first ends cancelled and no worker starts, which the row checks first.
    aiobotocore logs that the mandatory refresh failed, with the prompt's
    ``prompts.StoppedError``: Pivot's filter on its logger drops that record
    (``s3_loop._kept``), so first shows no line in the run's ``log_line`` events, which
    ``--show-output`` prints; with the filter taken out, the record gives first its line."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pseudo_terminal.answers_bounded(monkeypatch)
    _helper_current_lock(tmp_path, pipeline, _HELPER_OTHER)
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    remote = moto_remote.s3(moto_services, monkeypatch)
    filtered(monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    before = signal.signal(signal.SIGINT, _helper_ignored_signal)
    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)
            terminal.user_at(moto_remote.MFA_PROMPT, 1)
            results = dict[str, executor_core.ExecutionSummary]()
            with anyio.fail_after(30):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    results = await _helper_orchestrate(
                        engine,
                        tmp_path,
                        on_error=OnError.FAIL,
                        remote=run_cache.RemoteRef("origin", remote.url),
                    )
                    await events.close()
    finally:
        signal.signal(signal.SIGINT, before)

    assert (pool.starts, pool.submitted) == (0, []), "a worker started"
    assert _helper_statuses(results) == {
        _HELPER_FIRST: (StageStatus.CANCELLED, "cancelled"),
        _HELPER_OTHER: (StageStatus.CACHED, "unchanged"),
    }
    assert (terminal.at_ctrl_c(), terminal.opened_on) == (
        ["echo off", "echo on"],
        ["pivot-credential-prompt"],
    ), "the Ctrl-C did not end the prompt while it read"
    assert [
        (event["stage"], event["line"].splitlines()[0])
        for event in events.events
        if event["type"] == "log_line"
    ] == [(_HELPER_FIRST, line) for line in shown]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "ended"),
    [
        pytest.param(RuntimeError("the read broke"), StageStatus.FAILED, id="error"),
        pytest.param(exceptions.RunStopped(), StageStatus.CANCELLED, id="stopped"),
    ],
)
async def test_a_row_read_that_raises_after_a_library_warning_shows_its_line_under_its_stage(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    moto_services: Mapping[str, str],
    error: BaseException,
    ended: StageStatus,
) -> None:
    """Each stage's settle reads its row on the run's S3 remote, whose request, in the S3
    client, logs a library's warning and then raises: an error, which fails the stage, or the
    run's stop (``exceptions.RunStopped``), which ends it cancelled. Both requests raise the same
    exception object, and each settle's end reaches the engine only once both settles ended.
    Each stage, started in its turn, shows its own read's line once, as a stage's worker that
    logged it before failing did."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    remote = moto_remote.s3(
        moto_services, monkeypatch, lambda: aiobotocore.credentials.AioCredentials("a", "b")
    )
    names = [_HELPER_FIRST, _HELPER_OTHER]
    real = settle.settle_stage
    ended_settles = {name: threading.Event() for name in names}

    def settling(stage_name: str, *args: Any, **kwargs: Any) -> settle.Settled:
        try:
            return real(stage_name, *args, **kwargs)
        finally:
            ended_settles[stage_name].set()
            assert all(event.wait(10) for event in ended_settles.values()), "a settle never ended"

    async def requesting(_client: object, _operation: str, params: Mapping[str, object]) -> object:
        # The row's key: <prefix>ac/<stage name>/<run key>.json
        stage_name = str(params["Key"]).partition("/ac/")[2].rpartition("/")[0]
        logging.getLogger("botocore.credentials").warning("%s's read warned", stage_name)
        raise error

    monkeypatch.setattr(aiobotocore.client.AioBaseClient, "_make_api_call", requesting)
    monkeypatch.setattr(settle, "settle_stage", settling)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(
                    engine,
                    tmp_path,
                    no_commit=True,
                    remote=run_cache.RemoteRef("origin", remote.url),
                )
                await events.close()

    assert sorted(
        (event["stage"], event["line"]) for event in events.events if event["type"] == "log_line"
    ) == [(name, f"WARNING: {name}'s read warned") for name in sorted(names)]
    assert {name: results[name]["status"] for name in names} == dict.fromkeys(names, ended)


@pytest.mark.anyio
async def test_a_stage_waiting_for_a_lock_holds_up_no_other_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process holds WRITE on first's output, so first's settle waits for its artifact
    locks. other, ready beside it, settles and runs meanwhile; once the lock is let go, first
    settles and runs too."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    holder = _helper_take_write(tmp_path, _helper_out_key(pipeline, _HELPER_FIRST))
    seen = list[list[tuple[str, types.CompletionType]]]()

    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)

            async def _release_once_other_ran() -> None:
                try:
                    await events.wait_for(
                        lambda: (_HELPER_OTHER, StageStatus.RAN) in events.completed()
                        and events.entered(_HELPER_FIRST, StageExecutionState.WAITING_ON_LOCK)
                    )
                    seen.append(events.completed())
                finally:
                    holder.release()

            results = dict[str, executor_core.ExecutionSummary]()
            with anyio.fail_after(30):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_release_once_other_ran)
                    results = await _helper_orchestrate(engine, tmp_path)
                    await events.close()
    finally:
        holder.release()

    assert seen == [[(_HELPER_OTHER, StageStatus.RAN)]], "first had a result while it waited"
    assert {name: result["status"] for name, result in results.items()} == {
        _HELPER_FIRST: StageStatus.RAN,
        _HELPER_OTHER: StageStatus.RAN,
    }
    assert pool.submitted == [_HELPER_OTHER, _HELPER_FIRST]


async def _helper_cancel_the_task(_engine: Engine, run: anyio.CancelScope) -> None:
    """Cancel the run's task, as a stop of a session or Ctrl-C does."""
    run.cancel()


async def _helper_request_a_cancel(engine: Engine, _run: anyio.CancelScope) -> None:
    """Cancel the run as a `cancel` request does."""
    await engine._handle_cancel_requested()


def _helper_noted(noted: threading.Event, call: Callable[[], object]) -> None:
    """Set ``noted``, then make ``call``: one who finds ``noted`` unset knows ``call`` has not
    begun, as a test that asks whether a lock was let go yet."""
    noted.set()
    call()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cancel",
    [
        pytest.param(_helper_cancel_the_task, id="task-cancelled"),
        pytest.param(_helper_request_a_cancel, id="cancel-requested"),
    ],
)
async def test_a_run_cancelled_while_a_settle_waits_for_its_lock_stops_at_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: Callable[[Engine, anyio.CancelScope], Awaitable[None]],
) -> None:
    """Another process holds WRITE on first's output for 30 s, so first's settle waits for its
    artifact locks while other runs. The run is cancelled then. Its settle stops waiting
    (``exceptions.RunStopped``), so the run ends while that process still holds the lock; first
    ends with no decision, cancelled where the run reports its stages, and no artifact lock on
    its output stays held."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    settles = _HelperReturnedSettles(settle.settle_stage)
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_key = _helper_out_key(pipeline, _HELPER_FIRST)
    holder = _helper_take_write(tmp_path, first_key)
    released = threading.Event()
    late_release = threading.Timer(30, functools.partial(_helper_noted, released, holder.release))
    late_release.daemon = True
    results = dict[str, executor_core.ExecutionSummary]()
    ended_while_held = list[bool]()
    try:
        late_release.start()
        async with Engine(pipeline=pipeline) as engine:
            engine._run_state = engine_mod._RunState.RUNNING
            events = _HelperEvents(engine)
            run = anyio.CancelScope()

            async def _cancel_once_first_waits() -> None:
                await events.wait_for(
                    lambda: (_HELPER_OTHER, StageStatus.RAN) in events.completed()
                    and events.entered(_HELPER_FIRST, StageExecutionState.WAITING_ON_LOCK)
                )
                await cancel(engine, run)

            with anyio.fail_after(60):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_cancel_once_first_waits)
                    with run:
                        results = await _helper_orchestrate(engine, tmp_path)
                    ended_while_held.append(not released.is_set())
                    await events.close()
            decided = set(settles.decided)
    finally:
        late_release.cancel()
        late_release.join()
        holder.release()

    assert ended_while_held == [True], "the run ended only once the lock was let go"
    assert _HELPER_FIRST not in decided, "first was decided after its run stopped"
    assert _HELPER_FIRST not in results or (
        _helper_statuses(results)[_HELPER_FIRST] == (StageStatus.CANCELLED, "cancelled")
        and "outcome" not in results[_HELPER_FIRST]
    ), results
    assert _helper_write_free(tmp_path, first_key), "an artifact lock on first's output is held"


def _helper_release_once(fingerprinting: threading.Lock, released: threading.Event) -> None:
    """Let ``fingerprinting`` go, unless ``released`` says it was let go already."""
    if not released.is_set():
        released.set()
        fingerprinting.release()


@final
class _HelperWatchedLock:
    """Stands for ``Engine.fingerprinting`` (``real``): ``waiting`` is set once ``waiters``
    threads have each tried to take it and found it held, as a settle's wait for it does."""

    def __init__(self, real: threading.Lock, waiters: int) -> None:
        self.real = real
        self.waiting = threading.Event()
        self._waiters = waiters
        self._found_held = set[int]()
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        taken = self.real.acquire(blocking, timeout)
        if not taken:
            with self._lock:
                self._found_held.add(threading.get_ident())
                if len(self._found_held) >= self._waiters:
                    self.waiting.set()
        return taken

    def release(self) -> None:
        self.real.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cancel",
    [
        pytest.param(_helper_cancel_the_task, id="task-cancelled"),
        pytest.param(_helper_request_a_cancel, id="cancel-requested"),
    ],
)
async def test_a_run_cancelled_while_a_settle_waits_to_fingerprint_stops_at_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: Callable[[Engine, anyio.CancelScope], Awaitable[None]],
) -> None:
    """Another thread of the session holds the engine's fingerprinting lock
    (``Engine.fingerprinting``) for 30 s, as an RPC ``explain`` or ``commit`` holds it while it
    fingerprints a stage, so the settles of first and other wait for it. The run is cancelled
    then. Its settles stop waiting (``exceptions.RunStopped``), so the run ends while the lock is
    still held, and first ends with no decision.
    In-process: a serve session awaits the explain thread on shutdown, so a process stopped by
    Ctrl-C ends only when that thread does, whether or not the settle's wait ends."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    settles = _HelperReturnedSettles(settle.settle_stage)
    monkeypatch.setattr(settle, "settle_stage", settles)
    results = dict[str, executor_core.ExecutionSummary]()
    ended_while_held = list[bool]()
    async with Engine(pipeline=pipeline) as engine:
        fingerprinting = engine.fingerprinting
        assert fingerprinting.acquire(blocking=False), "nothing fingerprints before the run"
        watched = _HelperWatchedLock(fingerprinting, waiters=2)
        monkeypatch.setattr(engine, "_fingerprinting", watched)
        released = threading.Event()
        late_release = threading.Timer(
            30, functools.partial(_helper_release_once, fingerprinting, released)
        )
        late_release.daemon = True
        try:
            late_release.start()
            engine._run_state = engine_mod._RunState.RUNNING
            events = _HelperEvents(engine)
            run = anyio.CancelScope()

            async def _cancel_once_both_wait() -> None:
                assert await anyio.to_thread.run_sync(watched.waiting.wait, 10), (
                    "the settles of first and other did not both wait for the lock"
                )
                await cancel(engine, run)

            with anyio.fail_after(60):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_cancel_once_both_wait)
                    with run:
                        results = await _helper_orchestrate(engine, tmp_path)
                    ended_while_held.append(not released.is_set())
                    await events.close()
            decided = set(settles.decided)
        finally:
            late_release.cancel()
            late_release.join()
            _helper_release_once(fingerprinting, released)

    assert ended_while_held == [True], "the run ended only once the lock was let go"
    assert _HELPER_FIRST not in decided, "first was decided after its run stopped"
    assert _HELPER_FIRST not in results or (
        _helper_statuses(results)[_HELPER_FIRST] == (StageStatus.CANCELLED, "cancelled")
        and "outcome" not in results[_HELPER_FIRST]
    ), results


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cancel",
    [
        pytest.param(_helper_cancel_the_task, id="task-cancelled"),
        pytest.param(_helper_request_a_cancel, id="cancel-requested"),
    ],
)
async def test_a_run_cancelled_while_an_expansion_waits_for_its_lock_stops_at_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: Callable[[Engine, anyio.CancelScope], Awaitable[None]],
) -> None:
    """A ``--no-commit`` run: plan ran, and cut, mapped over plan's directory, expands over the
    files plan left there, under READ on that directory. Another process holds WRITE on it for
    30 s, so the expansion waits. The run is cancelled then. The expansion stops waiting
    (``exceptions.RunStopped``), so the run ends while that process still holds the lock; cut adds
    no instance and ends cancelled where the run reports its stages, and no artifact lock on the
    directory stays held."""
    pipeline = _helper_mapped_pipeline(tmp_path, monkeypatch)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles({_HELPER_PLAN: functools.partial(_helper_settled_run, _HELPER_PLAN)}),
    )
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    plan_key = _helper_out_key(pipeline, _HELPER_PLAN)
    holder = _helper_take_write(tmp_path, plan_key)
    released = threading.Event()
    late_release = threading.Timer(30, functools.partial(_helper_noted, released, holder.release))
    late_release.daemon = True
    results = dict[str, executor_core.ExecutionSummary]()
    ended_while_held = list[bool]()
    try:
        late_release.start()
        async with Engine(pipeline=pipeline) as engine:
            engine._run_state = engine_mod._RunState.RUNNING
            events = _HelperEvents(engine)
            run = anyio.CancelScope()

            async def _cancel_once_cut_expands() -> None:
                await events.wait_for(
                    lambda: events.entered(_HELPER_CUT, StageExecutionState.PREPARING)
                )
                await cancel(engine, run)

            with anyio.fail_after(60):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_cancel_once_cut_expands)
                    with run:
                        results = await _helper_orchestrate(engine, tmp_path, no_commit=True)
                    ended_while_held.append(not released.is_set())
                    await events.close()
            instances = pipeline.instances_of(_HELPER_CUT)
    finally:
        late_release.cancel()
        late_release.join()
        holder.release()

    assert ended_while_held == [True], "the run ended only once the lock was let go"
    assert instances == [], "cut added instances after its run stopped"
    assert pool.submitted == [_HELPER_PLAN]
    assert _HELPER_CUT not in results or (
        _helper_statuses(results)[_HELPER_CUT] == (StageStatus.CANCELLED, "cancelled")
    ), results
    assert _helper_write_free(tmp_path, plan_key), "an artifact lock on plan's output is held"


@final
class _HelperNotedAcquire:
    """Stands for ``artifact_lock.LocalFlockLockService.acquire_many`` (``real``): ``reached`` is
    set once an acquisition asks for artifact ``key``, before it takes or waits for any lock;
    every acquisition goes on as ``real`` makes it."""

    def __init__(self, real: Callable[..., artifact_lock.LockHandle], key: str) -> None:
        self.real = real
        self.key = key
        self.reached = threading.Event()

    def __get__(
        self, service: artifact_lock.LocalFlockLockService, owner: type | None = None
    ) -> Callable[..., artifact_lock.LockHandle]:
        return functools.partial(self.acquire, service)

    def acquire(
        self,
        service: artifact_lock.LocalFlockLockService,
        requests: list[artifact_lock.LockRequest],
        *args: object,
        **kwargs: object,
    ) -> artifact_lock.LockHandle:
        if any(request["key"] == self.key for request in requests):
            self.reached.set()
        return self.real(service, requests, *args, **kwargs)


def _helper_instance_left(tmp_path: pathlib.Path, instance: str, instance_of: str) -> None:
    """Leave the lock and one-file output a run of ``instance`` wrote while it was an instance of
    mapped stage ``instance_of``, in the project at ``tmp_path``. Its output's artifact lock key
    is ``instance``."""
    identity = types.ArtifactIdentity(instance, None)
    path = f"data/{instance}.txt"
    output = tmp_path / path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("left\n")
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    stages_dir.mkdir(parents=True, exist_ok=True)
    lock.StageLock(instance, stages_dir).write(
        LockData(
            code_manifest={},
            params={},
            dep_hashes={},
            output_hashes={identity: types.FileHash(hash="feedfacefeedface", isexec=False)},
            output_paths={identity: path},
            instance_of=instance_of,
        )
    )


def _helper_plan_lock(tmp_path: pathlib.Path, pipeline: Pipeline, files: list[str]) -> None:
    """Write plan's lock, as a run that wrote its directory with ``files`` leaves it, with the
    directory's listing beside it."""
    (out,) = pipeline.get_stage(_HELPER_PLAN)["outs"]
    members = listing.DirListing(
        files=[
            types.DirManifestEntry(relpath=name, hash="1111111111111111", size=1, isexec=False)
            for name in files
        ],
        empty_dirs=[],
    )
    data = listing.encode(members)
    hashed = listing.HashedDirectory(
        record=listing.record_of(members, data), listing=members, data=data
    )
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    stages_dir.mkdir(parents=True, exist_ok=True)
    output_path = _helper_output_path(tmp_path, pipeline, _HELPER_PLAN).relative_to(tmp_path)
    lock.StageLock(_HELPER_PLAN, stages_dir).write(
        LockData(
            code_manifest={},
            params={},
            dep_hashes={},
            output_hashes={out.identity: hashed["record"]},
            output_paths={out.identity: output_path.as_posix()},
        ),
        hashed_dirs={hashed["record"]["hash"]: hashed},
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cancel",
    [
        pytest.param(_helper_cancel_the_task, id="task-cancelled"),
        pytest.param(_helper_request_a_cancel, id="cancel-requested"),
    ],
)
async def test_a_run_cancelled_while_it_waits_to_remove_an_old_instance_stops_at_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: Callable[[Engine, anyio.CancelScope], Awaitable[None]],
) -> None:
    """first was mapped once, and its instance first@a keeps its lock and output, so the run
    removes first@a before any stage, under WRITE on its output. Another process holds that lock
    for 30 s, so the removal waits. The run is cancelled then. The removal stops waiting
    (``exceptions.RunStopped``), so the run ends while that process still holds the lock; first@a
    keeps its lock for a later run, no removal is reported, and no artifact lock on its output
    stays held."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    instance = f"{_HELPER_FIRST}@a"
    _helper_instance_left(tmp_path, instance, _HELPER_FIRST)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    holder = _helper_take_write(tmp_path, instance)
    acquires = _HelperNotedAcquire(artifact_lock.LocalFlockLockService.acquire_many, instance)
    monkeypatch.setattr(artifact_lock.LocalFlockLockService, "acquire_many", acquires)
    released = threading.Event()
    late_release = threading.Timer(30, functools.partial(_helper_noted, released, holder.release))
    late_release.daemon = True
    ended_while_held = list[bool]()
    try:
        late_release.start()
        async with Engine(pipeline=pipeline) as engine:
            engine._run_state = engine_mod._RunState.RUNNING
            events = _HelperEvents(engine)
            run = anyio.CancelScope()

            async def _cancel_once_the_removal_waits() -> None:
                assert await anyio.to_thread.run_sync(acquires.reached.wait, 30), (
                    "the removal never asked for the lock on first@a's output"
                )
                await cancel(engine, run)

            with anyio.fail_after(60):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_cancel_once_the_removal_waits)
                    with run:
                        await _helper_orchestrate(engine, tmp_path)
                    ended_while_held.append(not released.is_set())
                    await events.close()
    finally:
        late_release.cancel()
        late_release.join()
        holder.release()

    assert ended_while_held == [True], "the run ended only once the lock was let go"
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    assert lock.StageLock(instance, stages_dir).path.exists(), "first@a went after the stop"
    assert [event for event in events.events if event["type"] == "instances_removed"] == []
    assert _helper_write_free(tmp_path, instance), "an artifact lock on first@a's output is held"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "held",
    [
        pytest.param(_HELPER_PLAN, id="producer-read"),
        pytest.param(f"{_HELPER_CUT}@b", id="orphan-write"),
    ],
)
@pytest.mark.parametrize(
    "cancel",
    [
        pytest.param(_helper_cancel_the_task, id="task-cancelled"),
        pytest.param(_helper_request_a_cancel, id="cancel-requested"),
    ],
)
async def test_a_run_cancelled_while_an_expansion_waits_to_remove_an_orphan_stops_at_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    held: str,
    cancel: Callable[[Engine, anyio.CancelScope], Awaitable[None]],
) -> None:
    """plan is current, its lock listing a.yaml alone, so cut expands to cut@a; cut@b, an
    instance of an older plan, keeps its lock and output, so the expansion removes it: under READ
    on plan's directory it reads plan's listing again, then removes cut@b under WRITE on cut@b's
    output. Another process holds ``held``, the first or the second of those artifact locks, for
    30 s, so the removal waits. The run is cancelled then. The removal stops waiting
    (``exceptions.RunStopped``), so the run ends while that process still holds the lock; cut@b
    keeps its lock for a later run, and no artifact lock on ``held`` stays held."""
    pipeline = _helper_mapped_pipeline(tmp_path, monkeypatch)
    _helper_plan_lock(tmp_path, pipeline, ["a.yaml"])
    orphan = f"{_HELPER_CUT}@b"
    _helper_instance_left(tmp_path, orphan, _HELPER_CUT)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles({_HELPER_PLAN: functools.partial(_helper_settled_cached, _HELPER_PLAN)}),
    )
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    holder = _helper_take_write(tmp_path, held)
    acquires = _HelperNotedAcquire(artifact_lock.LocalFlockLockService.acquire_many, held)
    monkeypatch.setattr(artifact_lock.LocalFlockLockService, "acquire_many", acquires)
    released = threading.Event()
    late_release = threading.Timer(30, functools.partial(_helper_noted, released, holder.release))
    late_release.daemon = True
    ended_while_held = list[bool]()
    try:
        late_release.start()
        async with Engine(pipeline=pipeline) as engine:
            engine._run_state = engine_mod._RunState.RUNNING
            events = _HelperEvents(engine)
            run = anyio.CancelScope()

            async def _cancel_once_the_removal_waits() -> None:
                assert await anyio.to_thread.run_sync(acquires.reached.wait, 30), (
                    f"the removal never asked for the lock on {held}"
                )
                await events.wait_for(
                    lambda: events.entered(_HELPER_CUT, StageExecutionState.PREPARING)
                )
                await cancel(engine, run)

            with anyio.fail_after(60):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_cancel_once_the_removal_waits)
                    with run:
                        await _helper_orchestrate(engine, tmp_path)
                    ended_while_held.append(not released.is_set())
                    await events.close()
    finally:
        late_release.cancel()
        late_release.join()
        holder.release()

    assert ended_while_held == [True], "the run ended only once the lock was let go"
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    assert lock.StageLock(orphan, stages_dir).path.exists(), "cut@b went after the stop"
    assert _helper_write_free(tmp_path, held), f"an artifact lock on {held} is held"


@pytest.mark.anyio
async def test_a_settle_fingerprints_while_an_rpc_explain_hashes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once other ran, an RPC ``explain`` of other walks in a worker thread, and its walk is held
    in other's dependency hash (``decision_inputs.Observer.dependency_hashes``) while first's
    settle starts. The walk holds the engine's fingerprinting lock (``Engine.fingerprinting``)
    around its fingerprints alone, so first's settle fingerprints, decides and runs while the
    walk is held, and the explanation is given once the walk goes on."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    entered = threading.Event()
    let_go = threading.Event()
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperHeldSettle(settle.settle_stage, _HELPER_FIRST, entered, let_go),
    )
    held = _HelperHeldHash(decision_inputs.Observer.dependency_hashes)
    monkeypatch.setattr(decision_inputs.Observer, "dependency_hashes", held)
    answers = list[object]()
    ran_while_walking = list[bool]()
    results = dict[str, executor_core.ExecutionSummary]()
    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        handler = AgentRpcHandler(engine=engine)

        def _first_ran() -> bool:
            return (_HELPER_FIRST, StageStatus.RAN) in events.completed()

        async def _explain() -> None:
            answers.append(await handler.handle_query("explain", {"stage": _HELPER_OTHER}))

        async def _explain_while_first_settles() -> None:
            await events.wait_for(lambda: (_HELPER_OTHER, StageStatus.RAN) in events.completed())
            assert await anyio.to_thread.run_sync(entered.wait, 10), "first's settle began"
            held.armed.set()
            try:
                async with anyio.create_task_group() as explaining:
                    explaining.start_soon(_explain)
                    walking = await anyio.to_thread.run_sync(held.walking.wait, 10)
                    let_go.set()
                    with anyio.move_on_after(10):
                        await events.wait_for(_first_ran)
                    ran_while_walking.append(walking and _first_ran())
                    held.release.set()
            finally:
                let_go.set()
                held.release.set()

        with anyio.fail_after(60):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_explain_while_first_settles)
                results = await _helper_orchestrate(engine, tmp_path)
                await events.close()

    assert ran_while_walking == [True], "first's settle waited for the explain's walk"
    assert _helper_statuses(results)[_HELPER_FIRST][0] == StageStatus.RAN, results
    (answer,) = answers
    assert cast("StageExplanation", answer)["stage_name"] == _HELPER_OTHER, answer


@pytest.mark.anyio
async def test_each_settle_the_worker_count_admits_waits_for_its_lock_on_a_thread_of_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process holds WRITE on the outputs of first and other, the two stages a run of two
    workers settles at once, and anyio's default limiter, which the run's other thread work
    takes, holds one thread, as when other work of the process takes the rest. Each settle waits
    on a thread of the run's own: both stages wait for their locks at once, and both run once
    the locks are let go."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    names = (_HELPER_FIRST, _HELPER_OTHER)
    holders = [_helper_take_write(tmp_path, _helper_out_key(pipeline, name)) for name in names]
    both_waited = list[bool]()
    results = dict[str, executor_core.ExecutionSummary]()
    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)
            anyio.to_thread.current_default_thread_limiter().total_tokens = 1

            async def _release_once_both_wait() -> None:
                try:
                    with anyio.move_on_after(10):
                        await events.wait_for(
                            lambda: all(
                                events.entered(name, StageExecutionState.WAITING_ON_LOCK)
                                for name in names
                            )
                        )
                        both_waited.append(True)
                finally:
                    for holder in holders:
                        holder.release()

            with anyio.fail_after(60):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_release_once_both_wait)
                    results = await _helper_orchestrate(engine, tmp_path)
                    await events.close()
    finally:
        for holder in holders:
            holder.release()

    assert both_waited == [True], "a settle waited for a thread of anyio's default limiter"
    assert {name: result["status"] for name, result in results.items()} == dict.fromkeys(
        names, StageStatus.RAN
    )


@final
class _HelperLockTakenAfterDecision:
    """Stands for ``skip.decide``, which it calls (``real``): once it returns a decision of
    ``stage_name``, a directory takes the place of that stage's lock (``lock_path``), as another
    process can put something there between the settle's decisions."""

    def __init__(
        self, real: Callable[..., skip.Decision], stage_name: str, lock_path: pathlib.Path
    ) -> None:
        self.real = real
        self.stage_name = stage_name
        self.lock_path = lock_path

    def __call__(self, stage: skip.DecisionStage, *args: object, **kwargs: object) -> skip.Decision:
        decision = self.real(stage, *args, **kwargs)
        if stage.name == self.stage_name and not self.lock_path.is_dir():
            self.lock_path.unlink(missing_ok=True)
            self.lock_path.mkdir()
        return decision


@pytest.mark.anyio
async def test_a_lock_taken_between_a_settles_decisions_fails_its_stage_as_stage_decisions_names_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """first's lock is one an earlier version of first left, whose code differs, so its settle's
    decision under READ sends it to run. Before the decision under WRITE, a directory takes the
    lock's place, and that decision's read of the lock fails. The run fails first with the
    outcome, run key and reason ``stage_decisions`` gives it on that lock, cannot_run with no run
    key, not with those of the decision the settle made before the lock was taken."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    stages_dir.mkdir(parents=True, exist_ok=True)
    earlier = lock.StageLock(_HELPER_FIRST, stages_dir)
    earlier.write(LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={}))
    lock_path = earlier.path
    monkeypatch.setattr(
        skip, "decide", _HelperLockTakenAfterDecision(skip.decide, _HELPER_FIRST, lock_path)
    )

    async with Engine(pipeline=pipeline) as engine:
        with anyio.fail_after(30):
            results = await _helper_orchestrate(engine, tmp_path)
    (decided,) = [row for row in api.stage_decisions(pipeline) if row["stage"] == _HELPER_FIRST]

    first = results[_HELPER_FIRST]
    ran = (
        first["status"],
        first["outcome"] if "outcome" in first else None,
        first["run_key"] if "run_key" in first else None,
        first["reason"],
    )
    assert ran == (
        StageStatus.FAILED,
        decided["outcome"],
        decided["run_key"],
        decided["reason"],
    ), first
    assert (decided["outcome"], decided["run_key"]) == ("cannot_run", None), decided
    assert results[_HELPER_OTHER]["status"] == StageStatus.RAN, results


def _helper_file_in_place(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A state directory whose parent is a regular file."""
    del monkeypatch
    blocker = tmp_path / "blocked"
    blocker.write_text("a file")
    return blocker / "state"


def _helper_gone_below_unwritable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """A state directory whose missing parent lies in a directory this user cannot write in."""
    del monkeypatch
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    return locked / "gone" / "state"


def _helper_nul_byte(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A state directory whose path holds a NUL byte, which no path can."""
    del monkeypatch
    return tmp_path / "state\0dir"


def _helper_read_only_mount(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """A state directory to be made on a filesystem mounted read-only at ``mount``, which this
    user cannot mount: ``os.statvfs`` at or below it reports ``ST_RDONLY`` and each directory
    made below it fails with ``EROFS``, as on such a mount."""
    mount = tmp_path / "mount"
    mount.mkdir()
    real_statvfs = os.statvfs
    real_mkdir = os.mkdir

    def statvfs(path: os.PathLike[str] | str | int) -> os.statvfs_result:
        found = real_statvfs(path)
        if isinstance(path, int) or not pathlib.Path(path).is_relative_to(mount):
            return found
        fields = list(found)
        fields[8] |= os.ST_RDONLY
        return os.statvfs_result(fields)

    def mkdir(
        path: os.PathLike[str] | str, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> None:
        if pathlib.Path(path).is_relative_to(mount):
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), os.fspath(path))
        real_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "statvfs", statvfs)
    monkeypatch.setattr(os, "mkdir", mkdir)
    return mount / "state"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(_helper_file_in_place, id="file-in-place"),
        pytest.param(_helper_gone_below_unwritable, id="gone-below-unwritable"),
        pytest.param(_helper_nul_byte, id="nul-byte"),
        pytest.param(_helper_read_only_mount, id="read-only-mount"),
    ],
)
@pytest.mark.anyio
async def test_a_stage_whose_state_dir_cannot_be_made_fails_alone_as_stage_decisions_names_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: Callable[[pathlib.Path, pytest.MonkeyPatch], pathlib.Path],
) -> None:
    """first keeps its state in a directory that cannot be made. The run fails first alone,
    cannot_run with no run key and the error making the directory meets as its reason, which
    ``stage_decisions`` gives it before the run; other runs."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pipeline.get_stage(_HELPER_FIRST)["state_dir"] = fault(tmp_path, monkeypatch)
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    (decided,) = [row for row in api.stage_decisions(pipeline) if row["stage"] == _HELPER_FIRST]

    async with Engine(pipeline=pipeline) as engine:
        with anyio.fail_after(30):
            results = await _helper_orchestrate(engine, tmp_path)

    first = results[_HELPER_FIRST]
    ran = (
        first["status"],
        first["outcome"] if "outcome" in first else None,
        first["run_key"] if "run_key" in first else None,
        first["reason"],
    )
    assert ran == (StageStatus.FAILED, "cannot_run", None, decided["reason"]), (first, decided)
    assert (decided["outcome"], decided["run_key"]) == ("cannot_run", None), decided
    assert results[_HELPER_OTHER]["status"] == StageStatus.RAN, results
    assert pool.submitted == [_HELPER_OTHER], pool.submitted


@final
class _HelperEditedBeforeSettle:
    """Stands for ``settle.settle_stage``, which it calls (``real``): before ``stage_name``'s
    settle, ``path`` is given ``content``, as a person can edit a file between the end of a
    stage's producer and the stage's settle."""

    def __init__(
        self,
        real: Callable[..., settle.Settled],
        stage_name: str,
        path: pathlib.Path,
        content: str,
    ) -> None:
        self.real = real
        self.stage_name = stage_name
        self.path = path
        self.content = content

    def __call__(self, stage_name: str, *args: object, **kwargs: object) -> settle.Settled:
        if stage_name == self.stage_name:
            self.path.unlink()
            self.path.write_text(self.content)
        return self.real(stage_name, *args, **kwargs)


@pytest.mark.anyio
async def test_a_consumer_takes_its_producers_decided_lock_as_stage_decisions_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every stage is current: second reads first's output, third reads other's. Between
    first's settle, which skips it on its lock, and second's, first's output is edited. second's
    decision takes the output hash of first's decided result, its lock, as ``stage_decisions``
    took it before the run, not the edited bytes: the run skips second with the outcome and run
    key ``stage_decisions`` named, and no stage goes to a worker."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, consumers=True)
    for name in (_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD):
        _helper_current_lock(tmp_path, pipeline, name)
    predicted = {
        row["stage"]: (row["outcome"], row["run_key"]) for row in api.stage_decisions(pipeline)
    }
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperEditedBeforeSettle(
            settle.settle_stage,
            _HELPER_SECOND,
            _helper_output_path(tmp_path, pipeline, _HELPER_FIRST),
            "edited by hand",
        ),
    )

    async with Engine(pipeline=pipeline) as engine:
        with anyio.fail_after(30):
            results = await _helper_orchestrate(engine, tmp_path)

    second = results[_HELPER_SECOND]
    ran = (
        second["status"],
        second["outcome"] if "outcome" in second else None,
        second["run_key"] if "run_key" in second else None,
    )
    assert ran == (StageStatus.CACHED, *predicted[_HELPER_SECOND]), second
    assert predicted[_HELPER_SECOND][0] == "skip", predicted
    assert pool.submitted == [], pool.submitted


@pytest.mark.anyio
async def test_a_consumer_takes_the_output_hashes_its_producers_run_returned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """first has no lock, so it runs, and its worker returns the hash of the output it wrote:
    the output second's lock records second read. The workspace holds other bytes at first's
    output (the stand-in worker writes nothing). second's decision takes the hash first's result
    names, as a run's consumer takes its producer's result, committed or not, so it skips."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, chain=True)
    for name in (_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD):
        _helper_current_lock(tmp_path, pipeline, name)
    first_lock = lock.StageLock(_HELPER_FIRST, lock.get_stages_dir(tmp_path / ".pivot"))
    written = first_lock.read(foresee=None)
    assert written is not None
    first_lock.path.unlink()
    output = _helper_output_path(tmp_path, pipeline, _HELPER_FIRST)
    output.write_text("not what first wrote")
    ran_first = concurrent.futures.Future[types.StageResult]()
    ran_first.set_result(
        types.StageResult(
            status=StageStatus.RAN,
            reason="No previous run",
            input_hash=None,
            output_lines=[],
            output_hashes={
                types.identity_key(identity): hash_info
                for identity, hash_info in written["output_hashes"].items()
            },
        )
    )
    pool = _HelperRunPool(futures={_HELPER_FIRST: ran_first})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        with anyio.fail_after(30):
            results = await _helper_orchestrate(engine, tmp_path)

    assert results[_HELPER_FIRST]["status"] == StageStatus.RAN, results
    second = results[_HELPER_SECOND]
    assert (second["status"], second["outcome"] if "outcome" in second else None) == (
        StageStatus.CACHED,
        "skip",
    ), second
    assert pool.submitted == [_HELPER_FIRST], pool.submitted


@pytest.mark.anyio
async def test_settling_and_running_stages_share_the_worker_cap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one worker, two ready stages take turns although the cpu resource allows both: the
    second does not start settling while the first settles, nor while the first runs, and
    settles once the first's worker returns."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    first_entered, release_first = threading.Event(), threading.Event()
    first_future = concurrent.futures.Future[types.StageResult]()
    other_entry = list[tuple[bool, bool]]()

    def _other() -> settle.Settled:
        other_entry.append((release_first.is_set(), first_future.done()))
        return _helper_settled_run(_HELPER_OTHER)

    settles = _HelperSettles(
        {
            _HELPER_FIRST: _helper_held_until(
                first_entered, release_first, functools.partial(_helper_settled_run, _HELPER_FIRST)
            ),
            _HELPER_OTHER: _other,
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[object, ...]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                assert await anyio.to_thread.run_sync(first_entered.wait, 10)
                observed.append(
                    (
                        list(settles.calls),
                        set(engine._settling),
                        engine._get_stage_state(_HELPER_OTHER),
                    )
                )
                release_first.set()
                await events.wait_for(lambda: events.started(_HELPER_FIRST))
                observed.append(
                    (
                        list(settles.calls),
                        len(engine._futures),
                        engine._get_stage_state(_HELPER_OTHER),
                    )
                )
            finally:
                release_first.set()
                if not first_future.done():
                    first_future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(
                    engine, tmp_path, max_workers=1, resource_capacity={"cpu": 2}
                )
                await events.close()

    assert observed == [
        ([_HELPER_FIRST], {_HELPER_FIRST}, StageExecutionState.READY),
        ([_HELPER_FIRST], 1, StageExecutionState.READY),
    ]
    assert other_entry == [(True, True)], "other settled while first settled or ran"
    assert {name: result["status"] for name, result in results.items()} == {
        _HELPER_FIRST: StageStatus.RAN,
        _HELPER_OTHER: StageStatus.RAN,
    }


@pytest.mark.anyio
async def test_cached_settles_carry_the_run_with_their_notifications_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker, and a chain whose every lock matches. first's settle is held until the start
    passes that admitted it have returned, the last of them with the worker count full. The main
    loop's wait for settle progress has no deadline, so only a settle task's notification moves
    the run on: every stage is cached once, each output keeps its bytes, no worker pool is made,
    and the run ends."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, chain=True)
    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD]
    for stage_name in names:
        _helper_current_lock(tmp_path, pipeline, stage_name)
    first_entered, release_first = threading.Event(), threading.Event()
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperHeldSettle(settle.settle_stage, _HELPER_FIRST, first_entered, release_first),
    )
    monkeypatch.setattr(engine_mod, "anyio", _HelperUnpolledAnyio())
    observed = list[tuple[set[str], StageExecutionState]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _release_once_the_passes_returned() -> None:
            try:
                assert await anyio.to_thread.run_sync(first_entered.wait, 10)
                while engine._start_lock.locked():
                    await anyio.lowlevel.checkpoint()
                observed.append((set(engine._settling), engine._get_stage_state(_HELPER_OTHER)))
            finally:
                release_first.set()

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(10):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_release_once_the_passes_returned)
                results = await _helper_orchestrate(
                    engine, tmp_path, on_error=OnError.FAIL, max_workers=1
                )
                await events.close()
        pool = engine._worker_pool

    assert observed == [({_HELPER_FIRST}, StageExecutionState.READY)]
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.CACHED, "unchanged"))
    assert sorted(events.completed()) == sorted((name, StageStatus.CACHED) for name in names)
    assert {name: _helper_output_path(tmp_path, pipeline, name).read_text() for name in names} == {
        name: f"{name} output" for name in names
    }
    assert pool is None, "a cached chain made a worker pool"


@pytest.mark.anyio
async def test_a_freed_worker_starts_a_later_stage_past_one_waiting_for_its_resource(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers and one gpu. gpu_first and first run and fill both workers. first's worker
    returns while gpu_first still runs: gpu_second, ahead in the schedule, still waits for the
    gpu, and late, behind it, takes the freed worker and runs before gpu_first returns.
    gpu_second runs once gpu_first has returned."""
    pipeline = _helper_gpu_pipeline(tmp_path, monkeypatch)
    names = [_HELPER_GPU_FIRST, _HELPER_FIRST, _HELPER_GPU_SECOND, _HELPER_LATE]
    gpu_future = concurrent.futures.Future[types.StageResult]()
    first_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_GPU_FIRST: gpu_future, _HELPER_FIRST: first_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[object, ...]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_GPU_FIRST) and events.started(_HELPER_FIRST)
                )
                observed.append((sorted(pool.submitted), engine._get_stage_state(_HELPER_LATE)))
                first_future.set_result(_helper_ran())
                await events.wait_for(lambda: (_HELPER_LATE, StageStatus.RAN) in events.completed())
                observed.append((gpu_future.done(), events.started(_HELPER_GPU_SECOND)))
            finally:
                for future in (first_future, gpu_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(
                    engine, tmp_path, max_workers=2, resource_capacity={"gpu": 1, "cpu": 4}
                )
                await events.close()

    # gpu_first and first settle side by side, so either may reach the pool first
    assert observed == [
        (sorted([_HELPER_GPU_FIRST, _HELPER_FIRST]), StageExecutionState.READY),
        (False, False),
    ], "late waited for gpu_first, or gpu_second took the gpu while gpu_first held it"
    assert sorted(pool.submitted[:2]) == sorted([_HELPER_GPU_FIRST, _HELPER_FIRST])
    assert pool.submitted[2:] == [_HELPER_LATE, _HELPER_GPU_SECOND]
    assert {name: result["status"] for name, result in results.items()} == dict.fromkeys(
        names, StageStatus.RAN
    )


@pytest.mark.anyio
async def test_a_stage_that_runs_after_a_settle_is_collected_and_its_output_drained(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """Real settles send first (no lock) to the pool and cache other (matching lock and output).
    The pool must start only after the run decision. Its modeled result and sentinel output
    prove collection and draining, not real worker execution."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    _helper_current_lock(tmp_path, pipeline, _HELPER_OTHER)
    settles = mocker.spy(settle, "settle_stage")
    settled_at_start = list[dict[str, types.DecisionOutcome]]()

    async def _note_the_settles() -> None:
        settled_at_start.append(
            {
                settled.decision.explanation["stage_name"]: settled.decision.outcome
                for settled in settles.spy_return_list
            }
        )

    pool = _HelperRunPool(
        lines={_HELPER_FIRST: ["printed by the stage"]}, on_start=_note_the_settles
    )
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(engine, tmp_path)
                await events.close()

    assert [settled.get(_HELPER_FIRST) for settled in settled_at_start] == ["run"], (
        "the pool started before first's settle said run"
    )
    assert _helper_statuses(results) == {
        _HELPER_FIRST: (StageStatus.RAN, "worker completed"),
        _HELPER_OTHER: (StageStatus.CACHED, "unchanged"),
    }
    assert [
        (event["stage"], event["line"]) for event in events.events if event["type"] == "log_line"
    ] == [(_HELPER_FIRST, "printed by the stage")]
    assert (pool.starts, pool.submitted) == (1, [_HELPER_FIRST])


@pytest.mark.anyio
async def test_two_root_stages_that_run_start_one_pool(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two root stages settle together and both must run. The second asks for the pool while
    the first starts it, waits for that start, and takes the pool it started: one start."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    barrier = threading.Barrier(2, timeout=10)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                name: _helper_together(barrier, functools.partial(_helper_settled_run, name))
                for name in (_HELPER_FIRST, _HELPER_OTHER)
            }
        ),
    )

    async with Engine(pipeline=pipeline) as engine:
        both_asked = anyio.Event()
        asks = list[None]()
        ensure = engine._ensure_worker_pool

        async def _ask() -> WorkerPool | None:
            asks.append(None)
            if len(asks) == 2:
                both_asked.set()
            return await ensure()

        monkeypatch.setattr(engine, "_ensure_worker_pool", _ask)
        pool = _HelperRunPool(on_start=both_asked.wait)
        monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(engine, tmp_path)
                await events.close()

    assert pool.starts == 1
    assert sorted(pool.submitted) == sorted([_HELPER_FIRST, _HELPER_OTHER])
    assert {name: result["status"] for name, result in results.items()} == {
        _HELPER_FIRST: StageStatus.RAN,
        _HELPER_OTHER: StageStatus.RAN,
    }


@pytest.mark.anyio
async def test_a_settle_error_fails_its_stage_and_no_other(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """first's settle raises while other's is still deciding. first alone fails, with the error
    as its reason; other's settle is not cancelled, other runs, and the run returns its results
    with no exception group."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    other_entered, release_other = threading.Event(), threading.Event()

    def _broken() -> settle.Settled:
        raise RuntimeError("settle broke")

    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: _broken,
                _HELPER_OTHER: _helper_held_until(
                    other_entered,
                    release_other,
                    functools.partial(_helper_settled_run, _HELPER_OTHER),
                ),
            }
        ),
    )
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _release_once_first_failed() -> None:
            try:
                await events.wait_for(
                    lambda: (_HELPER_FIRST, StageStatus.FAILED) in events.completed()
                )
            finally:
                release_other.set()

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_release_once_first_failed)
                results = await _helper_orchestrate(engine, tmp_path)
                await events.close()

    assert other_entered.is_set()
    assert _helper_statuses(results) == {
        _HELPER_FIRST: (StageStatus.FAILED, "Unexpected RuntimeError: settle broke"),
        _HELPER_OTHER: (StageStatus.RAN, "worker completed"),
    }
    assert results[_HELPER_FIRST].get("outcome") == "cannot_run"
    assert sorted(events.completed()) == sorted(
        [(_HELPER_FIRST, StageStatus.FAILED), (_HELPER_OTHER, StageStatus.RAN)]
    )


@pytest.mark.anyio
async def test_a_stage_whose_submission_fails_keeps_its_decisions_outcome_and_run_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """One worker, and a pool whose every submission raises. Real settles send first, then
    other, to run (no lock), each with a run key of its own. Under keep-going each meets the
    broken pool and fails alone, with the error as its reason, and its result and its completion
    name the outcome and run key of the decision its settle made."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    settles = mocker.spy(settle, "settle_stage")
    pool = _HelperRunPool(broken="the pool broke")
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=1)
                await events.close()

    decided = {
        settled.decision.explanation["stage_name"]: (
            settled.decision.outcome,
            settled.decision.run_key,
        )
        for settled in settles.spy_return_list
    }
    assert {name: outcome for name, (outcome, _) in decided.items()} == dict.fromkeys(
        (_HELPER_FIRST, _HELPER_OTHER), "run"
    )
    run_keys = {run_key for _, run_key in decided.values()}
    assert None not in run_keys and len(run_keys) == 2, decided
    assert pool.submitted == [_HELPER_FIRST, _HELPER_OTHER]
    assert _helper_statuses(results) == dict.fromkeys(
        decided, (StageStatus.FAILED, "Unexpected RuntimeError: the pool broke")
    )
    assert {
        name: (result.get("outcome"), result.get("run_key")) for name, result in results.items()
    } == decided
    assert {
        event["stage"]: (event.get("outcome"), event.get("run_key"))
        for event in events.events
        if event["type"] == "stage_completed"
    } == decided


@pytest.mark.anyio
async def test_start_passes_do_not_interleave(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """first and other are cached together while the pass that started them still runs: the
    start each of their settles asks for waits for that pass, which passes again, so no two
    passes run at once and each consumer, second and third, is started once."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, consumers=True)
    barrier = threading.Barrier(2, timeout=10)
    settles = _HelperSettles(
        {
            _HELPER_FIRST: _helper_together(
                barrier, functools.partial(_helper_settled_cached, _HELPER_FIRST)
            ),
            _HELPER_OTHER: _helper_together(
                barrier, functools.partial(_helper_settled_cached, _HELPER_OTHER)
            ),
            _HELPER_SECOND: functools.partial(_helper_settled_cached, _HELPER_SECOND),
            _HELPER_THIRD: functools.partial(_helper_settled_cached, _HELPER_THIRD),
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    running = list[int]()

    async with Engine(pipeline=pipeline) as engine:
        active = 0
        asked_during_a_pass = anyio.Event()
        start_pass = engine._start_ready_pass
        start = engine._start_ready_stages

        async def _pass(scope: engine_mod._RunScope) -> int:
            nonlocal active
            active += 1
            running.append(active)
            try:
                started = await start_pass(scope)
                if len(running) == 1:
                    # The run's first pass runs on until a start is asked for meanwhile
                    await asked_during_a_pass.wait()
                return started
            finally:
                active -= 1

        async def _start(scope: engine_mod._RunScope) -> None:
            if active:
                asked_during_a_pass.set()
            await start(scope)

        monkeypatch.setattr(engine, "_start_ready_pass", _pass)
        monkeypatch.setattr(engine, "_start_ready_stages", _start)
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(engine, tmp_path)
                await events.close()

    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD]
    assert max(running) == 1, "two start passes ran at once"
    assert collections.Counter(settles.calls) == collections.Counter(names)
    assert sorted(events.completed()) == sorted((name, StageStatus.CACHED) for name in names)
    assert {name: result["status"] for name, result in results.items()} == dict.fromkeys(
        names, StageStatus.CACHED
    )


@pytest.mark.anyio
async def test_fail_fast_cancels_a_stage_whose_settle_returns_run_after_a_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under fail-fast, first's settle fails it while other's settle still decides; the run
    blocks second and third. other's settle then says run, holding WRITE on its output: the run
    starts no stage after the failure, so other is cancelled, its lock let go, and no pool
    starts."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, consumers=True)
    other_key = _helper_out_key(pipeline, _HELPER_OTHER)
    other_entered, release_other = threading.Event(), threading.Event()
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(
                    _helper_settled_failed, _HELPER_FIRST, "Missing deps: raw"
                ),
                _HELPER_OTHER: _helper_held_until(
                    other_entered,
                    release_other,
                    lambda: _helper_settled_run(
                        _HELPER_OTHER, _helper_take_write(tmp_path, other_key)
                    ),
                ),
            }
        ),
    )
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _release_once_blocked() -> None:
            try:
                await events.wait_for(
                    lambda: (_HELPER_SECOND, StageStatus.BLOCKED) in events.completed()
                )
            finally:
                release_other.set()

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_release_once_blocked)
                results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                await events.close()
        resources_free = _helper_resources_free(engine)

    assert _helper_statuses(results) == {
        _HELPER_FIRST: (StageStatus.FAILED, "Missing deps: raw"),
        _HELPER_SECOND: _HELPER_BLOCKED,
        _HELPER_THIRD: _HELPER_BLOCKED,
        _HELPER_OTHER: (StageStatus.CANCELLED, "cancelled"),
    }
    assert collections.Counter(stage for stage, _ in events.completed()) == collections.Counter(
        results.keys()
    )
    assert (pool.starts, pool.submitted) == (0, [])
    assert _helper_write_free(tmp_path, other_key), "other's artifact lock stayed held"
    assert resources_free


@pytest.mark.anyio
async def test_a_pool_refusal_is_probed_once_per_run_and_again_next_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a session, first and other say run together and the pool's start refuses: the
    children's imports are checked once in that run, and each stage fails with the refusal.
    The session's next run checks them again."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    refusal = _HelperRefusal()
    monkeypatch.setattr(admission, "refuse_hidden_dependencies", refusal)
    probes = list[int]()

    async with Engine(pipeline=pipeline) as engine:
        engine._exit_on_completion = False
        events = _HelperEvents(engine)
        with anyio.fail_after(60):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                for _ in range(2):
                    barrier = threading.Barrier(2, timeout=10)
                    monkeypatch.setattr(
                        settle,
                        "settle_stage",
                        _HelperSettles(
                            {
                                name: _helper_together(
                                    barrier, functools.partial(_helper_settled_run, name)
                                )
                                for name in (_HELPER_FIRST, _HELPER_OTHER)
                            }
                        ),
                    )
                    with pytest.raises(exceptions.HiddenDependencyError):
                        await _helper_orchestrate(engine, tmp_path)
                    probes.append(len(refusal.raised))
                await events.close()

    assert probes == [1, 2]
    failed = [(_HELPER_FIRST, StageStatus.FAILED), (_HELPER_OTHER, StageStatus.FAILED)]
    assert sorted(events.completed()) == sorted(failed * 2)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "on_error",
    [pytest.param(OnError.FAIL, id="fail_fast"), pytest.param(OnError.KEEP_GOING, id="keep_going")],
)
async def test_a_session_pool_refusal_fails_each_stage_that_needs_a_worker_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    on_error: OnError,
) -> None:
    """In a session, first and other say run together, each holding WRITE on its output, and
    the pool's start refuses. Whatever the error mode, each fails once with the refusal's text,
    second and third below them are blocked, every artifact lock and resource is let go, and
    nothing is submitted."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, consumers=True)
    keys = {name: _helper_out_key(pipeline, name) for name in (_HELPER_FIRST, _HELPER_OTHER)}
    barrier = threading.Barrier(2, timeout=10)

    def _holding(stage_name: str) -> Callable[[], settle.Settled]:
        return _helper_together(
            barrier,
            lambda: _helper_settled_run(stage_name, _helper_take_write(tmp_path, keys[stage_name])),
        )

    monkeypatch.setattr(
        settle, "settle_stage", _HelperSettles({name: _holding(name) for name in keys})
    )
    refusal = _HelperRefusal()
    monkeypatch.setattr(admission, "refuse_hidden_dependencies", refusal)
    submit = mocker.spy(WorkerPool, "submit")

    async with Engine(pipeline=pipeline) as engine:
        engine._exit_on_completion = False
        events = _HelperEvents(engine)
        errors = list[exceptions.HiddenDependencyError]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                with pytest.raises(exceptions.HiddenDependencyError) as raised:
                    await _helper_orchestrate(engine, tmp_path, on_error=on_error)
                errors.append(raised.value)
                await events.close()
        settling = set(engine._settling)
        resources_free = _helper_resources_free(engine)

    (error,) = errors
    assert error is refusal.raised[0]
    assert len(refusal.raised) == 1
    assert sorted(events.completed()) == sorted(
        [
            (_HELPER_FIRST, StageStatus.FAILED),
            (_HELPER_OTHER, StageStatus.FAILED),
            (_HELPER_SECOND, StageStatus.BLOCKED),
            (_HELPER_THIRD, StageStatus.BLOCKED),
        ]
    )
    reasons = events.reasons()
    assert (reasons[_HELPER_FIRST], reasons[_HELPER_OTHER]) == (str(error),) * 2
    assert all(_helper_write_free(tmp_path, key) for key in keys.values())
    assert (settling, resources_free, submit.call_count) == (set(), True, 0)


def _helper_late_cached(_tmp_path: pathlib.Path, _key: str) -> settle.Settled:
    """late's settle that caches it, filing its run-cache row (``_helper_row_writes``)."""
    return _helper_settled_cached(_HELPER_LATE, _helper_row_writes(_HELPER_LATE))


def _helper_late_run(tmp_path: pathlib.Path, key: str) -> settle.Settled:
    """late's settle that sends it to run, holding WRITE on its output, artifact ``key``."""
    return _helper_settled_run(_HELPER_LATE, _helper_take_write(tmp_path, key))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("late", "late_result", "row_filed"),
    [
        pytest.param(
            _helper_late_cached, (StageStatus.CACHED, "unchanged"), True, id="later_cached"
        ),
        pytest.param(
            _helper_late_run,
            (StageStatus.FAILED, str(exceptions.HiddenDependencyError(_HELPER_HIDDEN))),
            False,
            id="later_run",
        ),
    ],
)
async def test_a_session_pool_refusal_leaves_a_settling_stage_to_its_own_result(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    late: Callable[[pathlib.Path, str], settle.Settled],
    late_result: tuple[StageStatus, str],
    row_filed: bool,
) -> None:
    """In a session under fail-fast, first and other say run together and the pool's start
    refuses while late still settles: late is not failed for their refusal. Its own result
    then decides: cached, it is cached and its run-cache row filed; run, it fails with the
    stored refusal, not cancelled, with no second check of the children's imports. Either way
    its artifact lock is let go."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    late_key = _helper_out_key(pipeline, _HELPER_LATE)
    barrier = threading.Barrier(2, timeout=10)
    late_entered, release_late = threading.Event(), threading.Event()

    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: _helper_together(
                    barrier, functools.partial(_helper_settled_run, _HELPER_FIRST)
                ),
                _HELPER_OTHER: _helper_together(
                    barrier, functools.partial(_helper_settled_run, _HELPER_OTHER)
                ),
                _HELPER_LATE: _helper_held_until(
                    late_entered, release_late, functools.partial(late, tmp_path, late_key)
                ),
            }
        ),
    )
    refusal = _HelperRefusal()
    monkeypatch.setattr(admission, "refuse_hidden_dependencies", refusal)
    submit = mocker.spy(WorkerPool, "submit")
    while_refused = list[tuple[list[str], bool, StageExecutionState]]()

    async with Engine(pipeline=pipeline) as engine:
        engine._exit_on_completion = False
        events = _HelperEvents(engine)

        async def _release_once_both_failed() -> None:
            try:
                await events.wait_for(
                    lambda: {
                        (_HELPER_FIRST, StageStatus.FAILED),
                        (_HELPER_OTHER, StageStatus.FAILED),
                    }
                    <= set(events.completed())
                )
                while_refused.append(
                    (
                        [stage for stage, _ in events.completed()],
                        _HELPER_LATE in engine._settling,
                        engine._get_stage_state(_HELPER_LATE),
                    )
                )
            finally:
                release_late.set()

        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_release_once_both_failed)
                with pytest.raises(exceptions.HiddenDependencyError):
                    await _helper_orchestrate(
                        engine, tmp_path, on_error=OnError.FAIL, max_workers=3
                    )
                await events.close()
        settling = set(engine._settling)
        resources_free = _helper_resources_free(engine)

    assert late_entered.is_set()
    assert len(while_refused) == 1
    completed_then, late_settling, late_state = while_refused[0]
    assert _HELPER_LATE not in completed_then
    assert (late_settling, late_state) == (True, StageExecutionState.PREPARING)
    assert sorted(events.completed()) == sorted(
        [
            (_HELPER_FIRST, StageStatus.FAILED),
            (_HELPER_OTHER, StageStatus.FAILED),
            (_HELPER_LATE, late_result[0]),
        ]
    )
    assert events.reasons()[_HELPER_LATE] == late_result[1]
    assert _helper_row_filed(tmp_path, _HELPER_LATE) == row_filed
    assert _helper_write_free(tmp_path, late_key), "late's artifact lock stayed held"
    assert len(refusal.raised) == 1
    assert (settling, resources_free, submit.call_count) == (set(), True, 0)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("late", "late_completed", "row_filed"),
    [
        pytest.param(
            _helper_late_cached, [(_HELPER_LATE, StageStatus.CACHED)], True, id="later_cached"
        ),
        pytest.param(_helper_late_run, [], False, id="later_run"),
    ],
)
async def test_a_one_shot_pool_refusal_is_raised_once_after_the_settles_finish(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    late: Callable[[pathlib.Path, str], settle.Settled],
    late_completed: list[tuple[str, types.CompletionType]],
    row_filed: bool,
) -> None:
    """In a one-shot run, first and other say run together, holding WRITE on their outputs, and
    the pool's start refuses while late still settles. Neither is failed for the refusal: their
    locks and resources are let go and nothing is submitted. late's own result then follows its
    path: cached, its run-cache row is filed; run, its lock is let go and nothing more is
    checked. The refusal itself is raised once the settles end, as it was raised."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    keys = {
        name: _helper_out_key(pipeline, name)
        for name in (_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE)
    }
    barrier = threading.Barrier(2, timeout=10)
    late_entered, release_late = threading.Event(), threading.Event()

    def _holding(stage_name: str) -> Callable[[], settle.Settled]:
        return lambda: _helper_settled_run(
            stage_name, _helper_take_write(tmp_path, keys[stage_name])
        )

    late_settle = functools.partial(late, tmp_path, keys[_HELPER_LATE])

    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: _helper_together(barrier, _holding(_HELPER_FIRST)),
                _HELPER_OTHER: _helper_together(barrier, _holding(_HELPER_OTHER)),
                _HELPER_LATE: _helper_held_until(late_entered, release_late, late_settle),
            }
        ),
    )
    refusal = _HelperRefusal()
    monkeypatch.setattr(admission, "refuse_hidden_dependencies", refusal)
    submit = mocker.spy(WorkerPool, "submit")
    while_refused = list[tuple[list[tuple[str, types.CompletionType]], bool, bool, bool]]()
    ended = anyio.Event()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _release_once_the_others_settled() -> None:
            try:
                assert await anyio.to_thread.run_sync(refusal.refused.wait, 10)
                await _helper_settled(engine, {_HELPER_LATE})
                while_refused.append(
                    (
                        events.completed(),
                        ended.is_set(),
                        _helper_write_free(tmp_path, keys[_HELPER_FIRST]),
                        _helper_write_free(tmp_path, keys[_HELPER_OTHER]),
                    )
                )
            finally:
                release_late.set()

        errors = list[exceptions.HiddenDependencyError]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_release_once_the_others_settled)
                with pytest.raises(exceptions.HiddenDependencyError) as raised:
                    try:
                        await _helper_orchestrate(
                            engine, tmp_path, on_error=OnError.FAIL, max_workers=3
                        )
                    finally:
                        ended.set()
                errors.append(raised.value)
                await events.close()
        settling = set(engine._settling)
        resources_free = _helper_resources_free(engine)

    (error,) = errors
    assert type(error) is exceptions.HiddenDependencyError
    assert error is refusal.raised[0]
    assert len(refusal.raised) == 1
    assert while_refused == [([], False, True, True)]
    assert events.completed() == late_completed
    assert _helper_row_filed(tmp_path, _HELPER_LATE) == row_filed
    assert _helper_write_free(tmp_path, keys[_HELPER_LATE]), "late's lock stayed held"
    assert (settling, resources_free, submit.call_count) == (set(), True, 0)


async def _helper_refuse_the_start() -> None:
    """A pool start refused as ``admission.refuse_hidden_dependencies`` refuses it."""
    raise exceptions.HiddenDependencyError(_HELPER_HIDDEN)


@pytest.mark.anyio
async def test_a_one_shot_run_saves_at_its_end_the_hashes_a_settle_read_for_a_stage_never_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """scale's real settle reads raw.json's hash and sends scale to run, and the pool's start is
    refused: scale never runs, so no completion of it saves that hash. The run's end saves it in
    scale's state database, which held one before the run, at the stat raw.json has."""
    pipeline = _helper_watch_pipeline(tmp_path, monkeypatch)
    raw = tmp_path / "data" / "raw" / "raw.json"
    state_dir = tmp_path / ".pivot"
    with state_mod.StateDB(state_dir) as state_db:
        assert state_db.get(raw, raw.stat()) is None, "raw.json's hash was saved before the run"
    settles = mocker.spy(settle, "settle_stage")
    pool = _HelperRunPool(on_start=_helper_refuse_the_start)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                with pytest.raises(exceptions.HiddenDependencyError):
                    await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                await events.close()

    (settled,) = settles.spy_return_list
    assert (
        settled.decision.explanation["stage_name"],
        settled.decision.outcome,
        settled.result,
    ) == ("watch/_helper_watch_scale", "run", None)
    assert (pool.starts, pool.submitted, events.completed()) == (1, [], [])
    with state_mod.StateDB(state_dir, readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) == cache.hash_file(raw)[0]


@pytest.mark.anyio
@pytest.mark.parametrize("late", ["late_cached", "late_run"])
async def test_a_late_result_of_a_finished_stage_only_releases_its_handle(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    late: str,
) -> None:
    """first finishes elsewhere while its settle still decides. The settle's late result is not
    a second completion: no second event, deferred write or resource release, and no worker;
    only the artifact locks it holds are let go."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    first_key = _helper_out_key(pipeline, _HELPER_FIRST)
    first_entered, release_first = threading.Event(), threading.Event()

    def _late() -> settle.Settled:
        if late == "late_cached":
            return _helper_settled_cached(_HELPER_FIRST, _helper_row_writes(_HELPER_FIRST))
        return _helper_settled_run(_HELPER_FIRST, _helper_take_write(tmp_path, first_key))

    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: _helper_held_until(first_entered, release_first, _late),
                _HELPER_OTHER: functools.partial(_helper_settled_cached, _HELPER_OTHER),
            }
        ),
    )
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _finish_first_elsewhere() -> None:
            try:
                assert await anyio.to_thread.run_sync(first_entered.wait, 10)
                scope = engine._run_scope
                assert scope is not None, "the run shares its scope while it runs"
                await engine._complete_stage(
                    _HELPER_FIRST,
                    types.StageResult(
                        status=StageStatus.FAILED,
                        reason="finished elsewhere",
                        input_hash=None,
                        output_lines=[],
                    ),
                    time.perf_counter(),
                    scope,
                    on_lock=False,
                )
            finally:
                release_first.set()

        results = dict[str, executor_core.ExecutionSummary]()
        with (
            caplog.at_level(logging.ERROR, logger=engine_mod.__name__),
            anyio.fail_after(30),
        ):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_finish_first_elsewhere)
                results = await _helper_orchestrate(engine, tmp_path)
                await events.close()
        settling = set(engine._settling)
        resources_free = _helper_resources_free(engine)

    assert _helper_statuses(results) == {
        _HELPER_FIRST: (StageStatus.FAILED, "finished elsewhere"),
        _HELPER_OTHER: (StageStatus.CACHED, "unchanged"),
    }
    assert sorted(events.completed()) == sorted(
        [(_HELPER_FIRST, StageStatus.FAILED), (_HELPER_OTHER, StageStatus.CACHED)]
    )
    assert not _helper_row_filed(tmp_path, _HELPER_FIRST), "the late result's write applied"
    assert _helper_write_free(tmp_path, first_key), "the late result's lock stayed held"
    assert (pool.starts, pool.submitted) == (0, [])
    assert [record.getMessage() for record in caplog.records] == []
    assert (settling, resources_free) == (set(), True)


@pytest.mark.anyio
async def test_a_run_cancelled_while_a_stage_runs_stops_the_workers_before_its_locks_go(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """first runs in a worker, under the WRITE its settle took on its output, when the run's task
    group is cancelled, as a serve stop or a TUI quit cancels it. The run stops the workers
    (``WorkerPool.hard_cancel``) while that lock is still held and lets it go only then, so no
    worker writes once its locks are let go."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    first_key = _helper_out_key(pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: lambda: _helper_settled_run(
                    _HELPER_FIRST, _helper_take_write(tmp_path, first_key)
                ),
                _HELPER_OTHER: functools.partial(_helper_settled_cached, _HELPER_OTHER),
            }
        ),
    )
    pool = _HelperRunPool(futures={_HELPER_FIRST: concurrent.futures.Future[types.StageResult]()})
    held_at_stop = list[bool]()

    def _hard_cancel() -> None:
        held_at_stop.append(not _helper_write_free(tmp_path, first_key))
        pool.in_run = False

    monkeypatch.setattr(pool, "hard_cancel", _hard_cancel)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    run = anyio.CancelScope()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _cancel_once_first_runs() -> None:
            await events.wait_for(lambda: events.started(_HELPER_FIRST))
            run.cancel()

        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_cancel_once_first_runs)
                with run:
                    await _helper_orchestrate(engine, tmp_path)
                await events.close()

    assert run.cancelled_caught, "the run should end by its cancel"
    assert held_at_stop == [True], "the workers were not stopped while first's lock was held"
    assert _helper_write_free(tmp_path, first_key), "first's artifact lock stayed held"


# The run's wait for progress: a stage dispatched while the wait runs, a start announcement still
# under way when a result is collected, and a handoff cut short once a worker took the stage

_HELPER_BROKEN = "the event channel's receiver is gone"


def _helper_settled_holding(tmp_path: pathlib.Path, key: str, stage_name: str) -> settle.Settled:
    """A settle that sends ``stage_name`` to run holding WRITE on artifact ``key``, which it waits
    for while another holds it."""
    return _helper_settled_run(stage_name, _helper_take_write(tmp_path, key))


def _helper_overlap_settles(tmp_path: pathlib.Path, other_key: str) -> _HelperSettles:
    """first's settle sends it to run at once; other's waits for WRITE on its output
    (``other_key``) and sends it to run holding it."""
    return _HelperSettles(
        {
            _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
            _HELPER_OTHER: functools.partial(
                _helper_settled_holding, tmp_path, other_key, _HELPER_OTHER
            ),
        }
    )


@final
class _HelperWaits:
    """Stands for ``concurrent.futures.wait``, the boundary of the engine's thread wait: it
    records the futures of each wait before the real wait starts, so a test can wait for a wait
    on a future (``armed``). While ``unbounded``, which a test may change between waits, it calls
    the real wait with no timeout: only a done future or the engine's wake-up ends a wait, never
    the engine's poll."""

    def __init__(self, *, unbounded: bool) -> None:
        self._wait = concurrent.futures.wait
        self.unbounded = unbounded
        self._waited = list[set[concurrent.futures.Future[object]]]()
        self._changed = threading.Condition()

    def __call__(
        self,
        fs: Iterable[concurrent.futures.Future[object]],
        timeout: float | None = None,
        return_when: str = concurrent.futures.ALL_COMPLETED,
    ) -> tuple[set[concurrent.futures.Future[object]], set[concurrent.futures.Future[object]]]:
        futures = set(fs)
        with self._changed:
            self._waited.append(futures)
            self._changed.notify_all()
        return self._wait(
            futures, timeout=None if self.unbounded else timeout, return_when=return_when
        )

    def count(self) -> int:
        """How many waits have started."""
        with self._changed:
            return len(self._waited)

    def armed(
        self, future: concurrent.futures.Future[types.StageResult], timeout: float, after: int = 0
    ) -> bool:
        """Whether a wait on ``future``, other than the first ``after`` waits, started within
        ``timeout`` seconds."""
        with self._changed:
            return self._changed.wait_for(
                lambda: any(future in waited for waited in self._waited[after:]), timeout
            )


@final
class _HelperHeldStart:
    """Stands for the engine's output stream, its event channel: each event goes on to ``send``,
    but ``stage_name``'s ``stage_started`` event first sets ``reached`` and awaits
    ``at_start``."""

    def __init__(
        self,
        send: MemoryObjectSendStream[OutputEvent],
        stage_name: str,
        at_start: Callable[[], Awaitable[object]],
    ) -> None:
        self.reached = anyio.Event()
        self._send = send
        self._stage_name = stage_name
        self._at_start = at_start

    async def send(self, event: OutputEvent) -> None:
        if event["type"] == "stage_started" and event["stage"] == self._stage_name:
            self.reached.set()
            await self._at_start()
        await self._send.send(event)

    async def aclose(self) -> None:
        await self._send.aclose()


async def _helper_overlap(
    waits: _HelperWaits,
    holder: artifact_lock.LockHandle,
    events: _HelperEvents,
    first_future: concurrent.futures.Future[types.StageResult],
    other_future: concurrent.futures.Future[types.StageResult],
    observed: list[tuple[bool, list[tuple[str, types.CompletionType]]]],
) -> None:
    """Once the run's wait on first's result has started, let go of ``holder``, the WRITE on
    other's output that other's settle waits for; once a wait on other's future has started,
    complete that future, and once other has completed, record whether first was done and the
    stages completed then. Every barrier and future is let go, first's last, however it ends."""
    try:
        assert await anyio.to_thread.run_sync(waits.armed, first_future, 10), (
            "no wait on first's result started"
        )
        holder.release()
        assert await anyio.to_thread.run_sync(waits.armed, other_future, 10), (
            "no wait on other's future started once other was dispatched"
        )
        other_future.set_result(_helper_ran())
        await events.wait_for(lambda: (_HELPER_OTHER, StageStatus.RAN) in events.completed())
        observed.append((first_future.done(), events.completed()))
    finally:
        holder.release()
        for future in (other_future, first_future):
            if not future.done():
                future.set_result(_helper_ran())


async def _helper_cancel_the_run(run: anyio.CancelScope) -> None:
    """The run is cancelled, as a serve stop or a TUI quit cancels it."""
    run.cancel()
    await anyio.lowlevel.checkpoint()


async def _helper_break_the_channel(_run: anyio.CancelScope) -> None:
    """The event channel fails, as a send fails once its receiver is gone."""
    raise anyio.BrokenResourceError(_HELPER_BROKEN)


@pytest.mark.anyio
async def test_dispatch_wakes_a_wait_that_cannot_see_its_new_future(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers. first runs, its worker not yet returned, while other's settle waits for WRITE
    on its output, which another process holds. Once the run's wait on first's result has
    started, with no poll to end it, the lock is let go: other is dispatched and announced, which
    wakes that wait with no result to take, and the next wait takes other's future too. other's
    worker returns, and its result is collected while first still runs: other starts before it
    completes, and each stage completes once."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    other_key = _helper_out_key(pipeline, _HELPER_OTHER)
    monkeypatch.setattr(settle, "settle_stage", _helper_overlap_settles(tmp_path, other_key))
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    waits = _HelperWaits(unbounded=True)
    monkeypatch.setattr(concurrent.futures, "wait", waits)
    holder = _helper_take_write(tmp_path, other_key)
    observed = list[tuple[bool, list[tuple[str, types.CompletionType]]]]()

    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)
            results = dict[str, executor_core.ExecutionSummary]()
            with anyio.fail_after(30):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(
                        _helper_overlap,
                        waits,
                        holder,
                        events,
                        first_future,
                        other_future,
                        observed,
                    )
                    results = await _helper_orchestrate(engine, tmp_path)
                    await events.close()
    finally:
        holder.release()

    assert observed == [(False, [(_HELPER_OTHER, StageStatus.RAN)])], (
        "other's result was not collected while first ran"
    )
    assert events.lifecycle(_HELPER_OTHER) == ["stage_started", "stage_completed"]
    assert sorted(events.completed()) == sorted(
        [(_HELPER_FIRST, StageStatus.RAN), (_HELPER_OTHER, StageStatus.RAN)]
    )
    assert _helper_statuses(results) == dict.fromkeys(
        (_HELPER_FIRST, _HELPER_OTHER), (StageStatus.RAN, "worker completed")
    )
    assert pool.submitted == [_HELPER_FIRST, _HELPER_OTHER]
    assert _helper_write_free(tmp_path, other_key), "other's artifact lock stayed held"


@pytest.mark.anyio
async def test_a_live_rescan_waits_for_the_later_start_announcement(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """first runs under WRITE on its output. Once first has started, other's settle takes WRITE
    on its output, which another process held, and a worker takes other and returns at once,
    but other's start is held on the event channel. The run waits on first's result again, then
    first's worker returns: the run collects first alone, letting first's lock go and keeping
    other's. Once other's start goes through, other is collected: it starts before it
    completes, and each stage completes once."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    keys = {name: _helper_out_key(pipeline, name) for name in (_HELPER_FIRST, _HELPER_OTHER)}
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                name: functools.partial(_helper_settled_holding, tmp_path, key, name)
                for name, key in keys.items()
            }
        ),
    )
    first_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future})
    released = list[str]()
    collected = anyio.Event()

    def _release_consumers(stage_name: str) -> None:
        released.append(stage_name)
        collected.set()

    monkeypatch.setattr(pool, "release_consumers", _release_consumers)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    waits = _HelperWaits(unbounded=False)
    monkeypatch.setattr(concurrent.futures, "wait", waits)
    holder = _helper_take_write(tmp_path, keys[_HELPER_OTHER])
    release_start = anyio.Event()
    seen = list[tuple[list[str], bool, bool, bool]]()

    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)
            send = engine._output_send
            assert send is not None, "the engine owns its output stream"
            channel = _HelperHeldStart(send, _HELPER_OTHER, release_start.wait)
            monkeypatch.setattr(engine, "_output_send", channel)

            async def _complete_first_while_other_is_announced() -> None:
                try:
                    await events.wait_for(lambda: events.started(_HELPER_FIRST))
                    holder.release()
                    await channel.reached.wait()
                    after = waits.count()
                    assert await anyio.to_thread.run_sync(waits.armed, first_future, 10, after), (
                        "the run did not wait again while other's start was held"
                    )
                    first_future.set_result(_helper_ran())
                    await collected.wait()
                    seen.append(
                        (
                            list(released),
                            _helper_write_free(tmp_path, keys[_HELPER_FIRST]),
                            _helper_write_free(tmp_path, keys[_HELPER_OTHER]),
                            events.started(_HELPER_OTHER),
                        )
                    )
                finally:
                    holder.release()
                    release_start.set()
                    if not first_future.done():
                        first_future.set_result(_helper_ran())

            results = dict[str, executor_core.ExecutionSummary]()
            with anyio.fail_after(30):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_complete_first_while_other_is_announced)
                    results = await _helper_orchestrate(engine, tmp_path)
                    await events.close()
    finally:
        holder.release()

    assert seen == [([_HELPER_FIRST], True, False, False)], (
        "the run collected other, or let its lock go, before other's start was announced"
    )
    assert events.lifecycle(_HELPER_OTHER) == ["stage_started", "stage_completed"]
    assert sorted(events.completed()) == sorted(
        [(_HELPER_FIRST, StageStatus.RAN), (_HELPER_OTHER, StageStatus.RAN)]
    )
    assert _helper_statuses(results) == dict.fromkeys(
        (_HELPER_FIRST, _HELPER_OTHER), (StageStatus.RAN, "worker completed")
    )
    assert all(_helper_write_free(tmp_path, key) for key in keys.values())


@pytest.mark.anyio
async def test_a_held_start_lets_its_stage_on_while_an_older_worker_still_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers. first runs, its worker not yet returned. other's settle takes WRITE on its
    output, which another process held, and a worker takes other and returns at once, but other's
    start is held on the event channel. While other is both running and settling, the run waits
    on first's result twice, so a start pass in between meets the full worker count; other is not
    collected and keeps its lock. Then the run's wait loses its poll, and other's start goes
    through while first still runs: other is collected and lets its lock go, and third, which
    reads other's output, runs, all before first's worker returns. second runs once it has."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, consumers=True)
    other_key = _helper_out_key(pipeline, _HELPER_OTHER)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(
                    _helper_settled_holding, tmp_path, other_key, _HELPER_OTHER
                ),
                _HELPER_SECOND: functools.partial(_helper_settled_run, _HELPER_SECOND),
                _HELPER_THIRD: functools.partial(_helper_settled_run, _HELPER_THIRD),
            }
        ),
    )
    first_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    waits = _HelperWaits(unbounded=False)
    monkeypatch.setattr(concurrent.futures, "wait", waits)
    holder = _helper_take_write(tmp_path, other_key)
    release_start = anyio.Event()
    seen = list[tuple[object, ...]]()

    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)
            send = engine._output_send
            assert send is not None, "the engine owns its output stream"
            channel = _HelperHeldStart(send, _HELPER_OTHER, release_start.wait)
            monkeypatch.setattr(engine, "_output_send", channel)

            async def _announce_other_while_first_runs() -> None:
                try:
                    await events.wait_for(lambda: events.started(_HELPER_FIRST))
                    holder.release()
                    await channel.reached.wait()
                    after = waits.count()
                    assert await anyio.to_thread.run_sync(
                        waits.armed, first_future, 10, after + 1
                    ), "the run did not wait twice while other's start was held"
                    seen.append(
                        (
                            {pending.stage_name for pending in engine._futures.values()},
                            set(engine._settling),
                            _helper_write_free(tmp_path, other_key),
                            events.completed(),
                        )
                    )
                    waits.unbounded = True
                    after = waits.count()
                    assert await anyio.to_thread.run_sync(waits.armed, first_future, 10, after), (
                        "no wait without a poll started"
                    )
                    release_start.set()
                    await events.wait_for(
                        lambda: (_HELPER_THIRD, StageStatus.RAN) in events.completed()
                    )
                    seen.append(
                        (
                            first_future.done(),
                            _helper_write_free(tmp_path, other_key),
                            events.completed(),
                        )
                    )
                finally:
                    holder.release()
                    release_start.set()
                    if not first_future.done():
                        first_future.set_result(_helper_ran())

            results = dict[str, executor_core.ExecutionSummary]()
            with anyio.fail_after(30):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_announce_other_while_first_runs)
                    results = await _helper_orchestrate(engine, tmp_path)
                    await events.close()
    finally:
        holder.release()

    assert seen == [
        ({_HELPER_FIRST, _HELPER_OTHER}, {_HELPER_OTHER}, False, []),
        (False, True, [(_HELPER_OTHER, StageStatus.RAN), (_HELPER_THIRD, StageStatus.RAN)]),
    ], "other was collected or let its lock go while held, or waited for first's worker"
    assert events.lifecycle(_HELPER_OTHER) == ["stage_started", "stage_completed"]
    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD]
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))
    assert pool.submitted == [_HELPER_FIRST, _HELPER_OTHER, _HELPER_THIRD, _HELPER_SECOND]


@pytest.mark.anyio
async def test_a_cancel_after_a_full_start_pass_lets_an_unsubmitted_stage_lock_go(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker. first's settle sends it to run holding WRITE on its output, and the worker
    pool's start, which first's dispatch awaits, is held. While first settles, a start pass meets
    the full worker count and starts nothing; the run is then cancelled, and the pool's start
    goes on. No call reaches the pool: first and other each end cancelled once, first's lock is
    let go and no resource stays held. The engine's next run admits both stages, and both run."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    first_key = _helper_out_key(pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(
                    _helper_settled_holding, tmp_path, first_key, _HELPER_FIRST
                ),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            }
        ),
    )
    pool_reached, release_pool = anyio.Event(), anyio.Event()

    async def _hold_the_pool_start() -> None:
        pool_reached.set()
        await release_pool.wait()

    pool = _HelperRunPool(on_start=_hold_the_pool_start)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    full_pass = anyio.Event()

    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        start_pass = engine._start_ready_pass

        async def _pass(scope: engine_mod._RunScope) -> int:
            started = await start_pass(scope)
            if not started and engine._settling == {_HELPER_FIRST}:
                full_pass.set()
            return started

        monkeypatch.setattr(engine, "_start_ready_pass", _pass)
        events = _HelperEvents(engine)

        async def _cancel_after_the_full_pass() -> None:
            try:
                await pool_reached.wait()
                await full_pass.wait()
                await engine._handle_cancel_requested()
            finally:
                release_pool.set()

        cancelled = dict[str, executor_core.ExecutionSummary]()
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_cancel_after_the_full_pass)
                cancelled = await _helper_orchestrate(engine, tmp_path, max_workers=1)
                # Checked before the next run: its settle would wait forever on a lock left held
                assert (
                    list(pool.submitted),
                    _helper_write_free(tmp_path, first_key),
                    _helper_resources_free(engine),
                ) == ([], True, True), (
                    "a call reached the pool after the cancel, or first's lock or a resource "
                    "stayed held"
                )
                # The engine resets both as it starts each run it takes from its queue
                engine._cancel_event = anyio.Event()
                engine._run_state = engine_mod._RunState.RUNNING
                results = await _helper_orchestrate(engine, tmp_path, max_workers=1)
                await events.close()

    names = [_HELPER_FIRST, _HELPER_OTHER]
    assert sorted(events.completed()) == sorted(
        [(name, StageStatus.CANCELLED) for name in names]
        + [(name, StageStatus.RAN) for name in names]
    ), "a stage did not end once in each run"
    assert {name: result["status"] for name, result in cancelled.items()} == dict.fromkeys(
        names, StageStatus.CANCELLED
    )
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))
    assert pool.submitted == names
    assert _helper_write_free(tmp_path, first_key), "first's lock stayed held after the next run"


@final
class _HelperManager:
    """Stands for the pool's output-queue manager: an in-process queue, and a shutdown that has
    nothing to stop."""

    def Queue(self) -> queue.Queue[object]:  # noqa: N802 - the name of SyncManager's own method
        return queue.Queue()

    def shutdown(self) -> None:
        pass


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cancel",
    [
        pytest.param(_helper_cancel_the_task, id="task-cancelled"),
        pytest.param(_helper_request_a_cancel, id="cancel-requested"),
    ],
)
async def test_a_run_cancelled_while_the_pool_spawns_its_output_manager_ends_after_the_spawn(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: Callable[[Engine, anyio.CancelScope], Awaitable[None]],
) -> None:
    """first's settle sends it to run holding WRITE on its output, other's sends it to run
    holding nothing. The first dispatch starts the worker pool: its check of the workers' imports,
    then the output-queue manager's spawn (``executor_core.create_manager``), which here goes on
    until the cancel has landed, as a slow spawn does, on a worker thread, so the event loop goes
    on and the cancel lands during the spawn. The run ends once the spawn has, no stage reaches a
    worker, neither stage runs, and first's lock is let go."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    first_key = _helper_out_key(pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(
                    _helper_settled_holding, tmp_path, first_key, _HELPER_FIRST
                ),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            }
        ),
    )
    order = list[str]()
    spawning = threading.Event()
    spawn_may_end = threading.Event()
    submitted = list[object]()

    def _check(
        root: pathlib.Path | None,
        loader_modules: Collection[str],
        children: Mapping[str, admission.ChildModules],
        foresee: lock.ForeseenStores | None,
    ) -> None:
        order.append("check")

    def _held_spawn() -> _HelperManager:
        order.append("manager")
        spawning.set()
        assert spawn_may_end.wait(30), "the test let the spawn end"
        order.append("spawned")
        return _HelperManager()

    def _submit(*args: object, **_kwargs: object) -> concurrent.futures.Future[None]:
        submitted.append(args)
        raise AssertionError("a stage reached a worker after its run was cancelled")

    monkeypatch.setattr(admission, "refuse_hidden_dependencies", _check)
    monkeypatch.setattr(executor_core, "create_manager", _held_spawn)
    monkeypatch.setattr(executor_core, "submit", _submit)
    results = dict[str, executor_core.ExecutionSummary]()
    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        events = _HelperEvents(engine)
        run = anyio.CancelScope()

        async def _cancel_during_the_spawn() -> None:
            assert await anyio.to_thread.run_sync(spawning.wait, 30), "the manager's spawn began"
            await cancel(engine, run)
            order.append("cancelled")
            spawn_may_end.set()

        with anyio.fail_after(60):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_cancel_during_the_spawn)
                with run:
                    results = await _helper_orchestrate(engine, tmp_path)
                order.append("ended")
                await events.close()

    assert order == ["check", "manager", "cancelled", "spawned", "ended"], order
    assert submitted == [], submitted
    assert not any(status == StageStatus.RAN for _, status in events.completed()), (
        events.completed()
    )
    for name in (_HELPER_FIRST, _HELPER_OTHER):
        assert name not in results or _helper_statuses(results)[name] == (
            StageStatus.CANCELLED,
            "cancelled",
        ), results
    assert _helper_write_free(tmp_path, first_key), "an artifact lock on first's output is held"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("at_start", "ended"),
    [
        pytest.param(_helper_cancel_the_run, (True, list[str]()), id="cancelled"),
        pytest.param(
            _helper_break_the_channel, (False, [_HELPER_BROKEN]), id="announcement_failed"
        ),
    ],
)
async def test_a_partial_handoff_keeps_locks_until_the_worker_stops(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    at_start: Callable[[anyio.CancelScope], Awaitable[None]],
    ended: tuple[bool, list[str]],
) -> None:
    """One worker. first's settle holds WRITE on its output and a worker takes first, but its
    start announcement is cut short on the event channel: the run is cancelled there, or the
    channel fails. The worker owns the call: first gets no result while it may still write, the
    run ends, by its cancel or with the channel's error, and its cleanup stops the workers while
    first's lock is still held, letting it go only then."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    first_key = _helper_out_key(pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(
                    _helper_settled_holding, tmp_path, first_key, _HELPER_FIRST
                ),
                _HELPER_OTHER: functools.partial(_helper_settled_cached, _HELPER_OTHER),
            }
        ),
    )
    pool = _HelperRunPool(futures={_HELPER_FIRST: concurrent.futures.Future[types.StageResult]()})
    held_at_stop = list[bool]()

    def _hard_cancel() -> None:
        held_at_stop.append(not _helper_write_free(tmp_path, first_key))
        pool.in_run = False

    monkeypatch.setattr(pool, "hard_cancel", _hard_cancel)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    run = anyio.CancelScope()
    errors = list[str]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        send = engine._output_send
        assert send is not None, "the engine owns its output stream"
        monkeypatch.setattr(
            engine,
            "_output_send",
            _HelperHeldStart(send, _HELPER_FIRST, functools.partial(at_start, run)),
        )
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                try:
                    with run:
                        await _helper_orchestrate(engine, tmp_path, max_workers=1)
                except anyio.BrokenResourceError as error:
                    errors.append(str(error))
                await events.close()

    assert (run.cancelled_caught, errors) == ended
    assert held_at_stop == [True], "the workers were not stopped while first's lock was held"
    assert _helper_write_free(tmp_path, first_key), "first's artifact lock stayed held"
    assert events.entered(_HELPER_FIRST, StageExecutionState.RUNNING)
    assert (events.lifecycle(_HELPER_FIRST), events.completed()) == ([], []), (
        "a stage whose worker may still write got a result"
    )
    assert pool.submitted == [_HELPER_FIRST]


@pytest.mark.anyio
async def test_progress_wait_does_not_leak_into_a_later_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run with one worker is cancelled while its wait on first's result is under way, as a
    serve stop or a TUI quit cancels it. The engine's next run, with two workers, waits afresh:
    other is dispatched while that run's wait on first's result is under way, with no poll to end
    it, and other's result is collected while first still runs."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    other_key = _helper_out_key(pipeline, _HELPER_OTHER)
    monkeypatch.setattr(settle, "settle_stage", _helper_overlap_settles(tmp_path, other_key))
    cancelled_future = concurrent.futures.Future[types.StageResult]()
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    futures = {_HELPER_FIRST: cancelled_future}
    pool = _HelperRunPool(futures=futures)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observing = _HelperWaits(unbounded=False)
    monkeypatch.setattr(concurrent.futures, "wait", observing)
    waits = _HelperWaits(unbounded=True)
    holder = _helper_take_write(tmp_path, other_key)
    run = anyio.CancelScope()
    observed = list[tuple[bool, list[tuple[str, types.CompletionType]]]]()

    async def _cancel_once_the_wait_runs() -> None:
        assert await anyio.to_thread.run_sync(observing.armed, cancelled_future, 10), (
            "no wait on first's result started"
        )
        run.cancel()

    try:
        async with Engine(pipeline=pipeline) as engine:
            events = _HelperEvents(engine)
            results = dict[str, executor_core.ExecutionSummary]()
            with anyio.fail_after(30):
                async with anyio.create_task_group() as tg:
                    tg.start_soon(events.capture)
                    tg.start_soon(_cancel_once_the_wait_runs)
                    with run:
                        await _helper_orchestrate(engine, tmp_path, max_workers=1)
                    futures.update({_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
                    monkeypatch.setattr(concurrent.futures, "wait", waits)
                    tg.start_soon(
                        _helper_overlap,
                        waits,
                        holder,
                        events,
                        first_future,
                        other_future,
                        observed,
                    )
                    results = await _helper_orchestrate(engine, tmp_path)
                    await events.close()
    finally:
        holder.release()

    assert run.cancelled_caught, "the first run should end by its cancel"
    assert observed == [(False, [(_HELPER_OTHER, StageStatus.RAN)])], (
        "other's result was not collected while first ran"
    )
    assert events.lifecycle(_HELPER_OTHER) == ["stage_started", "stage_completed"]
    assert _helper_statuses(results) == dict.fromkeys(
        (_HELPER_FIRST, _HELPER_OTHER), (StageStatus.RAN, "worker completed")
    )
    assert pool.submitted == [_HELPER_FIRST, _HELPER_FIRST, _HELPER_OTHER]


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


def _helper_count_output_edited(engine: Engine, root: pathlib.Path) -> None:
    """count/s completed, then its output was edited in place: the same size, and its
    modification time set back."""
    _helper_count_completed(engine, root)
    (output,) = (path for path, seen in engine._watch_output_stats.items() if seen.entries[path])
    before = output.stat()
    time.sleep(0.02)  # past the clock step of the write
    output.write_text(output.read_text()[::-1])
    os.utime(output, ns=(before.st_atime_ns, before.st_mtime_ns))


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
        pytest.param(
            _CountCase(
                ["$output"],
                _helper_count_output_edited,
                ["Data changed: 1 file(s) affect 1 stage(s)"],
                [["count/u"]],
                [],
            ),
            id="output-edited-and-set-back",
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
            await engine._reload_registry()

        assert caught.value is _CONFIG_LOADER_FAILURE, f"the reload raised {caught.value!r}"
        assert engine._require_pipeline() is pipeline, "the reload replaced the pipeline"
        assert engine.pipeline_error is None, "the reload was rejected"
    assert config.get_merged_config() is previous_config, "the merged config changed"


# p/a writes FILE into its directory output data/p/a, which p/b reads, so the DAG orders p/b after
# it. p/b drops its worker's import caches first: a worker that met data/p/a missing still finds
# what p/a wrote.
_WRITTEN_MODULE_PIPELINE = """\
import importlib
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a() -> Annotated[dict[str, str], directory]:
A_LOOKUP    return {"FILE": "VALUE = 1\\n"}


@stage
def b(files: dict[str, str]) -> str:
    importlib.invalidate_caches()
    import B_MODULE

    return str(len(files)) + B_MODULE.__name__


with Pipeline("p") as pipeline:
    b(a())
"""
_WRITTEN_MODULE_REFUSAL = (
    "imports user module 'vrgen_mod' in its body, but pipeline discovery did not load it"
)


class _WrittenModuleRow(NamedTuple):
    lookup: str
    """The module p/a's body looks up before it returns, or none."""
    module: str
    """The module p/b's body imports."""
    file: str
    """The file p/a writes into data/p/a."""
    on_path: bool
    """data/p/a is on every command's PYTHONPATH; else a root link vrgen_mod names it."""


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_WrittenModuleRow("", "vrgen_mod", "vrgen_mod.py", True), id="WM1"),
        pytest.param(_WrittenModuleRow("vrgen_mod", "vrgen_mod", "vrgen_mod.py", True), id="WM1A"),
        pytest.param(_WrittenModuleRow("json", "json", "vrgen_mod.py", True), id="WM0"),
        pytest.param(_WrittenModuleRow("vrgen_mod", "vrgen_mod", "__init__.py", False), id="WL1A"),
    ],
)
def test_a_workers_output_is_located_before_the_next_stages_body_import(
    tmp_path: pathlib.Path, row: _WrittenModuleRow
) -> None:
    """On a first run, p/a's worker writes vrgen_mod where nothing stood: a module in a
    PYTHONPATH directory (``WM1``), also after p/a's own lookup found it missing (``WM1A``), or a
    package behind a root link (``WL1A``). The run decides p/b as a fresh ``pivot run p/b``
    does once the module stands: it refuses p/b's body import. ``WM0`` imports a library module
    instead: the run runs p/b, and the fresh run skips it with the run's key."""
    root, home = helpers.git_project(tmp_path)
    lookup = (
        f"    try:\n        import {row.lookup}\n    except ModuleNotFoundError:\n        pass\n"
        if row.lookup
        else ""
    )
    (root / "pipeline.py").write_text(
        _WRITTEN_MODULE_PIPELINE.replace("A_LOOKUP", lookup)
        .replace("FILE", row.file)
        .replace("B_MODULE", row.module)
    )
    output = root / "data" / "p" / "a"
    env = dict[str, str | None]()
    if row.on_path:
        env["PYTHONPATH"] = os.pathsep.join([str(output), os.environ["PYTHONPATH"]])
    else:
        (root / "vrgen_mod").symlink_to("data/p/a", target_is_directory=True)

    ran = helpers.run_pivot(root, home, "repro", "--jsonl", extra_env=env)
    fresh = helpers.run_pivot(root, home, "run", "p/b", "--jsonl", extra_env=env)

    shown = ran.stdout + ran.stderr + fresh.stdout + fresh.stderr
    first = helpers.completed_stages(ran.stdout)
    assert first["p/a"]["outcome"] == "run", shown
    assert (output / row.file).read_text() == "VALUE = 1\n"
    again = helpers.completed_stages(fresh.stdout)["p/b"]
    if row.module == "vrgen_mod":
        assert again["outcome"] == "cannot_run", shown
        assert _WRITTEN_MODULE_REFUSAL in str(again["reason"]), shown
        decided = [first["p/b"].get(key) for key in ("outcome", "run_key", "reason")]
        assert decided == [again.get(key) for key in ("outcome", "run_key", "reason")], shown
    else:
        assert first["p/b"]["outcome"] == "run", shown
        assert (again["outcome"], again["run_key"]) == ("skip", first["p/b"]["run_key"]), shown


@final
class _RefusingFinder:
    """A meta path finder whose first cache drop raises, as a third-party finder's can; later
    drops pass, so the test's cleanup can drop the caches."""

    def __init__(self) -> None:
        self.refused = False

    def find_spec(self, *_args: object) -> None:
        return None

    def invalidate_caches(self) -> None:
        if not self.refused:
            self.refused = True
            raise RuntimeError("finder refused invalidation")


@pytest.mark.parametrize(
    ("fails", "invalidation_fails", "raised"),
    [
        pytest.param(False, False, None, id="published"),
        pytest.param(True, False, "checkout failed", id="failed-after-publication"),
        pytest.param(False, True, "finder refused", id="published-and-invalidation-fails"),
        pytest.param(True, True, "checkout failed", id="publication-and-invalidation-fail"),
    ],
)
def test_a_coordinator_checkout_is_located_after_the_output_is_published(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
    invalidation_fails: bool,
    raised: str | None,
) -> None:
    """A commit beside a running pass replaces p/a's directory by a link to its cache tree.
    A settle in the gap after the removal records vrgen_mod missing; once the link is published,
    the next settle must refuse its body import, as a new pass does. That holds also where an
    import finder refuses to drop its caches once the link is published: the commit raises the
    checkout's own failure, else the finder's."""
    pipeline = helpers.discover_project(
        tmp_path,
        monkeypatch,
        {},
        _WRITTEN_MODULE_PIPELINE.replace("A_LOOKUP", "")
        .replace("FILE", "vrgen_mod.py")
        .replace("B_MODULE", "vrgen_mod"),
    )
    root = tmp_path / "project"
    store = store_mod.WorkspaceStore(
        root,
        pipeline.name,
        pipeline.input_bindings,
        cache_dir=root / ".pivot" / "cache" / "files",
        checkout_modes=[config.CheckoutMode.SYMLINK],
    )
    (ref,) = pipeline.get_stage("p/a")["outs"]
    output = store.resolve_display_path(ref)
    output.mkdir(parents=True)
    (output / "vrgen_mod.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(output))
    prepared = store.prepare_commit(ref, output)
    removed = cache._remove_checked
    before = list[dict[str, str]]()

    def remove_then_settle(
        path: pathlib.Path, check: Callable[[pathlib.Path], None], token: str | None
    ) -> None:
        removed(path, check, token)
        assert path == output and not output.exists()
        before.append(pipeline.ensure_fingerprint("p/b"))

    monkeypatch.setattr(cache, "_remove_checked", remove_then_settle)
    publish = cache.store_hashed_output

    def publish_then(*args: Any, **kwargs: Any) -> None:
        publish(*args, **kwargs)
        if invalidation_fails:
            monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, _RefusingFinder()])
        if fails:
            raise OSError(errno.ENOSPC, "checkout failed after publication")

    monkeypatch.setattr(cache, "store_hashed_output", publish_then)

    with fingerprint.fingerprint_pass():
        if raised is None:
            store.finish_commit(ref, output, prepared)
        else:
            with pytest.raises(Exception, match=raised):
                store.finish_commit(ref, output, prepared)
        assert output.is_symlink()
        assert (output / "vrgen_mod.py").read_text() == "VALUE = 1\n"
        assert len(before) == 1
        with pytest.raises(exceptions.PivotError, match="imports user module 'vrgen_mod'"):
            pipeline.ensure_fingerprint("p/b")

    with pytest.raises(exceptions.PivotError, match="imports user module 'vrgen_mod'"):
        pipeline.ensure_fingerprint("p/b")


def _helper_worker_died() -> concurrent.futures.Future[types.StageResult]:
    future = concurrent.futures.Future[types.StageResult]()
    future.set_exception(RuntimeError("worker died"))
    return future


def _helper_worker_ran() -> concurrent.futures.Future[types.StageResult]:
    future = concurrent.futures.Future[types.StageResult]()
    future.set_result(_helper_ran())
    return future


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("result", "reason"),
    [
        pytest.param(_helper_worker_died, "worker died", id="worker-failed"),
        pytest.param(_helper_worker_ran, "finder refused invalidation", id="worker-ran"),
    ],
)
async def test_a_workers_result_is_taken_where_the_note_of_its_writes_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    result: Callable[[], concurrent.futures.Future[types.StageResult]],
    reason: str,
) -> None:
    """An import finder refuses the cache drop of the note of first's worker's writes. first
    fails with its worker's own error where the worker raised, else with the finder's; other
    still runs, and the run ends."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    pool = _HelperRunPool(futures={_HELPER_FIRST: result()})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    finder = _RefusingFinder()
    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, finder])

    async with Engine(pipeline=pipeline) as engine:
        with anyio.fail_after(30):
            results = await _helper_orchestrate(engine, tmp_path, max_workers=1)

    assert finder.refused, "the note of first's worker's writes was made"
    assert pool.submitted == [_HELPER_FIRST, _HELPER_OTHER], pool.submitted
    assert results[_HELPER_FIRST]["status"] == StageStatus.FAILED, results
    assert reason in results[_HELPER_FIRST]["reason"], results
    assert results[_HELPER_OTHER]["status"] == StageStatus.RAN, results


# =============================================================================
# Settling ahead while every worker is busy, and the output summary read
# =============================================================================


def _helper_take_read(tmp_path: pathlib.Path, key: str) -> artifact_lock.LockHandle:
    """READ on artifact ``key`` in the project at ``tmp_path``, as a stage that reads it holds."""
    service = artifact_lock.LocalFlockLockService(tmp_path / ".pivot" / "locks")
    return service.acquire_many(
        [artifact_lock.LockRequest(key=key, mode=artifact_lock.LockMode.READ)]
    )


def _helper_hash_entry(path: pathlib.Path) -> types.FileHashEntry:
    """A hash of ``path`` as it is on disk, as a settle that read it hands it back."""
    return (str(path), *cache.file_hash_fields(path.stat()), "0123456789abcdef")


def _helper_hash_saved(tmp_path: pathlib.Path, path: pathlib.Path) -> bool:
    """Whether the state database of the project at ``tmp_path`` holds a hash of ``path`` as it
    is on disk."""
    with state_mod.StateDB(tmp_path / ".pivot", readonly=True) as state_db:
        return state_db.get(path, path.stat()) is not None


def _helper_worker_failed() -> types.StageResult:
    """What a worker whose stage raised returns."""
    return types.StageResult(
        status=StageStatus.FAILED, reason="worker failed", input_hash=None, output_lines=[]
    )


def _helper_ran_writing(stage_name: str) -> types.StageResult:
    """What a worker that ran ``stage_name`` returns, filing its run-cache row
    (``_helper_row_writes``)."""
    return types.StageResult(
        status=StageStatus.RAN,
        reason="worker completed",
        input_hash=None,
        output_lines=[],
        deferred_writes=_helper_row_writes(stage_name),
    )


def _helper_lifecycle(events: _HelperEvents, stage_name: str) -> list[tuple[object, ...]]:
    """What a consumer reads of ``stage_name``'s course, in order: each state it entered with the
    one it left, its start, and its end with its status and reason."""
    seen = list[tuple[object, ...]]()
    for event in events.events:
        if event["type"] == "stage_state_changed" and event["stage"] == stage_name:
            seen.append((event["type"], event["state"], event["previous_state"]))
        elif event["type"] == "stage_started" and event["stage"] == stage_name:
            seen.append((event["type"],))
        elif event["type"] == "stage_completed" and event["stage"] == stage_name:
            seen.append((event["type"], event["status"], event["reason"]))
    return seen


def _helper_states(events: _HelperEvents, stage_name: str) -> list[StageExecutionState]:
    """Each state ``stage_name`` entered, in order."""
    return [
        event["state"]
        for event in events.events
        if event["type"] == "stage_state_changed" and event["stage"] == stage_name
    ]


async def _helper_called(settles: _HelperSettles, count: int) -> None:
    """Wait until ``count`` settles were called, then a while longer, in which a further settle
    the engine would start is called too."""
    with anyio.fail_after(10):
        while len(settles.calls) < count:
            await anyio.sleep(0.01)
    await anyio.sleep(0.3)


@final
class _HelperAheadSettles:
    """Stands for ``settle.settle_stage``: each stage ``settles`` names settles as its function
    there says; every other settles as ``real`` settles it, telling ``waiting`` each time an
    artifact lock is not free before the engine's own status callback, and the outcome of its
    decision, or the name of the error it raised, is recorded."""

    def __init__(
        self, real: Callable[..., settle.Settled], settles: dict[str, Callable[[], settle.Settled]]
    ) -> None:
        self.real = real
        self.settles = settles
        self.waiting = threading.Event()
        self.outcomes = dict[str, str]()
        self._lock = threading.Lock()

    def __call__(
        self,
        stage_name: str,
        request: settle.SettleRequest,
        cache_dir: pathlib.Path,
        *,
        remote: run_cache.RemoteRef | None,
        remote_unreachable: threading.Event,
        producers: decision_inputs.Producers | None = None,
        on_lock_status: artifact_lock.StatusCallback | None = None,
        remote_logs: list[str] | None = None,
        read_dbs: decision_inputs.StateDBs | None = None,
        stop: threading.Event | None = None,
        asker: undeclared.Asker | None = None,
    ) -> settle.Settled:
        if stage_name in self.settles:
            return self.settles[stage_name]()

        def _status(key: str, mode: artifact_lock.LockMode, elapsed: float) -> None:
            self.waiting.set()
            if on_lock_status is not None:
                on_lock_status(key, mode, elapsed)

        try:
            settled = self.real(
                stage_name,
                request,
                cache_dir,
                remote=remote,
                remote_unreachable=remote_unreachable,
                producers=producers,
                on_lock_status=_status,
                remote_logs=remote_logs,
                read_dbs=read_dbs,
                stop=stop,
                asker=asker,
            )
        except BaseException as error:
            with self._lock:
                self.outcomes[stage_name] = type(error).__name__
            raise
        with self._lock:
            self.outcomes[stage_name] = settled.decision.outcome
        return settled


@final
class _HelperStatesAt(logging.Handler):
    """A handler of the engine's logger that notes, as the engine logs ``line``, the state the
    engine last announced for ``stage_name`` (its ``stage_state_changed`` events), None for none.
    The events are read as the engine emits them (``watching``), not as a reader of the output
    stream takes them, which may come later."""

    def __init__(self, stage_name: str, line: str) -> None:
        super().__init__()
        self._stage_name = stage_name
        self._line = line
        self._announced: StageExecutionState | None = None
        self.states = list[StageExecutionState | None]()

    def watching(
        self, emit: Callable[[OutputEvent], Awaitable[None]]
    ) -> Callable[[OutputEvent], Awaitable[None]]:
        """``emit``, the engine's ``Engine.emit``, noting each state it announces for the stage."""

        async def _emit(event: OutputEvent) -> None:
            if event["type"] == "stage_state_changed" and event["stage"] == self._stage_name:
                self._announced = event["state"]
            await emit(event)

        return _emit

    @override
    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == self._line:
            self.states.append(self._announced)


def _helper_late_missed() -> settle.Settled:
    """late's settle that sends it to run, its row read having found no row."""
    return _helper_settled_run(_HELPER_LATE)._replace(remote_miss=_HELPER_ROW_MISS)


@pytest.mark.anyio
async def test_a_stage_settles_ahead_while_every_worker_is_busy_and_starts_as_one_frees(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers and five stages that read nothing. While first and other run, late and spare
    settle, one for each running stage, and stay ready; extra does not settle. Once first's worker
    returns, the stage that settled for it starts, and extra settles for that stage. A stage that
    settled ahead is announced and runs as any stage is, after the result that freed its worker:
    late's row read logged a library warning and found no row, and late logs the line naming
    that miss and shows the warning's line only once it is PREPARING."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True, spares=True)
    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE, _HELPER_SPARE, _HELPER_EXTRA]
    futures = {name: concurrent.futures.Future[types.StageResult]() for name in names}
    extra_after_first = list[bool]()

    def _extra() -> settle.Settled:
        extra_after_first.append(futures[_HELPER_FIRST].done())
        return _helper_settled_run(_HELPER_EXTRA)

    settles = _HelperSettles(
        {
            **{name: functools.partial(_helper_settled_run, name) for name in names},
            _HELPER_EXTRA: _extra,
            _HELPER_LATE: _helper_late_missed,
        },
        logged={_HELPER_LATE: [_HELPER_ROW_WARNING]},
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    pool = _HelperRunPool(futures=futures)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[object, ...]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        missed = _HelperStatesAt(_HELPER_LATE, _HELPER_ROW_MISS)
        monkeypatch.setattr(engine, "emit", missed.watching(engine.emit))
        monkeypatch.setattr(logging.getLogger(engine_mod.__name__), "handlers", [missed])

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_FIRST) and events.started(_HELPER_OTHER)
                )
                await _helper_called(settles, 4)
                observed.append(
                    (
                        sorted(settles.calls),
                        [engine._get_stage_state(name) for name in names[2:]],
                        sorted(pool.submitted),
                    )
                )
                futures[_HELPER_FIRST].set_result(_helper_ran())
                await _helper_called(settles, 5)
            finally:
                for future in futures.values():
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    assert observed == [
        (
            sorted([_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE, _HELPER_SPARE]),
            [StageExecutionState.READY] * 3,
            sorted([_HELPER_FIRST, _HELPER_OTHER]),
        )
    ], "a stage settled ahead left the ready state, or more stages settled ahead than ran"
    assert extra_after_first == [True], "extra settled before a worker returned"
    assert missed.states == [StageExecutionState.PREPARING], (
        "late's miss line was logged before its PREPARING, or not once"
    )
    first_end = next(
        index for index, event in enumerate(events.events) if event["type"] == "stage_completed"
    )
    for name in (_HELPER_LATE, _HELPER_SPARE):
        assert _helper_states(events, name) == [
            StageExecutionState.READY,
            StageExecutionState.PREPARING,
            StageExecutionState.RUNNING,
            StageExecutionState.COMPLETED,
        ], name
        assert events.lifecycle(name) == ["stage_started", "stage_completed"], name
        preparing = next(
            index
            for index, event in enumerate(events.events)
            if event["type"] == "stage_state_changed"
            and event["stage"] == name
            and event["state"] == StageExecutionState.PREPARING
        )
        assert preparing > first_end, f"{name} was announced before a worker returned"
        if name == _HELPER_LATE:
            lines = [
                index
                for index, event in enumerate(events.events)
                if event["type"] == "log_line" and event["stage"] == name
            ]
            assert len(lines) == 1 and lines[0] > preparing, (
                "late's row read line came before its PREPARING, or not once"
            )
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))
    assert sorted(pool.submitted) == sorted(names)


async def _helper_fail_first(
    _engine: Engine, _run: anyio.CancelScope, first: concurrent.futures.Future[types.StageResult]
) -> None:
    """Fail first's worker, so the run starts no more stages (fail-fast)."""
    first.set_result(_helper_worker_failed())


async def _helper_cancel_requested(
    engine: Engine, run: anyio.CancelScope, _first: concurrent.futures.Future[types.StageResult]
) -> None:
    """Cancel the run as a `cancel` request does."""
    await _helper_request_a_cancel(engine, run)


async def _helper_cancel_then_collect_first(
    engine: Engine, run: anyio.CancelScope, first: concurrent.futures.Future[types.StageResult]
) -> None:
    """Cancel the run as a `cancel` request does, which leaves the run's stop on new starts
    (``Scheduler.stop_starting_new``) unset, then let first's worker return, so first's result
    is taken and the stage that settles ahead for it may take its place."""
    await _helper_request_a_cancel(engine, run)
    first.set_result(_helper_ran())


async def _helper_run_stopped(
    engine: Engine, run: anyio.CancelScope, _first: concurrent.futures.Future[types.StageResult]
) -> None:
    """Cancel the run's task, which stops the run (``Engine._settle_stop``)."""
    await _helper_cancel_the_task(engine, run)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("end", "ended"),
    [
        pytest.param(
            _helper_fail_first,
            _HELPER_BLOCKED,
            id="fail-fast",
        ),
        pytest.param(_helper_cancel_requested, (StageStatus.CANCELLED, "cancelled"), id="cancel"),
        pytest.param(_helper_run_stopped, None, id="stop"),
    ],
)
async def test_a_stage_settled_ahead_and_never_started_ends_as_one_never_settled(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    end: Callable[
        [Engine, anyio.CancelScope, concurrent.futures.Future[types.StageResult]],
        Awaitable[None],
    ],
    ended: tuple[StageStatus, object] | None,
) -> None:
    """Two workers and five stages that read nothing; first and other run. late's settle sends it
    to run holding WRITE on its output, with a hash it read; spare's sends it to run; extra never
    settles. A fail-fast, a cancel or a stop of the run then lands while late waits for a worker:
    late gets the events and the result extra gets, never reaches the pool, its lock is let go,
    the hash it read is not saved, and neither the line naming its row read's miss nor the line
    of the library warning that read logged shows."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True, spares=True)
    note = tmp_path / "note.txt"
    note.write_text("note")
    late_key = _helper_out_key(pipeline, _HELPER_LATE)

    def _late() -> settle.Settled:
        return _helper_settled_run(_HELPER_LATE, _helper_take_write(tmp_path, late_key))._replace(
            file_hash_entries=[_helper_hash_entry(note)], remote_miss=_HELPER_ROW_MISS
        )

    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE, _HELPER_SPARE, _HELPER_EXTRA]
    settles = _HelperSettles(
        {
            **{name: functools.partial(_helper_settled_run, name) for name in names},
            _HELPER_LATE: _late,
        },
        logged={_HELPER_LATE: [_HELPER_ROW_WARNING]},
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[object, ...]]()

    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        events = _HelperEvents(engine)
        missed = _HelperStatesAt(_HELPER_LATE, _HELPER_ROW_MISS)
        monkeypatch.setattr(engine, "emit", missed.watching(engine.emit))
        monkeypatch.setattr(logging.getLogger(engine_mod.__name__), "handlers", [missed])
        run = anyio.CancelScope()

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_FIRST) and events.started(_HELPER_OTHER)
                )
                await _helper_called(settles, 4)
                observed.append(
                    (
                        sorted(settles.calls),
                        engine._get_stage_state(_HELPER_LATE),
                        _helper_write_free(tmp_path, late_key),
                        sorted(pool.submitted),
                    )
                )
                await end(engine, run, first_future)
            finally:
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                with run:
                    results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                await events.close()

    assert observed == [
        (
            sorted([_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE, _HELPER_SPARE]),
            StageExecutionState.READY,
            False,
            sorted([_HELPER_FIRST, _HELPER_OTHER]),
        )
    ], "late did not settle ahead holding its lock, or left the ready state"
    assert _helper_lifecycle(events, _HELPER_LATE) == _helper_lifecycle(events, _HELPER_EXTRA), (
        "late's events differ from those of extra, which never settled"
    )
    statuses = _helper_statuses(results)
    assert (statuses.get(_HELPER_LATE), statuses.get(_HELPER_EXTRA)) == (ended, ended), results
    assert _HELPER_EXTRA not in settles.calls, settles.calls
    assert _HELPER_LATE not in pool.submitted, pool.submitted
    assert _helper_write_free(tmp_path, late_key), "late's lock stayed held"
    assert not _helper_hash_saved(tmp_path, note), "the hash late's settle read was saved"
    assert missed.states == [], "late's miss line was logged though late never started"
    assert [event for event in events.events if event["type"] == "log_line"] == [], (
        "late's row read line was shown though late never started"
    )


def _helper_stopped() -> settle.Settled:
    """A settle the run's stop ended (``exceptions.RunStopped``), as it does a row read."""
    raise exceptions.RunStopped


@pytest.mark.anyio
async def test_a_stage_started_while_its_settle_ahead_reads_shows_its_lines_once_the_stop_ends_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers; first and other run. late settles ahead, and its row read logs a library
    warning and waits. Both workers return, so late starts while its settle is under way; a
    cancel then stops the run, which ends that read (``exceptions.RunStopped``): late, which
    started, ends cancelled and shows its read's line once, after its PREPARING, as a stage in
    its turn that the stop ends does."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    entered, release = threading.Event(), threading.Event()
    settles = _HelperSettles(
        {
            _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
            _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            _HELPER_LATE: _helper_held_until(entered, release, _helper_stopped),
        },
        logged={_HELPER_LATE: [_HELPER_ROW_WARNING]},
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                assert await anyio.to_thread.run_sync(entered.wait, 10), "late did not settle"
                first_future.set_result(_helper_ran())
                other_future.set_result(_helper_ran())
                with anyio.fail_after(10):
                    await events.wait_for(
                        lambda: events.entered(_HELPER_LATE, StageExecutionState.PREPARING)
                    )
                await engine._handle_cancel_requested()
            finally:
                release.set()
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    preparing = next(
        index
        for index, event in enumerate(events.events)
        if event["type"] == "stage_state_changed"
        and event["stage"] == _HELPER_LATE
        and event["state"] == StageExecutionState.PREPARING
    )
    shown = [
        (index, event["line"])
        for index, event in enumerate(events.events)
        if event["type"] == "log_line" and event["stage"] == _HELPER_LATE
    ]
    assert [line for index, line in shown if index > preparing] == [_HELPER_ROW_WARNING], (
        "late's row read line was not shown once after its PREPARING"
    )
    assert len(shown) == 1, shown
    assert _helper_statuses(results).get(_HELPER_LATE) == (StageStatus.CANCELLED, "cancelled")
    assert _HELPER_LATE not in pool.submitted, pool.submitted


@final
class _HelperStatOs:
    """`os` as `worker_pool` uses it, with `stat` standing in for `os.stat`."""

    def __init__(self, stat: Callable[[str], os.stat_result]) -> None:
        self.stat = stat

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - forwards to `os`
        return getattr(os, name)


@final
class _HelperRecordUnderStat:
    """A pool's record of a worker's user-code files: `WorkerPool`'s own, of `real`, run while
    each `os.stat` `worker_pool` makes is refused for want of file descriptors, which
    `worker_pool` passes on to its caller; each report and each path the record stats are
    noted."""

    def __init__(self, real: worker_pool_mod.WorkerPool) -> None:
        self._real = real
        self.reports = list[list[str]]()
        self.statted = list[str]()

    def _refused_stat(self, path: str) -> os.stat_result:
        self.statted.append(path)
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)

    def __call__(self, paths: list[str]) -> None:
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(worker_pool_mod, "os", _HelperStatOs(self._refused_stat))
            self._real.record_user_code_files(paths)
        self.reports.append(paths)


@pytest.mark.anyio
async def test_a_stage_whose_user_code_files_no_stat_reaches_completes_and_the_run_ends(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """first's worker returns a result that reports a module of the archive `lib.zip` as a
    user-code file it imported, and every call to `worker_pool.os.stat` while the pool records
    that report is refused for want of file descriptors. The pool records the report as
    `WorkerPool` does, which stats nothing, as each run's start maps the files; first completes,
    and the run ends with both stages run. One case checks this boundary: a call through it
    would end the run with this stat's error or, where it swallowed that error, still leave the
    stat noted, so the row fails either way. Reads through `os.path` or `pathlib` are not
    intercepted."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    names = [_HELPER_FIRST, _HELPER_OTHER]
    settles = _HelperSettles({name: functools.partial(_helper_settled_run, name) for name in names})
    monkeypatch.setattr(settle, "settle_stage", settles)
    reporting = concurrent.futures.Future[types.StageResult]()
    reporting.set_result(
        types.StageResult(
            status=StageStatus.RAN,
            reason="worker completed",
            input_hash=None,
            output_lines=[],
            user_code_files=[str(tmp_path / "lib.zip" / "mod.py")],
        )
    )
    record = _HelperRecordUnderStat(worker_pool_mod.WorkerPool())
    pool = _HelperRunPool(futures={_HELPER_FIRST: reporting})
    monkeypatch.setattr(pool, "record_user_code_files", record)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        ended = "did not end"
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                try:
                    results = await _helper_orchestrate(engine, tmp_path)
                except Exception as error:  # noqa: BLE001 - the row names what ended the run
                    ended = type(error).__name__
                else:
                    ended = "returned"
                await events.close()

    assert (ended, sorted(events.completed())) == (
        "returned",
        sorted((name, StageStatus.RAN) for name in names),
    ), "first never completed, or the run did not end"
    assert (record.reports, record.statted) == ([[str(tmp_path / "lib.zip" / "mod.py")]], [])
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))


def _helper_late_cached_reading(
    _tmp_path: pathlib.Path, _late_key: str, note: pathlib.Path
) -> settle.Settled:
    """late cached on its lock, filing its run-cache row (``_helper_row_writes``), with a hash
    of ``note`` an earlier decision of its settle read."""
    return _helper_settled_cached(_HELPER_LATE, _helper_row_writes(_HELPER_LATE))._replace(
        file_hash_entries=[_helper_hash_entry(note)]
    )


def _helper_late_to_run(
    tmp_path: pathlib.Path, late_key: str, note: pathlib.Path
) -> settle.Settled:
    """late sent to run holding WRITE on its output (``late_key``), with a hash of ``note`` it
    read."""
    return _helper_settled_run(_HELPER_LATE, _helper_take_write(tmp_path, late_key))._replace(
        file_hash_entries=[_helper_hash_entry(note)]
    )


_HELPER_LATE_CACHED = [
    ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
    ("stage_state_changed", StageExecutionState.PREPARING, StageExecutionState.READY),
    ("stage_state_changed", StageExecutionState.COMPLETED, StageExecutionState.PREPARING),
    ("stage_completed", StageStatus.CACHED, "unchanged"),
]

_HELPER_LATE_CANCELLED = [
    ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
    ("stage_state_changed", StageExecutionState.COMPLETED, StageExecutionState.READY),
    ("stage_completed", StageStatus.CANCELLED, "cancelled"),
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("end", "decided", "lifecycle", "ended", "written"),
    [
        pytest.param(
            _helper_fail_first,
            _helper_late_cached_reading,
            _HELPER_LATE_CACHED,
            (StageStatus.CACHED, "unchanged"),
            True,
            id="fail-fast-cached",
        ),
        pytest.param(
            _helper_cancel_requested,
            _helper_late_cached_reading,
            _HELPER_LATE_CACHED,
            (StageStatus.CACHED, "unchanged"),
            True,
            id="cancel-cached",
        ),
        pytest.param(
            _helper_fail_first,
            _helper_late_to_run,
            [
                ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
                ("stage_state_changed", StageExecutionState.BLOCKED, StageExecutionState.READY),
                ("stage_completed", *_HELPER_BLOCKED),
            ],
            _HELPER_BLOCKED,
            False,
            id="fail-fast-run",
        ),
        pytest.param(
            _helper_cancel_requested,
            _helper_late_to_run,
            _HELPER_LATE_CANCELLED,
            (StageStatus.CANCELLED, "cancelled"),
            False,
            id="cancel-run",
        ),
        pytest.param(
            _helper_cancel_then_collect_first,
            _helper_late_cached_reading,
            _HELPER_LATE_CACHED,
            (StageStatus.CACHED, "unchanged"),
            True,
            id="cancel-then-leader-collected-cached",
        ),
        pytest.param(
            _helper_cancel_then_collect_first,
            _helper_late_to_run,
            _HELPER_LATE_CANCELLED,
            (StageStatus.CANCELLED, "cancelled"),
            False,
            id="cancel-then-leader-collected-run",
        ),
    ],
)
async def test_a_settle_ahead_under_way_when_the_run_stops_starting_stages_ends_as_in_its_turn(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    end: Callable[
        [Engine, anyio.CancelScope, concurrent.futures.Future[types.StageResult]],
        Awaitable[None],
    ],
    decided: Callable[[pathlib.Path, str, pathlib.Path], settle.Settled],
    lifecycle: list[tuple[object, ...]],
    ended: tuple[StageStatus, object],
    *,
    written: bool,
) -> None:
    """Two workers; first and other run, and late's settle ahead is under way when a fail-fast
    or a cancel lands: late gets no event then, also where first's result, which late follows,
    is taken after the cancel. Once its settle returns, a cached late completes as a settle in
    its turn does, its run-cache row filed and the hash its settle read saved; a late sent to
    run is dropped and ends as a ready stage no settle reached: blocked by fail-fast or
    cancelled with the run, never sent to the pool, its lock let go, its row not filed and the
    hash it read not saved."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    note = tmp_path / "note.txt"
    note.write_text("note")
    late_key = _helper_out_key(pipeline, _HELPER_LATE)
    entered, release = threading.Event(), threading.Event()
    settles = _HelperSettles(
        {
            _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
            _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            _HELPER_LATE: _helper_held_until(
                entered, release, functools.partial(decided, tmp_path, late_key, note)
            ),
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[list[tuple[object, ...]]]()

    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        events = _HelperEvents(engine)
        run = anyio.CancelScope()

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_FIRST) and events.started(_HELPER_OTHER)
                )
                assert await anyio.to_thread.run_sync(entered.wait, 10), "late settled ahead"
                await end(engine, run, first_future)
                await anyio.sleep(0.3)
                observed.append(_helper_lifecycle(events, _HELPER_LATE)[1:])
            finally:
                release.set()
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                await events.close()

    assert observed == [[]], "late was ended while its settle was under way"
    assert _helper_lifecycle(events, _HELPER_LATE) == lifecycle
    assert _helper_statuses(results)[_HELPER_LATE] == ended, results
    assert (
        _helper_row_filed(tmp_path, _HELPER_LATE),
        _helper_hash_saved(tmp_path, note),
    ) == (written, written), "late's row or the hash its settle read is not as late ended"
    assert _HELPER_LATE not in pool.submitted, pool.submitted
    assert _helper_write_free(tmp_path, late_key), "late's lock stayed held"


@pytest.mark.anyio
async def test_a_run_waits_for_a_settle_ahead_under_way_at_fail_fast_and_saves_nothing_it_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers; first and other run. reader, which reads note.txt and has no lock file,
    settles ahead as the run settles it: it takes WRITE on its output at once, before any
    decision, and waits for it, since the test holds READ there. first's worker fails and
    other's returns: fail-fast blocks no stage whose settle is under way, and the run does not
    end while reader's settle waits. Once the test lets its lock go, the settle hashes note.txt
    and decides, once, to run, and reader ends as a stage never settled does: blocked by
    fail-fast, never sent to the pool, its lock let go, no lock file written and the hash it
    read not saved."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, reader=True)
    note = tmp_path / "note.txt"
    reader_key = _helper_out_key(pipeline, _HELPER_READER)
    holder = _helper_take_read(tmp_path, reader_key)
    settles = _HelperAheadSettles(
        settle.settle_stage,
        {
            _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
            _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
        },
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    run_ended = anyio.Event()
    observed = list[tuple[bool, list[tuple[object, ...]]]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                assert await anyio.to_thread.run_sync(settles.waiting.wait, 10), (
                    "reader's settle did not wait for its output's lock"
                )
                first_future.set_result(_helper_worker_failed())
                await events.wait_for(
                    lambda: (_HELPER_FIRST, StageStatus.FAILED) in events.completed()
                )
                other_future.set_result(_helper_ran())
                await events.wait_for(
                    lambda: (_HELPER_OTHER, StageStatus.RAN) in events.completed()
                )
                await anyio.sleep(0.5)
                observed.append((run_ended.is_set(), _helper_lifecycle(events, _HELPER_READER)[1:]))
            finally:
                holder.release()
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                run_ended.set()
                await events.close()

    assert observed == [(False, [])], (
        "the run ended, or reader was blocked, while reader's settle still waited"
    )
    assert settles.outcomes == {_HELPER_READER: "run"}, "reader's settle did not decide to run"
    assert _helper_lifecycle(events, _HELPER_READER) == [
        ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
        ("stage_state_changed", StageExecutionState.BLOCKED, StageExecutionState.READY),
        ("stage_completed", *_HELPER_BLOCKED),
    ]
    assert _helper_statuses(results)[_HELPER_READER] == _HELPER_BLOCKED, results
    assert _HELPER_READER not in pool.submitted, pool.submitted
    assert _helper_write_free(tmp_path, reader_key), "reader's lock stayed held"
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    assert not lock.StageLock(_HELPER_READER, stages_dir).path.exists(), "reader's lock was written"
    assert not _helper_hash_saved(tmp_path, note), "the hash reader's settle read was saved"
    assert _helper_resources_free(engine)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("end", "lifecycle", "ended", "held"),
    [
        pytest.param(
            _helper_cancel_requested,
            [
                ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
                ("stage_state_changed", StageExecutionState.COMPLETED, StageExecutionState.READY),
                ("stage_completed", StageStatus.CANCELLED, "cancelled"),
            ],
            (StageStatus.CANCELLED, "cancelled"),
            0,
            id="cancel",
        ),
        pytest.param(
            _helper_run_stopped,
            [("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING)],
            None,
            2,
            id="stop",
        ),
    ],
)
async def test_a_settle_ahead_the_runs_stop_ends_leaves_its_stage_as_one_never_settled(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    end: Callable[
        [Engine, anyio.CancelScope, concurrent.futures.Future[types.StageResult]],
        Awaitable[None],
    ],
    lifecycle: list[tuple[object, ...]],
    ended: tuple[StageStatus, str] | None,
    held: int,
) -> None:
    """Two workers; first and other run. reader, which has no lock file, settles ahead as the
    run settles it and waits for WRITE on its output, on which the test holds READ. A cancel,
    or a stop of the run, ends that wait (``exceptions.RunStopped``) while reader has not
    started: reader gets the events and the result a ready stage gets, is never announced or
    sent to the pool, lets go of no resource it never took, so the run's cpus are those first
    and other still hold (none once they end after a cancel, both after a stop), its lock is
    let go and no lock file is written."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, reader=True)
    reader_key = _helper_out_key(pipeline, _HELPER_READER)
    holder = _helper_take_read(tmp_path, reader_key)
    settles = _HelperAheadSettles(
        settle.settle_stage,
        {
            _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
            _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
        },
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        engine._run_state = engine_mod._RunState.RUNNING
        events = _HelperEvents(engine)
        run = anyio.CancelScope()

        async def _step() -> None:
            try:
                assert await anyio.to_thread.run_sync(settles.waiting.wait, 10), (
                    "reader's settle did not wait for its output's lock"
                )
                await end(engine, run, first_future)
                with anyio.move_on_after(10):
                    while _HELPER_READER not in settles.outcomes:
                        await anyio.sleep(0.05)
            finally:
                holder.release()
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                with run:
                    results = await _helper_orchestrate(engine, tmp_path, on_error=OnError.FAIL)
                await events.close()

    assert settles.outcomes == {_HELPER_READER: "RunStopped"}, "the stop did not end the settle"
    assert _helper_lifecycle(events, _HELPER_READER) == lifecycle
    assert _helper_statuses(results).get(_HELPER_READER) == ended, results
    assert _HELPER_READER not in pool.submitted, pool.submitted
    assert _helper_write_free(tmp_path, reader_key), "reader's lock stayed held"
    stages_dir = lock.get_stages_dir(tmp_path / ".pivot")
    assert not lock.StageLock(_HELPER_READER, stages_dir).path.exists(), "reader's lock was written"
    assert engine._scheduler._resource_counts["cpu"] == held, "reader let go of a cpu it never took"
    assert not [record for record in caplog.records if "underflow" in record.getMessage()]


@pytest.mark.anyio
async def test_a_cached_stage_settled_ahead_holds_its_place_past_the_capacity_only_to_its_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two workers and two cpus, one for each stage; first and other run. late settles ahead and
    is cached on its lock, so it starts at once: while its completion waits for its output
    summary, the run counts three cpus and late among the stages settling. first's worker
    returns, and second, which reads first's output, does not start on that worker: late's place
    counts until its completion. Once late has completed, other's worker returns: second takes
    it, and third, which reads other's output, starts on first's worker while second still
    runs, since late's place and cpu count no more. No resource is released that was not held,
    and every resource is free once the run ends."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, consumers=True, late=True)
    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD]
    settles = _HelperSettles(
        {
            **{name: functools.partial(_helper_settled_run, name) for name in names},
            _HELPER_LATE: functools.partial(_helper_settled_cached, _HELPER_LATE),
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    second_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(
        futures={
            _HELPER_FIRST: first_future,
            _HELPER_OTHER: other_future,
            _HELPER_SECOND: second_future,
        }
    )
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[object, ...]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        read_summary = engine._compute_output_summary
        late_reading, late_read = anyio.Event(), anyio.Event()

        async def _summary(stage_name: str, state_dir: pathlib.Path) -> object:
            if stage_name == _HELPER_LATE:
                late_reading.set()
                await late_read.wait()
            return await read_summary(stage_name, state_dir)

        monkeypatch.setattr(engine, "_compute_output_summary", _summary)

        async def _step() -> None:
            try:
                with anyio.fail_after(10):
                    await late_reading.wait()
                    # first's and other's settles end on their own threads, in any order; the
                    # wait leaves late out, so the check reads whether late still counts
                    while engine._settling & {_HELPER_FIRST, _HELPER_OTHER}:
                        await anyio.lowlevel.checkpoint()
                observed.append(
                    (
                        engine._scheduler._resource_counts["cpu"],
                        engine._scheduler._resource_capacity["cpu"],
                        sorted(engine._settling),
                    )
                )
                first_future.set_result(_helper_ran())
                await events.wait_for(
                    lambda: (_HELPER_FIRST, StageStatus.RAN) in events.completed()
                )
                await _helper_called(settles, 4)
                observed.append(
                    (
                        events.entered(_HELPER_SECOND, StageExecutionState.PREPARING),
                        sorted(pool.submitted),
                    )
                )
                late_read.set()
                await events.wait_for(
                    lambda: (_HELPER_LATE, StageStatus.CACHED) in events.completed()
                )
                other_future.set_result(_helper_ran())
                with anyio.fail_after(10):
                    await events.wait_for(lambda: events.started(_HELPER_THIRD))
                observed.append((second_future.done(), sorted(pool.submitted)))
            finally:
                late_read.set()
                for future in (first_future, other_future, second_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    assert observed == [
        (3, 2, [_HELPER_LATE]),
        (False, sorted([_HELPER_FIRST, _HELPER_OTHER])),
        (False, sorted([_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD])),
    ], (
        "late's place and cpu did not count past the capacity, second took first's worker, or "
        "late's place and cpu still counted once it completed"
    )
    assert _helper_statuses(results) == {
        **dict.fromkeys(names, (StageStatus.RAN, "worker completed")),
        _HELPER_LATE: (StageStatus.CACHED, "unchanged"),
    }
    assert not [record for record in caplog.records if "underflow" in record.getMessage()]
    assert _helper_resources_free(engine)


@pytest.mark.anyio
async def test_with_one_worker_no_stage_settles_while_another_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker; first runs. other does not settle ahead while first runs: it settles once
    first's worker has returned, as each stage of a one-worker run settles once the stage before
    it ended."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_after_first = list[bool]()

    def _other() -> settle.Settled:
        other_after_first.append(first_future.done())
        return _helper_settled_run(_HELPER_OTHER)

    settles = _HelperSettles(
        {
            _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
            _HELPER_OTHER: _other,
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[list[str]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(lambda: events.started(_HELPER_FIRST))
                await anyio.sleep(0.3)
                observed.append(list(settles.calls))
            finally:
                if not first_future.done():
                    first_future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=1)
                await events.close()

    assert observed == [[_HELPER_FIRST]], "other settled while first ran"
    assert other_after_first == [True], "other settled before first's worker returned"
    assert _helper_statuses(results) == dict.fromkeys(
        [_HELPER_FIRST, _HELPER_OTHER], (StageStatus.RAN, "worker completed")
    )


@pytest.mark.anyio
@pytest.mark.parametrize("settled", [True, False], ids=["settled", "still_settling"])
async def test_a_stage_settled_ahead_takes_whichever_worker_frees_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, settled: bool
) -> None:
    """Two workers; first and other run, and late settles ahead for one of them. The worker of the
    one it does not follow returns first: late starts there, while the one it follows still runs,
    also where its settle is still under way. It settles once: what that settle decided is what it
    runs with."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE]
    late_entered, release_late = threading.Event(), threading.Event()
    settles = _HelperSettles(
        {
            **{name: functools.partial(_helper_settled_run, name) for name in names},
            _HELPER_LATE: _helper_held_until(
                late_entered, release_late, functools.partial(_helper_settled_run, _HELPER_LATE)
            ),
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    futures = {
        name: concurrent.futures.Future[types.StageResult]()
        for name in (_HELPER_FIRST, _HELPER_OTHER)
    }
    pool = _HelperRunPool(futures=futures)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[bool, bool]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(lambda: all(events.started(name) for name in futures))
                assert await anyio.to_thread.run_sync(late_entered.wait, 10), "late settled ahead"
                ahead = engine._ahead[_HELPER_LATE]
                if settled:
                    release_late.set()
                    while ahead.settling:
                        await anyio.sleep(0.01)
                (freed,) = futures.keys() - {ahead.after}
                futures[freed].set_result(_helper_ran())
                with anyio.move_on_after(5):
                    await events.wait_for(
                        lambda: events.entered(_HELPER_LATE, StageExecutionState.PREPARING)
                    )
                    release_late.set()
                    await events.wait_for(lambda: events.started(_HELPER_LATE))
                observed.append((events.started(_HELPER_LATE), futures[ahead.after].done()))
            finally:
                release_late.set()
                for future in futures.values():
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    assert observed == [(True, False)], "late waited for the stage it follows beside a free worker"
    assert settles.calls.count(_HELPER_LATE) == 1, "late settled again for the worker it took"
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))


@pytest.mark.anyio
async def test_a_stage_that_waits_for_a_lock_ahead_leaves_a_free_worker_to_the_next(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers; first and other run, and late settles ahead for one of them, waiting for an
    artifact lock. The worker of the one it does not follow returns: that stage's consumer, after
    late in the schedule, runs there, and late does not start. Once late has its lock, it starts on
    that worker, free again, while the one it follows still runs."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late_consumers=True)
    consumers = {_HELPER_FIRST: _HELPER_SECOND, _HELPER_OTHER: _HELPER_THIRD}
    names = [*consumers, _HELPER_LATE, *consumers.values()]
    late_entered, release_late = threading.Event(), threading.Event()
    settles = _HelperSettles(
        {
            **{name: functools.partial(_helper_settled_run, name) for name in names},
            _HELPER_LATE: _helper_held_until(
                late_entered, release_late, functools.partial(_helper_settled_run, _HELPER_LATE)
            ),
        },
        locked={_HELPER_LATE},
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    futures = {name: concurrent.futures.Future[types.StageResult]() for name in consumers}
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: _HelperRunPool(futures=futures))
    observed = list[tuple[bool, ...]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(lambda: all(events.started(name) for name in futures))
                assert await anyio.to_thread.run_sync(late_entered.wait, 10), "late settled ahead"
                leader = engine._ahead[_HELPER_LATE].after
                (freed,) = futures.keys() - {leader}
                consumer = consumers[freed]
                futures[freed].set_result(_helper_ran())
                with anyio.move_on_after(5):
                    await events.wait_for(lambda: (consumer, StageStatus.RAN) in events.completed())
                observed.append(
                    (
                        events.started(consumer),
                        events.entered(_HELPER_LATE, StageExecutionState.PREPARING),
                        futures[leader].done(),
                    )
                )
                release_late.set()
                with anyio.move_on_after(5):
                    await events.wait_for(lambda: events.started(_HELPER_LATE))
                observed.append((events.started(_HELPER_LATE), futures[leader].done()))
            finally:
                release_late.set()
                for future in futures.values():
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    assert observed == [
        (True, False, False),
        (True, False),
    ], "late held the free worker while it waited for its lock, or did not take it afterwards"
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))


@pytest.mark.anyio
async def test_a_stage_settles_ahead_only_for_a_running_stage_whose_resources_hold_its_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers and one gpu; first, then gpu_first, go to workers. gpu_second, which asks for
    the gpu, settles ahead for gpu_first, whose resources hold its own, not for first, which went
    to a worker before it; late settles for first. Once first's worker returns, late starts in
    its place, and gpu_second does not start while gpu_first holds the gpu, also once late has
    ended and its worker is free: it starts after gpu_first's result."""
    pipeline = _helper_gpu_pipeline(tmp_path, monkeypatch)
    names = [_HELPER_GPU_FIRST, _HELPER_FIRST, _HELPER_GPU_SECOND, _HELPER_LATE]
    gpu_entered, release_gpu = threading.Event(), threading.Event()
    settles = _HelperSettles(
        {
            **{name: functools.partial(_helper_settled_run, name) for name in names},
            _HELPER_GPU_FIRST: _helper_held_until(
                gpu_entered,
                release_gpu,
                functools.partial(_helper_settled_run, _HELPER_GPU_FIRST),
            ),
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    gpu_future = concurrent.futures.Future[types.StageResult]()
    first_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_GPU_FIRST: gpu_future, _HELPER_FIRST: first_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[object, ...]]()
    passes = 0

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        start_ready_pass = engine._start_ready_pass

        async def _counted_pass(scope: engine_mod._RunScope) -> int:
            nonlocal passes
            started = await start_ready_pass(scope)
            passes += 1
            return started

        monkeypatch.setattr(engine, "_start_ready_pass", _counted_pass)

        async def _step() -> None:
            try:
                await events.wait_for(lambda: events.started(_HELPER_FIRST))
                release_gpu.set()
                await events.wait_for(lambda: events.started(_HELPER_GPU_FIRST))
                await _helper_called(settles, 4)
                observed.append((list(pool.submitted), engine._get_stage_state(_HELPER_GPU_SECOND)))
                first_future.set_result(_helper_ran())
                with anyio.move_on_after(10):
                    await events.wait_for(lambda: events.started(_HELPER_LATE))
                    await events.wait_for(
                        lambda: (_HELPER_LATE, StageStatus.RAN) in events.completed()
                    )
                    # Two whole start passes with late's worker free and the gpu held
                    last = passes + 3
                    while passes < last:
                        await anyio.sleep(0.01)
                observed.append(
                    (
                        events.started(_HELPER_LATE),
                        events.entered(_HELPER_GPU_SECOND, StageExecutionState.PREPARING),
                        gpu_future.done(),
                    )
                )
            finally:
                release_gpu.set()
                for future in (gpu_future, first_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(
                    engine, tmp_path, max_workers=2, resource_capacity={"gpu": 1, "cpu": 4}
                )
                await events.close()

    assert gpu_entered.is_set()
    assert observed == [
        ([_HELPER_FIRST, _HELPER_GPU_FIRST], StageExecutionState.READY),
        (True, False, False),
    ], "gpu_second settled for first and took the gpu while gpu_first held it"
    assert pool.submitted == [_HELPER_FIRST, _HELPER_GPU_FIRST, _HELPER_LATE, _HELPER_GPU_SECOND]
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))


@pytest.mark.anyio
async def test_a_stage_settles_ahead_only_once_its_producer_ended_and_its_writes_applied(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers. first and other run, and late settles ahead; second reads first's output and
    third reads other's. Neither settles while its producer runs: each settles once its
    producer's result is taken, its run-cache row filed and the producer completed."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, consumers=True, late=True)
    written = {_HELPER_FIRST: threading.Event(), _HELPER_OTHER: threading.Event()}
    apply = state_mod.StateDB.apply_deferred_writes

    def _apply(
        state_db: state_mod.StateDB, stage_name: str, deferred: types.DeferredWrites
    ) -> None:
        apply(state_db, stage_name, deferred)
        if stage_name in written:
            written[stage_name].set()

    monkeypatch.setattr(state_mod.StateDB, "apply_deferred_writes", _apply)
    engines = list[Engine]()
    seen = dict[str, tuple[bool, StageExecutionState]]()

    def _consumer(stage_name: str, producer: str) -> settle.Settled:
        seen[stage_name] = (written[producer].is_set(), engines[0]._get_stage_state(producer))
        return _helper_settled_run(stage_name)

    settles = _HelperSettles(
        {
            _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
            _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            _HELPER_LATE: functools.partial(_helper_settled_run, _HELPER_LATE),
            _HELPER_SECOND: functools.partial(_consumer, _HELPER_SECOND, _HELPER_FIRST),
            _HELPER_THIRD: functools.partial(_consumer, _HELPER_THIRD, _HELPER_OTHER),
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    futures = {
        name: concurrent.futures.Future[types.StageResult]()
        for name in (_HELPER_FIRST, _HELPER_OTHER)
    }
    pool = _HelperRunPool(futures=futures)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[list[str]]()

    async with Engine(pipeline=pipeline) as engine:
        engines.append(engine)
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_FIRST) and events.started(_HELPER_OTHER)
                )
                await _helper_called(settles, 3)
                observed.append(sorted(settles.calls))
                for name, future in futures.items():
                    future.set_result(_helper_ran_writing(name))
            finally:
                for future in futures.values():
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    assert observed == [sorted([_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE])], (
        "a stage settled while its producer ran"
    )
    assert seen == {
        _HELPER_SECOND: (True, StageExecutionState.COMPLETED),
        _HELPER_THIRD: (True, StageExecutionState.COMPLETED),
    }, "a stage settled before its producer's writes were applied or before it completed"
    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_SECOND, _HELPER_THIRD, _HELPER_LATE]
    assert _helper_statuses(results) == dict.fromkeys(names, (StageStatus.RAN, "worker completed"))


@pytest.mark.anyio
@pytest.mark.parametrize(
    "failing",
    [
        pytest.param(_HELPER_OTHER, id="settled-in-turn"),
        pytest.param(_HELPER_LATE, id="settled-ahead"),
    ],
)
async def test_a_settle_that_fails_ahead_fails_its_stage_as_one_in_its_turn_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    """Two workers; first runs. The settle of ``failing`` raises: other's in its turn, or late's
    ahead while first and other run. Its stage fails as an error of its settle fails it, with the
    same events and result either way, and the other stages run."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    error = RuntimeError("settle failed")

    def _raise() -> settle.Settled:
        raise error

    names = [_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE]
    settles = _HelperSettles(
        {
            **{name: functools.partial(_helper_settled_run, name) for name in names},
            failing: _raise,
        }
    )
    monkeypatch.setattr(settle, "settle_stage", settles)
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(lambda: events.started(_HELPER_FIRST))
                with anyio.move_on_after(10):
                    await events.wait_for(
                        lambda: (failing, StageStatus.FAILED) in events.completed()
                    )
            finally:
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    reason = "Unexpected RuntimeError: settle failed"
    assert _helper_lifecycle(events, failing) == [
        ("stage_state_changed", StageExecutionState.READY, StageExecutionState.PENDING),
        ("stage_state_changed", StageExecutionState.PREPARING, StageExecutionState.READY),
        ("stage_state_changed", StageExecutionState.COMPLETED, StageExecutionState.PREPARING),
        ("stage_completed", StageStatus.FAILED, reason),
    ]
    assert _helper_statuses(results) == {
        **dict.fromkeys(names, (StageStatus.RAN, "worker completed")),
        failing: (StageStatus.FAILED, reason),
    }
    assert results[failing].get("outcome") == "cannot_run", results
    assert failing not in pool.submitted, pool.submitted


@pytest.mark.anyio
async def test_a_stages_output_summary_is_read_beside_its_completion_once_its_writes_are_applied(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker. first runs, and its worker's result files a run-cache row. The engine's output
    stream buffers nothing, and its reader takes no event after first's `stage_started` until
    first's lock read for its completion event is under way, so the COMPLETED state change cannot
    be sent before that read starts. The read sees the row, stays under way while first reaches
    COMPLETED, and the completion event waits for it and carries the lock's output hash."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    _helper_current_lock(tmp_path, pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            }
        ),
    )
    ran = concurrent.futures.Future[types.StageResult]()
    ran.set_result(_helper_ran_writing(_HELPER_FIRST))
    pool = _HelperRunPool(futures={_HELPER_FIRST: ran})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    read_started, release_read = threading.Event(), threading.Event()
    read_after_writes = list[bool]()
    completed_while_reading = list[bool]()
    read_before_completed = list[bool]()
    read = lock.StageLock.read

    def _read(stage_lock: lock.StageLock, **kwargs: Any) -> LockData | None:
        data = read(stage_lock, **kwargs)
        if stage_lock.stage_name == _HELPER_FIRST and _HELPER_FIRST in pool.submitted:
            read_after_writes.append(_helper_row_filed(tmp_path, _HELPER_FIRST))
            read_started.set()
            assert release_read.wait(10), "first's COMPLETED state lets its lock read return"
        return data

    monkeypatch.setattr(lock.StageLock, "read", _read)
    monkeypatch.setattr(engine_mod, "_OUTPUT_BUFFER_SIZE", 0)

    async def _hold(event: OutputEvent) -> None:
        if event["type"] == "stage_started" and event["stage"] == _HELPER_FIRST:
            read_before_completed.append(await anyio.to_thread.run_sync(read_started.wait, 10))

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.entered(_HELPER_FIRST, StageExecutionState.COMPLETED)
                )
                completed_while_reading.append(
                    (_HELPER_FIRST, StageStatus.RAN) in events.completed()
                )
            finally:
                release_read.set()

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.move_on_after(30) as bounded:
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture, _hold)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=1)
                await events.close()

    assert read_before_completed == [True], "first's lock read started after its COMPLETED change"
    assert not bounded.cancelled_caught, "the run did not end within 30 s"
    (out,) = pipeline.get_stage(_HELPER_FIRST)["outs"]
    lock_data = read(
        lock.StageLock(_HELPER_FIRST, lock.get_stages_dir(tmp_path / ".pivot")), foresee=None
    )
    assert lock_data is not None
    assert read_after_writes == [True], "first's lock was read for its event before its writes"
    assert completed_while_reading == [False], "first's completion did not wait for its lock read"
    assert _helper_lifecycle(events, _HELPER_FIRST)[-2:] == [
        ("stage_state_changed", StageExecutionState.COMPLETED, StageExecutionState.RUNNING),
        ("stage_completed", StageStatus.RAN, "worker completed"),
    ]
    (completed,) = [
        event
        for event in events.events
        if event["type"] == "stage_completed" and event["stage"] == _HELPER_FIRST
    ]
    assert completed.get("output_summary") == [
        {
            "identity": out.identity,
            "change_type": None,
            "output_type": "out",
            "old_hash": None,
            "new_hash": lock_data["output_hashes"][out.identity]["hash"],
        }
    ], completed
    assert _helper_statuses(results)[_HELPER_FIRST] == (StageStatus.RAN, "worker completed")


@pytest.mark.anyio
async def test_a_failed_read_of_a_stages_output_summary_leaves_its_event_without_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker. first runs, and the read of its lock for its completion event fails: first
    still ends as its worker ran, its event with no output summary, and other runs."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    _helper_current_lock(tmp_path, pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            }
        ),
    )
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    read = lock.StageLock.read

    def _read(stage_lock: lock.StageLock, **kwargs: Any) -> LockData | None:
        if stage_lock.stage_name == _HELPER_FIRST and _HELPER_FIRST in pool.submitted:
            raise OSError(errno.EIO, "the lock could not be read")
        return read(stage_lock, **kwargs)

    monkeypatch.setattr(lock.StageLock, "read", _read)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=1)
                await events.close()

    (completed,) = [
        event
        for event in events.events
        if event["type"] == "stage_completed" and event["stage"] == _HELPER_FIRST
    ]
    assert "output_summary" in completed, completed
    assert completed["output_summary"] is None, completed
    assert _helper_statuses(results) == dict.fromkeys(
        [_HELPER_FIRST, _HELPER_OTHER], (StageStatus.RAN, "worker completed")
    )


@pytest.mark.anyio
async def test_a_run_ends_only_once_an_output_summary_read_its_completion_left_has_ended(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker. first's worker returns and the read of its lock for its completion event
    starts; the completion then fails before its event. The run does not end while that read is
    held, and ends once it returns."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    _helper_current_lock(tmp_path, pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            }
        ),
    )
    pool = _HelperRunPool()
    refused = list[str]()

    def _release_consumers(stage_name: str) -> None:
        if stage_name == _HELPER_FIRST and not refused:
            refused.append(stage_name)
            raise RuntimeError("the consumers' workers could not be let go")

    monkeypatch.setattr(pool, "release_consumers", _release_consumers)
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    read_entered, release_read, read_returned = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    read = lock.StageLock.read

    def _read(stage_lock: lock.StageLock, **kwargs: Any) -> LockData | None:
        if stage_lock.stage_name != _HELPER_FIRST or _HELPER_FIRST not in pool.submitted:
            return read(stage_lock, **kwargs)
        read_entered.set()
        assert release_read.wait(10), "the test let the read go on"
        try:
            return read(stage_lock, **kwargs)
        finally:
            read_returned.set()

    monkeypatch.setattr(lock.StageLock, "read", _read)
    run_ended = anyio.Event()
    observed = list[bool]()
    ended_after_read = False

    async with Engine(pipeline=pipeline) as engine:

        async def _step() -> None:
            try:
                assert await anyio.to_thread.run_sync(read_entered.wait, 10), (
                    "no read of first's lock started for its completion"
                )
                await anyio.sleep(0.5)
                observed.append(run_ended.is_set())
            finally:
                release_read.set()

        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_step)
                await _helper_orchestrate(engine, tmp_path, max_workers=1)
                run_ended.set()
                ended_after_read = read_returned.is_set()

    assert refused == [_HELPER_FIRST], refused
    assert observed == [False], "the run ended while the read of first's lock was held"
    assert ended_after_read, "the run ended before the read of first's lock returned"


class _HelperReadAbort(BaseException):
    """An error a read raises that ``Engine._compute_output_summary`` does not catch."""


@pytest.mark.anyio
async def test_an_uncaught_error_of_a_stages_output_summary_read_ends_the_run_from_its_completion(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker. first runs, and the read of its lock for its completion event raises an error
    no read catches, which ``Engine._compute_output_summary`` raises when awaited. The run ends
    with that error raised from first's completion path, alone, and no event ends first."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    _helper_current_lock(tmp_path, pipeline, _HELPER_FIRST)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
            }
        ),
    )
    pool = _HelperRunPool()
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    aborts = list[_HelperReadAbort]()
    read = lock.StageLock.read

    def _read(stage_lock: lock.StageLock, **kwargs: Any) -> LockData | None:
        if stage_lock.stage_name == _HELPER_FIRST and _HELPER_FIRST in pool.submitted:
            aborts.append(_HelperReadAbort("the read was aborted"))
            raise aborts[-1]
        return read(stage_lock, **kwargs)

    monkeypatch.setattr(lock.StageLock, "read", _read)
    raised = list[BaseException]()
    frames = set[str]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                try:
                    await _helper_orchestrate(engine, tmp_path, max_workers=1)
                except _HelperReadAbort as error:
                    raised.append(error)
                    frames.update(frame.name for frame in traceback.extract_tb(error.__traceback__))
                await events.close()
        with pytest.raises(_HelperReadAbort):
            await engine._compute_output_summary(_HELPER_FIRST, tmp_path / ".pivot")

    assert raised == aborts[:1], raised
    assert {"_collect", "_complete_stage", "_handle_stage_completion"} <= frames, frames
    assert _HELPER_FIRST not in [stage for stage, _ in events.completed()], events.completed()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "max_workers", [pytest.param(2, id="settled-ahead"), pytest.param(3, id="in-its-turn")]
)
async def test_a_cached_settle_ends_without_a_worker_and_saves_its_hashes_ahead_or_in_its_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, max_workers: int
) -> None:
    """first and other run while late's settle caches it, handing back a hash it read: with two
    workers late settles ahead, with three in its turn. Either way late ends while first and
    other still run, announced and ended as a cached stage is, never reaching the pool, its
    run-cache row filed and the hash its settle read saved."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    note = tmp_path / "note.txt"
    note.write_text("note")
    late_key = _helper_out_key(pipeline, _HELPER_LATE)
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
                _HELPER_LATE: functools.partial(
                    _helper_late_cached_reading, tmp_path, late_key, note
                ),
            }
        ),
    )
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    observed = list[tuple[bool, ...]]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_FIRST) and events.started(_HELPER_OTHER)
                )
                with anyio.move_on_after(10):
                    await events.wait_for(
                        lambda: (_HELPER_LATE, StageStatus.CACHED) in events.completed()
                    )
                observed.append(
                    (
                        (_HELPER_LATE, StageStatus.CACHED) in events.completed(),
                        first_future.done(),
                        other_future.done(),
                    )
                )
            finally:
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=max_workers)
                await events.close()

    assert observed == [(True, False, False)], "late did not end cached while first and other ran"
    assert _helper_states(events, _HELPER_LATE) == [
        StageExecutionState.READY,
        StageExecutionState.PREPARING,
        StageExecutionState.COMPLETED,
    ]
    assert _helper_statuses(results)[_HELPER_LATE] == (StageStatus.CACHED, "unchanged"), results
    assert (_helper_row_filed(tmp_path, _HELPER_LATE), _helper_hash_saved(tmp_path, note)) == (
        True,
        True,
    ), "late's row was not filed or the hash its settle read was not saved"
    assert sorted(pool.submitted) == sorted([_HELPER_FIRST, _HELPER_OTHER]), pool.submitted
    assert _helper_resources_free(engine)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "max_workers", [pytest.param(2, id="settled-ahead"), pytest.param(3, id="in-its-turn")]
)
async def test_a_cached_stage_counts_its_settle_in_its_duration_whether_ahead_or_in_its_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, max_workers: int
) -> None:
    """first and other run while late's settle takes a second, as a restore of its outputs can,
    before it caches late: with two workers late settles ahead, with three in its turn. Either
    way late's duration, which its completion event carries and run history records, counts that
    second."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
                _HELPER_LATE: _helper_held_until(
                    entered, release, functools.partial(_helper_settled_cached, _HELPER_LATE)
                ),
            }
        ),
    )
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_FIRST) and events.started(_HELPER_OTHER)
                )
                assert await anyio.to_thread.run_sync(entered.wait, 10), "late settled"
                await anyio.sleep(1.0)
                release.set()
                await events.wait_for(
                    lambda: (_HELPER_LATE, StageStatus.CACHED) in events.completed()
                )
            finally:
                release.set()
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                await _helper_orchestrate(engine, tmp_path, max_workers=max_workers)
                await events.close()

    (duration,) = [
        event["duration_ms"]
        for event in events.events
        if event["type"] == "stage_completed" and event["stage"] == _HELPER_LATE
    ]
    assert duration >= 1000, f"late's duration {duration} ms leaves out the second it settled"


def _helper_timed(
    times: list[float], returned: threading.Event, settled: Callable[[], settle.Settled]
) -> Callable[[], settle.Settled]:
    """A settle that adds to ``times`` when it begins and when it has what ``settled`` gives, on
    the clock the run's durations read (``time.perf_counter``), then sets ``returned`` and
    returns it."""

    def _settle() -> settle.Settled:
        times.append(time.perf_counter())
        result = settled()
        times.append(time.perf_counter())
        returned.set()
        return result

    return _settle


@pytest.mark.anyio
async def test_a_stage_settled_ahead_leaves_out_of_its_duration_only_its_wait_for_a_worker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers; first and other run, and late settles ahead to run. The pool then breaks,
    and first's and other's workers return a tenth of a second after late's settle returned:
    late starts, its submission fails, and it fails with a duration that counts its settle and
    leaves out that wait between its settle's end and its start."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch, late=True)
    settled_at = list[float]()
    returned = threading.Event()
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: functools.partial(_helper_settled_run, _HELPER_FIRST),
                _HELPER_OTHER: functools.partial(_helper_settled_run, _HELPER_OTHER),
                _HELPER_LATE: _helper_timed(
                    settled_at, returned, functools.partial(_helper_settled_run, _HELPER_LATE)
                ),
            }
        ),
    )
    first_future = concurrent.futures.Future[types.StageResult]()
    other_future = concurrent.futures.Future[types.StageResult]()
    pool = _HelperRunPool(futures={_HELPER_FIRST: first_future, _HELPER_OTHER: other_future})
    monkeypatch.setattr(worker_pool_mod, "WorkerPool", lambda: pool)
    released_at = list[float]()

    async with Engine(pipeline=pipeline) as engine:
        events = _HelperEvents(engine)

        async def _step() -> None:
            try:
                await events.wait_for(
                    lambda: events.started(_HELPER_FIRST) and events.started(_HELPER_OTHER)
                )
                assert await anyio.to_thread.run_sync(returned.wait, 10), "late settled"
                pool.broken = "the pool broke"
                await anyio.sleep(0.1)
                released_at.append(time.perf_counter())
                first_future.set_result(_helper_ran())
                other_future.set_result(_helper_ran())
                await events.wait_for(
                    lambda: (_HELPER_LATE, StageStatus.FAILED) in events.completed()
                )
            finally:
                for future in (first_future, other_future):
                    if not future.done():
                        future.set_result(_helper_ran())

        results = dict[str, executor_core.ExecutionSummary]()
        with anyio.fail_after(30):
            async with anyio.create_task_group() as tg:
                tg.start_soon(events.capture)
                tg.start_soon(_step)
                results = await _helper_orchestrate(engine, tmp_path, max_workers=2)
                await events.close()

    assert sorted(pool.submitted) == sorted([_HELPER_FIRST, _HELPER_OTHER, _HELPER_LATE])
    assert _helper_statuses(results)[_HELPER_LATE][0] == StageStatus.FAILED, results
    (duration,) = [
        event["duration_ms"]
        for event in events.events
        if event["type"] == "stage_completed" and event["stage"] == _HELPER_LATE
    ]
    began, ended = settled_at
    (released,) = released_at
    settled_ms, waited_ms = (ended - began) * 1000, (released - ended) * 1000
    assert settled_ms <= duration < settled_ms + waited_ms, (
        f"late's duration {duration} ms leaves out its settle of {settled_ms} ms, or counts "
        f"its wait of {waited_ms} ms for a worker"
    )


def _helper_making(
    made: list[pathlib.Path], settled: Callable[[], settle.Settled]
) -> Callable[[], settle.Settled]:
    """A settle that makes each directory of ``made`` (``config.make_dirs``), then returns what
    ``settled`` returns."""

    def _settle() -> settle.Settled:
        for path in made:
            config.make_dirs(path)
        return settled()

    return _settle


@pytest.mark.anyio
async def test_a_run_remembers_the_directories_it_makes_only_while_it_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In one record, before is made and then removed before the run, whose settle of first
    makes before and during; during is removed after the run and made again, twice. Each make
    finds its directory missing and makes it: what ``config.make_dirs`` remembers outlives no
    start or end of a run, and nothing is remembered once the run ended."""
    pipeline = _helper_settle_pipeline(tmp_path, monkeypatch)
    before, during = tmp_path / "before", tmp_path / "during"
    monkeypatch.setattr(
        settle,
        "settle_stage",
        _HelperSettles(
            {
                _HELPER_FIRST: _helper_making(
                    [before, during], functools.partial(_helper_settled_cached, _HELPER_FIRST)
                ),
                _HELPER_OTHER: functools.partial(_helper_settled_cached, _HELPER_OTHER),
            }
        ),
    )
    results = dict[str, executor_core.ExecutionSummary]()
    token = state_dir_mod.begin_invocation(report=False)
    try:
        config.forget_made_dirs()
        config.make_dirs(before)
        before.rmdir()
        async with Engine(pipeline=pipeline) as engine:
            with anyio.fail_after(30):
                results = await _helper_orchestrate(engine, tmp_path)
        made_in_the_run = before.is_dir()
        during.rmdir()
        config.make_dirs(during)
        made_after_the_run = during.is_dir()
        during.rmdir()
        config.make_dirs(during)
        made_again_after_the_run = during.is_dir()
    finally:
        state_dir_mod.end_invocation(token)

    assert _helper_statuses(results) == dict.fromkeys(
        [_HELPER_FIRST, _HELPER_OTHER], (StageStatus.CACHED, "unchanged")
    )
    assert made_in_the_run, "the run took before as made, remembered from before it started"
    assert made_after_the_run, "during was taken as made after the run, remembered from it"
    assert made_again_after_the_run, "during was taken as made, remembered after the run ended"


async def _helper_run_with_nothing_to_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of a pipeline with no stage: its start plans nothing, and it returns no result."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with Pipeline("empty", root=tmp_path) as pipeline:
        pass
    async with Engine(pipeline=pipeline) as engine:
        assert await _helper_orchestrate(engine, tmp_path) == {}


async def _helper_run_a_session_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session's run whose start refuses gpu_first's request of a gpu where there is none: the
    session marks its pipeline invalid, and the run returns no result."""
    pipeline = _helper_gpu_pipeline(tmp_path, monkeypatch)
    async with Engine(pipeline=pipeline) as engine:
        engine.add_source(FilesystemSource(watch_paths=[]))
        assert await _helper_orchestrate(engine, tmp_path, resource_capacity={"gpu": 0}) == {}


async def _helper_run_whose_start_raises(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-shot run whose start refuses gpu_first's request of a gpu where there is none: the
    run raises the refusal."""
    pipeline = _helper_gpu_pipeline(tmp_path, monkeypatch)
    async with Engine(pipeline=pipeline) as engine:
        with pytest.raises(exceptions.ValidationError, match="gpu"):
            await _helper_orchestrate(engine, tmp_path, resource_capacity={"gpu": 0})


@pytest.mark.anyio
@pytest.mark.parametrize(
    "run",
    [
        pytest.param(_helper_run_with_nothing_to_run, id="nothing-to-run"),
        pytest.param(_helper_run_a_session_refuses, id="a-session-refuses-its-start"),
        pytest.param(_helper_run_whose_start_raises, id="its-start-raises"),
    ],
)
async def test_a_run_that_ends_before_any_stage_remembers_no_directory_after_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[pathlib.Path, pytest.MonkeyPatch], Awaitable[None]],
) -> None:
    """In one record, a run ends before it settles any stage, then after is made, removed and
    made again: the second make finds it missing and makes it, since nothing the run's start
    began to remember outlives the run (``config.make_dirs``)."""
    after = tmp_path / "after"
    token = state_dir_mod.begin_invocation(report=False)
    try:
        with anyio.fail_after(30):
            await run(tmp_path, monkeypatch)
        config.make_dirs(after)
        after.rmdir()
        config.make_dirs(after)
        made_again = after.is_dir()
    finally:
        state_dir_mod.end_invocation(token)

    assert made_again, "after was taken as made, remembered after the run ended"
