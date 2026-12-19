"""A worker pool's child probes run off the Engine's event loop.

Each test holds `admission._probe_children` until it releases it, then lets the real probes
run. A head that runs the probes on the event loop cannot run the test's release while the
probe is held: the hold then ends by its own limit, and the test fails instead of hanging.
"""

from __future__ import annotations

import functools
import threading
from typing import TYPE_CHECKING, final

import anyio
import anyio.to_thread
import pytest

from pivot import config, registry
from pivot.engine import engine as engine_mod
from pivot.engine.types import (
    CancelRequested,
    EngineState,
    InputEvent,
    RunRequested,
    StageExecutionState,
)
from pivot.executor import admission
from pivot.storage import artifact_lock, lock
from pivot.storage import state as state_mod
from pivot.types import StageStatus
from tests.integration import test_warm_workers as warm

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Collection, Mapping

    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream

    from pivot.engine.types import OutputEvent
    from pivot.registry import PipelineLike

# The stage writes `ran` only as the test's record, across processes, that it executed: the
# testing guide's file-based state, which shows whether a stage ran after its run was cancelled.
# It is not an example of a stage's I/O.
_PIPELINE = """\
import pathlib

from pivot.compose import Pipeline, stage


@stage
def mark() -> str:
    pathlib.Path("ran").write_text("ran")
    return "ran"


with Pipeline("admit") as pipeline:
    mark()
"""
_STAGE = "admit/mark"

# A root module named like a standard-library module that no child imports: every pool start
# probes the children, and the probes refuse nothing.
_HARMLESS_SUSPECT = "antigravity.py"

# How long a held probe waits for the test to release it.
_HOLD_S = 30.0


@final
class _HeldProbe:
    """`admission._probe_children`, held until the test releases it, then run as it is."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()
        self.released_in_time: bool | None = None
        self._probe = admission._probe_children

    def __call__(
        self,
        children: Mapping[str, admission.ChildModules],
        path: list[str],
        loader_modules: Collection[str],
        environments: Mapping[str, Mapping[str, str]],
        context: admission._ProbeContext,
    ) -> tuple[dict[str, admission.ChildImports], str | None]:
        self.entered.set()
        self.released_in_time = self.release.wait(_HOLD_S)
        try:
            return self._probe(children, path, loader_modules, environments, context)
        finally:
            self.returned.set()


class _Inputs:
    """Event source the test drives: each event reaches the engine as from an RPC client."""

    _send: MemoryObjectSendStream[InputEvent]
    _recv: MemoryObjectReceiveStream[InputEvent]

    def __init__(self) -> None:
        self._send, self._recv = anyio.create_memory_object_stream[InputEvent](4)

    async def run(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        async for event in self._recv:
            await send.send(event)

    async def put(self, event: InputEvent) -> None:
        await self._send.send(event)


def _helper_held_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, PipelineLike, _HeldProbe]:
    root = tmp_path.resolve() / "project"
    pipeline = warm._helper_project(root, monkeypatch, _PIPELINE)
    (root / _HARMLESS_SUSPECT).write_text("VALUE = 1\n")
    held = _HeldProbe()
    monkeypatch.setattr(admission, "_probe_children", held)
    return root, pipeline, held


def _helper_stage_ran(event: OutputEvent) -> bool:
    return (
        event["type"] == "stage_completed"
        and event["stage"] == _STAGE
        and event["status"] == StageStatus.RAN
    )


async def _helper_wait_until_held(held: _HeldProbe) -> None:
    entered = await anyio.to_thread.run_sync(held.entered.wait, _HOLD_S * 2)
    assert entered, "the run never started its child probes"


async def _helper_record_run_request(
    eng: engine_mod.Engine,
    requests: list[RunRequested],
    second_request: anyio.Event,
    event: RunRequested,
    *,
    recover_missing: bool = False,
) -> None:
    """`Engine._handle_run_requested` of `eng`, which first records the request it takes."""
    requests.append(event)
    if len(requests) == 2:
        second_request.set()
    await engine_mod.Engine._handle_run_requested(eng, event, recover_missing=recover_missing)


async def _helper_record_cancel(eng: engine_mod.Engine, cancelled: anyio.Event) -> None:
    """`Engine._handle_cancel_requested` of `eng`, which then records that it took the cancel."""
    await engine_mod.Engine._handle_cancel_requested(eng)
    cancelled.set()


@pytest.mark.anyio
async def test_the_engine_takes_another_input_while_a_child_probe_is_held(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the first run's probe is held, the Engine takes the next input, a second run
    request; once released, the first run runs its stage."""
    root, pipeline, held = _helper_held_project(tmp_path, monkeypatch)
    requests = list[RunRequested]()
    second_request = anyio.Event()
    recorder = warm._Recorder()
    inputs = _Inputs()
    async with engine_mod.Engine(pipeline=pipeline) as eng:
        monkeypatch.setattr(
            eng,
            "_handle_run_requested",
            functools.partial(_helper_record_run_request, eng, requests, second_request),
        )
        eng.add_sink(recorder)
        eng.add_source(inputs)
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            await inputs.put(eng.session_request(None, force=True, reason="test"))
            await _helper_wait_until_held(held)
            await inputs.put(eng.session_request(None, force=True, reason="test"))
            with anyio.fail_after(_HOLD_S * 2):
                await second_request.wait()
            assert not held.returned.is_set(), "the engine took the input only after the probe"
            held.release.set()
            await recorder.wait_for(_helper_stage_ran)
            tg.cancel_scope.cancel()
    assert held.released_in_time is True, "the probe held the event loop"
    assert (root / "ran").read_text() == "ran"


@pytest.mark.anyio
async def test_a_run_cancelled_during_its_child_probe_submits_no_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel taken while the run's probe is held ends that run with its stage cancelled and
    never submitted; the run's resources are released, so the next run runs the stage."""
    root, pipeline, held = _helper_held_project(tmp_path, monkeypatch)
    cancelled = anyio.Event()
    recorder = warm._Recorder()
    inputs = _Inputs()
    async with engine_mod.Engine(pipeline=pipeline) as eng:
        monkeypatch.setattr(
            eng,
            "_handle_cancel_requested",
            functools.partial(_helper_record_cancel, eng, cancelled),
        )
        eng.add_sink(recorder)
        eng.add_source(inputs)
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            await inputs.put(eng.session_request(None, force=True, reason="test"))
            await _helper_wait_until_held(held)
            await inputs.put(CancelRequested(type="cancel_requested"))
            with anyio.fail_after(_HOLD_S * 2):
                await cancelled.wait()
            assert not held.returned.is_set(), "the engine took the cancel only after the probe"
            held.release.set()
            active = await recorder.wait_for(warm._helper_engine_state(EngineState.ACTIVE))
            idle = await recorder.wait_for(
                warm._helper_engine_state(EngineState.IDLE), start=active
            )
            statuses = [
                event["status"]
                for event in recorder.events[active:idle]
                if event["type"] == "stage_completed" and event["stage"] == _STAGE
            ]
            assert statuses == [StageStatus.CANCELLED], statuses
            assert not (root / "ran").exists(), "a stage of the cancelled run was submitted"

            await inputs.put(eng.session_request(None, force=True, reason="test"))
            await recorder.wait_for(_helper_stage_ran, start=idle)
            tg.cancel_scope.cancel()
    assert held.released_in_time is True, "the probe held the event loop"
    assert (root / "ran").read_text() == "ran"


def _helper_failed_probe(
    _children: Mapping[str, admission.ChildModules],
    _path: list[str],
    _loader_modules: Collection[str],
    _environments: Mapping[str, Mapping[str, str]],
    _context: admission._ProbeContext,
) -> tuple[dict[str, admission.ChildImports], str | None]:
    return {}, "probe deliberate failure"


def _helper_acquire_then_remove_stage_lock(
    service: artifact_lock.LocalFlockLockService,
    requests: list[artifact_lock.LockRequest],
    on_status: artifact_lock.StatusCallback | None = None,
    stop: threading.Event | None = None,
    *,
    original: Callable[..., artifact_lock.LockHandle],
    stage_lock: pathlib.Path,
) -> artifact_lock.LockHandle:
    handle = original(service, requests, on_status, stop)
    # The settle takes its locks again (WRITE on outputs) before the run: the lock is gone then
    stage_lock.unlink(missing_ok=True)
    return handle


def _helper_lock_vanished(monkeypatch: pytest.MonkeyPatch, stage_lock: pathlib.Path) -> None:
    monkeypatch.setattr(
        artifact_lock.LocalFlockLockService,
        "acquire_many",
        functools.partialmethod(
            _helper_acquire_then_remove_stage_lock,
            original=artifact_lock.LocalFlockLockService.acquire_many,
            stage_lock=stage_lock,
        ),
    )


def _helper_raise_on_acquire(
    _service: artifact_lock.LocalFlockLockService,
    _requests: list[artifact_lock.LockRequest],
    on_status: artifact_lock.StatusCallback | None = None,
    stop: threading.Event | None = None,
) -> artifact_lock.LockHandle:
    del on_status, stop
    raise OSError("deliberate lock failure")


def _helper_skip_check_raises(monkeypatch: pytest.MonkeyPatch, _stage_lock: pathlib.Path) -> None:
    monkeypatch.setattr(
        artifact_lock.LocalFlockLockService, "acquire_many", _helper_raise_on_acquire
    )


def _helper_prepared_refusal(_monkeypatch: pytest.MonkeyPatch, stage_lock: pathlib.Path) -> None:
    stage_lock.unlink()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("prepare_refusal", "reason"),
    [
        pytest.param(_helper_lock_vanished, "probe deliberate failure", id="lock-vanished"),
        pytest.param(_helper_skip_check_raises, "deliberate lock failure", id="skip-check-raises"),
        pytest.param(_helper_prepared_refusal, "probe deliberate failure", id="prepared-refusal"),
    ],
)
async def test_a_persistent_child_refusal_completes_an_admitted_stage(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    prepare_refusal: Callable[[pytest.MonkeyPatch, pathlib.Path], None],
    reason: str,
) -> None:
    """With no run-cache row to restore it, a stage whose lock vanished or was removed needs a
    worker, and the pool's refusal completes it, as PREPARING does; a settle whose lock
    acquisition raises completes it with that error. Either way the stage completes once, failed,
    with its run history, and the next run recovers."""
    root = tmp_path.resolve() / "project"
    pipeline = warm._helper_project(root, monkeypatch, _PIPELINE)
    default_state_dir = config.get_state_dir()
    stage_state_dir = registry.get_stage_state_dir(pipeline.get_stage(_STAGE), default_state_dir)
    stage_lock = lock.StageLock(_STAGE, lock.get_stages_dir(stage_state_dir)).path
    original_probe = admission._probe_children
    original_acquire = artifact_lock.LocalFlockLockService.acquire_many
    recorder = warm._Recorder()
    inputs = _Inputs()
    async with engine_mod.Engine(pipeline=pipeline) as eng:
        eng.add_sink(recorder)
        eng.add_source(inputs)
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            await inputs.put(eng.session_request(None, force=True, reason="test"))
            ran = await recorder.wait_for(_helper_stage_ran)
            await recorder.wait_for(warm._helper_engine_state(EngineState.IDLE), start=ran)
            assert stage_lock.is_file(), "the first run must leave a lock for the skip check"
            # No run-cache row restores the stage in the coordinator, so it needs a worker
            with state_mod.StateDB(stage_state_dir) as state_db:
                assert state_db.prune_run_cache(frozenset()) > 0

            suspect = root / _HARMLESS_SUSPECT
            suspect.write_text("VALUE = 1\n")
            monkeypatch.setattr(admission, "_probe_children", _helper_failed_probe)
            prepare_refusal(monkeypatch, stage_lock)
            start = len(recorder.events)
            await inputs.put(eng.session_request(None, force=False, reason="test"))
            active = await recorder.wait_for(
                warm._helper_engine_state(EngineState.ACTIVE), start=start
            )
            idle = await recorder.wait_for(
                warm._helper_engine_state(EngineState.IDLE), start=active
            )
            completions = [
                event
                for event in recorder.events[active:idle]
                if event["type"] == "stage_completed" and event["stage"] == _STAGE
            ]
            assert len(completions) == 1, completions
            completion = completions[0]
            assert completion["type"] == "stage_completed"
            assert completion["status"] == StageStatus.FAILED, completion
            assert reason in completion["reason"], completion
            states = [
                event["state"]
                for event in recorder.events[active:idle]
                if event["type"] == "stage_state_changed" and event["stage"] == _STAGE
            ]
            assert states[-1] == StageExecutionState.COMPLETED, states
            run_id = completion.get("run_id")
            assert run_id, completion
            with state_mod.StateDB(default_state_dir, readonly=True) as state_db:
                manifest = state_db.read_run(run_id)
            assert manifest is not None, run_id
            assert _STAGE in manifest["stages"], manifest
            history = manifest["stages"][_STAGE]
            assert history["status"] == StageStatus.FAILED, history
            assert reason in history["reason"], history

            suspect.unlink()
            monkeypatch.setattr(admission, "_probe_children", original_probe)
            monkeypatch.setattr(
                artifact_lock.LocalFlockLockService, "acquire_many", original_acquire
            )
            await inputs.put(eng.session_request(None, force=True, reason="test"))
            recovered = await recorder.wait_for(_helper_stage_ran, start=idle)
            await recorder.wait_for(warm._helper_engine_state(EngineState.IDLE), start=recovered)
            tg.cancel_scope.cancel()
