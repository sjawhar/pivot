from __future__ import annotations

import contextlib
import dataclasses
import functools
import threading
from typing import TYPE_CHECKING, Any, NamedTuple

import anyio
import pytest
import watchfiles

from pivot import project, types
from pivot.engine import engine, worker_pool
from pivot.engine import types as engine_types
from pivot.storage import store as store_mod
from tests.engine import test_session_run_options as option_tests
from tests.integration import serve_test_support
from tests.integration import test_rpc_runs_and_reloads as rpc_tests

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection

    from pivot.registry import RegistryStageInfo

# Each test runs an in-process watch engine whose stages run in worker processes: CI only.
# The tests put the file watcher's events on the engine's input stream themselves, so each edit
# reaches the engine once, when the test sends it.

_TIMEOUT = rpc_tests._RUN_TIMEOUT


# p/held waits while the file HOLD exists and returns VERSION; p/kept reads it; p/gone reads
# p/kept's output and is left out where GONE_CALL is empty
_SOURCE = """\
import pathlib
import time

from pivot import Pipeline, stage

HOLD = {hold!r}


@stage
def held() -> str:
    deadline = time.monotonic() + 60
    while pathlib.Path(HOLD).exists():
        if time.monotonic() > deadline:
            raise RuntimeError("the stage hold was never released")
        time.sleep(0.01)
    return {version!r}


@stage
def kept(text: str) -> str:
    return text + "-kept"


@stage
def gone(text: str) -> str:
    return text + "-gone"


with Pipeline("p") as pipeline:
    value = kept(held())
{gone_call}"""


_GONE_CALL = "    gone(value)\n"


# A pipeline.py whose reload is rejected
_BROKEN_SOURCE = "def broken(:\n"


# A pipeline of no stage
_EMPTY_SOURCE = "from pivot import Pipeline\n\npipeline = Pipeline('p')\n"


# p/broken fails and p/other runs: the error mode decides whether p/other starts
_FAILING_SOURCE = """\
from pivot import Pipeline, stage


@stage
def broken() -> str:
    raise RuntimeError("broken on purpose")


@stage
def other() -> str:
    return "other"


with Pipeline("p") as pipeline:
    broken()
    other()
"""


# What the re-run of the edited pipeline (``_helper_source(..., "v2")``) completes
_HELD_AND_KEPT_RAN = [("p/held", types.StageStatus.RAN), ("p/kept", types.StageStatus.RAN)]


def _helper_source(hold: pathlib.Path, version: str, *, gone: bool = False) -> str:
    return _SOURCE.format(hold=str(hold), version=version, gone_call=_GONE_CALL if gone else "")


def _helper_edited_source(hold: pathlib.Path) -> str:
    """A good edit: p/held returns another value, and p/gone is no longer in the pipeline."""
    return _helper_source(hold, "v2")


def _helper_broken_source(hold: pathlib.Path) -> str:
    return _BROKEN_SOURCE


@pytest.fixture(autouse=True)
def _quiet_watcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(watchfiles, "awatch", option_tests._helper_quiet_awatch)


async def _helper_no_bridge() -> None:
    """A hold on the event loop needs no task to carry it from a worker thread."""


@dataclasses.dataclass
class _Hold:
    """A point of the reload that waits, the first time it is reached, until the test sets
    ``release``; ``reached`` is set when it gets there. ``bridge`` is a task the test runs beside
    the engine, for a point in a worker thread."""

    reached: anyio.Event = dataclasses.field(default_factory=anyio.Event)
    release: anyio.Event = dataclasses.field(default_factory=anyio.Event)
    bridge: Callable[[], Awaitable[None]] = _helper_no_bridge
    calls: int = 0

    async def wait(self) -> None:
        self.calls += 1
        if self.calls == 1:
            self.reached.set()
            await self.release.wait()


def _helper_hold_import(monkeypatch: pytest.MonkeyPatch) -> _Hold:
    """Hold the first reload before it imports the edited code (``Engine._reload_registry``)."""
    hold = _Hold()
    reload_registry = engine.Engine._reload_registry

    async def _held(
        eng: engine.Engine, changed_paths: list[str]
    ) -> dict[str, RegistryStageInfo] | str:
        await hold.wait()
        return await reload_registry(eng, changed_paths)

    monkeypatch.setattr(engine.Engine, "_reload_registry", _held)
    return hold


def _helper_hold_run_end(monkeypatch: pytest.MonkeyPatch) -> _Hold:
    """Hold the first end of a request a reload emptied (``Engine._send_run_end``)."""
    hold = _Hold()
    send_run_end = engine.Engine._send_run_end

    async def _held(eng: engine.Engine, run_id: str) -> None:
        await hold.wait()
        await send_run_end(eng, run_id)

    monkeypatch.setattr(engine.Engine, "_send_run_end", _held)
    return hold


def _helper_hold_reload_event(monkeypatch: pytest.MonkeyPatch) -> _Hold:
    """Hold the first reload event, after the pipeline swap (``Engine._emit_reload_event``)."""
    hold = _Hold()
    emit_reload_event = engine.Engine._emit_reload_event

    async def _held(eng: engine.Engine, old_stages: dict[str, RegistryStageInfo]) -> None:
        await hold.wait()
        await emit_reload_event(eng, old_stages)

    monkeypatch.setattr(engine.Engine, "_emit_reload_event", _held)
    return hold


def _helper_hold_pipeline_error(monkeypatch: pytest.MonkeyPatch) -> _Hold:
    """Hold the first report that the pipeline is invalid (``Engine._emit_pipeline_error``)."""
    hold = _Hold()
    emit_pipeline_error = engine.Engine._emit_pipeline_error

    async def _held(eng: engine.Engine, message: str | None) -> None:
        await hold.wait()
        await emit_pipeline_error(eng, message)

    monkeypatch.setattr(engine.Engine, "_emit_pipeline_error", _held)
    return hold


def _helper_hold_worker_restart(monkeypatch: pytest.MonkeyPatch) -> _Hold:
    """Hold the first replacement of the workers (``WorkerPool.restart``), which runs in a
    worker thread; the hold's bridge carries it to the test's events."""
    hold = _Hold()
    thread_reached, thread_release = threading.Event(), threading.Event()
    restart = worker_pool.WorkerPool.restart

    def _held(
        pool: worker_pool.WorkerPool, *, max_workers: int, loader_modules: Collection[str]
    ) -> None:
        thread_reached.set()
        if not thread_release.wait(_TIMEOUT):
            raise RuntimeError("the worker restart was never released")
        restart(pool, max_workers=max_workers, loader_modules=loader_modules)

    async def _bridge() -> None:
        try:
            while not thread_reached.is_set():
                await anyio.sleep(0.01)
            hold.reached.set()
            await hold.release.wait()
        finally:
            thread_release.set()

    hold.bridge = _bridge
    monkeypatch.setattr(worker_pool.WorkerPool, "restart", _held)
    return hold


@dataclasses.dataclass(frozen=True)
class _Deferred:
    """A watch engine whose run R of p/held waits on ``stage_hold``, and its client's view."""

    eng: engine.Engine
    events: rpc_tests._Events
    client: serve_test_support.Connection
    stage_hold: pathlib.Path


@contextlib.asynccontextmanager
async def _helper_deferred(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    source: Callable[[pathlib.Path], str],
    *,
    targets: list[str] | None = None,
) -> AsyncIterator[_Deferred]:
    """A served watch engine of ``source`` (given the stage hold's path) with one worker,
    started with ``targets``, in which run R of p/held runs and waits on the stage hold."""
    stage_hold = tmp_path / "stage.hold"
    pipeline = rpc_tests._helper_project(tmp_path, monkeypatch, source(stage_hold))
    async with (
        rpc_tests._helper_served(pipeline, watch=True, max_workers=1) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        monkeypatch.setattr(served.eng, "_session_targets", targets)
        events = rpc_tests._Events(poller)
        stage_hold.touch()
        try:
            await rpc_tests._helper_call(client, "run", {"stages": ["p/held"]})
            await events.wait_for(rpc_tests._helper_is("stage_started", stage="p/held"))
            yield _Deferred(served.eng, events, client, stage_hold)
        finally:
            stage_hold.unlink(missing_ok=True)
            # A red admission assertion must not leave the released import racing fixture cleanup.
            with anyio.CancelScope(shield=True):
                await _helper_wait(lambda: not served.eng.is_reloading)


async def _helper_input(eng: engine.Engine, event: engine_types.InputEvent) -> None:
    send = eng._input_send
    assert send is not None, "the engine has no input stream"
    await send.send(event)


async def _helper_edit(eng: engine.Engine, source: str) -> None:
    """Write ``source`` to pipeline.py and send the engine the change, as the watcher would."""
    pipeline_py = project.get_project_root() / "pipeline.py"
    pipeline_py.write_text(source)
    await _helper_input(
        eng,
        engine_types.CodeOrConfigChanged(
            type="code_or_config_changed", paths=[str(pipeline_py)], data_paths=[]
        ),
    )


async def _helper_defer_the_reload(deferred: _Deferred, source: str) -> None:
    """Edit pipeline.py while R runs, so its reload waits for R's end; then let R end."""
    await _helper_edit(deferred.eng, source)
    await _helper_wait(lambda: deferred.eng._reload_pending is not None)
    deferred.stage_hold.unlink()


async def _helper_wait(predicate: Callable[[], bool]) -> None:
    with anyio.fail_after(_TIMEOUT):
        while not predicate():
            await anyio.sleep(0.01)


async def _helper_reached(hold: _Hold, events: rpc_tests._Events) -> int:
    """Wait until the reload is at ``hold``; the number of events the client has then."""
    with anyio.fail_after(_TIMEOUT):
        await hold.reached.wait()
    await events.poll()
    return len(events.events)


def _helper_request(
    eng: engine.Engine, stages: list[str] | None, *, force: bool = False, no_commit: bool = False
) -> engine_types.RunRequested:
    """A ``run`` the server accepted before the reload began, with the session's options but
    ``force`` and ``no_commit``."""
    request = eng.session_request(stages, force=force, reason="agent")
    request["no_commit"] = no_commit
    return request


async def _helper_take(
    eng: engine.Engine, request: engine_types.RunRequested
) -> engine_types.RunReply | None:
    """Send ``request``, whose client waits for its id, and return the engine's answer once it
    took the request; None when the engine started a run without answering yet."""
    send, answers = anyio.create_memory_object_stream[engine_types.RunReply](1)
    async with send, answers:
        request["reply"] = send
        await _helper_input(eng, request)
        with anyio.fail_after(_TIMEOUT):
            while True:
                with contextlib.suppress(anyio.WouldBlock):
                    return answers.receive_nowait()
                if eng._run_state is not engine._RunState.IDLE:
                    return None
                await anyio.sleep(0.01)


async def _helper_take_unanswered(eng: engine.Engine, request: engine_types.RunRequested) -> None:
    """Send ``request``, whose client waits for no id, and wait until the engine took it: it
    queued the request, or it started a run."""
    queued = len(eng._restart_pending)
    await _helper_input(eng, request)
    await _helper_wait(
        lambda: len(eng._restart_pending) > queued or eng._run_state is not engine._RunState.IDLE
    )


def _helper_named(reply: engine_types.RunReply | None) -> str:
    """The queued id ``reply`` names: the engine queued the request and answered."""
    assert reply is not None, "the engine started a run for the request"
    assert (reply["error"], reply["removed_stages"]) == (None, None), reply
    run_id = reply["run_id"]
    assert run_id, f"the reply named no run: {reply}"
    return run_id


def _helper_removed(reply: engine_types.RunReply | None) -> str | None:
    """The engine dropped the request, whose stages a reload removed, and answered with them."""
    assert reply == engine_types.RunReply(run_id=None, error=None, removed_stages=["p/gone"]), reply
    return None


async def _helper_assert_held(eng: engine.Engine, events: rpc_tests._Events, start: int) -> None:
    """No run started since the event ``start``: none runs, and no ``active`` event came."""
    await anyio.wait_all_tasks_blocked()
    assert eng._run_state is engine._RunState.IDLE, "a run started while the reload was held"
    await events.poll()
    assert _helper_active_ids(events.events[start:]) == [], (
        f"a run started while the reload was held: {events.events[start:]}"
    )


async def _helper_good_reload(deferred: _Deferred, start: int, *, rejected: bool) -> int:
    """The index of the event of the good reload at or after ``start``. A rejected reload comes
    first when ``rejected``: no run starts while the pipeline is invalid, and the test then edits
    pipeline.py to the good edit."""
    events = deferred.events
    first = await events.wait_for(rpc_tests._helper_is("pipeline_reloaded", run_id=""), start=start)
    if not rejected:
        assert events.events[first]["error"] is None, events.events[first]
        return first
    assert isinstance(events.events[first]["error"], str), events.events[first]
    await _helper_wait(lambda: not deferred.eng.is_reloading)
    await _helper_assert_held(deferred.eng, events, start)
    await _helper_edit(deferred.eng, _helper_edited_source(deferred.stage_hold))
    return await events.wait_for(
        rpc_tests._helper_is("pipeline_reloaded", run_id="", error=None), start=first + 1
    )


async def _helper_finished(deferred: _Deferred, start: int) -> list[dict[str, object]]:
    """Each event from ``start`` on, once the engine has ended every run and reload."""
    await deferred.events.wait_for(
        rpc_tests._helper_is("engine_state_changed", state="idle"), start=start
    )
    await _helper_wait(lambda: deferred.eng._is_idle() and not deferred.eng.is_reloading)
    await anyio.wait_all_tasks_blocked()
    await deferred.events.poll()
    return deferred.events.events[start:]


def _helper_active_ids(events: list[dict[str, object]]) -> list[object]:
    """The run id of each ``active`` event among ``events``, in order."""
    return [
        event["run_id"]
        for event in events
        if event["type"] == "engine_state_changed" and event["state"] == "active"
    ]


def _helper_completed(
    events: list[dict[str, object]], run_id: object
) -> list[tuple[object, object]]:
    """Each stage run ``run_id`` completes among ``events``, with its status, in order."""
    return [
        (event["stage"], event["status"])
        for event in events
        if event["type"] == "stage_completed" and event["run_id"] == run_id
    ]


def _helper_record_runs(
    eng: engine.Engine, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[object, object, object]]:
    """Record the ``force``, ``no_commit`` and ``on_error`` of each run the engine starts."""
    runs = list[tuple[object, object, object]]()
    orchestrate = eng._orchestrate_execution

    async def _record(**kwargs: Any) -> Any:
        runs.append((kwargs["force"], kwargs["no_commit"], kwargs["on_error"]))
        return await orchestrate(**kwargs)

    monkeypatch.setattr(eng, "_orchestrate_execution", _record)
    return runs


# =============================================================================
# A run taken while a reload runs waits for the reload's re-run
# =============================================================================


class _Outcome(NamedTuple):
    """The runs that start after the hold, in order, each labelled ``named`` when it runs under
    the id the request's reply named and ``other`` otherwise; each run's (``force``,
    ``no_commit``); and the stages the named run completes, with their status."""

    runs: list[str]
    options: list[tuple[bool, bool]]
    named_stages: list[tuple[str, types.StageStatus]]


class _RequestCase(NamedTuple):
    """A request of ``stages`` with ``force`` and ``no_commit``, taken while the reload of an
    edit (rejected first when ``rejected``) imports it, with ``reader`` holding
    ``Engine.reading_registry`` until the good reload swapped the pipeline, and its outcome."""

    stages: list[str] | None
    force: bool
    no_commit: bool
    rejected: bool
    reader: bool
    outcome: _Outcome


_CACHED = [("p/held", types.StageStatus.CACHED), ("p/kept", types.StageStatus.CACHED)]

# Joins the re-run, which runs under its id
_JOINS = _Outcome(["named"], [(False, False)], _HELD_AND_KEPT_RAN)
# Joins the re-run, which runs forced under its id
_FORCED = _Outcome(["named"], [(True, False)], _HELD_AND_KEPT_RAN)
# Runs under its id after the re-run, whose options differ
_AFTER = _Outcome(["other", "named"], [(False, False), (False, True)], _CACHED)
# Ends with no stage under its id, then the re-run runs
_EMPTIED = _Outcome(["named", "other"], [(False, False)], [])

_REQUEST_CASES = [
    pytest.param(_RequestCase(None, False, False, False, False, _JOINS), id="session-options"),
    pytest.param(_RequestCase(None, True, False, False, False, _FORCED), id="force"),
    pytest.param(_RequestCase(None, False, True, False, False, _AFTER), id="no-commit"),
    pytest.param(
        _RequestCase(["p/gone", "p/kept"], False, False, False, True, _JOINS), id="removed-stage"
    ),
    pytest.param(_RequestCase(["p/gone"], False, False, False, False, _EMPTIED), id="only-removed"),
    pytest.param(
        _RequestCase(None, False, False, True, False, _JOINS), id="session-options-rejected"
    ),
    pytest.param(_RequestCase(None, True, False, True, False, _FORCED), id="force-rejected"),
    pytest.param(_RequestCase(None, False, True, True, False, _AFTER), id="no-commit-rejected"),
    pytest.param(
        _RequestCase(["p/gone", "p/kept"], False, False, True, True, _JOINS),
        id="removed-stage-rejected",
    ),
    pytest.param(
        _RequestCase(["p/gone"], False, False, True, False, _EMPTIED), id="only-removed-rejected"
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("case", _REQUEST_CASES)
async def test_a_run_taken_while_a_reload_imports_waits_for_the_re_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _RequestCase
) -> None:
    """Run R ends with a reload deferred to its end, which the test holds before it imports
    the edited code. The engine takes a request the server accepted before the reload: it
    queues it and names its id, and no run starts until the reload's re-run, also while a
    rejected reload leaves the pipeline invalid. The request then joins the re-run, runs after
    it when its options differ, or ends with no stage when the reload removed every stage it
    names; no stage of a run is p/gone, and the engine keeps serving."""
    hold = _helper_hold_import(monkeypatch)
    first_edit = _helper_broken_source if case.rejected else _helper_edited_source
    async with _helper_deferred(
        tmp_path, monkeypatch, functools.partial(_helper_source, version="v1", gone=True)
    ) as deferred:
        runs = _helper_record_runs(deferred.eng, monkeypatch)
        await _helper_defer_the_reload(deferred, first_edit(deferred.stage_hold))
        reading = deferred.eng.reading_registry() if case.reader else contextlib.nullcontext()
        try:
            start = await _helper_reached(hold, deferred.events)
            async with reading:
                reply = await _helper_take(
                    deferred.eng,
                    _helper_request(
                        deferred.eng, case.stages, force=case.force, no_commit=case.no_commit
                    ),
                )
                named = _helper_named(reply)
                await _helper_assert_held(deferred.eng, deferred.events, start)
                hold.release.set()
                reloaded = await _helper_good_reload(deferred, start, rejected=case.rejected)
            await _helper_finished(deferred, reloaded + 1)
        finally:
            hold.release.set()
        status = await rpc_tests._helper_status(deferred.client)

    after_hold = deferred.events.events[start:]
    labels = ["named" if run_id == named else "other" for run_id in _helper_active_ids(after_hold)]
    assert labels == case.outcome.runs, f"the runs after the hold: {after_hold}"
    assert [(force, no_commit) for force, no_commit, _ in runs] == case.outcome.options, runs
    assert _helper_completed(after_hold, named) == case.outcome.named_stages, after_hold
    assert [
        event
        for event in after_hold
        if event["type"] == "stage_started" and event["stage"] == "p/gone"
    ] == [], "a run started the stage the reload removed"
    assert status == serve_test_support.IDLE_STATUS, f"status answered {status}"


class _HoldPoint(NamedTuple):
    """A later point of the reload, ``hold``; requests that wait under the named ids of
    ``queued`` (each a stage list) when the reload starts; whether the edit is rejected first."""

    hold: Callable[[pytest.MonkeyPatch], _Hold]
    queued: list[list[str]]
    rejected: bool


@pytest.mark.anyio
@pytest.mark.parametrize(
    "point",
    [
        pytest.param(_HoldPoint(_helper_hold_run_end, [["p/gone"]], False), id="emptied-id-end"),
        pytest.param(_HoldPoint(_helper_hold_reload_event, [], False), id="reload-event"),
        pytest.param(_HoldPoint(_helper_hold_worker_restart, [], False), id="worker-restart"),
        pytest.param(
            _HoldPoint(_helper_hold_pipeline_error, [], True), id="rejected-pipeline-error"
        ),
    ],
)
async def test_a_run_taken_at_a_later_hold_point_waits_for_the_re_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, point: _HoldPoint
) -> None:
    """As the test above, with the reload held at a later await before its re-run: while it
    ends the ids of the queued requests it emptied, sends its event, replaces the workers, or
    reports that the edit left the pipeline invalid. A session-options request taken there
    gets a queued id, no run starts while the reload is held (or while the pipeline is
    invalid), and the re-run runs under the id its reply named."""
    hold = point.hold(monkeypatch)
    first_edit = _helper_broken_source if point.rejected else _helper_edited_source
    async with anyio.create_task_group() as bridge:
        bridge.start_soon(hold.bridge)
        async with _helper_deferred(
            tmp_path, monkeypatch, functools.partial(_helper_source, version="v1", gone=True)
        ) as deferred:
            queued = [
                serve_test_support.waiting_request(deferred.eng, stages) for stages in point.queued
            ]
            monkeypatch.setattr(deferred.eng, "_restart_pending", list(queued))
            # Worker replacement follows the reload event, so retain the cursor before the edit.
            await deferred.events.poll()
            edited = len(deferred.events.events)
            await _helper_defer_the_reload(deferred, first_edit(deferred.stage_hold))
            try:
                start = await _helper_reached(hold, deferred.events)
                reply = await _helper_take(deferred.eng, _helper_request(deferred.eng, None))
                named = _helper_named(reply)
                await _helper_assert_held(deferred.eng, deferred.events, start)
                hold.release.set()
                reloaded = await _helper_good_reload(deferred, edited, rejected=point.rejected)
                await _helper_finished(deferred, reloaded + 1)
            finally:
                hold.release.set()
            status = await rpc_tests._helper_status(deferred.client)
            after_hold = deferred.events.events[start:]
            assert _helper_active_ids(after_hold) == [
                *(waiting.request["run_id"] for waiting in queued),
                named,
            ], f"the runs after the hold: {after_hold}"
            assert _helper_completed(after_hold, named) == _HELD_AND_KEPT_RAN, after_hold
            assert status == serve_test_support.IDLE_STATUS, f"status answered {status}"
        bridge.cancel_scope.cancel()


class _EmptiedCase(NamedTuple):
    """Where the reload waits (``hold``) when the engine takes a request of p/gone alone;
    how it takes the request (``take``); what the answer gives (``answer`` checks it and returns
    the id it names, if any); and the events that carry that id."""

    hold: Callable[[pytest.MonkeyPatch], _Hold]
    take: Callable[
        [engine.Engine, engine_types.RunRequested], Awaitable[engine_types.RunReply | None]
    ]
    answer: Callable[[engine_types.RunReply | None], str | None]
    named_events: list[tuple[str, str]]


def _helper_unanswered(reply: engine_types.RunReply | None) -> str | None:
    assert reply is None, f"a request with no reply stream was answered: {reply}"
    return None


_ACTIVE_THEN_IDLE = [("engine_state_changed", "active"), ("engine_state_changed", "idle")]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _EmptiedCase(_helper_hold_import, _helper_take, _helper_named, _ACTIVE_THEN_IDLE),
            id="during-import",
        ),
        pytest.param(
            _EmptiedCase(_helper_hold_reload_event, _helper_take, _helper_removed, []),
            id="after-swap",
        ),
        pytest.param(
            _EmptiedCase(_helper_hold_import, _helper_take_unanswered, _helper_unanswered, []),
            id="no-return-run-id",
        ),
    ],
)
async def test_an_emptied_request_ends_by_when_the_engine_took_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _EmptiedCase
) -> None:
    """A request that names only p/gone, which the reload removes. Taken during the import, it
    is queued under the id its reply names, and once the pipeline is swapped that id gets
    ``active`` then ``idle`` with nothing between. Taken after the swap, the engine drops it
    and answers with its stages (the server's -32001), and no event carries an id for it.
    Taken during the import with no reply stream, it is queued and dropped with no event. In
    each case no run starts while the reload is held, and the reload's re-run runs."""
    hold = case.hold(monkeypatch)
    async with _helper_deferred(
        tmp_path, monkeypatch, functools.partial(_helper_source, version="v1", gone=True)
    ) as deferred:
        await _helper_defer_the_reload(deferred, _helper_edited_source(deferred.stage_hold))
        try:
            start = await _helper_reached(hold, deferred.events)
            request = _helper_request(deferred.eng, ["p/gone"])
            reply = await case.take(deferred.eng, request)
            named = case.answer(reply)
            await _helper_assert_held(deferred.eng, deferred.events, start)
            hold.release.set()
            reloaded = await _helper_good_reload(deferred, start, rejected=False)
            await _helper_finished(deferred, reloaded + 1)
        finally:
            hold.release.set()

    after_hold = deferred.events.events[start:]
    active = _helper_active_ids(after_hold)
    assert active[:-1] == [run_id for run_id in [named] if run_id is not None], after_hold
    assert _helper_completed(after_hold, active[-1]) == _HELD_AND_KEPT_RAN, after_hold
    assert [
        (event["type"], event.get("state"))
        for event in after_hold
        if named is not None and event["run_id"] == named
    ] == case.named_events, after_hold


# =============================================================================
# Precedence, exits with no re-run, a second edit and the session's error mode
# =============================================================================


_NEEDS_SOURCE = """\
from pivot import Pipeline, stage


@stage
def needs(text: str) -> str:
    return text


with Pipeline("p") as pipeline:
    needs(pipeline.input("missing.txt"))
"""


@pytest.mark.anyio
async def test_a_run_taken_during_a_reload_that_starts_with_the_pipeline_invalid_waits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first run stops on the missing input of p/needs. The input arrives, and its
    recovery run starts; the test holds it before it checks its inputs, removes the input
    again and edits pipeline.py to drop p/needs, so the recovery run marks the pipeline invalid
    again and the reload of the edit starts with the pipeline invalid. A request taken during
    that reload's import gets a queued id, not -32003, and joins the re-run of the good
    reload."""
    hold = _helper_hold_import(monkeypatch)
    pipeline = rpc_tests._helper_project(tmp_path, monkeypatch, _NEEDS_SOURCE)
    missing = project.get_project_root() / "data" / "raw" / "missing.txt"
    missing.parent.mkdir(parents=True)
    async with (
        rpc_tests._helper_served(pipeline, watch=True, max_workers=1) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        deferred = _Deferred(served.eng, rpc_tests._Events(poller), client, tmp_path / "unused")
        events = deferred.events
        await rpc_tests._helper_call(client, "run", {"stages": None})
        await events.wait_for_run()
        await _helper_wait(served.eng._is_idle)
        assert served.eng._missing_dependency_run is not None, "the first run did not stop"
        await events.poll()
        recovering = len(events.events)
        # The recovery run waits for each reader of the registry before it checks its inputs
        async with served.eng.reading_registry():
            missing.write_text("arrived")
            await _helper_input(
                served.eng,
                engine_types.DataArtifactChanged(
                    type="data_artifact_changed", paths=[str(missing)]
                ),
            )
            await events.wait_for(
                rpc_tests._helper_is("engine_state_changed", state="active"), start=recovering
            )
            missing.unlink()
            await _helper_edit(served.eng, _helper_edited_source(deferred.stage_hold))
            await _helper_wait(lambda: served.eng._reload_pending is not None)
        try:
            start = await _helper_reached(hold, events)
            assert served.eng.pipeline_error is not None, "the reload began with a valid pipeline"
            reply = await _helper_take(served.eng, _helper_request(served.eng, None))
            named = _helper_named(reply)
            await _helper_assert_held(served.eng, events, start)
            hold.release.set()
            reloaded = await _helper_good_reload(deferred, start, rejected=False)
            await _helper_finished(deferred, reloaded + 1)
        finally:
            hold.release.set()
        status = await rpc_tests._helper_status(client)

    after_hold = events.events[start:]
    assert _helper_active_ids(after_hold) == [named], after_hold
    assert _helper_completed(after_hold, named) == _HELD_AND_KEPT_RAN, after_hold
    assert status == serve_test_support.IDLE_STATUS, f"status answered {status}"


class _NoRerunCase(NamedTuple):
    """A session started with ``targets``; an edit to ``edit`` whose reload starts no re-run;
    a request of ``stages`` taken during its import; the stages the request's run starts."""

    targets: list[str] | None
    edit: Callable[[pathlib.Path], str]
    stages: list[str]
    started: list[str]


def _helper_empty_source(hold: pathlib.Path) -> str:
    return _EMPTY_SOURCE


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _NoRerunCase(["p/gone"], _helper_edited_source, ["p/kept"], ["p/held", "p/kept"]),
            id="targets-removed",
        ),
        pytest.param(_NoRerunCase(None, _helper_empty_source, ["p/gone"], []), id="empty-pipeline"),
    ],
)
async def test_reload_that_starts_no_rerun_releases_waiting_requests(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _NoRerunCase
) -> None:
    """A good reload that starts no re-run (it leaves a targeted session no target, or the
    pipeline no stage) releases the request it held: the request runs under its id after the
    reload, or ends with no stage when the reload removed every stage it names. A later edit
    that brings p/gone back reloads and runs, so nothing stays held."""
    hold = _helper_hold_import(monkeypatch)
    async with _helper_deferred(
        tmp_path,
        monkeypatch,
        functools.partial(_helper_source, version="v1", gone=True),
        targets=case.targets,
    ) as deferred:
        await _helper_defer_the_reload(deferred, case.edit(deferred.stage_hold))
        try:
            start = await _helper_reached(hold, deferred.events)
            named = _helper_named(
                await _helper_take(deferred.eng, _helper_request(deferred.eng, case.stages))
            )
            await _helper_assert_held(deferred.eng, deferred.events, start)
            hold.release.set()
            await _helper_good_reload(deferred, start, rejected=False)
            # The request's end can come before the reload's event: from the hold on
            await _helper_finished(deferred, start)
        finally:
            hold.release.set()
        released = deferred.events.events[start:]
        later = len(deferred.events.events)
        await _helper_edit(deferred.eng, _helper_source(deferred.stage_hold, "v3", gone=True))
        brought_back = await _helper_good_reload(deferred, later, rejected=False)
        rerun = await _helper_finished(deferred, brought_back + 1)
        status = await rpc_tests._helper_status(deferred.client)

    assert _helper_active_ids(released) == [named], released
    assert rpc_tests._helper_state_changes(released, named) == ["active", "idle"], released
    assert rpc_tests._helper_started(rpc_tests._helper_run_events(released, named)) == (
        case.started
    ), released
    assert rpc_tests._helper_started(rerun) == ["p/held", "p/kept", "p/gone"], rerun
    assert status == serve_test_support.IDLE_STATUS, f"status answered {status}"


def _helper_kept_output(eng: engine.Engine) -> str:
    """What p/kept wrote."""
    pipeline = eng._require_pipeline()
    store = store_mod.WorkspaceStore(
        project_root=project.get_project_root(),
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )
    return store.resolve_display_path(pipeline.get_stage("p/kept")["outs"][0]).read_text()


@pytest.mark.anyio
async def test_a_second_edit_during_a_held_reload_runs_after_the_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second edit arrives while the deferred reload of the first is held after its import.
    The second reload waits for the first, which runs its re-run, then reloads the later code:
    the last re-run writes the second edit's value. No run starts while either reload is
    held."""
    first, second = _Hold(), _Hold()
    imports = list[int]()
    reload_registry = engine.Engine._reload_registry

    async def _held(
        eng: engine.Engine, changed_paths: list[str]
    ) -> dict[str, RegistryStageInfo] | str:
        imports.append(len(imports))
        result = await reload_registry(eng, changed_paths)
        await (first if len(imports) == 1 else second).wait()
        return result

    monkeypatch.setattr(engine.Engine, "_reload_registry", _held)
    async with _helper_deferred(
        tmp_path, monkeypatch, functools.partial(_helper_source, version="v1", gone=True)
    ) as deferred:
        await _helper_defer_the_reload(deferred, _helper_source(deferred.stage_hold, "first"))
        try:
            first_start = await _helper_reached(first, deferred.events)
            await _helper_edit(deferred.eng, _helper_source(deferred.stage_hold, "second"))
            await _helper_assert_held(deferred.eng, deferred.events, first_start)
            assert imports == [0], "the second reload began during the first"
            first.release.set()
            second_start = await _helper_reached(second, deferred.events)
            await _helper_assert_held(deferred.eng, deferred.events, second_start)
            first_reloads = [
                event
                for event in deferred.events.events[first_start:second_start]
                if event["type"] == "pipeline_reloaded" and event["run_id"] == ""
            ]
            second.release.set()
            reloaded = await _helper_good_reload(deferred, second_start, rejected=False)
            await _helper_finished(deferred, reloaded + 1)
        finally:
            first.release.set()
            second.release.set()
        kept = _helper_kept_output(deferred.eng)
        status = await rpc_tests._helper_status(deferred.client)

    assert imports == [0, 1], f"the reloads: {imports}"
    assert [event["error"] for event in first_reloads] == [None], first_reloads
    assert kept == "second-kept", f"the last re-run wrote {kept!r}"
    assert status == serve_test_support.IDLE_STATUS, f"status answered {status}"


def _helper_failing_source(hold: pathlib.Path) -> str:
    return _FAILING_SOURCE


@pytest.mark.anyio
async def test_set_on_error_reaches_a_request_held_by_a_reload(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A forced ``--no-commit`` request queues during the import of a rejected reload; then
    ``set_on_error`` sets ``keep_going``. After the fixing edit, the re-run and then the
    request, under the id its reply named, both run in the new mode: p/broken fails and p/other
    still runs."""
    hold = _helper_hold_import(monkeypatch)
    async with _helper_deferred(
        tmp_path, monkeypatch, functools.partial(_helper_source, version="v1", gone=True)
    ) as deferred:
        runs = _helper_record_runs(deferred.eng, monkeypatch)
        await _helper_defer_the_reload(deferred, _BROKEN_SOURCE)
        try:
            start = await _helper_reached(hold, deferred.events)
            named = _helper_named(
                await _helper_take(
                    deferred.eng, _helper_request(deferred.eng, None, force=True, no_commit=True)
                )
            )
            accepted = await rpc_tests._helper_call(
                deferred.client, "set_on_error", {"mode": "keep_going"}
            )
            await _helper_assert_held(deferred.eng, deferred.events, start)
            hold.release.set()
            rejected = await deferred.events.wait_for(
                rpc_tests._helper_is("pipeline_reloaded", run_id=""), start=start
            )
            await _helper_wait(lambda: not deferred.eng.is_reloading)
            await _helper_assert_held(deferred.eng, deferred.events, start)
            await _helper_edit(deferred.eng, _helper_failing_source(deferred.stage_hold))
            reloaded = await deferred.events.wait_for(
                rpc_tests._helper_is("pipeline_reloaded", run_id="", error=None),
                start=rejected + 1,
            )
            await _helper_finished(deferred, reloaded + 1)
        finally:
            hold.release.set()

    assert accepted == rpc_tests._KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    after_reload = deferred.events.events[reloaded:]
    active = _helper_active_ids(after_reload)
    assert len(active) == 2 and active[0] != named and active[1] == named, after_reload
    assert runs == [
        (False, False, types.OnError.KEEP_GOING),
        (True, True, types.OnError.KEEP_GOING),
    ], f"the runs started with {runs}"
    for run_id in active:
        assert dict(_helper_completed(after_reload, run_id)) == {
            "p/broken": types.StageStatus.FAILED,
            "p/other": types.StageStatus.RAN,
        }, after_reload
