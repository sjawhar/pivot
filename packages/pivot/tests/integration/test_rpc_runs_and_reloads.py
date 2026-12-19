from __future__ import annotations

import contextlib
import dataclasses
import datetime
import functools
import logging
import threading
from typing import TYPE_CHECKING, cast

import anyio
import pytest
import watchfiles

from pivot import config, discovery, project, run_history, types
from pivot.cli import repro
from pivot.engine import agent_rpc, engine, sources
from pivot.engine import types as engine_types
from pivot.storage import artifact_lock, state
from tests import helpers
from tests.integration import serve_test_support

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncIterator, Callable, Iterator, Mapping

    from pivot.registry import PipelineLike, RegistryStageInfo

# The longest a test waits for a served engine to reach an event, in seconds: a run starts
# worker processes
_RUN_TIMEOUT = 60


# demo/slow and demo/twin wait while the file HOLD exists; demo/after reads demo/slow's output
_HELD_SOURCE = """\
import os
import time

from pivot.compose import Pipeline, stage

HOLD = {hold!r}


@stage
def slow() -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return "slow"


@stage
def after(text: str) -> str:
    return text + "-after"


@stage
def twin() -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return "twin"


@stage
def other() -> str:
    return "other"


with Pipeline("demo") as pipeline:
    after(slow())
    twin()
{other_call}"""


_OTHER_CALL = "    other()\n"


def _helper_held_source(hold: pathlib.Path, *, other_call: str = _OTHER_CALL) -> str:
    """``_HELD_SOURCE`` for the file ``hold``; an empty ``other_call`` leaves demo/other out."""
    return _HELD_SOURCE.format(hold=str(hold), other_call=other_call)


# A run of every stage after its inputs change (held.txt, redone.txt, stopped.txt) ends each
# stage its own way: demo/held waits while the file HOLD exists, demo/kept is cached, demo/redone
# runs, demo/broken fails, demo/after_broken is blocked, and demo/stopped can be cancelled
_COMPLETIONS_SOURCE = """\
import os
import time

from pivot.compose import Pipeline, stage

HOLD = {hold!r}


@stage
def held(text: str) -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return text


@stage
def kept() -> str:
    return "kept"


@stage
def redone(text: str) -> str:
    return text


@stage
def broken() -> str:
    raise RuntimeError("broken on purpose")


@stage
def after_broken(text: str) -> str:
    return text


@stage
def stopped(text: str) -> str:
    return text


with Pipeline("demo") as pipeline:
    held(pipeline.input("held.txt"))
    kept()
    redone(pipeline.input("redone.txt"))
    after_broken(broken())
    stopped(pipeline.input("stopped.txt"))
"""


_COMPLETIONS_INPUTS = {
    "data/raw/held.txt": "1",
    "data/raw/redone.txt": "1",
    "data/raw/stopped.txt": "1",
}


# demo/cut is mapped over demo/plan's files a.txt and b.txt (instances demo/cut@a, demo/cut@b);
# demo/plan waits while HOLD_PLAN exists, each instance while HOLD_CUT exists
_MAPPED_SOURCE = """\
import os
import time
from typing import Annotated

from pivot.compose import Pipeline, directory, stage

HOLD_PLAN = {hold_plan!r}
HOLD_CUT = {hold_cut!r}


@stage
def plan() -> Annotated[dict[str, str], directory]:
    while os.path.exists(HOLD_PLAN):
        time.sleep(0.05)
    return {{"a.txt": "a", "b.txt": "b"}}


@stage
def cut(entry: str) -> str:
    while os.path.exists(HOLD_CUT):
        time.sleep(0.05)
    return entry


with Pipeline("demo") as pipeline:
    cut(pipeline.map(plan()))
"""


_INSTANCES = ("demo/cut@a", "demo/cut@b")


def _helper_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    files: Mapping[str, str] | None = None,
) -> PipelineLike:
    """A project at ``tmp_path/project``, resolved as the paths in its pipeline's messages are,
    with ``source`` as its ``pipeline.py`` and ``files`` (each path relative to its root, with
    its text); it is the project root and the working directory. Returns its pipeline."""
    pipeline = helpers.discover_project(tmp_path.resolve(), monkeypatch, files or {}, source)
    monkeypatch.chdir(project.get_project_root())
    return pipeline


@dataclasses.dataclass(frozen=True)
class _Served:
    """An engine served on the project's socket as ``pivot repro --watch --serve`` serves its
    own: its stages run in workers, and its events reach ``events_since`` through an
    ``EventBuffer``. Its session's error mode is ``fail``."""

    eng: engine.Engine
    socket_path: pathlib.Path


@contextlib.asynccontextmanager
async def _helper_served(
    pipeline: PipelineLike,
    *,
    watch: bool = False,
    all_pipelines: bool = False,
    max_workers: int = 2,
) -> AsyncIterator[_Served]:
    """Run an engine of ``pipeline`` with its server at ``.pivot/agent.sock`` while the block
    runs. With ``watch`` it also watches the project, as a watch session does, and the block
    starts once its startup snapshot is taken. No run starts until a client asks for one."""
    root = project.get_project_root()
    socket_path = root / serve_test_support.SOCKET
    buffer = agent_rpc.EventBuffer()
    ready = threading.Event()
    async with engine.Engine(
        pipeline=pipeline, all_pipelines=all_pipelines, max_workers=max_workers
    ) as eng:
        eng.add_sink(buffer)
        eng.add_source(
            agent_rpc.AgentRpcSource(
                socket_path=socket_path,
                handler=agent_rpc.AgentRpcHandler(engine=eng, event_buffer=buffer),
                ready=ready,
            )
        )
        if watch:
            eng.add_source(sources.FilesystemSource(watch_paths=[root], debounce_ms=50))
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            with anyio.fail_after(_RUN_TIMEOUT):
                while not ready.is_set():
                    await anyio.sleep(0.01)
                await eng.wait_for_fingerprints()
            await anyio.wait_all_tasks_blocked()
            yield _Served(eng, socket_path)
            tg.cancel_scope.cancel()


@contextlib.contextmanager
def _helper_holding(hold: pathlib.Path) -> Iterator[None]:
    """Keep each stage that waits on the file ``hold`` waiting while the block runs."""
    hold.touch()
    try:
        yield
    finally:
        hold.unlink(missing_ok=True)


class _Events:
    """The engine's events as a client polls them with ``events_since`` on a connection of its
    own, oldest first, each as it crossed the wire."""

    _connection: serve_test_support.Connection
    _version: int
    events: list[dict[str, object]]

    def __init__(self, connection: serve_test_support.Connection) -> None:
        self._connection = connection
        self._version = 0
        self.events = list[dict[str, object]]()

    async def poll(self) -> None:
        """Read the events after the last one read."""
        await self._connection.send(
            {
                "jsonrpc": "2.0",
                "method": "events_since",
                "params": {"version": self._version},
                "id": "events",
            }
        )
        reply = await self._connection.reply()
        result = cast("dict[str, list[dict[str, object]]]", reply["result"])
        for versioned in result["events"]:
            self.events.append(cast("dict[str, object]", versioned["event"]))
            self._version = cast("int", versioned["version"])

    async def wait_for(
        self, predicate: Callable[[dict[str, object]], bool], *, start: int = 0
    ) -> int:
        """The index of the first event at or after ``start`` that matches ``predicate``,
        polling until one arrives."""
        with anyio.fail_after(_RUN_TIMEOUT):
            while True:
                for index in range(start, len(self.events)):
                    if predicate(self.events[index]):
                        return index
                await anyio.sleep(0.05)
                await self.poll()

    async def wait_for_run(self, *, start: int = 0) -> tuple[int, int]:
        """The indexes of the next ``active`` event at or after ``start`` and of the state
        change that ends that run, once it has ended."""
        active = await self.wait_for(
            _helper_is("engine_state_changed", state="active"), start=start
        )
        end = await self.wait_for(_helper_is("engine_state_changed"), start=active + 1)
        return active, end


def _helper_is(event_type: str, **fields: object) -> Callable[[dict[str, object]], bool]:
    """Whether a polled event is of ``event_type`` and holds each of ``fields``."""

    def _matches(event: dict[str, object]) -> bool:
        return event["type"] == event_type and all(
            event.get(name) == value for name, value in fields.items()
        )

    return _matches


def _helper_starts_one_of(*stages: str) -> Callable[[dict[str, object]], bool]:
    """Whether a polled event starts one of ``stages``."""

    def _matches(event: dict[str, object]) -> bool:
        return event["type"] == "stage_started" and event["stage"] in stages

    return _matches


def _helper_starts_a_run_but(run_id: str) -> Callable[[dict[str, object]], bool]:
    """Whether a polled event starts a run other than ``run_id``."""

    def _matches(event: dict[str, object]) -> bool:
        return (
            event["type"] == "engine_state_changed"
            and event["state"] == "active"
            and event["run_id"] != run_id
        )

    return _matches


def _helper_run_events(events: list[dict[str, object]], run_id: str) -> list[dict[str, object]]:
    """Run ``run_id``'s events: its ``active`` event, the events after it, and the first state
    change after it, which ends the run."""
    starts = [
        index
        for index, event in enumerate(events)
        if event["type"] == "engine_state_changed"
        and event["state"] == "active"
        and event["run_id"] == run_id
    ]
    assert len(starts) == 1, f"run {run_id} started {len(starts)} times"
    ends = [
        index
        for index in range(starts[0] + 1, len(events))
        if events[index]["type"] == "engine_state_changed"
    ]
    assert ends, f"run {run_id} has not ended"
    return events[starts[0] : ends[0] + 1]


def _helper_completions(events: list[dict[str, object]]) -> dict[object, object]:
    """Each stage that ``events`` complete, with its status."""
    return {
        event["stage"]: event["status"] for event in events if event["type"] == "stage_completed"
    }


def _helper_started(events: list[dict[str, object]]) -> list[object]:
    """Each stage that ``events`` start, in order."""
    return [event["stage"] for event in events if event["type"] == "stage_started"]


def _helper_state_changes(events: list[dict[str, object]], run_id: str) -> list[object]:
    """The state of each state change among ``events`` that carries ``run_id``."""
    return [
        event["state"]
        for event in events
        if event["type"] == "engine_state_changed" and event["run_id"] == run_id
    ]


async def _helper_call(
    connection: serve_test_support.Connection, method: str, params: dict[str, object]
) -> dict[str, object]:
    """Send ``method`` with ``params`` on ``connection`` and return the server's reply."""
    await connection.send({"jsonrpc": "2.0", "method": method, "params": params, "id": method})
    return await connection.reply()


async def _helper_status(connection: serve_test_support.Connection) -> object:
    """The result of ``status`` on ``connection``."""
    return (await _helper_call(connection, "status", {}))["result"]


async def _helper_after_the_second_of(run_id: str) -> None:
    """Wait until a run id made now carries a later time than ``run_id``: run ids sort by that
    time (``run_history.run_id_time``), to the second."""
    made = run_history.run_id_time(run_id)
    with anyio.fail_after(serve_test_support.TIMEOUT):
        while run_history.run_id_time(run_history.generate_run_id()) == made:
            await anyio.sleep(0.05)


async def _helper_wait_deferred(caplog: pytest.LogCaptureFixture) -> None:
    """Wait until the engine defers a reload to the end of its run."""
    with anyio.fail_after(_RUN_TIMEOUT):
        while "deferring reload" not in caplog.text:
            await anyio.sleep(0.05)


def _helper_stage_lock(pipeline: PipelineLike, stage: str) -> list[artifact_lock.LockRequest]:
    """The lock that ``stage`` takes to write its outputs."""
    return artifact_lock.expand_lock_requests(
        {}, pipeline.get_stage(stage)["outs"], project.get_project_root()
    )


def _helper_lock_service() -> artifact_lock.LocalFlockLockService:
    """The artifact locks of the project's state directory, which its stages take."""
    return artifact_lock.LocalFlockLockService(config.get_state_dir() / "locks")


# =============================================================================
# What `status` lists
# =============================================================================


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_are_empty_without_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the first run and between two runs, ``status`` lists no stage."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        before = await _helper_status(client)
        await _helper_call(client, "run", {"stages": ["demo/after"]})
        await events.wait_for_run()
        between = await _helper_status(client)

    assert before == serve_test_support.IDLE_STATUS, f"status before the first run: {before}"
    assert between == serve_test_support.IDLE_STATUS, f"status between runs: {between}"


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_is_empty_before_the_schedule_of_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that has started but has not built its schedule lists no stage, not even one that
    an earlier run left unfinished: demo/after_broken stays blocked in the scheduler after the
    run in which demo/broken failed."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _COMPLETIONS_SOURCE.format(hold=str(tmp_path / "hold")),
        _COMPLETIONS_INPUTS,
    )

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await _helper_call(client, "run", {"stages": ["demo/after_broken"]})
        earlier_start, earlier_end = await events.wait_for_run()
        # A run start waits for each reader of the registry, before it builds its schedule
        async with served.eng.reading_registry():
            await _helper_call(client, "run", {"stages": ["demo/kept"]})
            await events.wait_for(
                _helper_is("engine_state_changed", state="active"), start=earlier_end + 1
            )
            unscheduled = await _helper_status(client)
        await events.wait_for_run(start=earlier_end + 1)

    assert _helper_completions(events.events[earlier_start : earlier_end + 1]) == {
        "demo/broken": types.StageStatus.FAILED,
        "demo/after_broken": types.StageStatus.BLOCKED,
    }
    assert unscheduled == {"state": "active", "running": [], "pending": []}, (
        f"status before the run's schedule: {unscheduled}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_names_running_and_pending_stages(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While demo/slow runs, demo/after, which reads its output, waits: ``status`` lists the
    first as running and the second as pending."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            during = await _helper_status(client)
        await events.wait_for_run()

    assert during == {"state": "active", "running": ["demo/slow"], "pending": ["demo/after"]}, (
        f"status while demo/slow runs: {during}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_a_ready_stage_as_pending(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one worker, of two stages that depend on nothing, one runs and the other is ready
    and waits for the worker: ``status`` lists it as pending."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline, max_workers=1) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow", "demo/twin"]})
            started = await events.wait_for(_helper_starts_one_of("demo/slow", "demo/twin"))
            during = await _helper_status(client)
        await events.wait_for_run()

    running = events.events[started]["stage"]
    ready = [stage for stage in ("demo/slow", "demo/twin") if stage != running]
    assert during == {"state": "active", "running": [running], "pending": ready}, (
        f"status while {running} has the one worker: {during}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_a_stage_waiting_on_a_lock_as_running(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test holds the lock on demo/slow's output: the run's check of demo/slow waits on it,
    and ``status`` lists demo/slow as running and demo/after as pending."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await _helper_call(client, "run", {"stages": ["demo/after"]})
        _, first_end = await events.wait_for_run()
        with _helper_lock_service().acquire_many(_helper_stage_lock(pipeline, "demo/slow")):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(
                _helper_is(
                    "stage_state_changed",
                    stage="demo/slow",
                    state=engine_types.StageExecutionState.WAITING_ON_LOCK,
                ),
                start=first_end + 1,
            )
            waiting = await _helper_status(client)
        await events.wait_for_run(start=first_end + 1)

    assert waiting == {"state": "active", "running": ["demo/slow"], "pending": ["demo/after"]}, (
        f"status while demo/slow waits on its lock: {waiting}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_leaves_out_each_completed_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While demo/held runs, every other stage of the run has completed: demo/kept cached,
    demo/redone ran, demo/broken failed, demo/after_broken blocked, and demo/stopped cancelled.
    ``status`` lists none of them.

    demo/stopped is cancelled while its check waits on the lock the test holds on its output:
    the cancel comes first, so once the lock is free the run starts it no more. Each ready stage
    settles beside the others (``executor.settle``), so demo/stopped can wait on its lock before
    another stage has started: the cancel waits until demo/held has started and every other
    stage has completed, so it reaches demo/stopped alone.
    """
    hold = tmp_path / "hold"
    pipeline = _helper_project(
        tmp_path, monkeypatch, _COMPLETIONS_SOURCE.format(hold=str(hold)), _COMPLETIONS_INPUTS
    )
    root = project.get_project_root()
    completed = ("demo/kept", "demo/redone", "demo/broken", "demo/after_broken", "demo/stopped")

    async with (
        _helper_served(pipeline, max_workers=4) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await _helper_call(
            client,
            "run",
            {"stages": ["demo/held", "demo/kept", "demo/redone", "demo/stopped"]},
        )
        _, first_end = await events.wait_for_run()
        for name in _COMPLETIONS_INPUTS:
            (root / name).write_text("2")
        with _helper_holding(hold):
            with _helper_lock_service().acquire_many(_helper_stage_lock(pipeline, "demo/stopped")):
                await _helper_call(client, "run", {"stages": None})
                await events.wait_for(
                    _helper_is("stage_started", stage="demo/held"), start=first_end + 1
                )
                for stage in completed[:-1]:
                    await events.wait_for(
                        _helper_is("stage_completed", stage=stage), start=first_end + 1
                    )
                await events.wait_for(
                    _helper_is(
                        "stage_state_changed",
                        stage="demo/stopped",
                        state=engine_types.StageExecutionState.WAITING_ON_LOCK,
                    ),
                    start=first_end + 1,
                )
                await _helper_call(client, "cancel", {})
                await anyio.wait_all_tasks_blocked()
            for stage in completed:
                await events.wait_for(
                    _helper_is("stage_completed", stage=stage), start=first_end + 1
                )
            during = await _helper_status(client)
        second_start, second_end = await events.wait_for_run(start=first_end + 1)

    assert _helper_completions(events.events[second_start : second_end + 1]) == {
        "demo/held": types.StageStatus.RAN,
        "demo/kept": types.StageStatus.CACHED,
        "demo/redone": types.StageStatus.RAN,
        "demo/broken": types.StageStatus.FAILED,
        "demo/after_broken": types.StageStatus.BLOCKED,
        "demo/stopped": types.StageStatus.CANCELLED,
    }
    assert during == {"state": "active", "running": ["demo/held"], "pending": []}, (
        f"status while only demo/held is unfinished: {during}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_lists_instances_and_no_template(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The template demo/cut is in neither list, before or after it expands; each instance it
    adds is listed by its state: with one worker, one runs and the other is pending."""
    hold_plan = tmp_path / "hold_plan"
    hold_cut = tmp_path / "hold_cut"
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _MAPPED_SOURCE.format(hold_plan=str(hold_plan), hold_cut=str(hold_cut)),
    )

    async with (
        _helper_served(pipeline, max_workers=1) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold_cut):
            with _helper_holding(hold_plan):
                await _helper_call(client, "run", {"stages": None})
                await events.wait_for(_helper_is("stage_started", stage="demo/plan"))
                producing = await _helper_status(client)
            started = await events.wait_for(_helper_starts_one_of(*_INSTANCES))
            expanded = await _helper_status(client)
        await events.wait_for_run()

    running = events.events[started]["stage"]
    ready = [instance for instance in _INSTANCES if instance != running]
    assert producing == {"state": "active", "running": ["demo/plan"], "pending": []}, (
        f"status before the template expands: {producing}"
    )
    assert expanded == {"state": "active", "running": [running], "pending": ready}, (
        f"status after the template expanded: {expanded}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_during_a_cancel_lists_running_until_they_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a ``cancel``, demo/slow still runs and demo/after, which the cancel keeps from
    starting, is still pending until the engine marks it cancelled at the run's end."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            await _helper_call(client, "cancel", {})
            await anyio.wait_all_tasks_blocked()
            cancelling = await _helper_status(client)
        start, end = await events.wait_for_run()
        ended = await _helper_status(client)

    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.CANCELLED,
    }
    assert cancelling == {"state": "active", "running": ["demo/slow"], "pending": ["demo/after"]}, (
        f"status while the cancelled run stops: {cancelling}"
    )
    assert ended == serve_test_support.IDLE_STATUS, f"status after the cancelled run ended: {ended}"


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_status_keeps_its_three_keys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idle or during a run, the ``status`` result holds exactly ``state``, ``running`` and
    ``pending``."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        idle = await _helper_status(client)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            during = await _helper_status(client)
        await events.wait_for_run()

    for result in (idle, during):
        assert isinstance(result, dict), f"status gave {result}"
        assert sorted(cast("dict[str, object]", result)) == ["pending", "running", "state"], result


# =============================================================================
# What `run` replies, through a served engine
# =============================================================================


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_returns_the_id_of_the_run_it_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run`` with ``return_run_id: true`` on an idle engine names the run it starts, and every
    event of that run carries that id."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        reply = await _helper_call(client, "run", {"stages": ["demo/after"], "return_run_id": True})
        run_id = serve_test_support.named_run(reply)
        await events.wait_for_run()

    run_events = _helper_run_events(events.events, run_id)
    assert {event["run_id"] for event in run_events} == {run_id}, run_events
    assert _helper_completions(run_events) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.RAN,
    }


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_during_a_run_returns_the_restart_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run`` with ``return_run_id: true`` during a run cancels it and names a new id N for the
    restart it queues; the restart runs under N with the cancelled run's stages. The run's
    manifest under N holds the time the restart started, and run history lists N before the
    cancelled run."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled_id = cast("str", events.events[started]["run_id"])
            await _helper_after_the_second_of(cancelled_id)
            reply = await _helper_call(
                client, "run", {"stages": ["demo/after"], "return_run_id": True}
            )
        restart_id = serve_test_support.named_run(reply)
        restart_start = await events.wait_for(
            _helper_is("engine_state_changed", state="active", run_id=restart_id)
        )
        await events.wait_for(_helper_is("engine_state_changed"), start=restart_start + 1)

    with state.StateDB(config.get_state_dir()) as state_db:
        listed = [run["run_id"] for run in state_db.list_runs()]
        restart_manifest = state_db.read_run(restart_id)
        cancelled_manifest = state_db.read_run(cancelled_id)
    assert _helper_completions(_helper_run_events(events.events, cancelled_id)) == {
        "demo/slow": types.StageStatus.RAN
    }
    assert _helper_completions(_helper_run_events(events.events, restart_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
    }
    assert listed == [restart_id, cancelled_id], f"run history lists {listed}"
    assert restart_manifest is not None, f"no run manifest under {restart_id}"
    assert cancelled_manifest is not None, f"no run manifest under {cancelled_id}"
    assert datetime.datetime.fromisoformat(
        restart_manifest["started_at"]
    ) >= datetime.datetime.fromisoformat(cancelled_manifest["ended_at"]), (
        "the restart's manifest holds a start before the cancelled run ended: "
        + f"{restart_manifest['started_at']} < {cancelled_manifest['ended_at']}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_joining_a_queued_restart_returns_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``run`` with ``return_run_id: true`` while a restart with the session's options waits
    under Q gets Q, and one run under Q runs both requests."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            queued = await _helper_call(
                client, "run", {"stages": ["demo/after"], "return_run_id": True}
            )
            joining = await _helper_call(
                client, "run", {"stages": ["demo/other"], "return_run_id": True}
            )
        queued_id = serve_test_support.named_run(queued)
        queued_start = await events.wait_for(
            _helper_is("engine_state_changed", state="active", run_id=queued_id)
        )
        await events.wait_for(_helper_is("engine_state_changed"), start=queued_start + 1)

    assert serve_test_support.named_run(joining) == queued_id, (
        "the joining request was named another run"
    )
    assert _helper_completions(_helper_run_events(events.events, queued_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/other": types.StageStatus.RAN,
    }


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_whose_client_left_still_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A client sends ``run`` with ``return_run_id: true`` and closes its end at once: the run
    still starts and runs, the server logs no error, and it goes on serving other clients."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))
    caplog.set_level(logging.ERROR, logger=agent_rpc.__name__)

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        async with await serve_test_support.Connection.open(served.socket_path) as leaving:
            await leaving.send(
                {
                    "jsonrpc": "2.0",
                    "method": "run",
                    "params": {"stages": ["demo/other"], "return_run_id": True},
                    "id": 1,
                }
            )
        start, end = await events.wait_for_run()
        after = await _helper_status(client)

    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/other": types.StageStatus.RAN
    }
    assert after == serve_test_support.IDLE_STATUS, f"another client got {after}"
    assert serve_test_support.logged_errors(caplog) == [], (
        "the server logged an error for the client"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_replay_of_a_cancelled_run_never_takes_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``run`` during a run cancels it; the replay that runs the cancelled run's stages with
    the new request's runs under another id than the cancelled run's."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled_id = cast("str", events.events[started]["run_id"])
            await _helper_call(client, "run", {"stages": ["demo/after"]})
        replay_start = await events.wait_for(_helper_starts_a_run_but(cancelled_id))
        replay_id = cast("str", events.events[replay_start]["run_id"])
        await events.wait_for(_helper_is("engine_state_changed"), start=replay_start + 1)

    assert replay_id not in (cancelled_id, ""), f"the replay ran under {replay_id!r}"
    assert _helper_completions(_helper_run_events(events.events, replay_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
    }


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_queued_request_whose_stages_a_reload_removes_is_dropped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``run`` of demo/other waits to replay; an edit that removes demo/other reloads once the
    running run ends, and the engine drops the request: demo/other never starts."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            await _helper_call(client, "run", {"stages": ["demo/other"]})
            helpers.publish_file(
                project.get_project_root() / "pipeline.py",
                _helper_held_source(hold, other_call=""),
                staging=tmp_path,
            )
            await _helper_wait_deferred(caplog)
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=started)
        rerun_start, rerun_end = await events.wait_for_run(start=reload)

    assert events.events[reload]["stages_removed"] == ["demo/other"], events.events[reload]
    assert "demo/other" not in _helper_started(events.events[started:]), (
        "the request of the removed stage ran"
    )
    assert _helper_completions(events.events[rerun_start : rerun_end + 1]) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
    }


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_that_empties_a_queued_request_ends_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``run`` of demo/other with ``return_run_id: true`` waits under Q; a reload removes
    demo/other. The engine ends Q as a run of no stage: ``active`` then ``idle``, both under Q,
    with no event between them, so a client that waits on Q sees its end."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            reply = await _helper_call(
                client, "run", {"stages": ["demo/other"], "return_run_id": True}
            )
            queued_id = serve_test_support.named_run(reply)
            helpers.publish_file(
                project.get_project_root() / "pipeline.py",
                _helper_held_source(hold, other_call=""),
                staging=tmp_path,
            )
            await _helper_wait_deferred(caplog)
        await events.wait_for(
            _helper_is("engine_state_changed", state="idle", run_id=queued_id), start=started
        )
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=started)
        rerun = await events.wait_for(_helper_starts_a_run_but(queued_id), start=reload)
        await events.wait_for(_helper_is("engine_state_changed"), start=rerun + 1)

    assert _helper_state_changes(events.events, queued_id) == ["active", "idle"], (
        f"the emptied request's id changed state as {_helper_state_changes(events.events, queued_id)}"
    )
    assert [event["type"] for event in _helper_run_events(events.events, queued_id)] == [
        "engine_state_changed",
        "engine_state_changed",
    ], "the emptied request's run is not one of no event"
    assert [event for event in events.events if event["run_id"] == queued_id] == (
        _helper_run_events(events.events, queued_id)
    ), "an event outside the emptied request's two state changes carries its id"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_that_empties_the_restart_replays_the_cancelled_run_under_its_own_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A restart named N cancels a run; a reload deferred to that run's end removes every stage
    of N. N ends as a run of no stage, and the cancelled run's stages replay with the reload's
    re-run under the id the engine made for them when the restart cancelled their run: neither
    the cancelled run's id nor N, and no later than N."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled_id = cast("str", events.events[started]["run_id"])
            reply = await _helper_call(
                client, "run", {"stages": ["demo/other"], "return_run_id": True}
            )
            restart_id = serve_test_support.named_run(reply)
            helpers.publish_file(
                project.get_project_root() / "pipeline.py",
                _helper_held_source(hold, other_call=""),
                staging=tmp_path,
            )
            await _helper_wait_deferred(caplog)
            # A run id made from here on carries a later time than N
            await _helper_after_the_second_of(restart_id)
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=started)
        replay_start = await events.wait_for(_helper_starts_a_run_but(restart_id), start=reload)
        replay_id = cast("str", events.events[replay_start]["run_id"])
        await events.wait_for(_helper_is("engine_state_changed"), start=replay_start + 1)
        await events.wait_for(
            _helper_is("engine_state_changed", state="idle", run_id=restart_id), start=started
        )

    assert _helper_state_changes(events.events, restart_id) == ["active", "idle"], (
        f"the emptied restart changed state as {_helper_state_changes(events.events, restart_id)}"
    )
    assert replay_id not in (cancelled_id, restart_id, ""), f"the replay ran under {replay_id!r}"
    replay_time = run_history.run_id_time(replay_id)
    restart_time = run_history.run_id_time(restart_id)
    assert replay_time is not None and restart_time is not None, (replay_id, restart_id)
    assert replay_time <= restart_time, (
        f"the replay's id {replay_id} was made after the restart's {restart_id}"
    )
    assert _helper_completions(_helper_run_events(events.events, replay_id)) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
    }


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_run_start_that_drops_an_emptied_queued_request_ends_its_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request waits to replay under S naming demo/gone, a stage the loaded pipeline no longer
    has (the test puts it in the queue). A ``run`` with the same options takes it when its run
    starts, drops it, and ends S as a run of no stage; the ``run`` runs under its own id."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        stale = serve_test_support.waiting_request(served.eng, ["demo/gone"])
        stale_id = stale.request["run_id"]
        assert stale_id is not None, "the waiting request carries no id"
        monkeypatch.setattr(served.eng, "_restart_pending", [stale])
        reply = await _helper_call(client, "run", {"stages": ["demo/other"], "return_run_id": True})
        run_id = serve_test_support.named_run(reply)
        run_start = await events.wait_for(
            _helper_is("engine_state_changed", state="active", run_id=run_id)
        )
        await events.wait_for(_helper_is("engine_state_changed"), start=run_start + 1)

    assert _helper_state_changes(events.events, stale_id) == ["active", "idle"], (
        f"the dropped request's id changed state as {_helper_state_changes(events.events, stale_id)}"
    )
    assert [event for event in events.events if event["run_id"] == stale_id] == (
        _helper_run_events(events.events, stale_id)
    ), "an event outside the dropped request's two state changes carries its id"
    assert run_id != stale_id, "the run took the dropped request's id"
    assert _helper_completions(_helper_run_events(events.events, run_id)) == {
        "demo/other": types.StageStatus.RAN
    }


# =============================================================================
# What a client sees after a failed reload
# =============================================================================

_SYNTAX_ERROR_SOURCE = "def broken(:\n"


def _helper_syntax_error(pipeline_py: pathlib.Path) -> str:
    """The error of a reload of ``_SYNTAX_ERROR_SOURCE`` at ``pipeline_py``."""
    return f"Failed to load {pipeline_py}: invalid syntax (pipeline.py, line 1)"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_failed_reload_event_ends_the_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit that puts a syntax error in pipeline.py while the engine is idle: the events
    hold one ``pipeline_reloaded`` whose ``error`` names pipeline.py and the syntax error, with
    no run id, and no run starts after it."""
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(tmp_path / "hold"))
    pipeline_py = project.get_project_root() / "pipeline.py"

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await events.poll()
        edited = len(events.events)
        helpers.publish_file(pipeline_py, _SYNTAX_ERROR_SOURCE, staging=tmp_path)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=edited)
        await anyio.wait_all_tasks_blocked()
        await events.poll()
        after = await _helper_status(client)

    assert events.events[failed]["error"] == _helper_syntax_error(pipeline_py), events.events[
        failed
    ]
    assert events.events[failed]["run_id"] == "", events.events[failed]
    assert [
        event for event in events.events[failed:] if event["type"] == "engine_state_changed"
    ] == [], "the engine changed state after the failed reload"
    assert after == serve_test_support.IDLE_STATUS, f"status after the failed reload: {after}"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_failed_reload_after_a_run_ends_the_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The same edit during a run: the reload waits for the run to end; then come
    ``pipeline_reloaded`` with the error and ``engine_state_changed`` with state ``idle``, and
    no run starts."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            helpers.publish_file(pipeline_py, _SYNTAX_ERROR_SOURCE, staging=tmp_path)
            await _helper_wait_deferred(caplog)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
        await events.wait_for(_helper_is("engine_state_changed"), start=failed)
        await anyio.wait_all_tasks_blocked()
        await events.poll()

    changes = [
        (event["type"], event.get("state"), event.get("error"))
        for event in events.events[started:]
        if event["type"] in ("pipeline_reloaded", "engine_state_changed")
    ]
    assert changes[:2] == [
        ("pipeline_reloaded", None, _helper_syntax_error(pipeline_py)),
        ("engine_state_changed", "idle", None),
    ], f"after the run: {changes}"
    assert ("engine_state_changed", "active", None) not in changes, (
        f"a run started after the failed reload: {changes}"
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_fix_after_a_failed_reload_runs_under_the_queued_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``run`` with ``return_run_id: true`` queued under Q, then a failed reload: Q waits.
    The edit that fixes the error reloads, and the re-run runs under Q, since it merges the
    request that waits under Q."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            queued_id = serve_test_support.named_run(
                await _helper_call(client, "run", {"stages": ["demo/after"], "return_run_id": True})
            )
            helpers.publish_file(pipeline_py, _SYNTAX_ERROR_SOURCE, staging=tmp_path)
            await _helper_wait_deferred(caplog)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
        await events.wait_for(_helper_is("engine_state_changed", state="idle"), start=failed)
        helpers.publish_file(pipeline_py, _helper_held_source(hold), staging=tmp_path)
        fixed = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=failed + 1)
        fixed_start, fixed_end = await events.wait_for_run(start=fixed)

    assert events.events[failed]["error"] == _helper_syntax_error(pipeline_py), events.events[
        failed
    ]
    assert events.events[fixed_start]["run_id"] == queued_id, (
        f"the run after the fix ran under {events.events[fixed_start]['run_id']}, not {queued_id}"
    )
    assert _helper_completions(events.events[fixed_start : fixed_end + 1]) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
        "demo/other": types.StageStatus.RAN,
    }


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_request_queued_before_a_failed_reload_replays_after_the_fix(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A forced ``run`` of demo/after queued before a failed reload: nothing runs while the
    pipeline is invalid, and the request replays with the re-run after the fix."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            await _helper_call(client, "run", {"stages": ["demo/after"], "force": True})
            helpers.publish_file(pipeline_py, _SYNTAX_ERROR_SOURCE, staging=tmp_path)
            await _helper_wait_deferred(caplog)
        failed = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
        await events.wait_for(_helper_is("engine_state_changed", state="idle"), start=failed)
        helpers.publish_file(pipeline_py, _helper_held_source(hold), staging=tmp_path)
        fixed = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=failed + 1)
        fixed_start, fixed_end = await events.wait_for_run(start=fixed)

    assert events.events[failed]["error"] == _helper_syntax_error(pipeline_py), events.events[
        failed
    ]
    assert _helper_started(events.events[failed:fixed]) == [], "a stage ran before the fix"
    assert _helper_completions(events.events[fixed_start : fixed_end + 1]) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
        "demo/other": types.StageStatus.RAN,
    }


# =============================================================================
# `set_on_error` over the socket
# =============================================================================

# demo/failing fails, once the file HOLD_FAILING is gone; demo/slow waits while the file HOLD
# exists; demo/downstream reads demo/slow's output, so it runs after a failure only in
# keep-going mode; it appends the suffix the template is given to that output
_KEEP_GOING_SOURCE = """\
import os
import time

from pivot.compose import Pipeline, stage

HOLD = {hold!r}
HOLD_FAILING = {hold_failing!r}


@stage
def failing(text: str) -> str:
    while os.path.exists(HOLD_FAILING):
        time.sleep(0.05)
    raise RuntimeError("failing on purpose")


@stage
def slow(text: str) -> str:
    while os.path.exists(HOLD):
        time.sleep(0.05)
    return text


@stage
def downstream(text: str) -> str:
    return text + {downstream_suffix!r}


@stage
def needs(text: str) -> str:
    return text


with Pipeline("demo") as pipeline:
    raw = pipeline.input("data.txt")
    failing(raw)
    downstream(slow(raw))
{needs_call}"""


# demo/needs reads data/raw/missing.txt, which no test writes before it says so
_NEEDS_CALL = '    needs(pipeline.input("missing.txt"))\n'


_KEEP_GOING_INPUTS = {"data/raw/data.txt": "1"}


_KEEP_GOING_REPLY: dict[str, object] = {"jsonrpc": "2.0", "result": True, "id": "set_on_error"}


def _helper_keep_going_source(
    tmp_path: pathlib.Path, *, needs_call: str = "", downstream_suffix: str = "-downstream"
) -> str:
    """``_KEEP_GOING_SOURCE`` for the files ``tmp_path/hold`` and ``tmp_path/hold_failing``. A
    ``downstream_suffix`` other than the default is an edit that changes what demo/downstream
    returns: a reload of it finds demo/downstream modified and no stage added or removed."""
    return _KEEP_GOING_SOURCE.format(
        hold=str(tmp_path / "hold"),
        hold_failing=str(tmp_path / "hold_failing"),
        needs_call=needs_call,
        downstream_suffix=downstream_suffix,
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_reaches_the_next_watch_rerun(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going``, then a watch rerun in which demo/failing fails:
    demo/downstream, which does not depend on it, still runs."""
    pipeline = _helper_project(
        tmp_path, monkeypatch, _helper_keep_going_source(tmp_path), _KEEP_GOING_INPUTS
    )
    root = project.get_project_root()

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
        await events.poll()
        edited = len(events.events)
        with _helper_holding(tmp_path / "hold"):
            helpers.publish_file(root / "data" / "raw" / "data.txt", "2", staging=tmp_path)
            await events.wait_for(_helper_is("stage_completed", stage="demo/failing"), start=edited)
        rerun_start, rerun_end = await events.wait_for_run(start=edited)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert _helper_completions(events.events[rerun_start : rerun_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
    }


@contextlib.asynccontextmanager
async def _helper_watch_session(pipeline: PipelineLike) -> AsyncIterator[_Served]:
    """Run a watch session of ``pipeline`` with its server at ``.pivot/agent.sock`` while the
    block runs, its file watcher and its startup run configured as ``pivot repro --watch
    --serve`` configures them (``repro._configure_watch_sources``): the startup run, of every
    stage, starts after the startup snapshot. The block starts once the server listens, which
    can be before the snapshot ends."""
    root = project.get_project_root()
    socket_path = root / serve_test_support.SOCKET
    buffer = agent_rpc.EventBuffer()
    ready = threading.Event()
    async with engine.Engine(pipeline=pipeline, max_workers=2) as eng:
        eng.add_sink(buffer)
        eng.add_source(
            agent_rpc.AgentRpcSource(
                socket_path=socket_path,
                handler=agent_rpc.AgentRpcHandler(engine=eng, event_buffer=buffer),
                ready=ready,
            )
        )
        repro._configure_watch_sources(
            eng,
            sources.FilesystemSource(watch_paths=[root], debounce_ms=50),
            force=False,
            stages=None,
        )
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            with anyio.fail_after(_RUN_TIMEOUT):
                while not ready.is_set():
                    await anyio.sleep(0.01)
            yield _Served(eng, socket_path)
            tg.cancel_scope.cancel()


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_during_the_startup_snapshot_reaches_the_startup_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going`` while a watch session takes its startup snapshot,
    which the test holds: the startup run, which starts after the snapshot, takes
    ``keep_going``, so demo/downstream, which does not depend on demo/failing, still runs when
    demo/failing fails."""
    pipeline = _helper_project(
        tmp_path, monkeypatch, _helper_keep_going_source(tmp_path), _KEEP_GOING_INPUTS
    )
    snapshot_release = anyio.Event()
    take_snapshot = engine.Engine._fingerprint_watched_stages

    async def _held_snapshot(eng: engine.Engine) -> None:
        await snapshot_release.wait()
        await take_snapshot(eng)

    monkeypatch.setattr(engine.Engine, "_fingerprint_watched_stages", _held_snapshot)

    async with (
        _helper_watch_session(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(tmp_path / "hold"):
            accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
            starting = served.eng.is_starting
            snapshot_release.set()
            await events.wait_for(_helper_is("stage_completed", stage="demo/failing"))
        start, end = await events.wait_for_run()

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert starting, "the startup snapshot had ended before set_on_error was answered"
    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
    }, "the startup run did not take the mode set during the startup snapshot"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_leaves_the_running_run_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going`` during a run of mode ``fail``: that run keeps
    ``fail``, so demo/downstream is blocked when demo/failing fails; the next run, a watch
    rerun, takes ``keep_going`` and runs it."""
    pipeline = _helper_project(
        tmp_path, monkeypatch, _helper_keep_going_source(tmp_path), _KEEP_GOING_INPUTS
    )
    root = project.get_project_root()

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(tmp_path / "hold"):
            with _helper_holding(tmp_path / "hold_failing"):
                await _helper_call(client, "run", {"stages": None})
                await events.wait_for(_helper_is("stage_started", stage="demo/failing"))
                await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
                accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
            await events.wait_for(_helper_is("stage_completed", stage="demo/failing"))
        first_start, first_end = await events.wait_for_run()
        # demo/slow waits until demo/failing has failed, as in the first run
        with _helper_holding(tmp_path / "hold"):
            helpers.publish_file(root / "data" / "raw" / "data.txt", "2", staging=tmp_path)
            await events.wait_for(
                _helper_is("stage_completed", stage="demo/failing"), start=first_end + 1
            )
        rerun_start, rerun_end = await events.wait_for_run(start=first_end + 1)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert _helper_completions(events.events[first_start : first_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.BLOCKED,
    }, "the run in progress did not keep its mode"
    assert _helper_completions(events.events[rerun_start : rerun_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
    }, "the next run did not take the new mode"


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_during_a_run_reaches_the_request_a_missing_input_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``set_on_error`` with ``keep_going`` during a run that then stops on the missing input
    data/raw/missing.txt: when the input arrives, the request the stop held runs with
    ``keep_going``."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path, needs_call=_NEEDS_CALL),
        _KEEP_GOING_INPUTS,
    )
    root = project.get_project_root()

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        # The run waits for each reader of the registry before it checks its inputs
        async with served.eng.reading_registry():
            await _helper_call(client, "run", {"stages": None})
            await events.wait_for(_helper_is("engine_state_changed", state="active"))
            accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
        stopped_start, stopped_end = await events.wait_for_run()
        with _helper_holding(tmp_path / "hold"):
            helpers.publish_file(root / "data" / "raw" / "missing.txt", "m", staging=tmp_path)
            recovered = await events.wait_for(
                _helper_is("engine_state_changed", state="active"), start=stopped_end + 1
            )
            await events.wait_for(
                _helper_is("stage_completed", stage="demo/failing"), start=recovered
            )
        recovered_start, recovered_end = await events.wait_for_run(start=stopped_end + 1)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert _helper_completions(events.events[stopped_start : stopped_end + 1]) == {}, (
        "the run ran a stage although an input was missing"
    )
    assert _helper_completions(events.events[recovered_start : recovered_end + 1]) == {
        "demo/failing": types.StageStatus.FAILED,
        "demo/slow": types.StageStatus.RAN,
        "demo/downstream": types.StageStatus.RAN,
        "demo/needs": types.StageStatus.RAN,
    }, "the held request did not take the new mode"


# demo/needs reads data/raw/missing.txt, which never exists; demo/healthy returns VERSION
_SKIP_SOURCE = """\
from pivot.compose import Pipeline, stage


@stage
def healthy() -> str:
    return {version!r}


@stage
def needs(text: str) -> str:
    return text


with Pipeline("demo") as pipeline:
    healthy()
    needs(pipeline.input("missing.txt"))
"""


def _helper_ends_the_skip(event: dict[str, object]) -> bool:
    """Whether a polled event is demo/healthy's completion, or the pipeline found invalid."""
    return (event["type"] == "stage_completed" and event["stage"] == "demo/healthy") or (
        event["type"] == "pipeline_reloaded" and event["error"] is not None
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_set_on_error_changes_the_reload_skip_of_missing_dependencies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A watch session across all pipelines started in mode ``fail``; ``set_on_error`` with
    ``keep_going``; then an edit of pipeline.py. The reload's re-run leaves out demo/needs,
    whose input is missing, and runs demo/healthy, as keep-going across all pipelines does."""
    _helper_project(tmp_path, monkeypatch, _SKIP_SOURCE.format(version="v1"))
    root = project.get_project_root()
    pipeline = discovery.discover_pipeline(root, all_pipelines=True)
    assert pipeline is not None, "pipeline.py should define a pipeline"

    async with (
        _helper_served(pipeline, watch=True, all_pipelines=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        accepted = await _helper_call(client, "set_on_error", {"mode": "keep_going"})
        await events.poll()
        edited = len(events.events)
        helpers.publish_file(
            root / "pipeline.py", _SKIP_SOURCE.format(version="v2"), staging=tmp_path
        )
        reload = await events.wait_for(_helper_is("pipeline_reloaded", error=None), start=edited)
        outcome = await events.wait_for(_helper_ends_the_skip, start=reload + 1)
        await events.wait_for(_helper_is("engine_state_changed", state="idle"), start=outcome)

    assert accepted == _KEEP_GOING_REPLY, f"set_on_error got {accepted}"
    assert (events.events[outcome]["type"], events.events[outcome].get("status")) == (
        "stage_completed",
        types.StageStatus.RAN,
    ), f"the reload's re-run ended as {events.events[outcome]}"
    assert "demo/needs" not in _helper_started(events.events[reload:]), (
        f"the reload's re-run started demo/needs, whose input is missing: {events.events[reload:]}"
    )


# CI: the served engine runs stages in worker processes
@pytest.mark.anyio
async def test_cancel_over_the_socket_starts_no_new_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After ``cancel`` over the socket, the run starts no new stage: demo/slow, already
    running, ends, and demo/after, which waited for it, is cancelled."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))

    async with (
        _helper_served(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/after"]})
            await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            cancelled = await _helper_call(client, "cancel", {})
            await anyio.wait_all_tasks_blocked()
        start, end = await events.wait_for_run()

    assert cancelled == {"jsonrpc": "2.0", "result": "accepted", "id": "cancel"}, cancelled
    assert _helper_started(events.events[start : end + 1]) == ["demo/slow"], (
        "the cancelled run started a stage after the cancel"
    )
    assert _helper_completions(events.events[start : end + 1]) == {
        "demo/slow": types.StageStatus.RAN,
        "demo/after": types.StageStatus.CANCELLED,
    }


# =============================================================================
# Which `pipeline_reloaded` event gives the result of an edit's reload
# =============================================================================

# The error of a run that stops because data/raw/missing.txt, which demo/needs reads, is missing
_MISSING_INPUT_ERROR = (
    "Stage 'demo/needs' depends on input 'missing.txt' (path data/raw/missing.txt), "
    + "which does not exist"
)


# What a `run` sent while the engine reloads edited code gets
_RELOADING_REPLY: dict[str, object] = {
    "jsonrpc": "2.0",
    "error": {
        "code": -32004,
        "message": "Engine is reloading: fingerprinting edited stages; try again when it is ready",
    },
    "id": "run",
}


def _helper_reload_changes(events: list[dict[str, object]]) -> list[tuple[object, ...]]:
    """The type, the state, the run id and the error of each ``pipeline_reloaded`` and
    ``engine_state_changed`` event among ``events``, in order."""
    return [
        (event["type"], event.get("state"), event["run_id"], event.get("error"))
        for event in events
        if event["type"] in ("pipeline_reloaded", "engine_state_changed")
    ]


def _helper_reload_diff(event: dict[str, object]) -> tuple[object, object, object]:
    """The stages that a ``pipeline_reloaded`` event names as added, removed and modified."""
    return (event["stages_added"], event["stages_removed"], event["stages_modified"])


def _helper_hold_the_reload_import(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first reload of edited code before it imports the code
    (``Engine._reload_registry``) until the test sets the second event; the first is set when
    the reload gets there. The engine is reloading meanwhile (``Engine.is_reloading``)."""
    reached, release = anyio.Event(), anyio.Event()
    reload_registry = engine.Engine._reload_registry

    async def _held(eng: engine.Engine) -> dict[str, RegistryStageInfo] | str:
        if not reached.is_set():
            reached.set()
            await release.wait()
        return await reload_registry(eng)

    monkeypatch.setattr(engine.Engine, "_reload_registry", _held)
    return reached, release


def _helper_hold_the_reload_after_its_import(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first reload of edited code once it has imported the code
    (``Engine._reload_registry``), before it sends its ``pipeline_reloaded``, until the test sets
    the second event; the first is set when the reload gets there."""
    reached, release = anyio.Event(), anyio.Event()
    reload_registry = engine.Engine._reload_registry

    async def _held(eng: engine.Engine) -> dict[str, RegistryStageInfo] | str:
        result = await reload_registry(eng)
        if not reached.is_set():
            reached.set()
            await release.wait()
        return result

    monkeypatch.setattr(engine.Engine, "_reload_registry", _held)
    return reached, release


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_event_of_an_edit_while_idle_has_an_empty_run_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit of pipeline.py while no run is in progress: the first ``pipeline_reloaded`` after
    it has an empty run id and gives the reload's result (demo/downstream modified). The re-run
    that the reload starts stops on the missing input of demo/needs and sends a
    ``pipeline_reloaded`` of its own, with the re-run's id."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path, needs_call=_NEEDS_CALL),
        _KEEP_GOING_INPUTS,
    )
    pipeline_py = project.get_project_root() / "pipeline.py"

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        await events.poll()
        edited = len(events.events)
        helpers.publish_file(
            pipeline_py,
            _helper_keep_going_source(
                tmp_path, needs_call=_NEEDS_CALL, downstream_suffix="-edited"
            ),
            staging=tmp_path,
        )
        reload = await events.wait_for(_helper_is("pipeline_reloaded"), start=edited)
        rerun_start, rerun_end = await events.wait_for_run(start=reload)

    rerun = events.events[rerun_start]["run_id"]
    changes = _helper_reload_changes(events.events[edited : rerun_end + 1])
    assert changes == [
        ("pipeline_reloaded", None, "", None),
        ("engine_state_changed", "active", rerun, None),
        ("pipeline_reloaded", None, rerun, _MISSING_INPUT_ERROR),
        ("engine_state_changed", "idle", rerun, None),
    ], f"after the edit: {changes}"
    assert _helper_reload_diff(events.events[reload]) == ([], [], ["demo/downstream"]), (
        f"the first pipeline_reloaded after the edit is not the reload's: {events.events[reload]}"
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_event_of_an_edit_during_a_run_has_an_empty_run_id_after_the_runs_own(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An edit of pipeline.py while run R is in progress: the reload waits for R's end. R then
    stops on the missing input of demo/needs and sends a ``pipeline_reloaded`` of its own, with
    R's id. The reload's ``pipeline_reloaded``, the first after the edit with an empty run id,
    comes next and gives the reload's result (demo/downstream modified). The re-run that the
    reload starts sends a ``pipeline_reloaded`` of its own, with the re-run's id."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path, needs_call=_NEEDS_CALL),
        _KEEP_GOING_INPUTS,
    )
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        # The run waits for each reader of the registry before it checks its inputs
        async with served.eng.reading_registry():
            await _helper_call(client, "run", {"stages": None})
            run_start = await events.wait_for(_helper_is("engine_state_changed", state="active"))
            helpers.publish_file(
                pipeline_py,
                _helper_keep_going_source(
                    tmp_path, needs_call=_NEEDS_CALL, downstream_suffix="-edited"
                ),
                staging=tmp_path,
            )
            await _helper_wait_deferred(caplog)
        reload = await events.wait_for(_helper_is("pipeline_reloaded", run_id=""), start=run_start)
        rerun_start, rerun_end = await events.wait_for_run(start=reload)

    run_r = events.events[run_start]["run_id"]
    rerun = events.events[rerun_start]["run_id"]
    changes = _helper_reload_changes(events.events[run_start : rerun_end + 1])
    assert changes == [
        ("engine_state_changed", "active", run_r, None),
        ("pipeline_reloaded", None, run_r, _MISSING_INPUT_ERROR),
        ("pipeline_reloaded", None, "", None),
        ("engine_state_changed", "active", rerun, None),
        ("pipeline_reloaded", None, rerun, _MISSING_INPUT_ERROR),
        ("engine_state_changed", "idle", rerun, None),
    ], f"from R's start: {changes}"
    assert _helper_reload_diff(events.events[reload]) == ([], [], ["demo/downstream"]), (
        f"the first pipeline_reloaded with an empty run id is not the reload's: "
        f"{events.events[reload]}"
    )


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_reload_event_has_an_empty_run_id_while_a_run_taken_during_its_import_waits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Run R of demo/slow ends with a reload deferred to its end, of an edit that removes
    demo/other; the test holds the reload before it imports the edited code. A ``run`` sent
    now gets -32004, but the engine takes run C of demo/twin, which the server passed to it
    before the reload began (the test puts C in the engine's input stream). C waits: no run
    starts while the import is held, the reload's ``pipeline_reloaded`` has an empty run id,
    and C joins the reload's re-run, which runs under the id C's reply named."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    caplog.set_level(logging.INFO, logger=engine.__name__)
    import_reached, import_release = _helper_hold_the_reload_import(monkeypatch)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        input_send = served.eng._input_send
        assert input_send is not None, "the engine has no input stream"
        with _helper_holding(hold):
            await _helper_call(client, "run", {"stages": ["demo/slow"]})
            started = await events.wait_for(_helper_is("stage_started", stage="demo/slow"))
            helpers.publish_file(
                pipeline_py, _helper_held_source(hold, other_call=""), staging=tmp_path
            )
            await _helper_wait_deferred(caplog)
        with anyio.fail_after(_RUN_TIMEOUT):
            await import_reached.wait()
        refused = await _helper_call(client, "run", {"stages": ["demo/twin"]})
        send, answers = anyio.create_memory_object_stream[engine_types.RunReply](1)
        try:
            async with send, answers:
                request = served.eng.session_request(["demo/twin"], force=False, reason="agent")
                request["reply"] = send
                await input_send.send(request)
                with anyio.fail_after(_RUN_TIMEOUT):
                    answer = await answers.receive()
                assert (answer["error"], answer["removed_stages"]) == (None, None), answer
                assert answer["run_id"] is not None, "C's reply named no run"
                await anyio.wait_all_tasks_blocked()
                assert served.eng._run_state is engine._RunState.IDLE, "C started a run"
                await events.poll()
                assert [
                    event
                    for event in events.events[started + 1 :]
                    if event["type"] == "engine_state_changed" and event["state"] == "active"
                ] == [], "a run started during the held import"
                import_release.set()
                reload = await events.wait_for(_helper_is("pipeline_reloaded"), start=started)
                replay_start, replay_end = await events.wait_for_run(start=reload)
        finally:
            import_release.set()

    replay = events.events[replay_start]["run_id"]
    assert refused == _RELOADING_REPLY, f"a run sent during the reload got {refused}"
    changes = _helper_reload_changes(events.events[started : replay_end + 1])
    assert changes == [
        ("pipeline_reloaded", None, "", None),
        ("engine_state_changed", "active", replay, None),
        ("engine_state_changed", "idle", replay, None),
    ], f"after R's stage started: {changes}"
    assert replay == answer["run_id"], f"C's reply named {answer['run_id']}, the re-run {replay}"
    assert events.events[reload]["stages_removed"] == ["demo/other"], events.events[reload]
    assert _helper_completions(events.events[replay_start : replay_end + 1]) == {
        "demo/slow": types.StageStatus.CACHED,
        "demo/after": types.StageStatus.RAN,
        "demo/twin": types.StageStatus.RAN,
    }


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_first_reload_event_after_an_edit_during_a_reload_can_be_the_earlier_reloads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit E1 of pipeline.py removes demo/other. Once E1's reload has imported the edited
    code, and before it sends its ``pipeline_reloaded`` (the test holds it there), an edit E2
    brings demo/other back. The first ``pipeline_reloaded`` after E2, with an empty run id, is
    E1's result, which misses E2."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"
    import_reached, import_release = _helper_hold_the_reload_after_its_import(monkeypatch)

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        helpers.publish_file(
            pipeline_py, _helper_held_source(hold, other_call=""), staging=tmp_path
        )
        with anyio.fail_after(_RUN_TIMEOUT):
            await import_reached.wait()
        await events.poll()
        second_edit = len(events.events)
        helpers.publish_file(pipeline_py, _helper_held_source(hold), staging=tmp_path)
        import_release.set()
        first = await events.wait_for(_helper_is("pipeline_reloaded"), start=second_edit)
        await events.wait_for_run(start=first)

    first_reload = events.events[first]
    assert (first_reload["run_id"], first_reload["error"]) == ("", None), first_reload
    assert _helper_reload_diff(first_reload) == ([], ["demo/other"], []), (
        f"the first pipeline_reloaded after E2 is not E1's result: {first_reload}"
    )


# A params.yaml key that names no stage of `_KEEP_GOING_SOURCE`'s pipeline: the startup snapshot
# finds the pipeline invalid, and so does each reload until the key goes
_BAD_PARAMS = "demo/zzz:\n  x: 1\n"


_BAD_PARAMS_ERROR = (
    "params.yaml key 'demo/zzz' names no stage in pipeline 'demo'; "
    + "run 'pivot list' to see its stages"
)


# What a `run` sent while a watched engine takes its startup snapshot gets
_STARTING_REPLY: dict[str, object] = {
    "jsonrpc": "2.0",
    "error": {
        "code": -32004,
        "message": "Engine is starting: fingerprinting stages; try again when it is ready",
    },
    "id": "run",
}


# How long a test waits for a reload that must not come, in seconds: forty times the file
# watcher's debounce of 50 ms
_NO_RELOAD_S = 2


# CI: a watch engine, which runs stages in worker processes once its pipeline is valid
@pytest.mark.anyio
async def test_edit_during_the_startup_snapshot_gets_no_reload_and_the_snapshots_event_follows_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit of pipeline.py while a watch session takes its startup snapshot, which the test
    holds and which finds params.yaml bad: ``run`` gets -32004 then. The file watcher starts
    after the snapshot and reports only later changes, so the edit gets no reload. The first
    ``pipeline_reloaded`` the client sees after the edit is the snapshot's, with an empty run id
    and the snapshot's error, and no other comes within ``_NO_RELOAD_S``. An edit made once the
    snapshot's event has arrived gets its reload."""
    pipeline = _helper_project(
        tmp_path,
        monkeypatch,
        _helper_keep_going_source(tmp_path),
        {**_KEEP_GOING_INPUTS, "params.yaml": _BAD_PARAMS},
    )
    pipeline_py = project.get_project_root() / "pipeline.py"
    snapshot_release = anyio.Event()
    take_snapshot = engine.Engine._fingerprint_watched_stages

    async def _held_snapshot(eng: engine.Engine) -> None:
        await snapshot_release.wait()
        await take_snapshot(eng)

    monkeypatch.setattr(engine.Engine, "_fingerprint_watched_stages", _held_snapshot)

    async with (
        _helper_watch_session(pipeline) as served,
        await serve_test_support.Connection.open(served.socket_path) as client,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        refused = await _helper_call(client, "run", {})
        pipeline_py.write_text(_helper_keep_going_source(tmp_path, downstream_suffix="-edited"))
        snapshot_release.set()
        await events.wait_for(_helper_is("pipeline_reloaded"))
        await anyio.sleep(_NO_RELOAD_S)
        await events.poll()
        quiet = len(events.events)
        helpers.publish_file(
            pipeline_py,
            _helper_keep_going_source(tmp_path, downstream_suffix="-again"),
            staging=tmp_path,
        )
        later = await events.wait_for(_helper_is("pipeline_reloaded"), start=quiet)

    assert refused == _STARTING_REPLY, f"a run sent during the startup snapshot got {refused}"
    changes = _helper_reload_changes(events.events[:quiet])
    assert changes == [("pipeline_reloaded", None, "", _BAD_PARAMS_ERROR)], (
        f"until {_NO_RELOAD_S} s after the snapshot's event: {changes}"
    )
    assert _helper_reload_changes(events.events[later : later + 1]) == [
        ("pipeline_reloaded", None, "", _BAD_PARAMS_ERROR)
    ], f"the edit made after the snapshot's event got {events.events[later]}"


def _helper_hold_the_watcher_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the next file watch that starts (``watchfiles.awatch``) before it watches, until the
    test sets the second event; the first is set when that start gets there. The watch that runs
    now keeps running. ``FilesystemSource.run`` starts the next watch once a reload has set its
    watch paths (``FilesystemSource.set_watch_paths``), which stops the watch that runs."""
    reached, release = anyio.Event(), anyio.Event()
    awatch = watchfiles.awatch

    async def _held(
        *paths: pathlib.Path, debounce: int, stop_event: threading.Event
    ) -> AsyncIterator[set[tuple[watchfiles.Change, str]]]:
        if not reached.is_set():
            reached.set()
            await release.wait()
        async with contextlib.aclosing(
            awatch(*paths, debounce=debounce, stop_event=stop_event)
        ) as watch:
            async for changes in watch:
                yield changes

    monkeypatch.setattr(watchfiles, "awatch", _held)
    return reached, release


# CI: a watch engine runs stages in worker processes
@pytest.mark.anyio
async def test_edit_after_a_reload_event_and_before_the_watcher_restarts_gets_no_reload(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit E1 of pipeline.py removes demo/other. Its reload sends its ``pipeline_reloaded``,
    then restarts the file watcher: it stops the old watch, and the test holds the new one
    before it starts. Once the client has E1's event and E1's re-run has ended, an edit E2
    brings demo/other back while no watch runs. So E2 gets no reload: once the test lets the
    new watch start, no ``pipeline_reloaded`` and no run come within ``_NO_RELOAD_S``. The same
    edit made again, E3, gets its reload, which finds demo/other added: the engine never loaded
    E2."""
    hold = tmp_path / "hold"
    pipeline = _helper_project(tmp_path, monkeypatch, _helper_held_source(hold))
    pipeline_py = project.get_project_root() / "pipeline.py"

    async with (
        _helper_served(pipeline, watch=True) as served,
        await serve_test_support.Connection.open(served.socket_path) as poller,
    ):
        events = _Events(poller)
        restart_reached, restart_release = _helper_hold_the_watcher_restart(monkeypatch)
        await events.poll()
        first_edit = len(events.events)
        helpers.publish_file(
            pipeline_py, _helper_held_source(hold, other_call=""), staging=tmp_path
        )
        reload = await events.wait_for(_helper_is("pipeline_reloaded", run_id=""), start=first_edit)
        await events.wait_for_run(start=reload)
        with anyio.fail_after(_RUN_TIMEOUT):
            await restart_reached.wait()
        await events.poll()
        second_edit = len(events.events)
        pipeline_py.write_text(_helper_held_source(hold))
        restart_release.set()
        await anyio.sleep(_NO_RELOAD_S)
        await events.poll()
        quiet = len(events.events)
        helpers.publish_file(pipeline_py, _helper_held_source(hold), staging=tmp_path)
        again = await events.wait_for(_helper_is("pipeline_reloaded", run_id=""), start=quiet)
        await events.wait_for_run(start=again)

    first_reload = events.events[reload]
    assert (first_reload["error"], _helper_reload_diff(first_reload)) == (
        None,
        ([], ["demo/other"], []),
    ), f"the first pipeline_reloaded after E1 is not E1's result: {first_reload}"
    changes = _helper_reload_changes(events.events[second_edit:quiet])
    assert changes == [], f"until {_NO_RELOAD_S} s after the new watch could start: {changes}"
    again_reload = events.events[again]
    assert (again_reload["error"], _helper_reload_diff(again_reload)) == (
        None,
        (["demo/other"], [], []),
    ), f"the edit made again once the new watch could start got {again_reload}"
