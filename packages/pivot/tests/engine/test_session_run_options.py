"""A watch session keeps its run options across RPC runs and restarts.

Each test runs the real ``Engine.run`` input loop of a watch session (a startup run, then
filesystem changes) on a discovered ``pipeline.py``, with real orchestration and loky workers.
The tests put events on the engine's input channel as the watcher or the RPC server would, and
can hold a run before its orchestration starts, as a run with long stages would be held.
"""

from __future__ import annotations

import functools
import threading
from typing import TYPE_CHECKING, Any

import anyio
import anyio.to_thread
import pytest
import watchfiles

from pivot import discovery
from pivot.engine import agent_rpc, sources
from pivot.engine import engine as engine_mod
from pivot.engine.types import (
    CodeOrConfigChanged,
    DataArtifactChanged,
    EngineState,
    InputEvent,
    OutputEvent,
    RunReply,
    RunRequested,
)
from pivot.types import OnError

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncGenerator, Callable

    from anyio.abc import TaskGroup

# Every run of the session uses one worker, so only the options a test sets differ
_MAX_WORKERS = 1

_PIPELINE = """\
from __future__ import annotations

from pivot.compose import Pipeline, stage


@stage
def a(raw: str) -> str:
    return raw + "-a"


@stage
def b(x: str) -> str:
    return x + "-b"


@stage
def c(other: str) -> str:
    return other + "-c"


with Pipeline("p") as pipeline:
    b(a(pipeline.input("input.txt")))
    c(pipeline.input("other.txt"))
"""


class _Recorder:
    events: list[OutputEvent]

    def __init__(self) -> None:
        self.events = list[OutputEvent]()

    async def handle(self, event: OutputEvent) -> None:
        self.events.append(event)

    async def close(self) -> None:
        pass

    def idle_count(self) -> int:
        return sum(1 for state, _ in self.states() if state == EngineState.IDLE)

    def states(self) -> list[tuple[EngineState, str]]:
        return [
            (event["state"], event["run_id"])
            for event in self.events
            if event["type"] == "engine_state_changed" and "run_id" in event
        ]

    def completed(self) -> list[tuple[str, str]]:
        return [
            (event["stage"], event["run_id"])
            for event in self.events
            if event["type"] == "stage_completed" and "run_id" in event
        ]


async def _helper_quiet_awatch(
    *_paths: object, debounce: int, stop_event: threading.Event
) -> AsyncGenerator[set[Any]]:
    """No filesystem events: the tests put the watcher's events on the input channel."""
    await anyio.to_thread.run_sync(stop_event.wait)
    for batch in list[set[Any]]():
        yield batch


async def _helper_wait_until(predicate: Callable[[], bool], timeout: float = 60.0) -> None:
    with anyio.fail_after(timeout):
        while not predicate():
            await anyio.sleep(0.005)


def _helper_request(
    stages: list[str] | None, *, no_commit: bool, on_error: OnError
) -> RunRequested:
    """A run request with its own options, as a library caller or another source sends one."""
    return RunRequested(
        type="run_requested",
        stages=stages,
        force=False,
        reason="test",
        single_stage=False,
        parallel=True,
        max_workers=_MAX_WORKERS,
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


class _Harness:
    """A watch session on the real Engine, which holds the session's run options: a
    FilesystemSource, a startup run built from them, and an RPC server sent requests directly.

    Set ``gates`` (keyed by orchestration call index) before entering.
    """

    root: pathlib.Path
    engine: engine_mod.Engine
    recorder: _Recorder
    calls: list[dict[str, Any]]
    gates: dict[int, anyio.Event]
    _rpc: agent_rpc.AgentRpcSource
    _task_group: TaskGroup

    def __init__(
        self, root: pathlib.Path, *, no_commit: bool = False, on_error: OnError = OnError.FAIL
    ) -> None:
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the project should define a pipeline"
        self.root = root
        self.engine = engine_mod.Engine(
            pipeline=pipeline, max_workers=_MAX_WORKERS, no_commit=no_commit, on_error=on_error
        )
        self.recorder = _Recorder()
        self.calls = list[dict[str, Any]]()
        self.gates = dict[int, anyio.Event]()
        self._rpc = agent_rpc.AgentRpcSource(
            socket_path=root / "unused.sock",
            handler=agent_rpc.AgentRpcHandler(engine=self.engine),
        )
        self._task_group = anyio.create_task_group()

    def inject(self, event: InputEvent) -> None:
        assert self.engine._input_send is not None
        self.engine._input_send.send_nowait(event)

    async def rpc_run(self, stages: list[str] | None) -> None:
        """Send an RPC ``run`` of ``stages`` as a client of the session's server would."""
        assert self.engine._input_send is not None
        response = await self._rpc._handle_request(
            {"jsonrpc": "2.0", "method": "run", "params": {"stages": stages}, "id": 1},
            self.engine._input_send,
        )
        assert response is not None and "result" in response, f"RPC run refused: {response}"

    def _record_orchestration(self) -> None:
        real = self.engine._orchestrate_execution

        async def orchestrate(**kwargs: Any) -> Any:
            index = len(self.calls)
            self.calls.append(
                {
                    "stages": kwargs["stages"],
                    "no_commit": kwargs["no_commit"],
                    "on_error": kwargs["on_error"],
                }
            )
            if index in self.gates:
                await self.gates[index].wait()
            return await real(**kwargs)

        self.engine._orchestrate_execution = orchestrate  # pyright: ignore[reportAttributeAccessIssue] - test seam

    async def __aenter__(self) -> _Harness:
        await self.engine.__aenter__()
        self.engine.add_sink(self.recorder)
        self.engine.add_source(sources.FilesystemSource(watch_paths=[self.root], debounce_ms=50))
        self.engine.add_source(
            sources.OneShotSource.from_request(
                self.engine.session_request(None, force=False, reason="watch:initial")
            )
        )
        self._record_orchestration()
        await self._task_group.__aenter__()
        self._task_group.start_soon(functools.partial(self.engine.run, exit_on_completion=False))
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._task_group.cancel_scope.cancel()
        await self._task_group.__aexit__(None, None, None)
        await self.engine.__aexit__(None, None, None)

    def idle(self) -> bool:
        return self.engine._run_state == engine_mod._RunState.IDLE and not self.engine.is_reloading

    def locks(self) -> set[str]:
        stages_dir = self.root / ".pivot" / "stages"
        if not stages_dir.exists():
            return set()
        return {path.stem for path in stages_dir.rglob("*.lock")}


@pytest.fixture(autouse=True)
def _quiet_watcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(watchfiles, "awatch", _helper_quiet_awatch)


@pytest.fixture
def project_root(set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    root = set_project_root
    monkeypatch.chdir(root)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (root / "pipeline.py").write_text(_PIPELINE)
    (raw / "input.txt").write_text("x")
    (raw / "other.txt").write_text("y")
    return root


async def _helper_settle() -> None:
    """Give every ready task time to run until all are blocked."""
    await anyio.sleep(0.5)
    await anyio.wait_all_tasks_blocked()


# =============================================================================
# A restart keeps each request's options
# =============================================================================


@pytest.mark.anyio
async def test_request_with_other_options_during_a_no_commit_run_runs_after_its_replay(
    project_root: pathlib.Path,
) -> None:
    """A committing, fail-fast request for p/a arrives during a `--no-commit --keep-going`
    startup run. The startup run replays with its own options, then p/a runs alone with the
    request's: only p/a's lock is written."""
    h = _Harness(project_root, no_commit=True, on_error=OnError.KEEP_GOING)
    h.gates[0] = anyio.Event()
    async with h:
        await _helper_wait_until(lambda: len(h.calls) == 1)
        h.inject(_helper_request(["p/a"], no_commit=False, on_error=OnError.FAIL))
        await _helper_wait_until(lambda: bool(h.engine._restart_pending))
        h.gates[0].set()
        await _helper_wait_until(
            lambda: len(h.calls) >= 2 and h.idle() and h.recorder.idle_count() >= 1
        )
        await _helper_settle()

    assert h.calls[1] == {"stages": None, "no_commit": True, "on_error": OnError.KEEP_GOING}, (
        "the cancelled no-commit run should replay with its own options"
    )
    assert h.calls[2:] == [{"stages": ["p/a"], "no_commit": False, "on_error": OnError.FAIL}], (
        "the committing request should run alone, after the replay, with its own options"
    )
    assert h.locks() == {"a"}, "only the committing request's stage should write a lock"


@pytest.mark.anyio
async def test_rpc_run_during_a_no_commit_run_replays_with_the_session_options(
    project_root: pathlib.Path,
) -> None:
    """An RPC `run p/a` during a `--no-commit --keep-going` startup run takes the session's
    options, so one replay runs both, writing no lock."""
    h = _Harness(project_root, no_commit=True, on_error=OnError.KEEP_GOING)
    h.gates[0] = anyio.Event()
    async with h:
        await _helper_wait_until(lambda: len(h.calls) == 1)
        await h.rpc_run(["p/a"])
        await _helper_wait_until(lambda: bool(h.engine._restart_pending))
        h.gates[0].set()
        await _helper_wait_until(
            lambda: len(h.calls) >= 2 and h.idle() and h.recorder.idle_count() >= 1
        )
        await _helper_settle()

    assert h.calls[1] == {"stages": None, "no_commit": True, "on_error": OnError.KEEP_GOING}, (
        "the replay should run the startup run's stages with the session's options"
    )
    assert len(h.calls) == 2, f"requests with the same options should replay as one run: {h.calls}"
    assert h.locks() == set(), "a no-commit session should write no lock"


@pytest.mark.anyio
async def test_no_commit_session_run_alone_writes_no_lock(project_root: pathlib.Path) -> None:
    """Control: the `--no-commit` startup run alone writes no lock file."""
    async with _Harness(project_root, no_commit=True, on_error=OnError.FAIL) as h:
        await _helper_wait_until(lambda: h.recorder.idle_count() >= 1 and h.idle())
        await _helper_settle()

    assert h.calls == [{"stages": None, "no_commit": True, "on_error": OnError.FAIL}]
    assert h.locks() == set(), "a no-commit run should write no lock file"


# =============================================================================
# Runs the engine starts keep the session's options
# =============================================================================


@pytest.mark.anyio
async def test_watch_run_after_a_request_with_other_options_keeps_the_session_options(
    project_root: pathlib.Path,
) -> None:
    """A committing, fail-fast request for p/c in a `--no-commit --keep-going` session commits
    p/c alone; the run a later data change starts keeps the session's options."""
    input_txt = project_root / "data" / "raw" / "input.txt"
    async with _Harness(project_root, no_commit=True, on_error=OnError.KEEP_GOING) as h:
        await _helper_wait_until(lambda: h.recorder.idle_count() >= 1 and h.idle())
        h.inject(_helper_request(["p/c"], no_commit=False, on_error=OnError.FAIL))
        await _helper_wait_until(
            lambda: len(h.calls) == 2 and h.idle() and h.recorder.idle_count() >= 2
        )
        locks_before = h.locks()
        input_txt.write_text("x2")
        h.inject(DataArtifactChanged(type="data_artifact_changed", paths=[str(input_txt)]))
        await _helper_wait_until(
            lambda: len(h.calls) == 3 and h.idle() and h.recorder.idle_count() >= 3
        )
        await _helper_settle()

    assert locks_before == {"c"}, "the committing request should commit p/c"
    watch_run = h.calls[2]
    assert watch_run["no_commit"] is True, "the session's --no-commit should hold for watch runs"
    assert watch_run["on_error"] == OnError.KEEP_GOING, (
        "the session's --keep-going should hold for watch runs"
    )
    assert h.locks() == {"c"}, "the watch-triggered run should commit nothing"


@pytest.mark.anyio
async def test_rpc_run_and_the_next_watch_run_keep_the_session_options(
    project_root: pathlib.Path,
) -> None:
    """An RPC `run p/c` in a `--no-commit --keep-going` session runs with the session's options,
    and so does the run a later data change starts: neither writes a lock."""
    input_txt = project_root / "data" / "raw" / "input.txt"
    async with _Harness(project_root, no_commit=True, on_error=OnError.KEEP_GOING) as h:
        await _helper_wait_until(lambda: h.recorder.idle_count() >= 1 and h.idle())
        await h.rpc_run(["p/c"])
        await _helper_wait_until(
            lambda: len(h.calls) == 2 and h.idle() and h.recorder.idle_count() >= 2
        )
        input_txt.write_text("x2")
        h.inject(DataArtifactChanged(type="data_artifact_changed", paths=[str(input_txt)]))
        await _helper_wait_until(
            lambda: len(h.calls) == 3 and h.idle() and h.recorder.idle_count() >= 3
        )
        await _helper_settle()

    session = {"no_commit": True, "on_error": OnError.KEEP_GOING}
    assert h.calls[1] == {"stages": ["p/c"], **session}, "the RPC run should take the session's"
    assert {key: h.calls[2][key] for key in session} == session, (
        "the watch run should keep the session's options"
    )
    assert h.locks() == set(), "a no-commit session should write no lock"


# =============================================================================
# Controls: the restart queue keeps this lifecycle behaviour
# =============================================================================


@pytest.mark.anyio
async def test_data_change_after_idle_runs_as_a_run_of_its_own(project_root: pathlib.Path) -> None:
    """Control: a data change after the session went idle starts one run, reported ACTIVE
    then IDLE, whose stage events carry its run_id."""
    input_txt = project_root / "data" / "raw" / "input.txt"
    async with _Harness(project_root) as h:
        await _helper_wait_until(lambda: h.recorder.idle_count() >= 1 and h.idle())
        input_txt.write_text("x2")
        h.inject(DataArtifactChanged(type="data_artifact_changed", paths=[str(input_txt)]))
        await _helper_wait_until(lambda: h.recorder.idle_count() >= 2 and h.idle())
        await _helper_settle()

    states = h.recorder.states()
    assert [state for state, _ in states] == [
        EngineState.ACTIVE,
        EngineState.IDLE,
        EngineState.ACTIVE,
        EngineState.IDLE,
    ]
    assert {run_id for _, run_id in h.recorder.completed()[-2:]} == {states[2][1]}


@pytest.mark.anyio
async def test_missing_input_that_arrives_after_the_stop_recovers(
    project_root: pathlib.Path,
) -> None:
    """Control: the startup run stops on a missing input; the input arriving after the
    stop runs the stages that waited for it."""
    input_txt = project_root / "data" / "raw" / "input.txt"
    input_txt.unlink()
    async with _Harness(project_root) as h:
        await _helper_wait_until(lambda: h.recorder.idle_count() >= 1 and h.idle())
        await _helper_settle()
        assert h.engine.pipeline_error is not None, "the missing input should stop the session"
        input_txt.write_text("x")
        h.inject(DataArtifactChanged(type="data_artifact_changed", paths=[str(input_txt)]))
        await _helper_wait_until(lambda: h.recorder.idle_count() >= 2 and h.idle())
        await _helper_settle()

    assert h.engine.pipeline_error is None, "the arrival should clear the stop"
    assert {stage for stage, _ in h.recorder.completed()} >= {"p/a", "p/b"}


@pytest.mark.anyio
async def test_edit_removing_a_stage_during_a_run_reloads_after_it(
    project_root: pathlib.Path,
) -> None:
    """Control: an edit removing p/b while the startup run runs is reloaded once the run
    ends; the session survives and re-runs the stages that are left."""
    pipeline_py = project_root / "pipeline.py"
    h = _Harness(project_root)
    h.gates[0] = anyio.Event()
    async with h:
        await _helper_wait_until(lambda: len(h.calls) == 1)
        pipeline_py.write_text(
            _PIPELINE.replace(
                '    b(a(pipeline.input("input.txt")))', '    a(pipeline.input("input.txt"))'
            )
        )
        h.inject(
            CodeOrConfigChanged(
                type="code_or_config_changed", paths=[str(pipeline_py)], data_paths=[]
            )
        )
        await _helper_wait_until(lambda: h.engine._reload_pending is not None)
        h.gates[0].set()
        await _helper_wait_until(
            lambda: len(h.calls) >= 2 and h.idle() and h.recorder.idle_count() >= 1
        )
        await _helper_settle()

    assert [set(call["stages"] or []) for call in h.calls[1:]] == [{"p/a", "p/c"}], (
        "the reload's re-run should run the stages that are left"
    )


@pytest.mark.anyio
async def test_held_request_loses_a_stage_an_edit_removes_while_no_run_runs(
    project_root: pathlib.Path,
) -> None:
    """A keep-going request for p/c in a fail-fast session waits while the startup run is
    stopped on a missing input. An edit that removes p/c, reloaded while no run runs, takes p/c
    out of that request: nothing runs p/c and the session survives the reload's re-run."""
    input_txt = project_root / "data" / "raw" / "input.txt"
    input_txt.unlink()
    pipeline_py = project_root / "pipeline.py"
    h = _Harness(project_root)
    h.gates[0] = anyio.Event()
    async with h:
        await _helper_wait_until(lambda: len(h.calls) == 1)
        h.inject(_helper_request(["p/c"], no_commit=False, on_error=OnError.KEEP_GOING))
        await _helper_wait_until(lambda: bool(h.engine._restart_pending))
        h.gates[0].set()
        await _helper_wait_until(
            lambda: h.engine.pipeline_error is not None
            and h.idle()
            and h.recorder.idle_count() >= 1
        )
        await _helper_settle()
        assert ["p/c"] not in [call["stages"] for call in h.calls], "the request should wait"
        assert h.engine._restart_pending, "the missing input should hold the request"

        input_txt.write_text("x")
        pipeline_py.write_text(_PIPELINE.replace('    c(pipeline.input("other.txt"))\n', ""))
        h.inject(
            CodeOrConfigChanged(
                type="code_or_config_changed", paths=[str(pipeline_py)], data_paths=[]
            )
        )
        await _helper_wait_until(
            lambda: h.engine.pipeline_error is None and h.idle() and h.recorder.idle_count() >= 2
        )
        await _helper_settle()

    assert ["p/c"] not in [call["stages"] for call in h.calls], (
        "no replay should name the stage the edit removed"
    )
    assert h.engine._restart_pending == [], "the request left with no stage should be dropped"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "run_during_import", [True, False], ids=["run-during-import", "control-no-run"]
)
async def test_run_taken_during_a_deferred_reload_starts_after_the_import_without_the_stage_it_removed(
    project_root: pathlib.Path, run_during_import: bool
) -> None:
    """An edit removing p/c waits for the startup run to end. While the reload imports it, the
    input loop takes a request for p/b and p/c that names its id: no run starts while the import
    is held, and the request joins the reload's re-run without p/c. The runs are the startup run
    and the re-run, and the session survives."""
    pipeline_py = project_root / "pipeline.py"
    h = _Harness(project_root)
    h.gates[0] = anyio.Event()
    h.gates[1] = anyio.Event()
    import_blocked = threading.Event()
    release_import = threading.Event()
    real_load = h.engine._load_pipeline

    def held_load(root: pathlib.Path) -> Any:
        import_blocked.set()
        assert release_import.wait(30), "the import was never released"
        return real_load(root)

    async with h:
        try:
            await _helper_wait_until(lambda: len(h.calls) == 1)
            h.engine._load_pipeline = held_load
            pipeline_py.write_text(_PIPELINE.replace('    c(pipeline.input("other.txt"))\n', ""))
            h.inject(
                CodeOrConfigChanged(
                    type="code_or_config_changed", paths=[str(pipeline_py)], data_paths=[]
                )
            )
            await _helper_wait_until(lambda: h.engine._reload_pending is not None)
            h.gates[0].set()
            await _helper_wait_until(import_blocked.is_set)
            if run_during_import:
                send, answers = anyio.create_memory_object_stream[RunReply](1)
                async with send, answers:
                    request = h.engine.session_request(["p/b", "p/c"], force=False, reason="agent")
                    request["reply"] = send
                    # A `run` the RPC server accepted before the reload began
                    h.inject(request)
                    with anyio.fail_after(30):
                        reply = await answers.receive()
                    await anyio.wait_all_tasks_blocked()
                    assert (reply["error"], reply["removed_stages"]) == (None, None), reply
                    assert reply["run_id"] is not None, "the reply named no run"
                    assert h.engine._run_state == engine_mod._RunState.IDLE, (
                        "a run started while the import was held"
                    )
                    assert len(h.calls) == 1, "a run started while the import was held"
            release_import.set()
            await _helper_wait_until(lambda: len(h.calls) == 2)
            h.gates[1].set()
            await _helper_wait_until(lambda: h.idle() and h.recorder.idle_count() >= 1)
            await _helper_settle()
        finally:
            release_import.set()
            h.gates[0].set()
            h.gates[1].set()

    runs = [None if call["stages"] is None else sorted(call["stages"]) for call in h.calls]
    assert runs == [None, ["p/a", "p/b"]], f"the runs were {h.calls}"
