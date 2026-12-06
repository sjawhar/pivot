from __future__ import annotations

import contextlib
import dataclasses
import datetime
import functools
import itertools
import pathlib
from typing import TYPE_CHECKING, NamedTuple, cast, override

import anyio
import pytest

from pivot import exceptions, run_history, types
from pivot.engine import agent_rpc, engine, sources
from pivot.engine import types as engine_types
from tests.integration import serve_test_support

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream

# =============================================================================
# The restart queue: which run a request's id names
# =============================================================================

# The stages of the engine whose restart queue a test drives
_QUEUE_STAGES = ("p/a", "p/b", "p/c", "p/d", "p/gone")


# The input a run stopped on, in the tests of a request a missing input holds
_MISSING_INPUT = pathlib.Path("/project/data/raw/missing.txt")


@dataclasses.dataclass(frozen=True)
class _StartedRun:
    """A run the engine started: the id its events carry, its stages and its error mode."""

    run_id: str | None
    stages: object
    on_error: object


class _StagesOnly:
    """A stand-in for the loaded pipeline that holds ``stages`` and no mapped stage: what the
    restart queue reads to drop the stages a reload removed, and what the server reads to check
    a ``run``'s stages. Like an engine with no pipeline, it resolved no state directory."""

    stages: list[str]
    resolved_state_dirs: None = None

    def __init__(self, stages: list[str]) -> None:
        self.stages = stages

    def list_stages(self) -> list[str]:
        return list(self.stages)

    def list_templates(self) -> list[str]:
        return list[str]()


@dataclasses.dataclass
class _QueueEngine:
    """An engine whose runs only record that they started, driven as its input loop drives it,
    with no worker. The first run stays in progress until the test sets ``release``, as a run
    whose stage still runs does, and so does each later run that ``holds`` names by its index in
    ``runs``, until the test sets its event; every other run ends at once. A run of a stage the
    stand-in pipeline lacks raises ``StageNotFoundError`` before it starts, as the engine's own
    run does (``Engine._orchestrate_execution``), and the error ends the engine."""

    eng: engine.Engine
    pipeline: _StagesOnly
    release: anyio.Event
    runs: list[_StartedRun] = dataclasses.field(default_factory=list[_StartedRun])
    holds: dict[int, anyio.Event] = dataclasses.field(default_factory=dict[int, anyio.Event])

    def loaded_pipeline(self) -> _StagesOnly:
        return self.pipeline

    async def orchestrate(self, **options: object) -> dict[str, object]:
        stages = cast("list[str] | None", options["stages"])
        unknown = [stage for stage in stages or [] if stage not in self.pipeline.stages]
        if unknown:
            raise exceptions.StageNotFoundError(unknown, available_stages=self.pipeline.stages)
        index = len(self.runs)
        self.runs.append(_StartedRun(self.eng._current_run_id, stages, options["on_error"]))
        hold = self.release if index == 0 else self.holds.get(index)
        if hold is not None:
            with anyio.fail_after(serve_test_support.TIMEOUT):
                await hold.wait()
        return {}


@contextlib.asynccontextmanager
async def _helper_queue_engine(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_QueueEngine]:
    """A ``_QueueEngine`` of the stages ``_QUEUE_STAGES``, with the session's default options
    (error mode ``fail``). The block ends once every run it started has ended."""
    async with engine.Engine() as eng:
        queue = _QueueEngine(eng, _StagesOnly(list(_QUEUE_STAGES)), anyio.Event())
        monkeypatch.setattr(eng, "_orchestrate_execution", queue.orchestrate)
        monkeypatch.setattr(eng, "_require_pipeline", queue.loaded_pipeline)
        async with anyio.create_task_group() as tg:
            monkeypatch.setattr(eng, "_run_task_group", tg)
            yield queue


def _helper_rpc_request(
    eng: engine.Engine,
    stages: list[str],
    answers: MemoryObjectSendStream[engine_types.RunReply] | None,
) -> engine_types.RunRequested:
    """A ``run`` of ``stages`` with the session's options, as the server sends it to ``eng``:
    with the stream on which the engine names the run when the client asked for its id."""
    request = eng.session_request(stages, force=False, reason="agent")
    request["reply"] = answers
    return request


def _helper_reply_stream() -> tuple[
    MemoryObjectSendStream[engine_types.RunReply], MemoryObjectReceiveStream[engine_types.RunReply]
]:
    """A stream on which the engine answers a ``run``, with room for more than one answer."""
    return anyio.create_memory_object_stream["engine_types.RunReply"](8)


def _helper_answers(
    answers: MemoryObjectReceiveStream[engine_types.RunReply],
) -> list[engine_types.RunReply]:
    """Each answer the engine has sent on ``answers`` so far, oldest first."""
    received: list[engine_types.RunReply] = []
    with contextlib.suppress(anyio.WouldBlock, anyio.EndOfStream):
        while True:
            received.append(answers.receive_nowait())
    return received


def _helper_named_id(answers: MemoryObjectReceiveStream[engine_types.RunReply]) -> str:
    """The run id the engine named on ``answers``: it must have answered once, with an id."""
    received = _helper_answers(answers)
    assert [answer["error"] for answer in received] == [None], (
        f"the engine answered {received}, not once with a run id"
    )
    run_id = received[0]["run_id"]
    assert run_id, f"the engine answered {received}, not once with a run id"
    return run_id


@pytest.mark.anyio
async def test_run_while_a_replay_waits_returns_its_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle engine with a request waiting to replay under P (after a cancel or a deferred
    reload): a ``run`` that asks for its id gets P, and one run under P runs both requests."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            waiting = serve_test_support.waiting_request(queue.eng, ["p/a"])
            monkeypatch.setattr(queue.eng, "_restart_pending", [engine._WaitingRequest(waiting)])
            queue.release.set()
            await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/b"], send))
        received = _helper_answers(answers)

    assert received == [{"run_id": waiting["run_id"], "error": None, "removed_stages": None}], (
        f"the engine answered {received}, not with the waiting request's id"
    )
    assert queue.runs == [_StartedRun(waiting["run_id"], ["p/a", "p/b"], types.OnError.FAIL)]


@pytest.mark.anyio
async def test_cancel_after_a_queued_restart_still_runs_the_restart_under_its_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit ``cancel`` after a restart was queued under N stops the running run and
    keeps its own stages from replaying; the restart still runs, under N."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            await eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
            queue.release.set()
        restart_id = _helper_named_id(answers)

    assert [run.stages for run in queue.runs] == [["p/a"], ["p/b"]], (
        "the cancelled run's own stages replayed after an explicit cancel"
    )
    assert queue.runs[1].run_id == restart_id, "the restart ran under another id than its reply's"


@pytest.mark.anyio
async def test_two_runs_queued_during_one_run_share_one_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two ``run`` requests made during one run, each asking for its id, join one restart: both
    replies name its id N, and one run under N runs both, with the cancelled run's stages."""
    first_send, first_answers = _helper_reply_stream()
    second_send, second_answers = _helper_reply_stream()
    async with first_send, first_answers, second_send, second_answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], first_send))
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/c"], second_send))
            queue.release.set()
        first_id = _helper_named_id(first_answers)
        second_id = _helper_named_id(second_answers)

    assert second_id == first_id, "the two requests of one restart were named two runs"
    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a", "p/b", "p/c"]]
    assert queue.runs[1].run_id == first_id, "the restart ran under another id than its replies'"


class _PathCase(NamedTuple):
    """A path out of ``Engine._handle_run_requested``: ``drive`` takes the engine there with a
    ``run`` of ``p/b``. Then ``runs`` holds the stages of each run that started, and ``answer``
    the one answer the request's reply stream gets: ``("run", <index of the run it names>)``,
    ``("error", <the pipeline error>)`` or ``("removed", <the stages a reload removed>)``."""

    drive: Callable[[_QueueEngine, engine_types.RunRequested, pytest.MonkeyPatch], Awaitable[None]]
    runs: list[list[str]]
    answer: tuple[str, object]


async def _helper_path_start(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle engine starts the request's run."""
    queue.release.set()
    await queue.eng._handle_run_requested(request)


async def _helper_path_queue_while_running(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request cancels the run in progress and waits to replay after it."""
    await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/a"], None))
    await anyio.wait_all_tasks_blocked()
    await queue.eng._handle_run_requested(request)
    queue.release.set()


async def _helper_path_queue_while_cancelling(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier request cancelled the run, which still stops: the request joins the queue."""
    await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/a"], None))
    await anyio.wait_all_tasks_blocked()
    await queue.eng._handle_run_requested(_helper_rpc_request(queue.eng, ["p/c"], None))
    await queue.eng._handle_run_requested(request)
    queue.release.set()


async def _helper_path_merge_into_a_waiting_request(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle engine with a request waiting to replay under its id: the request merges into
    it."""
    waiting = engine._WaitingRequest(serve_test_support.waiting_request(queue.eng, ["p/c"]))
    monkeypatch.setattr(queue.eng, "_restart_pending", [waiting])
    queue.release.set()
    await queue.eng._handle_run_requested(request)


async def _helper_path_pipeline_invalid(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline is invalid: the engine refuses the request."""
    monkeypatch.setattr(queue.eng, "_pipeline_error", serve_test_support.PIPELINE_ERROR)
    await queue.eng._handle_run_requested(request)


async def _helper_path_missing_input_recovery(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing input holds a request; the request comes as the recovery once it arrives."""
    held = _helper_rpc_request(queue.eng, ["p/c"], None)
    monkeypatch.setattr(
        queue.eng,
        "_missing_dependency_run",
        engine._MissingDependencyRun(
            request=held,
            input_paths=frozenset({_MISSING_INPUT}),
            resolved_input_paths=frozenset({_MISSING_INPUT}),
        ),
    )
    monkeypatch.setattr(queue.eng, "_pipeline_error", serve_test_support.PIPELINE_ERROR)
    queue.release.set()
    await queue.eng._handle_run_requested(request, recover_missing=True)


async def _helper_path_reload_emptied(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request waits under its id for a stage a reload removed since: the request's run
    start drops it."""
    waiting = engine._WaitingRequest(serve_test_support.waiting_request(queue.eng, ["p/gone"]))
    monkeypatch.setattr(queue.eng, "_restart_pending", [waiting])
    queue.pipeline.stages.remove("p/gone")
    queue.release.set()
    await queue.eng._handle_run_requested(request)


def _helper_watched(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the engine a watched one, the only kind that reloads, whose startup snapshot has
    ended."""
    eng.add_source(sources.FilesystemSource(watch_paths=[pathlib.Path()]))
    snapshot_taken = anyio.Event()
    snapshot_taken.set()
    monkeypatch.setattr(eng, "_startup_fingerprinted", snapshot_taken)


async def _helper_path_stages_removed(
    queue: _QueueEngine, request: engine_types.RunRequested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reload removed the request's stage after the server checked it, before the watched
    engine takes the request: the engine starts no run for it."""
    _helper_watched(queue.eng, monkeypatch)
    queue.pipeline.stages.remove("p/b")
    await queue.eng._handle_run_requested(request)


def _helper_answer_outcome(
    answer: engine_types.RunReply, runs: list[_StartedRun]
) -> tuple[str, object]:
    """``answer`` as ``_PathCase.answer`` gives it; a run id that names no started run gives
    ``("run", None)``."""
    if answer["removed_stages"] is not None:
        return "removed", answer["removed_stages"]
    if answer["error"] is not None:
        return "error", answer["error"]
    run_ids = [run.run_id for run in runs]
    return "run", run_ids.index(answer["run_id"]) if answer["run_id"] in run_ids else None


# Each path out of `Engine._handle_run_requested`, which a request of `p/b` takes
_PATH_CASES = [
    pytest.param(_PathCase(_helper_path_start, [["p/b"]], ("run", 0)), id="start"),
    pytest.param(
        _PathCase(_helper_path_queue_while_running, [["p/a"], ["p/a", "p/b"]], ("run", 1)),
        id="queue-while-running",
    ),
    pytest.param(
        _PathCase(
            _helper_path_queue_while_cancelling, [["p/a"], ["p/a", "p/c", "p/b"]], ("run", 1)
        ),
        id="queue-while-cancelling",
    ),
    pytest.param(
        _PathCase(_helper_path_merge_into_a_waiting_request, [["p/c", "p/b"]], ("run", 0)),
        id="merge-into-a-waiting-request",
    ),
    pytest.param(
        _PathCase(_helper_path_pipeline_invalid, [], ("error", serve_test_support.PIPELINE_ERROR)),
        id="pipeline-invalid",
    ),
    pytest.param(
        _PathCase(_helper_path_missing_input_recovery, [["p/c", "p/b"]], ("run", 0)),
        id="missing-input-recovery",
    ),
    pytest.param(
        _PathCase(_helper_path_reload_emptied, [["p/b"]], ("run", 0)),
        id="request-a-reload-emptied",
    ),
    pytest.param(
        _PathCase(_helper_path_stages_removed, [], ("removed", ["p/b"])),
        id="stages-a-reload-removed",
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("case", _PATH_CASES)
async def test_every_run_request_path_answers_once(
    monkeypatch: pytest.MonkeyPatch, case: _PathCase
) -> None:
    """Each path out of ``Engine._handle_run_requested`` answers a request's reply stream
    exactly once, with the id of the run that runs it or with the refusal."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            await case.drive(queue, _helper_rpc_request(queue.eng, ["p/b"], send), monkeypatch)
        received = _helper_answers(answers)

    assert [run.stages for run in queue.runs] == case.runs, f"the runs were {queue.runs}"
    assert [_helper_answer_outcome(answer, queue.runs) for answer in received] == [case.answer], (
        f"the reply stream got {received} for runs {queue.runs}"
    )


@pytest.mark.anyio
@pytest.mark.parametrize("case", _PATH_CASES)
async def test_every_run_request_path_without_a_reply_stream_starts_the_same_runs(
    monkeypatch: pytest.MonkeyPatch, case: _PathCase
) -> None:
    """A request with no reply stream (from the CLI, a watched change, a reload) takes each
    path out of ``Engine._handle_run_requested`` to the runs a request with one starts."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await case.drive(queue, _helper_rpc_request(queue.eng, ["p/b"], None), monkeypatch)

    assert [run.stages for run in queue.runs] == case.runs, f"the runs were {queue.runs}"


@pytest.mark.anyio
async def test_only_a_request_with_a_reply_gets_an_id_in_the_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watched change and a library request wait in the queue with no id; a ``run`` that asks
    for its id gets one there, and the watched change it merges with runs under it. The
    library request gets its id when its run starts."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(
                eng.session_request(["p/b"], force=False, reason="watch:affected")
            )
            after_watch = [waiting.request for waiting in eng._restart_pending]
            library = eng.session_request(["p/c"], force=False, reason="library")
            library["no_commit"] = True
            await eng._handle_run_requested(library)
            after_library = [waiting.request for waiting in eng._restart_pending]
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/d"], send))
            after_reply = [waiting.request for waiting in eng._restart_pending]
            queue.release.set()
        named = _helper_named_id(answers)

    assert [request["run_id"] for request in after_watch] == [None], after_watch
    assert [request["run_id"] for request in after_library] == [None, None], after_library
    assert [request["run_id"] for request in after_reply] == [named, None], after_reply
    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a", "p/b", "p/d"], ["p/c"]]
    assert queue.runs[1].run_id == named, "the merged restart ran under another id than named"
    assert queue.runs[2].run_id not in (None, named, queue.runs[0].run_id), (
        f"the library request ran under {queue.runs[2].run_id}, not an id of its own"
    )


def _helper_increasing_run_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each run id the engine makes from now on (``run_history.generate_run_id``) carry a
    time one second after the last one's, whatever the clock says: the ids sort, by their time
    (``run_history.run_id_time``) and whole, in the order the engine made them."""
    made = itertools.count()
    first = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)

    def _generate_run_id() -> str:
        number = next(made)
        return f"{first + datetime.timedelta(seconds=number):%Y%m%d_%H%M%S}_{number:08x}"

    monkeypatch.setattr(run_history, "generate_run_id", _generate_run_id)


@pytest.mark.anyio
async def test_cancelled_run_with_other_options_replays_under_an_id_made_before_the_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart named N cancels a one-shot run made with ``--checkout-missing``: the cancelled
    run's request replays alone, first, under an id made when the restart cancelled it, never
    the cancelled run's own and before N; then N runs. Each id the engine makes carries a later
    second than the one before, so the replay's id carries an earlier time than N only when it
    was made first."""
    _helper_increasing_run_ids(monkeypatch)
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            one_shot = eng.session_request(["p/a"], force=False, reason="cli")
            one_shot["checkout_missing"] = True
            await eng._handle_run_requested(one_shot)
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            queue.release.set()
        restart_id = _helper_named_id(answers)

    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a"], ["p/b"]], queue.runs
    cancelled, replay, restart = queue.runs
    assert restart.run_id == restart_id, "the restart ran under another id than its reply's"
    assert replay.run_id not in (None, cancelled.run_id, restart_id), (
        f"the replay ran under {replay.run_id}: cancelled {cancelled.run_id}, restart {restart_id}"
    )
    replay_time = run_history.run_id_time(replay.run_id or "")
    restart_time = run_history.run_id_time(restart_id)
    assert replay_time is not None and restart_time is not None, (replay.run_id, restart_id)
    assert replay_time < restart_time, (
        f"the replay's id {replay.run_id} was made after the restart's {restart_id}"
    )


async def _helper_replay_running(
    queue: _QueueEngine, send: MemoryObjectSendStream[engine_types.RunReply]
) -> anyio.Event:
    """A one-shot run A of ``p/a`` made with ``--checkout-missing`` runs; a restart Q of ``p/b``,
    whose client waits for its id on ``send``, cancels it. A ends, and the replay of A's
    request, R1, starts and stays running while Q waits. Returns the event that ends R1."""
    eng = queue.eng
    replay_release = anyio.Event()
    queue.holds[1] = replay_release
    one_shot = eng.session_request(["p/a"], force=False, reason="cli")
    one_shot["checkout_missing"] = True
    await eng._handle_run_requested(one_shot)
    await anyio.wait_all_tasks_blocked()
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
    queue.release.set()
    await anyio.wait_all_tasks_blocked()
    assert len(queue.runs) == 2, f"the replay had not started: {queue.runs}"
    return replay_release


def _helper_assert_runs_in_id_order(queue: _QueueEngine) -> None:
    """The runs started in the order of their ids, each under an id of its own."""
    run_ids = [run.run_id or "" for run in queue.runs]
    assert run_ids == sorted(set(run_ids)), f"the runs started out of their ids' order: {run_ids}"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reason", "checkout_missing", "runs"),
    [
        pytest.param(
            "watch:affected",
            False,
            [["p/a"], ["p/a"], ["p/b", "p/c"], ["p/a"]],
            id="alone",
        ),
        pytest.param(
            "library",
            True,
            [["p/a"], ["p/a"], ["p/b"], ["p/a", "p/c"]],
            id="merged",
        ),
    ],
)
async def test_cancelled_run_made_after_a_waiting_named_id_replays_after_it(
    monkeypatch: pytest.MonkeyPatch, reason: str, checkout_missing: bool, runs: list[list[str]]
) -> None:
    """A restart named Q cancels a one-shot run made with ``--checkout-missing``, whose request
    replays first, as R1, while Q waits. A request of ``p/c`` then cancels R1: R1's request
    waits again, under an id C2 made then, after Q. A watched change, whose options differ from
    R1's, joins Q, and R1's request replays alone (``alone``); a library request with R1's
    options cannot join Q and merges with R1's request under C2 (``merged``). Either way C2
    runs after Q: the runs start in the order of their ids. Each id the engine makes carries a
    later second than the one before."""
    _helper_increasing_run_ids(monkeypatch)
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            replay_release = await _helper_replay_running(queue, send)
            request = eng.session_request(["p/c"], force=False, reason=reason)
            request["checkout_missing"] = checkout_missing
            await eng._handle_run_requested(request)
            replay_release.set()
        restart_id = _helper_named_id(answers)

    assert [run.stages for run in queue.runs] == runs, (
        f"the cancelled replay did not wait for the restart named before it: {queue.runs}"
    )
    assert queue.runs[2].run_id == restart_id, "the restart ran under another id than its reply's"
    _helper_assert_runs_in_id_order(queue)


@pytest.mark.anyio
async def test_runs_start_in_the_order_of_their_ids_across_two_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-shot run A made with ``--checkout-missing`` runs under #0. A restart Q1 that asks
    for its id cancels it: A's request waits under C1 = #1, Q1 under #2. A ends, and C1 replays
    as R1. A watched change W cancels R1: R1's request waits under C2 = #3, and W joins Q1. R1
    ends: C2 waits after Q1, which runs with W under #2. A watched change V cancels that run:
    its request waits under C3 = #4, and V, whose options differ from C2's, waits alone. That
    run ends: C3 joins V and waits after C2, whose id is earlier. Each id the engine makes
    carries a later second than the one before, and the runs start in the order of their
    ids."""
    _helper_increasing_run_ids(monkeypatch)
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            restart_release = anyio.Event()
            queue.holds[2] = restart_release
            replay_release = await _helper_replay_running(queue, send)
            await eng._handle_run_requested(
                eng.session_request(["p/c"], force=False, reason="watch:affected")
            )
            replay_release.set()
            # R1 ends, and Q1 with W starts and stays running
            await anyio.wait_all_tasks_blocked()
            restart_started = len(queue.runs)
            await eng._handle_run_requested(
                eng.session_request(["p/d"], force=False, reason="watch:affected")
            )
            restart_release.set()
        restart_id = _helper_named_id(answers)

    assert restart_started == 3, f"the runs were {queue.runs}"
    assert [run.stages for run in queue.runs] == [
        ["p/a"],
        ["p/a"],
        ["p/b", "p/c"],
        ["p/a"],
        ["p/b", "p/c", "p/d"],
    ], f"a cancelled run's request did not wait for the earlier id before it: {queue.runs}"
    assert queue.runs[2].run_id == restart_id, "the restart ran under another id than its reply's"
    _helper_assert_runs_in_id_order(queue)


def _helper_emitted(eng: engine.Engine) -> list[tuple[object, object, object]]:
    """The type, the state (None for an event of no state) and the run id of each event ``eng``
    has emitted that no one has read, oldest first."""
    output = eng._output_recv
    assert output is not None, "the engine has no output stream"
    emitted = list[tuple[object, object, object]]()
    with contextlib.suppress(anyio.WouldBlock):
        while True:
            event: dict[str, object] = dict(output.receive_nowait())
            emitted.append((event["type"], event.get("state"), event["run_id"]))
    return emitted


@pytest.mark.anyio
async def test_emptied_request_ends_after_the_run_in_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run A is in progress, as one is that started while a deferred reload imported the
    edited code, when the reload drops a request that waits under B, a named id, because it
    removed every stage of it. B's end, ``active`` then ``idle`` with B's id, comes right after
    A's own ``idle``, with no event between B's two: a client that waits on A sees A's end, and
    one that waits on B sees B's."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
        await anyio.wait_all_tasks_blocked()
        emptied = serve_test_support.waiting_request(eng, ["p/gone"])
        monkeypatch.setattr(eng, "_restart_pending", [engine._WaitingRequest(emptied)])
        queue.pipeline.stages.remove("p/gone")
        # The drop the reload makes once its import ends (`Engine._reload_and_rerun`)
        await eng._drop_removed_stages_from_queue()
        queue.release.set()
        await anyio.wait_all_tasks_blocked()
        emitted = _helper_emitted(eng)

    run_a, run_b = queue.runs[0].run_id, emptied["run_id"]
    assert emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_a),
        ("engine_state_changed", engine_types.EngineState.IDLE, run_a),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_b),
        ("engine_state_changed", engine_types.EngineState.IDLE, run_b),
    ], f"A is {run_a}, B is {run_b}; the engine emitted {emitted}"


async def _helper_restart_emptied_by_a_reload(queue: _QueueEngine) -> None:
    """Run R of ``p/a`` and ``p/gone`` is in progress, as one is that started while a deferred
    reload imported the edited code. A restart S of ``p/gone`` cancels R, so R's request waits
    apart to replay. Then the reload, once its import ends, removes ``p/gone``: that empties S,
    and the reload starts no re-run (``Engine._drop_removed_stages_from_queue``). R still runs,
    and nothing waits in the queue."""
    eng = queue.eng
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a", "p/gone"], None))
    await anyio.wait_all_tasks_blocked()
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/gone"], None))
    queue.pipeline.stages.remove("p/gone")
    # The drop the reload makes once its import ends (`Engine._reload_and_rerun`)
    await eng._drop_removed_stages_from_queue()


@pytest.mark.anyio
async def test_cancelled_run_replays_at_its_end_when_a_reload_empties_its_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R's request waits apart to replay after a restart S cancelled R, and a reload removed
    every stage of S, so nothing waits in the queue when R ends. R's request still replays at
    R's end, with no further input: its stage that the pipeline still has runs at once under a
    new id, whose ``active`` ends R."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await _helper_restart_emptied_by_a_reload(queue)
        queue.release.set()
        await anyio.wait_all_tasks_blocked()
        emitted = _helper_emitted(queue.eng)

    assert [run.stages for run in queue.runs] == [["p/a", "p/gone"], ["p/a"]], (
        f"R's request did not replay at R's end: the runs were {queue.runs}"
    )
    run_r, replay = (run.run_id for run in queue.runs)
    assert replay not in (run_r, None), f"R ran under {run_r}, its replay under {replay}"
    assert emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_r),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, replay),
        ("engine_state_changed", engine_types.EngineState.IDLE, replay),
    ], f"R is {run_r}, its replay {replay}; the engine emitted {emitted}"


@pytest.mark.anyio
async def test_explicit_cancel_drops_the_cancelled_run_when_a_reload_empties_its_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same queue as in the test above, then an explicit ``cancel``: it drops R's request,
    so nothing replays at R's end, and R's ``idle``, with R's id, ends R."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await _helper_restart_emptied_by_a_reload(queue)
        await queue.eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
        queue.release.set()
        await anyio.wait_all_tasks_blocked()
        emitted = _helper_emitted(queue.eng)

    assert [run.stages for run in queue.runs] == [["p/a", "p/gone"]], (
        f"R's own stages replayed after an explicit cancel: the runs were {queue.runs}"
    )
    run_r = queue.runs[0].run_id
    assert emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, run_r),
        ("engine_state_changed", engine_types.EngineState.IDLE, run_r),
    ], f"R is {run_r}; the engine emitted {emitted}"


class _RemovedCase(NamedTuple):
    """A ``run`` of ``stages``, with ``return_run_id``, of which a reload removes ``removed``
    while it waits in the engine's input stream: ``runs`` holds the stages of each run that
    starts, and ``reply`` the run's reply as ``_helper_run_reply_outcome`` gives it."""

    stages: list[str]
    removed: list[str]
    return_run_id: bool
    runs: list[list[str]]
    reply: tuple[str, object]


def _helper_run_reply_outcome(
    reply: dict[str, object], runs: list[_StartedRun]
) -> tuple[str, object]:
    """A ``run`` reply as ``_RemovedCase.reply`` gives it: ``("accepted", None)``, ``("run",
    <index of the run it names>)`` or ``("error", <its error>)``; a run id that names no started
    run gives ``("run", None)``."""
    if "error" in reply:
        return "error", reply["error"]
    if reply["result"] == "accepted":
        return "accepted", None
    run_id = serve_test_support.named_run(reply)
    run_ids = [run.run_id for run in runs]
    return "run", run_ids.index(run_id) if run_id in run_ids else None


_REMOVED_CASES = [
    pytest.param(
        _RemovedCase(["p/a", "p/gone"], ["p/gone"], False, [["p/a"]], ("accepted", None)),
        id="some-left",
    ),
    pytest.param(
        _RemovedCase(["p/a", "p/gone"], ["p/gone"], True, [["p/a"]], ("run", 0)),
        id="some-left-with-return-run-id",
    ),
    pytest.param(
        _RemovedCase(["p/d", "p/gone"], ["p/d", "p/gone"], False, [], ("accepted", None)),
        id="none-left",
    ),
    pytest.param(
        _RemovedCase(
            ["p/d", "p/gone"],
            ["p/d", "p/gone"],
            True,
            [],
            ("error", {"code": -32001, "message": "Unknown stages: p/d, p/gone"}),
        ),
        id="none-left-with-return-run-id",
    ),
    # An empty list names every stage, as no list does: no reload can leave it with none
    pytest.param(
        _RemovedCase([], ["p/gone"], True, [[]], ("run", 0)),
        id="empty-list-with-return-run-id",
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("case", _REMOVED_CASES)
async def test_run_drops_the_stages_a_reload_removed_while_it_waited_for_the_engine(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _RemovedCase
) -> None:
    """A ``run`` passes the server's stage check; then a reload removes some or all of its
    stages while the request waits in the watched engine's input stream. The engine takes the
    request without those stages: it runs the stages left, or, with none left, it starts no run
    and a client that waits for an id gets -32001 naming the stages. The connection then
    answers its next request. The reload is a change of the stand-in pipeline, as in the other
    tests of the restart queue: the test drives the engine's input loop itself, so the engine
    takes the request after the reload for certain, which a served engine's own loop does not
    let a test arrange."""
    socket_path = tmp_path / "agent.sock"
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        _helper_watched(eng, monkeypatch)
        # The server checks a run's stages against the engine's loaded pipeline
        monkeypatch.setattr(eng, "_pipeline", queue.pipeline)
        queue.release.set()
        async with (
            serve_test_support.serving(
                socket_path, agent_rpc.AgentRpcHandler(engine=eng)
            ) as engine_queue,
            await serve_test_support.Connection.open(socket_path) as connection,
        ):
            params = {"stages": case.stages, "return_run_id": case.return_run_id}
            await connection.send({"jsonrpc": "2.0", "method": "run", "params": params, "id": 1})
            with anyio.fail_after(serve_test_support.TIMEOUT):
                request = await engine_queue.receive()
            for stage in case.removed:
                queue.pipeline.stages.remove(stage)
            # The drop the reload makes once its import ends (`Engine._reload_and_rerun`)
            await eng._drop_removed_stages_from_queue()
            await eng._handle_input_event(request)
            reply = await connection.reply()
            later = await connection.replies_before_probe()

    assert [run.stages for run in queue.runs] == case.runs, f"the runs were {queue.runs}"
    assert _helper_run_reply_outcome(reply, queue.runs) == case.reply, f"the run got {reply}"
    assert later == [], f"the connection answered other lines before its next request: {later}"


@pytest.mark.anyio
async def test_cancelled_run_merged_with_a_queued_request_drops_the_stages_a_reload_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run R of ``p/a`` is in progress; a restart Q of ``p/b`` and ``p/gone`` cancels it, so R's
    request waits apart to replay. Then ``p/gone`` leaves the pipeline while Q still names it in
    the queue: the test removes it from the stand-in pipeline and leaves the queue as it is, and
    the engine, which has no file watcher, takes each request as it comes. At R's end R's
    request merges with Q (``Engine._queue_cancelled_request``), and the merged run runs ``p/a``
    and ``p/b``: without ``p/gone``, whose ``StageNotFoundError`` would end the engine."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
        await anyio.wait_all_tasks_blocked()
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b", "p/gone"], None))
        queue.pipeline.stages.remove("p/gone")
        queue.release.set()

    assert [run.stages for run in queue.runs] == [["p/a"], ["p/a", "p/b"]], (
        f"the merged replay kept a stage the pipeline lacks: the runs were {queue.runs}"
    )


@pytest.mark.anyio
async def test_queued_empty_stage_list_stays_every_stage_when_a_request_joins_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run R of ``p/a`` is in progress; a restart Q with ``stages`` ``[]``, which names every
    stage as no list does, cancels it, and a later request of ``p/b`` joins Q in the queue. The
    merge keeps every stage (``Engine._merge_run_requests``), and so does R's request merged into
    it at R's end: the replay runs every stage, not ``p/a`` and ``p/b`` alone."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
        await anyio.wait_all_tasks_blocked()
        await eng._handle_run_requested(_helper_rpc_request(eng, [], None))
        await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], None))
        queue.release.set()

    assert [run.stages for run in queue.runs] == [["p/a"], None], (
        f"the replay of a request for every stage ran fewer: the runs were {queue.runs}"
    )


async def _helper_run_that_starts_a_stage(
    queue: _QueueEngine, **options: object
) -> dict[str, object]:
    """A run of ``queue`` (``_QueueEngine.orchestrate``) that, once it may end, reports that its
    first stage started, as a run whose stage ran does."""
    result = await queue.orchestrate(**options)
    stage = cast("list[str]", options["stages"])[0]
    await queue.eng.emit(
        engine_types.StageStarted(type="stage_started", stage=stage, index=1, total=1)
    )
    return result


def _helper_hold_the_idle_send(
    eng: engine.Engine, monkeypatch: pytest.MonkeyPatch
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first send of an ``idle`` event, which ends a run (``Engine._emit_idle``), until
    the test sets the second event; the first is set when the send is reached."""
    reached, release = anyio.Event(), anyio.Event()
    send_stamped = eng._send_stamped

    async def held(event: engine_types.OutputEvent, run_id: str) -> None:
        if (
            not reached.is_set()
            and event["type"] == "engine_state_changed"
            and event["state"] == engine_types.EngineState.IDLE
        ):
            reached.set()
            await release.wait()
        await send_stamped(event, run_id)

    monkeypatch.setattr(eng, "_send_stamped", held)
    return reached, release


class _HeldCondition(anyio.Condition):
    """An idle condition (``Engine._idle_condition``) whose first entry waits until the test
    sets ``entry_released``; ``entry_reached`` is set when a task first enters it."""

    entry_reached: anyio.Event
    entry_released: anyio.Event

    def __init__(self, entry_reached: anyio.Event, entry_released: anyio.Event) -> None:
        super().__init__()
        self.entry_reached = entry_reached
        self.entry_released = entry_released

    @override
    async def __aenter__(self) -> None:
        self.entry_reached.set()
        await self.entry_released.wait()
        await super().__aenter__()


def _helper_hold_the_idle_condition(
    eng: engine.Engine, monkeypatch: pytest.MonkeyPatch
) -> tuple[anyio.Event, anyio.Event]:
    """Hold the first entry into the condition a run's end notifies (``Engine._idle_condition``)
    until the test sets the second event; the first is set when the entry is reached."""
    reached, release = anyio.Event(), anyio.Event()
    monkeypatch.setattr(eng, "_idle_condition", _HeldCondition(reached, release))
    return reached, release


class _ReloadThatStartsNoRun:
    """A stand-in for ``Engine._handle_code_or_config_changed``: a valid reload that starts no
    re-run (as when the edit leaves none of the session's targets). It records the paths of
    each reload in ``paths``."""

    paths: list[list[str]]

    def __init__(self) -> None:
        self.paths = list[list[str]]()

    async def __call__(self, event: engine_types.CodeOrConfigChanged) -> None:
        self.paths.append(event["paths"])


class _RunEnd(NamedTuple):
    """What the engine showed when a ``run`` C reached it while run A ended: A's id, the id C's
    reply named, the id of each run in the order the runs started, each event the engine
    emitted (``_helper_emitted``), and the paths of each reload that A's end made."""

    run_a: str | None
    run_c: str
    started: list[str | None]
    emitted: list[tuple[object, object, object]]
    reloads: list[list[str]]


async def _helper_run_ends_as_a_run_starts(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[engine.Engine, pytest.MonkeyPatch], tuple[anyio.Event, anyio.Event]],
    reload_pending: set[str] | None,
) -> _RunEnd:
    """Run A of ``p/a`` ends with ``reload_pending`` deferred to its end (None: no reload),
    which A's end replays through ``_ReloadThatStartsNoRun``. While ``hold`` holds A's end, a
    ``run`` C of ``p/b`` that asks for its id reaches the engine, as the input loop takes it.
    Each run reports that its stage started (``_helper_run_that_starts_a_stage``). Returns what
    the engine showed once C has ended."""
    reloads = _ReloadThatStartsNoRun()
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            monkeypatch.setattr(
                eng,
                "_orchestrate_execution",
                functools.partial(_helper_run_that_starts_a_stage, queue),
            )
            monkeypatch.setattr(eng, "_handle_code_or_config_changed", reloads)
            queue.holds[1] = anyio.Event()
            reached, release = hold(eng, monkeypatch)
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            monkeypatch.setattr(eng, "_reload_pending", reload_pending)
            queue.release.set()
            with anyio.fail_after(serve_test_support.TIMEOUT):
                await reached.wait()
            # C reaches the engine while A's end is held, as the input loop takes it
            async with anyio.create_task_group() as tg:
                tg.start_soon(eng._handle_run_requested, _helper_rpc_request(eng, ["p/b"], send))
                await anyio.wait_all_tasks_blocked()
                release.set()
            await anyio.wait_all_tasks_blocked()
            queue.holds[1].set()
            await anyio.wait_all_tasks_blocked()
            emitted = _helper_emitted(eng)
        run_c = _helper_named_id(answers)
    return _RunEnd(
        run_a=queue.runs[0].run_id,
        run_c=run_c,
        started=[run.run_id for run in queue.runs],
        emitted=emitted,
        reloads=reloads.paths,
    )


# Where the end of run A waits while a ``run`` C reaches the engine
_RUN_END_HOLDS = [
    pytest.param(_helper_hold_the_idle_send, id="idle-send"),
    pytest.param(_helper_hold_the_idle_condition, id="idle-condition"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("hold", _RUN_END_HOLDS)
async def test_run_that_starts_as_a_run_ends_carries_the_id_its_reply_named(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[engine.Engine, pytest.MonkeyPatch], tuple[anyio.Event, anyio.Event]],
) -> None:
    """A ``run`` C that asks for its id reaches the engine while run A ends: while A's ``idle``
    is sent, or while A's end waits to notify the tasks that wait for the engine to be idle.
    A's ``idle`` comes before C's ``active``, with A's id. C runs under the id its reply named,
    which its run-history record takes (``Engine._orchestrate_execution``), and its stage event
    and its ``idle`` carry that id, with no ``engine_state_changed`` event between C's
    ``active`` and its ``idle``."""
    end = await _helper_run_ends_as_a_run_starts(monkeypatch, hold, None)

    assert end.reloads == [], f"A's end reloaded {end.reloads} with no reload deferred to it"
    assert end.emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_a),
        ("stage_started", None, end.run_a),
        ("engine_state_changed", engine_types.EngineState.IDLE, end.run_a),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_c),
        ("stage_started", None, end.run_c),
        ("engine_state_changed", engine_types.EngineState.IDLE, end.run_c),
    ], f"A is {end.run_a}, C's reply named {end.run_c}; the engine emitted {end.emitted}"
    assert end.started == [end.run_a, end.run_c], (
        f"C's reply named {end.run_c}, but the runs started under {end.started}"
    )


@pytest.mark.anyio
@pytest.mark.parametrize("hold", _RUN_END_HOLDS)
async def test_run_that_starts_as_a_run_ends_after_a_reload_that_starts_no_run_carries_its_id(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[engine.Engine, pytest.MonkeyPatch], tuple[anyio.Event, anyio.Event]],
) -> None:
    """As in the test above, but a reload of pipeline.py was deferred to A's end, and A's end
    replays it first: a valid reload that starts no re-run (as when the edit leaves none of the
    session's targets). A's ``idle``, which comes after a replay, carries no id, and it still
    comes before C's ``active``; C runs under the id its reply named, and its stage event and
    its ``idle`` carry that id."""
    end = await _helper_run_ends_as_a_run_starts(monkeypatch, hold, {"pipeline.py"})

    assert end.reloads == [["pipeline.py"]], f"A's end reloaded {end.reloads}"
    assert end.emitted == [
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_a),
        ("stage_started", None, end.run_a),
        ("engine_state_changed", engine_types.EngineState.IDLE, ""),
        ("engine_state_changed", engine_types.EngineState.ACTIVE, end.run_c),
        ("stage_started", None, end.run_c),
        ("engine_state_changed", engine_types.EngineState.IDLE, end.run_c),
    ], f"A is {end.run_a}, C's reply named {end.run_c}; the engine emitted {end.emitted}"
    assert end.started == [end.run_a, end.run_c], (
        f"C's reply named {end.run_c}, but the runs started under {end.started}"
    )


# =============================================================================
# `set_on_error` and the requests that wait
# =============================================================================


async def _helper_set_on_error(eng: engine.Engine, mode: types.OnError) -> None:
    """Send ``set_on_error`` with ``mode`` to a server of ``eng``, as the TUI does; the server
    must accept it."""
    source = agent_rpc.AgentRpcSource(
        socket_path=pathlib.Path("unused.sock"), handler=agent_rpc.AgentRpcHandler(engine=eng)
    )
    send, receive = anyio.create_memory_object_stream[engine_types.InputEvent](1)
    async with send, receive:
        reply = await source._handle_request(
            {"jsonrpc": "2.0", "method": "set_on_error", "params": {"mode": mode.value}, "id": 1},
            send,
        )
    assert reply == {"jsonrpc": "2.0", "result": True, "id": 1}, f"set_on_error got {reply}"


@pytest.mark.anyio
async def test_set_on_error_reaches_a_queued_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """``set_on_error`` with ``keep_going`` while a restart is queued under Q: the restart runs
    with ``keep_going``, under Q."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            # An explicit cancel keeps the cancelled run's request out: the restart replays alone
            await eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            queue.release.set()
        received = _helper_answers(answers)

    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (["p/a"], types.OnError.FAIL),
        (["p/b"], types.OnError.KEEP_GOING),
    ], f"the queued restart did not take the new mode: {queue.runs}"
    assert received == [{"run_id": queue.runs[1].run_id, "error": None, "removed_stages": None}], (
        f"the restart ran under another id than its reply's: {received}"
    )


async def _helper_held_by_a_cancel(queue: _QueueEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``--no-commit`` request cancels the running run, whose request waits apart to replay
    first, alone, as their options differ; ``set_on_error`` comes while it waits."""
    eng = queue.eng
    await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
    await anyio.wait_all_tasks_blocked()
    other_options = eng.session_request(["p/b"], force=False, reason="library")
    other_options["no_commit"] = True
    await eng._handle_run_requested(other_options)
    await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
    queue.release.set()


async def _helper_held_by_a_missing_input(
    queue: _QueueEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run stopped on a missing input holds its request; ``set_on_error`` comes while it
    waits, then the input arrives and the engine runs the request it holds."""
    eng = queue.eng
    monkeypatch.setattr(
        eng,
        "_missing_dependency_run",
        engine._MissingDependencyRun(
            request=_helper_rpc_request(eng, ["p/a"], None),
            input_paths=frozenset({_MISSING_INPUT}),
            resolved_input_paths=frozenset({_MISSING_INPUT}),
        ),
    )
    monkeypatch.setattr(eng, "_pipeline_error", serve_test_support.PIPELINE_ERROR)
    await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
    queue.release.set()
    held = eng._missing_dependency_run
    assert held is not None, "set_on_error dropped the request the missing input holds"
    await eng._handle_run_requested(held.request, recover_missing=True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("hold", "runs"),
    [
        pytest.param(
            _helper_held_by_a_cancel,
            [
                (["p/a"], types.OnError.FAIL),
                (["p/a"], types.OnError.KEEP_GOING),
                (["p/b"], types.OnError.KEEP_GOING),
            ],
            id="replay",
        ),
        pytest.param(
            _helper_held_by_a_missing_input,
            [(["p/a"], types.OnError.KEEP_GOING)],
            id="missing-input",
        ),
    ],
)
async def test_set_on_error_reaches_a_held_request(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[_QueueEngine, pytest.MonkeyPatch], Awaitable[None]],
    runs: list[tuple[list[str], types.OnError]],
) -> None:
    """``set_on_error`` with ``keep_going`` while a cancel or a missing input holds a request
    back: the request runs with ``keep_going`` when it starts."""
    async with _helper_queue_engine(monkeypatch) as queue:
        await hold(queue, monkeypatch)

    assert [(run.stages, run.on_error) for run in queue.runs] == runs, (
        f"the held request did not take the new mode: {queue.runs}"
    )


@pytest.mark.anyio
async def test_set_on_error_merges_no_two_waiting_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two requests wait under Q1 (mode ``fail``) and Q2 (mode ``keep_going``); ``set_on_error``
    with ``keep_going`` gives both its mode, and they stay two runs under Q1 and Q2 although
    their options are now equal. A request made later joins the first, Q1."""
    first_send, first_answers = _helper_reply_stream()
    second_send, second_answers = _helper_reply_stream()
    third_send, third_answers = _helper_reply_stream()
    async with first_send, first_answers, second_send, second_answers, third_send, third_answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], first_send))
            keep_going = _helper_rpc_request(eng, ["p/c"], second_send)
            keep_going["on_error"] = types.OnError.KEEP_GOING
            await eng._handle_run_requested(keep_going)
            # An explicit cancel keeps the cancelled run's request out of both replays
            await eng._handle_input_event(engine_types.CancelRequested(type="cancel_requested"))
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/d"], third_send))
            queue.release.set()
        received = [
            _helper_answers(answers) for answers in (first_answers, second_answers, third_answers)
        ]

    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (["p/a"], types.OnError.FAIL),
        (["p/b", "p/d"], types.OnError.KEEP_GOING),
        (["p/c"], types.OnError.KEEP_GOING),
    ], f"the waiting requests merged or kept their modes: {queue.runs}"
    first, second = (run.run_id for run in queue.runs[1:])
    assert received == [
        [{"run_id": first, "error": None, "removed_stages": None}],
        [{"run_id": second, "error": None, "removed_stages": None}],
        [{"run_id": first, "error": None, "removed_stages": None}],
    ], f"the replies named {received}; the runs were {queue.runs}"
    assert first != second, "the two waiting requests ran under one id"


@pytest.mark.anyio
async def test_set_on_error_during_a_run_reaches_its_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``set_on_error`` with ``keep_going`` during a run, then a restart cancels that run: the
    run kept ``fail``; one run under the restart's id, with ``keep_going``, runs its stages and
    the cancelled run's."""
    send, answers = _helper_reply_stream()
    async with send, answers:
        async with _helper_queue_engine(monkeypatch) as queue:
            eng = queue.eng
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/a"], None))
            await anyio.wait_all_tasks_blocked()
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            await eng._handle_run_requested(_helper_rpc_request(eng, ["p/b"], send))
            queue.release.set()
        received = _helper_answers(answers)

    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (["p/a"], types.OnError.FAIL),
        (["p/a", "p/b"], types.OnError.KEEP_GOING),
    ], f"the restart did not take the new mode, or the running run changed: {queue.runs}"
    assert received == [{"run_id": queue.runs[1].run_id, "error": None, "removed_stages": None}], (
        f"the restart ran under another id than its reply's: {received}"
    )


@pytest.mark.anyio
async def test_set_on_error_reaches_a_run_request_still_in_the_input_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An RPC ``run`` sent into the engine's input stream before a ``set_on_error`` with
    ``keep_going`` is accepted, and taken by the engine after that reply, runs with
    ``keep_going``. A one-shot run's request (``OneShotSource``), made with its own mode
    ``fail`` and taken after the same reply, keeps ``fail``."""
    async with _helper_queue_engine(monkeypatch) as queue:
        eng = queue.eng
        source = agent_rpc.AgentRpcSource(
            socket_path=pathlib.Path("unused.sock"), handler=agent_rpc.AgentRpcHandler(engine=eng)
        )
        send, input_stream = anyio.create_memory_object_stream[engine_types.InputEvent](
            serve_test_support.ENGINE_QUEUE
        )
        async with send, input_stream:
            reply = await source._handle_request({"jsonrpc": "2.0", "method": "run", "id": 1}, send)
            one_shot = sources.OneShotSource(
                stages=["p/b"], force=False, reason="cli", on_error=types.OnError.FAIL
            )
            await one_shot.run(send)
            await _helper_set_on_error(eng, types.OnError.KEEP_GOING)
            queue.release.set()
            # The engine takes each request after the reply, as its input loop does; each run
            # ends before it takes the next
            for _ in range(2):
                await eng._handle_input_event(input_stream.receive_nowait())
                await anyio.wait_all_tasks_blocked()

    assert reply == {"jsonrpc": "2.0", "result": "accepted", "id": 1}, f"run got {reply}"
    assert [(run.stages, run.on_error) for run in queue.runs] == [
        (None, types.OnError.KEEP_GOING),
        (["p/b"], types.OnError.FAIL),
    ], f"the requests in the input stream ran with {queue.runs}"
