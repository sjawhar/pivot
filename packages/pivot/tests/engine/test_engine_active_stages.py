"""``Engine.active_stages``: the stages of the run in progress that the RPC ``status`` lists.

Each test drives the engine's record of its run through the methods the engine itself calls
when a run builds its schedule (``_initialize_orchestration``), adds a template's instances
(``Scheduler.extend``), sets a stage's state (``_set_stage_state``) and emits a stage's result
(``_handle_stage_completion``, ``_emit_terminal_stage``, ``_apply_fail_fast``,
``_finalize_cancelled_stages``), with no worker. A run starts and ends as
``Engine._handle_run_requested`` and ``Engine._run_execution_task`` set it: the engine's state
and its run id.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import networkx as nx
import pytest

from pivot import compose, run_history, types
from pivot.engine import engine, sources
from pivot.engine import graph as engine_graph
from pivot.engine import types as engine_types
from pivot.executor import core as executor_core

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable

_State = engine_types.StageExecutionState

# What ``Engine.active_stages`` lists: (running, pending)
_Listed = tuple[list[str], list[str]]

# A run's results so far, as ``Engine._orchestrate_execution`` keeps them
_Results = dict[str, executor_core.ExecutionSummary]

# The stage whose state ``test_active_stages_sort_each_state`` sets: a stage of the schedule, or
# an instance that template ``_SUBJECT_TEMPLATE`` adds (``Pipeline.map``)
_SUBJECT = "p/s@a"
_SUBJECT_TEMPLATE = "p/s"


@compose.stage
def _helper_make() -> str:
    return "made"


@compose.stage
def _helper_read(raw: str) -> str:
    return raw


@compose.stage(resources={"gpu": 2})
def _helper_two_gpus() -> str:
    return "two gpus"


def _helper_graph(edges: list[tuple[str, str]], *names: str) -> nx.DiGraph[str]:
    """A run's graph of ``names`` and of the stages of ``edges``, where the second stage of each
    pair reads an output of the first."""
    g: nx.DiGraph[str] = nx.DiGraph()
    for name in names:
        g.add_node(engine_graph.stage_node(name), type=engine_types.NodeType.STAGE)
    for upstream, downstream in edges:
        for name in (upstream, downstream):
            g.add_node(engine_graph.stage_node(name), type=engine_types.NodeType.STAGE)
        output = f"artifact:{upstream}__{downstream}"
        g.add_node(output, type=engine_types.NodeType.ARTIFACT)
        g.add_edge(engine_graph.stage_node(upstream), output)
        g.add_edge(output, engine_graph.stage_node(downstream))
    return g


def _helper_start_run(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> str:
    """Start a run as ``Engine._handle_run_requested`` does, before the run builds its schedule:
    the engine is active under a new run id, which this returns."""
    run_id = run_history.generate_run_id()
    monkeypatch.setattr(eng, "_current_run_id", run_id)
    monkeypatch.setattr(eng, "_state", engine_types.EngineState.ACTIVE)
    return run_id


def _helper_end_run(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """End the run in progress as ``Engine._run_execution_task`` does when nothing waits: the
    engine is idle, with no run id."""
    monkeypatch.setattr(eng, "_state", engine_types.EngineState.IDLE)
    monkeypatch.setattr(eng, "_current_run_id", None)


def _helper_no_idle(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """Go from a run to the next with no ``idle`` between, as a cancelled run and its replay
    do (``Engine._run_execution_task`` starts the replay before it reports idle)."""


async def _helper_schedule(
    eng: engine.Engine,
    monkeypatch: pytest.MonkeyPatch,
    order: list[str],
    graph: nx.DiGraph[str] | None = None,
    *,
    templates: list[str] | None = None,
    max_workers: int = 2,
) -> None:
    """Build the run's schedule of ``order`` over ``graph``, ``templates`` among them, as
    ``Engine._orchestrate_execution`` does once it has checked the run."""
    monkeypatch.setattr(eng, "_graph", graph)
    await eng._initialize_orchestration(order, max_workers, templates=templates or [])


async def _helper_previous_run(eng: engine.Engine, monkeypatch: pytest.MonkeyPatch) -> _Listed:
    """A run of old/a and old/b, with one worker, in which old/a runs and old/b is ready;
    returns what ``active_stages`` lists during it. The scheduler keeps both states after the
    run ends."""
    _helper_start_run(eng, monkeypatch)
    await _helper_schedule(eng, monkeypatch, ["old/a", "old/b"], max_workers=1)
    await _helper_run_stage(eng, "old/a")
    return eng.active_stages()


async def _helper_run_stage(eng: engine.Engine, stage: str) -> None:
    """Start ``stage`` as ``Engine._start_ready_stages`` does once its check finds it must run."""
    eng._scheduler.acquire_resources(stage)
    await eng._set_stage_state(stage, _State.PREPARING)
    await eng._set_stage_state(stage, _State.RUNNING)


async def _helper_finish_stage(
    eng: engine.Engine, stage: str, status: types.CompletionType, results: _Results
) -> None:
    """``stage``'s worker returns with ``status``, and the run records it, as the run's loop
    does."""
    result = types.StageResult(status=status, reason="", input_hash=None, output_lines=[])
    await eng._handle_stage_completion(stage, result, 0.0)
    results[stage] = executor_core.ExecutionSummary(status=status, reason="", input_hash=None)


# =============================================================================
# No run, or a run that has not built its schedule
# =============================================================================


@pytest.mark.anyio
async def test_active_stages_are_empty_while_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before the first run, and after a run ends, ``active_stages`` lists nothing, though the
    scheduler keeps the states of the run that ended."""
    async with engine.Engine() as eng:
        before = eng.active_stages()
        during = await _helper_previous_run(eng, monkeypatch)
        _helper_end_run(eng, monkeypatch)
        after = eng.active_stages()

    assert before == ([], []), f"before the first run: {before}"
    assert during == (["old/a"], ["old/b"]), f"during the run: {during}"
    assert after == ([], []), f"after the run ended: {after}"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "between",
    [
        pytest.param(_helper_end_run, id="after-idle"),
        pytest.param(_helper_no_idle, id="replay-after-a-cancel"),
    ],
)
async def test_active_stages_ignore_the_previous_run_before_the_schedule(
    monkeypatch: pytest.MonkeyPatch,
    between: Callable[[engine.Engine, pytest.MonkeyPatch], None],
) -> None:
    """A run that has started but has not built its schedule lists nothing, not the stages of
    the run before it, which the scheduler still holds; once it builds its schedule, it lists
    its own."""
    async with engine.Engine() as eng:
        previous = await _helper_previous_run(eng, monkeypatch)
        between(eng, monkeypatch)
        _helper_start_run(eng, monkeypatch)
        unscheduled = eng.active_stages()
        await _helper_schedule(eng, monkeypatch, ["new/c"])
        scheduled = eng.active_stages()

    assert previous == (["old/a"], ["old/b"]), f"during the previous run: {previous}"
    assert unscheduled == ([], []), f"before the run's schedule: {unscheduled}"
    assert scheduled == ([], ["new/c"]), f"after the run's schedule: {scheduled}"


class _EarlyReturn(NamedTuple):
    """A run that returns before it builds its schedule. ``project`` writes the project at the
    root it is given and returns its pipeline. ``session`` readies the engine as the session
    the run belongs to does. The run runs ``stages`` with ``on_error``, in an engine that runs
    across all pipelines when ``all_pipelines`` is set."""

    project: Callable[[pathlib.Path], compose.Pipeline]
    session: Callable[[engine.Engine, pathlib.Path, pytest.MonkeyPatch], None]
    stages: list[str] | None
    on_error: types.OnError
    all_pipelines: bool


def _helper_moved_state_dir(root: pathlib.Path) -> compose.Pipeline:
    """A pipeline whose project's ``core.state_dir`` moved after the pipeline loaded."""
    with compose.Pipeline("early", root=root) as pipeline:
        _helper_make()
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: moved\n")
    return pipeline


def _helper_missing_input(root: pathlib.Path) -> compose.Pipeline:
    """A pipeline whose stage early/_helper_read reads an input that does not exist, beside
    early/_helper_make, which reads nothing."""
    with compose.Pipeline("early", root=root) as pipeline:
        _helper_read(pipeline.input("raw.txt", path="data/raw/raw.txt", t=str))
        _helper_make()
    return pipeline


def _helper_no_stage(root: pathlib.Path) -> compose.Pipeline:
    """A pipeline with no stage."""
    with compose.Pipeline("early", root=root) as pipeline:
        pass
    return pipeline


def _helper_too_many_gpus(root: pathlib.Path) -> compose.Pipeline:
    """A pipeline whose one stage asks for 2 units of resource ``gpu``, whose capacity is 1."""
    with compose.Pipeline("early", root=root) as pipeline:
        _helper_two_gpus()
    return pipeline


def _helper_bad_params(root: pathlib.Path) -> compose.Pipeline:
    """A pipeline whose project's ``params.yaml`` holds a list, not a mapping."""
    with compose.Pipeline("early", root=root) as pipeline:
        _helper_make()
    (root / "params.yaml").write_text("- not a mapping\n")
    return pipeline


def _helper_one_shot(
    eng: engine.Engine, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-shot run's session: the engine watches nothing."""


def _helper_watching(
    eng: engine.Engine, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A watch session's engine: it watches the project."""
    eng.add_source(sources.FilesystemSource(watch_paths=[root]))


def _helper_watching_a_held_run(
    eng: engine.Engine, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A watch session whose earlier run a missing input stopped: the engine holds that run's
    request until the input arrives."""
    _helper_watching(eng, root, monkeypatch)
    missing = root / "data" / "raw" / "raw.txt"
    monkeypatch.setattr(
        eng,
        "_missing_dependency_run",
        engine._MissingDependencyRun(
            request=eng.session_request(None, force=False, reason="watch"),
            input_paths=frozenset({missing}),
            resolved_input_paths=frozenset({missing}),
        ),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    [
        # A refused state directory, source or cache overlap
        pytest.param(
            _EarlyReturn(
                _helper_moved_state_dir, _helper_watching, None, types.OnError.FAIL, False
            ),
            id="refused-state-dir",
        ),
        pytest.param(
            _EarlyReturn(_helper_missing_input, _helper_watching, None, types.OnError.FAIL, False),
            id="missing-input",
        ),
        pytest.param(
            _EarlyReturn(
                _helper_missing_input,
                _helper_watching_a_held_run,
                ["early/_helper_read"],
                types.OnError.KEEP_GOING,
                True,
            ),
            id="keep-going-recovery-leaves-no-stage",
        ),
        pytest.param(
            _EarlyReturn(
                _helper_missing_input,
                _helper_one_shot,
                ["early/_helper_read"],
                types.OnError.KEEP_GOING,
                True,
            ),
            id="every-target-left-out",
        ),
        pytest.param(
            _EarlyReturn(_helper_no_stage, _helper_one_shot, None, types.OnError.FAIL, False),
            id="empty-execution-order",
        ),
        pytest.param(
            _EarlyReturn(_helper_too_many_gpus, _helper_watching, None, types.OnError.FAIL, False),
            id="validation-error",
        ),
        pytest.param(
            _EarlyReturn(_helper_bad_params, _helper_watching, None, types.OnError.FAIL, False),
            id="params-error",
        ),
    ],
)
async def test_active_stages_are_empty_when_a_run_ends_before_its_schedule(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _EarlyReturn
) -> None:
    """A run that returns before it builds its schedule (each ``return {}`` of
    ``Engine._orchestrate_execution`` before ``_initialize_orchestration``) leaves the
    scheduler with the states of the run before it. While the engine is still active under the
    run that returned, ``active_stages`` lists none of them."""
    root = set_project_root
    pipeline = case.project(root)
    async with engine.Engine(pipeline=pipeline, all_pipelines=case.all_pipelines) as eng:
        case.session(eng, root, monkeypatch)
        previous = await _helper_previous_run(eng, monkeypatch)
        _helper_start_run(eng, monkeypatch)
        monkeypatch.setattr(
            eng, "_running_request", eng.session_request(case.stages, force=False, reason="test")
        )
        results = await eng._orchestrate_execution(
            stages=case.stages,
            force=False,
            single_stage=False,
            parallel=True,
            max_workers=1,
            resource_capacity={},
            no_commit=True,
            on_error=case.on_error,
            cache_dir=root / ".pivot" / "cache",
        )
        after = eng.active_stages()
        state = eng.state

    assert previous == (["old/a"], ["old/b"]), f"during the previous run: {previous}"
    assert results == {}, f"the run did not return before its schedule: {results}"
    assert state == engine_types.EngineState.ACTIVE, "the engine left the run that returned"
    assert after == ([], []), f"after the run returned before its schedule: {after}"


# =============================================================================
# A run whose schedule is built
# =============================================================================


async def _helper_place_stage(
    eng: engine.Engine, monkeypatch: pytest.MonkeyPatch, run_id: str
) -> None:
    """``_SUBJECT`` is a stage of the run's schedule."""
    await _helper_schedule(eng, monkeypatch, [_SUBJECT])


async def _helper_place_instance(
    eng: engine.Engine, monkeypatch: pytest.MonkeyPatch, run_id: str
) -> None:
    """``_SUBJECT`` is an instance that template ``_SUBJECT_TEMPLATE`` added as it expanded,
    before it completed."""
    graph = _helper_graph([], _SUBJECT_TEMPLATE, _SUBJECT)
    await _helper_schedule(
        eng, monkeypatch, [_SUBJECT_TEMPLATE], graph, templates=[_SUBJECT_TEMPLATE]
    )
    await eng._set_stage_state(_SUBJECT_TEMPLATE, _State.PREPARING)
    eng._scheduler.extend([_SUBJECT], graph, stage_resources={_SUBJECT: {"cpu": 1}})
    await eng._complete_template(_SUBJECT_TEMPLATE, failed=False, results={}, run_id=run_id)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "place",
    [
        pytest.param(_helper_place_stage, id="stage"),
        pytest.param(_helper_place_instance, id="instance"),
    ],
)
@pytest.mark.parametrize(
    ("state", "listed"),
    [
        pytest.param(_State.PENDING, (list[str](), [_SUBJECT]), id="pending"),
        pytest.param(_State.BLOCKED, (list[str](), [_SUBJECT]), id="blocked"),
        pytest.param(_State.READY, (list[str](), [_SUBJECT]), id="ready"),
        pytest.param(_State.PREPARING, ([_SUBJECT], list[str]()), id="preparing"),
        pytest.param(_State.WAITING_ON_LOCK, ([_SUBJECT], list[str]()), id="waiting-on-lock"),
        pytest.param(_State.RUNNING, ([_SUBJECT], list[str]()), id="running"),
        pytest.param(_State.COMPLETED, (list[str](), list[str]()), id="completed"),
    ],
)
async def test_active_stages_sort_each_state(
    monkeypatch: pytest.MonkeyPatch,
    place: Callable[[engine.Engine, pytest.MonkeyPatch, str], Awaitable[None]],
    state: engine_types.StageExecutionState,
    listed: _Listed,
) -> None:
    """A stage of the run, or an instance a template of it added, with no result yet: one that
    prepares, waits on an artifact lock or runs is running; one that is pending, blocked or
    ready is pending; a completed one is in neither list."""
    async with engine.Engine() as eng:
        run_id = _helper_start_run(eng, monkeypatch)
        await place(eng, monkeypatch, run_id)
        await eng._set_stage_state(_SUBJECT, state)
        active = eng.active_stages()

    assert active == listed, f"{_SUBJECT} in state {state.name}: {active}"


async def _helper_fail_fast(eng: engine.Engine, results: _Results, run_id: str) -> None:
    """The run stops at its first failure (``OnError.FAIL``): it blocks every stage it has not
    started, each with its result."""
    await eng._apply_fail_fast(results, run_id)


async def _helper_block_at_the_end(eng: engine.Engine, results: _Results, run_id: str) -> None:
    """The run keeps going (``OnError.KEEP_GOING``): at the end of its loop it gives p/b, which
    p/a's failure blocked, its result."""
    await eng._emit_terminal_stage(
        "p/b", types.StageStatus.BLOCKED, "upstream 'p/a' failed", results, run_id=run_id
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("finish", "after"),
    [
        pytest.param(_helper_fail_fast, (["p/c"], list[str]()), id="fail"),
        pytest.param(_helper_block_at_the_end, (["p/c"], ["p/d"]), id="keep-going"),
    ],
)
async def test_active_stages_leave_out_a_blocked_stage_once_it_has_its_result(
    monkeypatch: pytest.MonkeyPatch,
    finish: Callable[[engine.Engine, _Results, str], Awaitable[None]],
    after: _Listed,
) -> None:
    """p/b reads p/a's output; p/c runs and p/d is ready. p/a fails, so p/b is blocked, and it
    is pending until it has its blocked result. The scheduler keeps it in state ``BLOCKED``
    after that result, and ``active_stages`` lists it no more. A run that stops at its first
    failure blocks p/d with its result too; one that keeps going leaves p/d ready."""
    results = _Results()
    async with engine.Engine() as eng:
        run_id = _helper_start_run(eng, monkeypatch)
        graph = _helper_graph([("p/a", "p/b")], "p/c", "p/d")
        await _helper_schedule(eng, monkeypatch, ["p/a", "p/b", "p/c", "p/d"], graph, max_workers=3)
        await _helper_run_stage(eng, "p/a")
        await _helper_run_stage(eng, "p/c")
        await _helper_finish_stage(eng, "p/a", types.StageStatus.FAILED, results)
        blocked = eng.active_stages()
        await finish(eng, results, run_id)
        finished = eng.active_stages()

    assert blocked == (["p/c"], ["p/b", "p/d"]), f"before p/b has its result: {blocked}"
    assert finished == after, f"after p/b has its result: {finished}"


@pytest.mark.anyio
async def test_active_stages_never_list_a_template(monkeypatch: pytest.MonkeyPatch) -> None:
    """Template p/cut (``Pipeline.map``) waits for its producer p/plan, prepares, adds its
    instances and completes; it is in neither list at any point, and each instance is listed by
    its state. The engine holds no ``_map_run`` here, as after the run clears it before its
    end, so ``active_stages`` knows the template from the run's own record."""
    results = _Results()
    seen = list[tuple[str, _Listed]]()
    async with engine.Engine() as eng:
        run_id = _helper_start_run(eng, monkeypatch)
        graph = _helper_graph([("p/plan", "p/cut"), ("p/plan", "p/cut@a"), ("p/plan", "p/cut@b")])
        await _helper_schedule(eng, monkeypatch, ["p/plan", "p/cut"], graph, templates=["p/cut"])
        seen.append(("scheduled", eng.active_stages()))
        await _helper_run_stage(eng, "p/plan")
        seen.append(("producer runs", eng.active_stages()))
        await _helper_finish_stage(eng, "p/plan", types.StageStatus.RAN, results)
        seen.append(("template ready", eng.active_stages()))
        await eng._set_stage_state("p/cut", _State.PREPARING)
        seen.append(("template expands", eng.active_stages()))
        eng._scheduler.extend(
            ["p/cut@a", "p/cut@b"],
            graph,
            stage_resources={"p/cut@a": {"cpu": 1}, "p/cut@b": {"cpu": 1}},
        )
        seen.append(("instances added", eng.active_stages()))
        await eng._complete_template("p/cut", failed=False, results=results, run_id=run_id)
        seen.append(("template completed", eng.active_stages()))
        await _helper_run_stage(eng, "p/cut@a")
        seen.append(("instance runs", eng.active_stages()))

    assert seen == [
        ("scheduled", ([], ["p/plan"])),
        ("producer runs", (["p/plan"], [])),
        ("template ready", ([], [])),
        ("template expands", ([], [])),
        ("instances added", ([], ["p/cut@a", "p/cut@b"])),
        ("template completed", ([], ["p/cut@a", "p/cut@b"])),
        ("instance runs", (["p/cut@a"], ["p/cut@b"])),
    ], f"a template was listed, or an instance was not: {seen}"


@pytest.mark.anyio
async def test_active_stages_during_a_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one worker, p/s runs and p/r is ready. After a cancel, p/s is running until it has
    its result, and p/r, which the cancel keeps from starting, is pending until the run marks
    it cancelled."""
    results = _Results()
    seen = list[tuple[str, _Listed]]()
    async with engine.Engine() as eng:
        run_id = _helper_start_run(eng, monkeypatch)
        await _helper_schedule(eng, monkeypatch, ["p/s", "p/r"], max_workers=1)
        await _helper_run_stage(eng, "p/s")
        seen.append(("running", eng.active_stages()))
        monkeypatch.setattr(eng, "_run_state", engine._RunState.RUNNING)
        await eng._handle_cancel_requested()
        seen.append(("cancelled", eng.active_stages()))
        await _helper_finish_stage(eng, "p/s", types.StageStatus.RAN, results)
        seen.append(("running stage ended", eng.active_stages()))
        await eng._finalize_cancelled_stages(results, run_id)
        seen.append(("ready stage cancelled", eng.active_stages()))

    assert seen == [
        ("running", (["p/s"], ["p/r"])),
        ("cancelled", (["p/s"], ["p/r"])),
        ("running stage ended", ([], ["p/r"])),
        ("ready stage cancelled", ([], [])),
    ], f"the cancelled run listed {seen}"
