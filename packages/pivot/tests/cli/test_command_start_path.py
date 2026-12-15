from __future__ import annotations

import ast
import builtins
import collections.abc
import enum
import functools
import inspect
import os
import pathlib
import sys
import textwrap
import types
from typing import TYPE_CHECKING, NamedTuple, cast

import click
import pytest
import yaml

import pivot
from conftest import isolated_pivot_dir
from pivot import cli, compose, exceptions, project
from pivot.cli import _run_common, repro, run
from pivot.cli import helpers as cli_helpers
from pivot.engine import agent_rpc, start

if TYPE_CHECKING:
    from click.testing import CliRunner, Result


@compose.stage
def upstream(input_file: str) -> str:
    return input_file


@compose.stage
def downstream(upstream_output: str) -> str:
    return upstream_output


def _register_chain(pipeline: compose.Pipeline) -> None:
    raw = pipeline.root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "input.txt").write_text("data")
    with pipeline:
        downstream(upstream(pipeline.input("input.txt", t=str)))


def _register_nothing(pipeline: compose.Pipeline) -> None:
    with pipeline:
        pass


_CHAIN_PIPELINE = """\
from pivot.compose import Pipeline, stage


@stage
def upstream(input_file: str) -> str:
    return input_file


@stage
def downstream(upstream_output: str) -> str:
    return upstream_output


with Pipeline("test") as pipeline:
    downstream(upstream(pipeline.input("input.txt")))
"""

_EMPTY_PIPELINE = """\
from pivot.compose import Pipeline

with Pipeline("test") as pipeline:
    pass
"""


def _write_project(root: pathlib.Path, pipeline: str) -> None:
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("data")
    (root / "pipeline.py").write_text(pipeline)


# =============================================================================
# The trace of a command from its entry to the run's start
# =============================================================================


class _Step(NamedTuple):
    """A call that can refuse, and the arguments it was called with."""

    name: str
    arguments: tuple[tuple[str, object], ...]


class _Trace(NamedTuple):
    calls: list[str]
    """Each call into the pivot package, in order, outside the exemptions' own calls."""
    steps: list[tuple[int, _Step]]
    """The first call of each step, with its index in ``calls``."""
    reached: bool
    """The command entered ``start.plan``."""
    refusal: tuple[int, str]
    """How the command ended when it did not reach ``start.plan`` (``_refusal``)."""


class _ReachedStart(BaseException):  # noqa: N818 - a signal that ends the trace, not an error
    """Raised as ``start.plan`` is entered: the trace ends there, before the start reads
    anything, so no stage and no worker runs."""


_PLAN = start.plan.__code__
_PLAN_IGNORED = frozenset({"writes", "on_inputs_met"})


def _layers(command: click.Command) -> list[types.CodeType]:
    """The code of ``command``'s click callback and of each function it wraps, down to the
    command's own function: the command itself, not a step it takes."""
    codes = list[types.CodeType]()
    function = command.callback
    while function is not None:
        codes.append(function.__code__)
        function = getattr(function, "__wrapped__", None)
    return codes


# The click callback of `repro` and of `run` (one wrapper's code), which discovers the pipeline
# before it calls the command's own function
_ENTRIES = frozenset(_layers(command)[0] for command in (repro.repro, run.run))
_FUNCTIONS = frozenset(_layers(command)[-1] for command in (repro.repro, run.run))
_COMMAND_LAYERS = frozenset(code for command in (repro.repro, run.run) for code in _layers(command))
# The exemptions: the before_run hook, the run's interactive display, and the run's own output,
# whose failure is a failed write
_EXEMPT = frozenset(
    {
        _run_common.planned_run.__code__,
        _run_common.validate_tui_log.__code__,
        inspect.unwrap(agent_rpc.claim_socket).__code__,
        cli_helpers.emit_jsonl.__code__,
    }
)
_REFUSALS = (
    exceptions.PivotError,
    click.ClickException,
    OSError,
    SystemExit,
    click.exceptions.Exit,
)


def _resolve(expression: ast.expr, namespace: collections.abc.Mapping[str, object]) -> object:
    """The object a dotted name in ``namespace`` (then the builtins) names; None for any other
    expression or a name it lacks."""
    parts = list[str]()
    while isinstance(expression, ast.Attribute):
        parts.append(expression.attr)
        expression = expression.value
    if not isinstance(expression, ast.Name):
        return None
    found = namespace.get(expression.id, getattr(builtins, expression.id, None))
    for part in reversed(parts):
        found = getattr(found, part, None)
    return found


def _own_nodes(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    """Every node of ``function``'s body outside the functions, lambdas and classes it defines,
    which run as calls of their own."""
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
    nodes = list[ast.AST]()
    pending: list[ast.AST] = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, nested):
            continue
        nodes.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return nodes


def _function_tree(code: types.CodeType) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if code.co_name.startswith("<"):
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(code)))
    except (OSError, TypeError, SyntaxError):
        return None
    function = tree.body[0] if tree.body else None
    return function if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) else None


@functools.cache
def _refuses(code: types.CodeType, module: str) -> bool:
    """Whether the function of ``code`` raises a refusal in its own body: an exception whose
    class, named in its module, is a ``_REFUSALS`` class other than a usage error, or one the
    source names no class for (a refusal made or caught elsewhere)."""
    function = _function_tree(code)
    if function is None:
        return False
    namespace = vars(sys.modules[module])
    for node in _own_nodes(function):
        if not isinstance(node, ast.Raise) or node.exc is None:
            continue
        raised = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        cls = _resolve(raised, namespace)
        if not (isinstance(cls, type) and issubclass(cls, BaseException)):
            return True
        if issubclass(cls, _REFUSALS) and not issubclass(cls, click.UsageError):
            return True
    return False


@functools.cache
def _start_steps() -> frozenset[types.CodeType]:
    """The code of each function ``start.plan`` calls by name, read from ``start.py``."""
    function = _function_tree(_PLAN)
    assert function is not None
    namespace = vars(start)
    codes = set[types.CodeType]()
    for node in _own_nodes(function):
        if isinstance(node, ast.Call):
            called = _resolve(node.func, namespace)
            if isinstance(called, types.FunctionType):
                codes.add(called.__code__)
    return frozenset(codes)


@functools.cache
def _classify(code: types.CodeType, module: str) -> tuple[str, bool]:
    """The name of the function of ``code``, and whether a call of it is a step that can
    refuse: a function ``start.plan`` calls by name, or one that raises a refusal itself
    (``_refuses``); never one of the command's own layers or an exemption."""
    step = code not in _COMMAND_LAYERS and code not in _EXEMPT
    return f"{module}.{code.co_qualname}", step and (
        code in _start_steps() or _refuses(code, module)
    )


_NO_NAMES = frozenset[str]()


def _value(value: object, depth: int = 0) -> object:
    """``value`` as a step's argument compares across two commands: data by value, a function or
    class by its name, any other object by its class."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}.{value.name}"
    if isinstance(value, pathlib.PurePath):
        return str(value)
    if isinstance(value, (types.FunctionType, types.MethodType, types.BuiltinFunctionType, type)):
        return value.__qualname__
    if depth < 4:
        if isinstance(value, collections.abc.Mapping):
            mapping = cast("collections.abc.Mapping[object, object]", value)
            return tuple((_value(k, depth + 1), _value(v, depth + 1)) for k, v in mapping.items())
        if isinstance(value, (list, tuple, set, frozenset)):
            items = [
                _value(item, depth + 1) for item in cast("collections.abc.Iterable[object]", value)
            ]
            return (
                tuple(items)
                if isinstance(value, (list, tuple))
                else tuple(sorted(map(repr, items)))
            )
    return type(value).__qualname__


def _arguments(
    frame: types.FrameType, ignored: frozenset[str] = _NO_NAMES
) -> tuple[tuple[str, object], ...]:
    info = inspect.getargvalues(frame)
    names = [*info.args, *filter(None, (info.varargs, info.keywords))]
    return tuple((name, _value(info.locals[name])) for name in names if name not in ignored)


def _within(frame: types.FrameType, stop: types.FrameType) -> bool:
    """Whether ``frame`` runs inside an exempt call, or for the standard ``logging`` machinery
    (a log record's handlers and formatters), below ``stop`` (the command's entry)."""
    caller = frame.f_back
    while caller is not None and caller is not stop:
        if caller.f_code in _EXEMPT or caller.f_globals.get("__name__") == "logging":
            return True
        caller = caller.f_back
    return False


_PIVOT_SOURCE = str(pathlib.Path(pivot.__file__).parent) + os.sep


def _trace(runner: CliRunner, argv: list[str]) -> _Trace:
    """Run ``pivot`` with ``argv`` in this process, tracing each call into the pivot package
    (``sys.monitoring``'s start of a Python function) to ``start.plan``'s, or to the command's
    end: its steps from the command's entry, its discovery included, and its calls from the
    start of the command's own function, where a prediction can first leave the run's path."""
    monitoring = sys.monitoring
    calls = list[str]()
    steps = list[tuple[int, _Step, types.FrameType]]()
    entry = list[types.FrameType]()
    inside = list[bool]()
    path = set[int]()

    def started(code: types.CodeType, _offset: int) -> object:
        if path or not code.co_filename.startswith(_PIVOT_SOURCE):
            return monitoring.DISABLE
        frame = sys._getframe(1)
        if not entry:
            if code in _ENTRIES:
                entry.append(frame)
            return None
        if code is _PLAN:
            calls.append("pivot.engine.start.plan")
            steps.append(
                (len(calls) - 1, _Step(calls[-1], _arguments(frame, _PLAN_IGNORED)), frame)
            )
            caller = frame.f_back
            while caller is not None:
                path.add(id(caller))
                caller = caller.f_back
            raise _ReachedStart
        if code in _FUNCTIONS:
            inside.append(True)
        name, step = _classify(code, str(frame.f_globals["__name__"]))
        if inside:
            calls.append(name)
        if step and not _within(frame, entry[0]):
            steps.append((len(calls) - 1, _Step(name, _arguments(frame)), frame))
        return None

    # Each command finds its project root as a new process does
    project._project_root_cache = None
    tool = next(tool for tool in range(6) if monitoring.get_tool(tool) is None)
    monitoring.use_tool_id(tool, "command start path")
    monitoring.register_callback(tool, monitoring.events.PY_START, started)
    monitoring.set_events(tool, monitoring.events.PY_START)
    result: Result | None = None
    try:
        result = runner.invoke(cli.cli, argv)
    except _ReachedStart:
        pass
    finally:
        monitoring.set_events(tool, monitoring.events.NO_EVENTS)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)
    reached = "pivot.engine.start.plan" in calls
    first = list[tuple[int, _Step]]()
    seen = set[_Step]()
    for index, step, frame in steps:
        # A call still open at the start is the way to it, not a step taken before it; a step
        # called again with the same arguments decides again what it decided first
        if id(frame) in path or step in seen:
            continue
        seen.add(step)
        first.append((index, step))
    if reached:
        return _Trace(calls, first, reached=True, refusal=(0, ""))
    assert result is not None
    return _Trace(calls, first, reached=False, refusal=_refusal(result))


def _refusal(result: Result) -> tuple[int, str]:
    """The command's exit code, and its stderr from its first ``Error:`` (empty without one)."""
    stderr = result.stderr
    return result.exit_code, stderr[stderr.find("Error:") :] if "Error:" in stderr else ""


def _branch(run_trace: _Trace, predicted: _Trace) -> int:
    """The index of the first call the run and the prediction do not share."""
    shared = 0
    for ran, predicted_call in zip(run_trace.calls, predicted.calls, strict=False):
        if ran != predicted_call:
            break
        shared += 1
    return shared


def _steps(trace: _Trace) -> list[_Step]:
    return [step for _, step in trace.steps]


def _agree(ran: _Trace, predicted: _Trace) -> None:
    """``predicted`` takes ``ran``'s steps, with the same arguments, in the same order, and ends
    as it does; ``ran`` takes no step after it leaves ``predicted``'s path but the start."""
    assert 2 not in (ran.refusal[0], predicted.refusal[0]), "a usage error is out of scope"
    assert _steps(predicted) == _steps(ran), (
        "the prediction's steps differ from its run's",
        [step.name for step in _steps(predicted)],
        [step.name for step in _steps(ran)],
    )
    assert (predicted.reached, predicted.refusal) == (ran.reached, ran.refusal)
    branch = _branch(ran, predicted)
    after_branch = [step.name for index, step in ran.steps if index >= branch]
    assert after_branch in ([], ["pivot.engine.start.plan"]), (
        f"the run leaves its prediction's path at {ran.calls[branch]}, then takes these steps "
        + "before its start",
        after_branch,
    )


# =============================================================================
# Guard: the run and each prediction take the same steps to the start
# =============================================================================

_PREDICTIONS = ("--dry-run", "--explain")
_MODES = [pytest.param((), id="text"), pytest.param(("--json",), id="json")]


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(
    ("command", "pipeline"),
    [
        pytest.param(("repro",), _CHAIN_PIPELINE, id="repro"),
        pytest.param(("repro", "test/downstream"), _CHAIN_PIPELINE, id="repro-targets"),
        pytest.param(("run", "test/downstream"), _CHAIN_PIPELINE, id="run-targets"),
        pytest.param(("repro", "--all", "--keep-going"), _CHAIN_PIPELINE, id="leave-out"),
        pytest.param(
            ("repro", "--all", "--keep-going", "test/downstream"),
            _CHAIN_PIPELINE,
            id="leave-out-targets",
        ),
        pytest.param(("repro",), _EMPTY_PIPELINE, id="repro-no-stage"),
        pytest.param(("repro", "--all", "--keep-going"), _EMPTY_PIPELINE, id="leave-out-no-stage"),
    ],
)
def test_each_prediction_takes_its_runs_steps_to_the_start(
    runner: CliRunner,
    tmp_path: pathlib.Path,
    command: tuple[str, ...],
    pipeline: str,
    mode: tuple[str, ...],
) -> None:
    """`pivot repro` and `pivot run`, in text and JSON mode, untargeted and targeted, and in
    leave-out mode (`--all --keep-going`), take each step that can refuse, with the arguments
    it decides by, in the order and with the outcome that each prediction of them
    (`--dry-run`, `--explain`) takes it, up to the run's start (`engine.start.plan`); and after
    the run leaves its prediction's path, it takes no such step before that start.

    The trace (`_trace`) records each call into the pivot package on the command's thread
    (`sys.setprofile`), from the entry of the command's function to the entry of `start.plan`,
    which ends it before the start reads anything, or to the command's end. A step that can
    refuse is a call of a function that `start.plan` calls by name (read from `start.py`'s
    syntax tree: its checks, wherever they are called), or of a function whose own body raises
    an exception whose class, named in its module, is a `PivotError`, a `click.ClickException`
    other than a `click.UsageError`, an `OSError` or an exit, or whose class the source does
    not name (a refusal made or caught elsewhere). Its arguments are the values it was called
    with: data by value, a function or class by its name, any other object by its class; those
    of `start.plan` all but `writes` (only the run writes) and `on_inputs_met` (a callback).
    A step called again with the same arguments counts at its first call. A call still open
    when `start.plan` is entered (the command, the engine's run) is the way to the start, not
    a step taken before it. Exempt, with every call they make: the `before_run` hook
    (`_run_common.planned_run`), the run's interactive display (`validate_tui_log`,
    `agent_rpc.claim_socket`; the `pivot-tui` import is outside the package) and the run's
    JSONL output (`cli_helpers.emit_jsonl`), whose failure is a failed write. Usage errors
    (exit 2) are excluded by their class.

    The trace does not see a refusal raised in the body of the command or of a call open at
    the start, nor a step on another thread: the outcomes compared here catch the first where
    a case meets it, as the cases with no stage do."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _write_project(root, pipeline)
        # This process keeps what its first discovery loaded: a command run first meets the
        # state each later one meets
        runner.invoke(cli.cli, [*command, *mode, "--dry-run"])
        ran = _trace(runner, [*command, *mode])

        for flag in _PREDICTIONS:
            _agree(ran, _trace(runner, [*command, *mode, flag]))


# =============================================================================
# Refusals the command made outside the start, now made where the run makes them
# =============================================================================


def _close_a_cycle(pipeline: compose.Pipeline) -> None:
    """Make `test/upstream` read `test/downstream`'s output: the stage graph holds a cycle."""
    loop = pipeline.get_stage("test/downstream")["outs"][0]
    pipeline.get_stage("test/upstream")["deps"]["loop"] = loop


def _close_a_cycle_beside_a_missing_tracked_file(
    pipeline: compose.Pipeline, runner: CliRunner
) -> None:
    tracked = pipeline.root / "notes.txt"
    tracked.write_text("notes")
    assert runner.invoke(cli.cli, ["track", "notes.txt"]).exit_code == 0
    tracked.unlink()
    _close_a_cycle(pipeline)


_CYCLE_COMMANDS: dict[str, tuple[str, ...]] = {
    "repro": ("repro",),
    "repro-json": ("repro", "--json"),
    "repro-targets": ("repro", "test/downstream"),
    "run-targets": ("run", "test/downstream"),
    "leave-out": ("repro", "--all", "--keep-going"),
}


def test_a_cycle_refuses_alike_on_every_surface(
    mock_discovery: compose.Pipeline, runner: CliRunner
) -> None:
    """A cycle in the stage graph is refused by the start's graph check (`engine.start.plan`)
    with one error on every surface: each run, and each prediction of it."""
    _register_chain(mock_discovery)
    _close_a_cycle(mock_discovery)
    argvs = [
        (*command, *flags)
        for command in _CYCLE_COMMANDS.values()
        for flags in ((), *((flag,) for flag in _PREDICTIONS))
    ]

    refusals = {argv: _refusal(runner.invoke(cli.cli, list(argv))) for argv in argvs}

    assert len(set(refusals.values())) == 1, refusals
    exit_code, error = next(iter(refusals.values()))
    assert (exit_code, bool(error)) == (1, True), refusals


@pytest.mark.parametrize("command", _CYCLE_COMMANDS.values(), ids=_CYCLE_COMMANDS.keys())
def test_a_cycle_beside_an_earlier_refusal_refuses_as_the_start_orders_them(
    mock_discovery: compose.Pipeline, runner: CliRunner, command: tuple[str, ...]
) -> None:
    """The start checks the tracked files before it builds its graph: with a tracked file
    missing beside a cycle, the run gives the refusal its start gives first, as each
    prediction does, and no surface refuses the cycle before that check."""
    _register_chain(mock_discovery)
    _close_a_cycle_beside_a_missing_tracked_file(mock_discovery, runner)

    ran = _refusal(runner.invoke(cli.cli, list(command)))

    assert ran[0] == 1, ran
    for flag in _PREDICTIONS:
        assert _refusal(runner.invoke(cli.cli, [*command, flag])) == ran, flag


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("repro",), id="repro"),
        pytest.param(("repro", "--all", "--keep-going"), id="leave-out"),
    ],
)
def test_each_prediction_refuses_the_push_remote_its_run_cannot_open(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
    command: tuple[str, ...],
    mode: tuple[str, ...],
) -> None:
    """With `remote.push_on_repro` set and no `--push`, the run opens the push remote before
    any stage, and refuses one it cannot open (none is configured); each prediction opens it
    as the run does and refuses alike, though it pushes nothing."""
    _register_chain(mock_discovery)
    (mock_discovery.root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remote": {"push_on_repro": True}})
    )

    ran = _refusal(runner.invoke(cli.cli, [*command, *mode]))

    assert ran[0] == 1, ran
    for flag in _PREDICTIONS:
        assert _refusal(runner.invoke(cli.cli, [*command, *mode, flag])) == ran, flag
