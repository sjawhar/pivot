from __future__ import annotations

import _io
import ast
import builtins
import collections.abc
import contextlib
import dataclasses
import enum
import functools
import inspect
import io
import os
import pathlib
import shutil
import sys
import tempfile
import textwrap
import types
from typing import IO, TYPE_CHECKING, NamedTuple, cast, override

import click
import pytest
import yaml

import pivot
import pivot_tui.run
from conftest import isolated_pivot_dir, restore_owner_access
from pivot import cli, compose, exceptions, project, state_dir
from pivot.cli import _run_common, repro, run
from pivot.cli import helpers as cli_helpers
from pivot.engine import agent_rpc, engine, start
from pivot.storage import mounts
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement
from tests.cli import tui_stub_runner
from tests.engine import test_start_writes_agree as read_faults

if TYPE_CHECKING:
    import subprocess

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

# The chain beside test/cut, mapped over test/plan's files: test/plan has not run, so test/cut
# has not expanded
_MAPPED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def upstream(input_file: str) -> str:
    return input_file


@stage
def downstream(upstream_output: str) -> str:
    return upstream_output


@stage
def plan(
    input_file: str,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"a.yaml": {"value": len(input_file)}}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


with Pipeline("test") as pipeline:
    raw = pipeline.input("input.txt")
    downstream(upstream(raw))
    cut(pipeline.map(plan(raw)))
"""


def _write_project(root: pathlib.Path, pipeline: str, config: dict[str, object]) -> None:
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("data")
    (root / "pipeline.py").write_text(pipeline)
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump(config))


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
    snapshots: list[str]
    """Each check a watch or serve session's startup snapshot made before ``start.plan``, in
    order (``_snapshot_check``)."""


class _ReachedStart(BaseException):  # noqa: N818 - a signal that ends the trace, not an error
    """Raised as ``start.plan`` is entered: the trace ends there, before the start reads
    anything, so no stage and no worker runs."""


_PLAN = start.plan.__code__
_SNAPSHOT = start.snapshot_error.__code__
_PARAMS_CHECK = start.params_error.__code__
_SNAPSHOT_CHECKS = (_SNAPSHOT, _PARAMS_CHECK)
# What the run passes that a prediction cannot: its writes, its replay callback and its engine's
# fingerprint lock
_PLAN_IGNORED = frozenset({"writes", "on_inputs_met", "fingerprinting"})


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
# The exemptions: the before_run hook; the claim of the agent socket that the run's interactive
# display and a serve session make (the session's claim of its control socket is not a step on
# the run's path to its stages); a watch or serve session's startup snapshot, with the check of
# each stage it runs in a worker thread, outside its own frames, and its check of params.yaml (it
# refuses nothing: an error leaves the session logging and waiting for a reload, and each
# prediction takes the same snapshot as `start.plan`'s first step, which `_snapshots` checks);
# and the run's own output, whose failure is a failed write
_EXEMPT = frozenset(
    {
        _run_common.planned_run.__code__,
        _run_common.validate_tui_log.__code__,
        inspect.unwrap(agent_rpc.claim_socket).__code__,
        inspect.unwrap(engine.Engine._fingerprint_watched_stages).__code__,
        _SNAPSHOT,
        cli_helpers.emit_jsonl.__code__,
    }
)
# Each (caller, callee) whose calls are exempt where that caller makes them: the serve session's
# RPC source's check of the socket path as it adopts the command's claim, the same claim of the
# session's control socket, not a step on the run's path to its stages; and the state directory
# a serve session makes for its socket before its first run's start, part of that claim, a write
# that comes after the state-directory check every surface makes first
_EXEMPT_CALLS = frozenset(
    {
        (
            inspect.unwrap(agent_rpc.AgentRpcSource.run).__code__,
            inspect.unwrap(agent_rpc._check_path).__code__,
        ),
        (repro._run_serve_mode.__code__, state_dir.ensure_state_dir.__code__),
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
    """The code of each step of the start (``start.STEPS``, the one tuple ``start.plan`` and
    ``start.decision_plan`` take), and of each function that ``start.plan`` or one of those
    steps calls by name, read from ``start.py``."""
    namespace = vars(start)
    steps = [step.__code__ for step in start.STEPS]
    codes = set(steps)
    for code in (_PLAN, *steps):
        function = _function_tree(code)
        assert function is not None, code.co_qualname
        for node in _own_nodes(function):
            if isinstance(node, ast.Call):
                called = _resolve(node.func, namespace)
                if isinstance(called, types.FunctionType):
                    codes.add(called.__code__)
    return frozenset(codes)


@functools.cache
def _classify(code: types.CodeType, module: str) -> tuple[str, bool]:
    """The name of the function of ``code``, and whether a call of it is a step that can
    refuse: a step of the start or a function it calls by name (``_start_steps``), or one that
    raises a refusal itself (``_refuses``); never one of the command's own layers or an
    exemption."""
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


def _exempt(frame: types.FrameType) -> bool:
    """Whether ``frame`` is an exempt call (``_EXEMPT``, or ``_EXEMPT_CALLS`` where its caller
    is the one named there) or a call of the standard ``logging`` machinery (a log record's
    handlers and formatters)."""
    caller = frame.f_back
    return (
        frame.f_code in _EXEMPT
        or (caller is not None and (caller.f_code, frame.f_code) in _EXEMPT_CALLS)
        or frame.f_globals.get("__name__") == "logging"
    )


def _within(frame: types.FrameType, stop: types.FrameType) -> bool:
    """Whether ``frame`` is, or runs inside, an exempt call (``_exempt``) below ``stop`` (the
    command's entry): a call ``_EXEMPT_CALLS`` names is exempt itself."""
    caller: types.FrameType | None = frame
    while caller is not None and caller is not stop:
        if _exempt(caller):
            return True
        caller = caller.f_back
    return False


def _on_the_way(frame: types.FrameType | None, entry: types.FrameType) -> bool:
    """Whether ``frame`` runs below ``entry`` (the command's entry) on its thread, outside an
    exempt call (``_exempt``)."""
    while frame is not None and frame is not entry:
        if _exempt(frame):
            return False
        frame = frame.f_back
    return frame is entry


_REAL_OPEN_CODE = io.open_code


def _never() -> bool:
    return False


@dataclasses.dataclass
class _WayRecorder(read_faults._Recorder):
    """The I/O entry points' stand-in that makes the read faults (``read_faults._Recorder``),
    recording only the reads and writes made while ``on_the_way`` holds (``_outcome`` sets it):
    those the command makes on its way to the start. A fault it simulates (a read-only mount, a
    FIFO's wait) holds everywhere."""

    on_the_way: collections.abc.Callable[[], bool] = _never

    @override
    def read(
        self, op: str, path: read_faults._PathArgument, dir_fd: int | None = None
    ) -> str | None:
        if self.on_the_way():
            return super().read(op, path, dir_fd)
        return self.where(path, dir_fd)

    @override
    def write(
        self, op: str, path: read_faults._PathArgument, dir_fd: int | None = None
    ) -> str | None:
        if self.on_the_way():
            return super().write(op, path, dir_fd)
        before = set(self.touched)
        try:
            return super().write(op, path, dir_fd)
        finally:
            self.touched.intersection_update(before)

    def open_code(self, path: str) -> IO[bytes]:
        """``io.open_code``, which the import system reads a module's source and bytecode
        with, past ``open``."""
        self.blocks(self.read("open", path), os.O_RDONLY)
        return _REAL_OPEN_CODE(path)


_PIVOT_SOURCE = str(pathlib.Path(pivot.__file__).parent) + os.sep


class _MountTables(NamedTuple):
    """Copies of this process's two mount tables, ``mounts._MOUNTINFO`` and
    ``mounts._MOUNTS_TABLE``; a table that could not be read has no copy at its path."""

    mountinfo: pathlib.Path
    mounts: pathlib.Path


def _copy_mount_tables(directory: pathlib.Path) -> _MountTables:
    """Copy this process's mount tables into ``directory``, for the commands of one pair to
    read in their place."""
    directory.mkdir()
    copies = _MountTables(directory / "mountinfo", directory / "mounts")
    for table, copy in (
        (mounts._MOUNTINFO, copies.mountinfo),
        (mounts._MOUNTS_TABLE, copies.mounts),
    ):
        with contextlib.suppress(OSError):
            copy.write_bytes(table.read_bytes())
    return copies


def _trace(runner: CliRunner, argv: list[str], tables: _MountTables) -> _Trace:
    """Run ``pivot`` with ``argv`` in this process, tracing each call into the pivot package
    (``sys.monitoring``'s start of a Python function, on any thread) to ``start.plan``'s, or to
    the command's end: its steps from the command's entry, its discovery included, and its calls
    from the start of the command's own function, where a prediction can first leave the run's
    path. The command reads the mount tables from ``tables``."""
    monitoring = sys.monitoring
    calls = list[str]()
    steps = list[tuple[int, _Step, types.FrameType]]()
    entry = list[types.FrameType]()
    inside = list[bool]()
    path = set[int]()
    snapshots = list[str]()

    def started(code: types.CodeType, _offset: int) -> object:
        if not code.co_filename.startswith(_PIVOT_SOURCE):
            return monitoring.DISABLE
        # A disabled location stays disabled in every later trace: a pivot function first
        # called after the start would vanish from each later command's calls
        if path:
            return None
        frame = sys._getframe(1)
        if not entry:
            if code in _ENTRIES:
                entry.append(frame)
            return None
        if code in _SNAPSHOT_CHECKS:
            snapshots.append(_snapshot_check(code, frame))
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
        with pytest.MonkeyPatch.context() as patch:
            # Each command reads the mount tables first as a new process does, from the copies
            # its pair shares. Parsing a table calls into the package once per mount, so a mount
            # another process makes or removes between the two commands (another test worker's
            # bind mount) would otherwise give them different calls, as would a second read of
            # the table after the process's watch reports that mount.
            patch.setattr(mounts, "_MOUNTINFO", tables.mountinfo)
            patch.setattr(mounts, "_MOUNTS_TABLE", tables.mounts)
            patch.setattr(mounts, "_MOUNTS_MEMO", mounts._MountsMemo())
            patch.setattr(mounts, "mount_generation", lambda: 0)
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
        return _Trace(calls, first, reached=True, refusal=(0, ""), snapshots=snapshots)
    assert result is not None
    return _Trace(calls, first, reached=False, refusal=_refusal(result), snapshots=snapshots)


def _outcome(
    runner: CliRunner, argv: list[str], recorder: _WayRecorder
) -> tuple[bool, tuple[int, str]]:
    """Run ``pivot`` with ``argv`` in this process, the I/O entry points reporting to
    ``recorder`` (``read_faults._recording``), to the entry of ``start.plan`` or to the
    command's end: whether it reached ``start.plan``, and how it ended where it did not
    (``_refusal``). ``recorder`` records what the command reads and writes on its thread from
    its entry to the start, outside the exemptions (``_on_the_way``)."""
    monitoring = sys.monitoring
    entry = list[types.FrameType]()
    reached = list[bool]()

    def started(code: types.CodeType, _offset: int) -> object:
        if code is _PLAN:
            reached.append(True)
            raise _ReachedStart
        if not entry:
            entry.append(sys._getframe(1))
        return None

    def on_the_way() -> bool:
        return bool(entry) and not reached and _on_the_way(sys._getframe(1), entry[0])

    recorder.on_the_way = on_the_way
    project._project_root_cache = None
    tool = next(tool for tool in range(6) if monitoring.get_tool(tool) is None)
    monitoring.use_tool_id(tool, "command start path")
    monitoring.register_callback(tool, monitoring.events.PY_START, started)
    # Only the entries and the start: the outcome needs no other call
    for code in (*_ENTRIES, _PLAN):
        monitoring.set_local_events(tool, code, monitoring.events.PY_START)
    result: Result | None = None
    try:
        with read_faults._recording(recorder), pytest.MonkeyPatch.context() as patch:
            # The import system opens a module's source and bytecode with `_io.open_code`,
            # past `open`: a FIFO in their place would hold the command for good
            patch.setattr(_io, "open_code", recorder.open_code)
            result = runner.invoke(cli.cli, argv)
    except _ReachedStart:
        pass
    finally:
        for code in (*_ENTRIES, _PLAN):
            monitoring.set_local_events(tool, code, monitoring.events.NO_EVENTS)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)
    if reached:
        return True, (0, "")
    assert result is not None
    return False, _refusal(result)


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
    run_steps, predicted_steps = _steps(ran), _steps(predicted)
    at = next(
        (
            index
            for index, (run_step, predicted_step) in enumerate(
                zip(run_steps, predicted_steps, strict=False)
            )
            if run_step != predicted_step
        ),
        min(len(run_steps), len(predicted_steps)),
    )
    assert predicted_steps == run_steps, (
        f"the prediction's steps differ from its run's at step {at}",
        run_steps[at : at + 1],
        predicted_steps[at : at + 1],
        [step.name for step in predicted_steps],
        [step.name for step in run_steps],
    )
    assert (predicted.reached, predicted.refusal) == (ran.reached, ran.refusal)
    branch = _branch(ran, predicted)
    after_branch = [step.name for index, step in ran.steps if index >= branch]
    assert after_branch in ([], ["pivot.engine.start.plan"]), (
        f"the run leaves its prediction's path at {ran.calls[branch]}, then takes these steps "
        + "before its start",
        after_branch,
    )


def _snapshot_check(code: types.CodeType, frame: types.FrameType) -> str:
    """What the call of ``code`` at ``frame``, one of ``_SNAPSHOT_CHECKS``, checks as a watch or
    serve session's snapshot does: a stage's fingerprint (``start.snapshot_error``), by the
    stage's name, or ``params.yaml`` (``start.params_error``)."""
    return str(frame.f_locals["stage_name"]) if code is _SNAPSHOT else "params.yaml"


def _snapshots(runner: CliRunner, argv: list[str]) -> list[str]:
    """Run ``pivot`` with ``argv`` in this process, to its end: each check it made as a watch or
    serve session's snapshot does (``_snapshot_check``), in order."""
    monitoring = sys.monitoring
    checked = list[str]()

    def started(code: types.CodeType, _offset: int) -> object:
        checked.append(_snapshot_check(code, sys._getframe(1)))
        return None

    project._project_root_cache = None
    tool = next(tool for tool in range(6) if monitoring.get_tool(tool) is None)
    monitoring.use_tool_id(tool, "snapshot")
    monitoring.register_callback(tool, monitoring.events.PY_START, started)
    for code in _SNAPSHOT_CHECKS:
        monitoring.set_local_events(tool, code, monitoring.events.PY_START)
    try:
        runner.invoke(cli.cli, argv)
    finally:
        for code in _SNAPSHOT_CHECKS:
            monitoring.set_local_events(tool, code, monitoring.events.NO_EVENTS)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)
    return checked


# =============================================================================
# Guard: the run and each prediction take the same steps to the start
# =============================================================================

_PREDICTIONS = ("--dry-run", "--explain")
_MODES = [pytest.param((), id="text"), pytest.param(("--json",), id="json")]
_LEAVE_OUT = ("repro", "--all", "--keep-going")
# Each form a target takes, by the name of the form: a mapped stage, an instance of one, an
# output path (test/upstream's) and a name nothing resolves
_TARGET_FORMS = {
    "mapped": "test/cut",
    "instance": "test/cut@a",
    "path": "data/test/upstream.txt",
    "unknown": "test/nosuch",
}
# Each case: the command, the pipeline, and the project's `remote` settings
_CASES = [
    pytest.param(("repro",), _CHAIN_PIPELINE, {}, id="repro"),
    pytest.param(("repro", "test/downstream"), _CHAIN_PIPELINE, {}, id="repro-targets"),
    pytest.param(("run", "test/downstream"), _CHAIN_PIPELINE, {}, id="run-targets"),
    pytest.param(_LEAVE_OUT, _CHAIN_PIPELINE, {}, id="leave-out"),
    pytest.param((*_LEAVE_OUT, "test/downstream"), _CHAIN_PIPELINE, {}, id="leave-out-targets"),
    pytest.param(("repro",), _EMPTY_PIPELINE, {}, id="repro-no-stage"),
    pytest.param(_LEAVE_OUT, _EMPTY_PIPELINE, {}, id="leave-out-no-stage"),
    *(
        pytest.param(("repro", target), _MAPPED_PIPELINE, {}, id=f"repro-{form}")
        for form, target in _TARGET_FORMS.items()
    ),
    *(
        pytest.param((*_LEAVE_OUT, target), _MAPPED_PIPELINE, {}, id=f"leave-out-{form}")
        for form, target in _TARGET_FORMS.items()
    ),
    pytest.param(("run", "test/cut"), _MAPPED_PIPELINE, {}, id="run-mapped"),
    pytest.param(("run", "test/cut@a"), _MAPPED_PIPELINE, {}, id="run-instance"),
    pytest.param(("repro",), _CHAIN_PIPELINE, {"run_cache": True}, id="repro-remote-run-cache"),
    pytest.param(_LEAVE_OUT, _CHAIN_PIPELINE, {"run_cache": True}, id="leave-out-remote-run-cache"),
    pytest.param(("repro",), _CHAIN_PIPELINE, {"push_on_repro": True}, id="repro-push-on-repro"),
    pytest.param(
        _LEAVE_OUT, _CHAIN_PIPELINE, {"push_on_repro": True}, id="leave-out-push-on-repro"
    ),
    pytest.param(("repro", "--checkout-missing"), _CHAIN_PIPELINE, {}, id="repro-checkout-missing"),
    pytest.param(
        ("run", "--checkout-missing", "test/downstream"),
        _CHAIN_PIPELINE,
        {},
        id="run-checkout-missing",
    ),
    pytest.param(
        (*_LEAVE_OUT, "--checkout-missing"), _CHAIN_PIPELINE, {}, id="leave-out-checkout-missing"
    ),
    pytest.param(("repro", "--watch"), _CHAIN_PIPELINE, {}, id="watch"),
    pytest.param(("repro", "--watch", "--serve"), _CHAIN_PIPELINE, {}, id="serve"),
]


@pytest.fixture
def remote(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> str:
    """A fresh bucket on the in-process moto server (``helpers.reached_s3_bucket``), as the URL
    of a remote that this process's environment reaches."""
    return helpers.reached_s3_bucket(moto_services["s3"], monkeypatch).remote.url


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(("command", "pipeline", "settings"), _CASES)
def test_each_prediction_takes_its_runs_steps_to_the_start(
    runner: CliRunner,
    tmp_path: pathlib.Path,
    remote: str,
    command: tuple[str, ...],
    pipeline: str,
    settings: dict[str, object],
    mode: tuple[str, ...],
) -> None:
    """`pivot repro` and `pivot run`, in text and JSON mode, untargeted and targeted (a stage, a
    mapped stage, an instance of one, an output path, a name nothing resolves), in leave-out
    mode (`--all --keep-going`), with `remote.run_cache` or `remote.push_on_repro` on and the
    project's one remote usable, with `--checkout-missing`, and the first run of a watch
    session (`--watch`) and of a serve session (`--watch --serve`), take each step that can
    refuse, with the arguments it decides by, in the order and with the outcome that each
    prediction of them (`--dry-run`, `--explain`) takes it, up to the run's start
    (`engine.start.plan`); and after the run leaves its prediction's path, it takes no such step
    before that start.

    The trace (`_trace`) records each call into the pivot package, on any thread
    (`sys.monitoring`'s start of a Python function), from the entry of the command's function
    to the entry of `start.plan`, which ends it before the start reads anything, or to the
    command's end. A step that can refuse is a call of a step of the start (`start.STEPS`, the
    tuple `start.plan` takes in order), or of a function that `start.plan` or one of those
    steps calls by name (read from `start.py`'s syntax tree: its checks, wherever they are
    called), so a step added to the tuple is one here; or of a function whose own body raises
    an exception whose class, named in its module, is a `PivotError`, a `click.ClickException`
    other than a `click.UsageError`, an `OSError` or an exit, or whose class the source does
    not name (a refusal made or caught elsewhere). Its arguments are the values it was called
    with: data by value, a function or class by its name, any other object by its class; those
    of `start.plan` all but `writes` (only the run writes), `on_inputs_met` (a callback) and
    `fingerprinting` (the engine's fingerprint lock). A step called again with the same
    arguments counts at its first call. A call still open when `start.plan` is entered (the
    command, the engine's run) is the way to the start, not a step taken before it. Exempt,
    with every call they make: the `before_run` hook (`_run_common.planned_run`); the claim of
    the agent socket that the run's interactive display and a serve session make
    (`validate_tui_log`, `agent_rpc.claim_socket`; the `pivot-tui` import is outside the
    package), and the serve session's RPC source's check of the socket path as it adopts that
    claim (`agent_rpc._check_path`, where `agent_rpc.AgentRpcSource.run` calls it): the
    session's claim of its control socket is not a step on the run's path to its stages; the
    state directory a serve session makes for that socket (`state_dir.ensure_state_dir`, where
    `repro._run_serve_mode` calls it), which it writes after the state-directory check that
    every surface makes first; a watch or serve session's startup snapshot
    (`engine.Engine._fingerprint_watched_stages`, with `start.snapshot_error`, which it runs for
    each stage in a worker thread, and `start.params_error`), which refuses nothing: an error
    leaves the session logging and waiting for a reload. A prediction takes that snapshot as
    `start.plan`'s first step, and the test checks that it makes each check the session made
    before its start, each stage's fingerprint and params.yaml, in the same order (`_snapshots`),
    so the exemption hides no dropped check. Also exempt is the run's
    JSONL output (`cli_helpers.emit_jsonl`), whose failure is a failed write. Usage errors
    (exit 2) are excluded by their class, `--fail-fast` beside `--keep-going` among them:
    `pivot repro --explain` takes that pair (exit 0), as the way it leaves leave-out mode, where
    the run and `--dry-run` refuse it.

    A watch session with its terminal interface (`--watch --tui`) is not traced: what it does
    before its start that its predictions do not (its stage order, `repro._display_order`; its
    run of the interface, `_run_common.run_tui_with_engine`; the RPC server's answers to the
    interface's event poller) is its interactive display, outside the steps. Its refusal is held
    to its predictions' by outcome
    (`test_a_tui_watch_session_refuses_a_cycle_as_its_predictions_do`).

    The trace does not see a refusal raised in the body of the command or of a call open at
    the start, nor one that a call meets without a `raise` of its own (an `OSError` of an open
    or a stat, an error of the state database's open). The outcomes compared here catch such a
    refusal only in the states these cases set up (a chain, a mapped stage not yet expanded, no
    stage, a watch and a serve session, the settings above); the read faults of
    `test_each_prediction_ends_as_its_run_under_each_read_fault_on_the_way_to_the_start` catch
    one at each path a command reads on its way to the start."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _write_project(root, pipeline, {"remotes": {"origin": remote}, "remote": settings})
        # This process keeps what its first discovery loaded: a command run first meets the
        # state each later one meets
        checked = _snapshots(runner, [*command, *mode, "--dry-run"])
        tables = _copy_mount_tables(tmp_path / "mount-tables")
        ran = _trace(runner, [*command, *mode], tables)

        assert checked == ran.snapshots, "the prediction makes each check the session makes"
        for flag in _PREDICTIONS:
            _agree(ran, _trace(runner, [*command, *mode, flag], tables))


def _starts(runner: CliRunner, argv: list[str]) -> list[tuple[str, list[str]]]:
    """Run ``pivot`` with ``argv`` in this process: each call of ``start.plan`` and of
    ``start.decision_plan``, by name, with the name of each step of ``start.STEPS`` it took, in
    order (``sys.monitoring``'s start of each of those functions)."""
    monitoring = sys.monitoring
    plans = {start.plan.__code__: "plan", start.decision_plan.__code__: "decision_plan"}
    steps = {step.__code__: step.__name__ for step in start.STEPS}
    taken = list[tuple[str, list[str]]]()

    def started(code: types.CodeType, _offset: int) -> object:
        if code in plans:
            taken.append((plans[code], []))
        else:
            taken[-1][1].append(steps[code])
        return None

    project._project_root_cache = None
    tool = next(tool for tool in range(6) if monitoring.get_tool(tool) is None)
    monitoring.use_tool_id(tool, "start steps")
    monitoring.register_callback(tool, monitoring.events.PY_START, started)
    for code in (*plans, *steps):
        monitoring.set_local_events(tool, code, monitoring.events.PY_START)
    try:
        result = runner.invoke(cli.cli, argv)
    finally:
        for code in (*plans, *steps):
            monitoring.set_local_events(tool, code, monitoring.events.NO_EVENTS)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)
    assert result.exit_code == 0, result.output
    return taken


@pytest.mark.parametrize(
    ("command", "plans"),
    [
        pytest.param(("repro", "--dry-run"), {"plan"}, id="prediction"),
        pytest.param(("status",), {"decision_plan"}, id="status"),
    ],
)
def test_the_start_and_the_decision_plan_each_take_every_step_of_the_one_tuple(
    mock_discovery: compose.Pipeline, runner: CliRunner, command: tuple[str, ...], plans: set[str]
) -> None:
    """The start that a prediction of `pivot repro` makes (`start.plan`) and the plan that
    `pivot status` decides with (`start.decision_plan`) each take every step of `start.STEPS`,
    once, in its order, on a chain that passes every check: the steps the guard above reads
    from that tuple (`_start_steps`) are the steps of both, so a step added to the tuple is a
    step of each."""
    _register_chain(mock_discovery)

    taken = _starts(runner, list(command))

    assert {name for name, _ in taken} == plans, taken
    every = [step.__name__ for step in start.STEPS]
    assert [steps for _, steps in taken] == [every] * len(taken), taken


# =============================================================================
# Guard: the run and each prediction end alike under each read fault on the way to the start
# =============================================================================


def _restore(root: pathlib.Path, pristine: pathlib.Path) -> None:
    """Put the project at ``root``, the working directory, back as ``pristine`` holds it."""
    os.chdir(root.parent)
    restore_owner_access(root)
    shutil.rmtree(root)
    shutil.copytree(pristine, root, symlinks=True)
    os.chdir(root)


def _outcome_under(
    runner: CliRunner,
    argv: list[str],
    root: pathlib.Path,
    pristine: pathlib.Path,
    fault: tuple[str, str] | None = None,
) -> tuple[tuple[bool, tuple[int, str]], _WayRecorder]:
    """``_outcome`` of ``argv``, and its recorder, in the project at ``root`` put back as
    ``pristine`` holds it, with ``fault`` (a ``read_faults._FAULTS`` name and a path relative
    to ``root``) made there first."""
    _restore(root, pristine)
    read_only = () if fault is None else read_faults._FAULTS[fault[0]].make(root / fault[1])
    recorder = _WayRecorder(str(root), read_only=read_only)
    return _outcome(runner, argv, recorder), recorder


def _fault_cases(
    pristine: pathlib.Path, recorders: collections.abc.Iterable[_WayRecorder]
) -> list[tuple[str, str]]:
    """Each (``read_faults._FAULTS`` name, path relative to the root) to make: a read-only
    mount at each directory a recorder saw touched, and each other fault whose kind of path
    (``read_faults._Fault.on``) is that of a path one saw read, as ``pristine`` holds it."""
    recorded = list(recorders)
    read = set[str]().union(*(recorder.read_paths for recorder in recorded))
    touched = set[str]().union(*(recorder.touched for recorder in recorded))
    return sorted(
        (name, relative)
        for relative in touched - {"."}
        for name, fault in read_faults._FAULTS.items()
        if read_faults._helper_kind(pristine / relative) in fault.on
        and (relative in read or name == "read_only_mount")
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("repro",), id="repro"),
        pytest.param(("run", "test/downstream"), id="run-targets"),
        pytest.param((*_LEAVE_OUT, "test/downstream"), id="leave-out-targets"),
    ],
)
def test_each_prediction_ends_as_its_run_under_each_read_fault_on_the_way_to_the_start(
    runner: CliRunner, tmp_path: pathlib.Path, command: tuple[str, ...]
) -> None:
    """Under each fault a read shows (`read_faults._FAULTS`, as `test_start_writes_agree` makes
    them at the start's reads), at each path that `pivot repro` or `pivot run`, or a prediction
    of it (`--dry-run`, `--explain`), reads on its thread from its entry to the run's start
    outside the exemptions, and a read-only mount at each directory one reads or writes there
    (`_outcome`, whose `_WayRecorder` records them), each prediction reaches the start where
    the run does, and refuses as the run does where it does not. So a read that refuses with no
    `raise` of its own (an `OSError` of an open or a stat, an error of the state database's
    open), which the trace counts no step for, refuses alike in each. Each command runs in text
    mode on the chain project as it was before the first of them, with the fault made anew."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _write_project(root, _CHAIN_PIPELINE, {})
        runner.invoke(cli.cli, [*command, "--dry-run"])
        pristine = tmp_path / "pristine"
        shutil.copytree(root, pristine, symlinks=True)
        argvs = [list(command), *([*command, flag] for flag in _PREDICTIONS)]
        cases = _fault_cases(
            pristine, [_outcome_under(runner, argv, root, pristine)[1] for argv in argvs]
        )

        departures = list[str]()
        for case in cases:
            ran, *predicted = (
                _outcome_under(runner, argv, root, pristine, case)[0] for argv in argvs
            )
            departures.extend(
                f"{case[0]} at {case[1]}: the run ends {ran}, {flag} {outcome}"
                for flag, outcome in zip(_PREDICTIONS, predicted, strict=True)
                if outcome != ran
            )

    assert cases, "the commands read nothing on their way to the start"
    assert departures == [], "\n".join(departures)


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


_SESSIONS: dict[str, tuple[str, ...]] = {
    "watch": ("repro", "--watch"),
    "serve": ("repro", "--watch", "--serve"),
}


@pytest.mark.parametrize("session", _SESSIONS.values(), ids=_SESSIONS.keys())
def test_a_watch_session_refuses_a_cycle_where_its_first_run_starts(
    mock_discovery: compose.Pipeline, runner: CliRunner, session: tuple[str, ...]
) -> None:
    """A watch or serve session refuses a cycle at its first run's start (`engine.start.plan`),
    with the run's error, after the start's earlier checks: with a tracked file missing beside
    the cycle it refuses that file, as the run does, and the cycle once the file is back."""
    _register_chain(mock_discovery)
    _close_a_cycle_beside_a_missing_tracked_file(mock_discovery, runner)

    missing = _refusal(runner.invoke(cli.cli, ["repro"]))
    missing_in_session = _refusal(runner.invoke(cli.cli, list(session)))
    (mock_discovery.root / "notes.txt").write_text("notes")
    cycle = _refusal(runner.invoke(cli.cli, ["repro"]))
    cycle_in_session = _refusal(runner.invoke(cli.cli, list(session)))

    assert missing[0] == 1 and "notes.txt" in missing[1], missing
    assert cycle[0] == 1 and "test/upstream" in cycle[1] and "test/downstream" in cycle[1], cycle
    assert missing_in_session == missing, "the session refused before the start's tracked files"
    assert cycle_in_session == cycle, "the session refused the cycle with another error"


def test_a_tui_watch_session_refuses_a_cycle_as_its_predictions_do(
    mock_discovery: compose.Pipeline,
    runner: CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watch session with its terminal interface, which the step trace does not follow
    (`test_each_prediction_takes_its_runs_steps_to_the_start`), refuses a cycle in the stage
    graph with the exit code and the whole error of each prediction of it: `pivot repro --watch
    --tui`, its interface a stand-in that waits, with no terminal, until the session's engine
    ends, and `pivot repro --watch --tui --dry-run` and `--explain`."""
    _register_chain(mock_discovery)
    _close_a_cycle(mock_discovery)
    stand_in = tmp_path_factory.mktemp("tui")
    monkeypatch.setattr(
        pivot_tui.run,
        "PivotApp",
        functools.partial(
            tui_stub_runner._StubApp,
            tui_stub_runner.Stub(wait_for_shutdown=True),
            stand_in,
            stand_in / "report.json",
        ),
    )
    command = ["repro", "--watch", "--tui"]

    ran = _refusal(runner.invoke(cli.cli, command))

    assert ran[0] == 1 and ran[1] != "", ran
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


def _error(proc: subprocess.CompletedProcess[str]) -> tuple[int, str]:
    """The installed command's exit code, and its stderr from its first ``Error:``."""
    stderr = proc.stderr
    return proc.returncode, stderr[stderr.find("Error:") :] if "Error:" in stderr else ""


# Each prediction, beside the run it predicts
_PREDICTED_RUNS: dict[tuple[str, ...], tuple[str, ...]] = {
    ("repro", "--dry-run", "--json"): ("repro", "--json"),
    ("repro", "--dry-run"): ("repro", "--json"),
    ("repro", "--explain"): ("repro", "--json"),
    ("repro", "--all", "--keep-going", "--dry-run", "--json"): (
        "repro",
        "--all",
        "--keep-going",
        "--json",
    ),
    ("run", "test/value", "--dry-run", "--json"): ("run", "test/value", "--json"),
    ("run", "test/value", "--explain"): ("run", "test/value", "--json"),
}


def _start_copy(root: pathlib.Path) -> pathlib.Path:
    """A copy of the project at ``root`` as it is now, in a directory of its own beside it, for
    one command to start from."""
    copied = pathlib.Path(tempfile.mkdtemp(dir=root.parent)) / root.name
    shutil.copytree(root, copied, symlinks=True)
    return copied


@pytest.mark.parametrize(
    ("hiding", "cached"),
    [
        pytest.param(True, False, id="hiding-file-and-a-stage-to-run"),
        pytest.param(True, True, id="hiding-file-and-every-stage-cached"),
        pytest.param(False, False, id="no-hiding-file"),
    ],
)
def test_each_prediction_refuses_a_hidden_dependency_where_its_run_starts_workers(
    tmp_path: pathlib.Path, hiding: bool, cached: bool
) -> None:
    """A project file that would hide a module Pivot's workers import (`json.py`) refuses the
    run once a stage goes to a worker, whose pool checks what its workers would import before it
    starts them; each prediction of that run refuses alike, before any stage. A run whose every
    stage is cached starts no worker, so neither it nor a prediction refuses, and without such a
    file nothing refuses. Each command starts from a copy of its own of the project as set up
    here (``_start_copy``), so each prediction meets the tree its run starts from."""
    root = agreement._project(tmp_path)
    if cached:
        agreement._seed(root)
    if hiding:
        (root / "json.py").write_text("")

    ran = {
        args: _error(agreement._cli(_start_copy(root), *args))
        for args in set(_PREDICTED_RUNS.values())
    }

    refuses = hiding and not cached
    for args, refused in ran.items():
        assert refused[0] == int(refuses), (args, refused)
        assert ("json.py" in refused[1]) == refuses, (args, refused)
    for args, run_args in _PREDICTED_RUNS.items():
        predicted = agreement._cli(_start_copy(root), *args)
        assert _error(predicted) == ran[run_args], (args, predicted.stdout + predicted.stderr)
        if refuses:
            assert "test/value" not in predicted.stdout, (args, predicted.stdout)


def test_each_prediction_refuses_a_hidden_dependency_where_a_deleted_metric_goes_to_a_worker(
    tmp_path: pathlib.Path,
) -> None:
    """The metric pipeline's one stage, its metric output deleted while the cache holds an object
    at its locked hash (a tracked file of the same bytes): the run never restores a metric, so the
    stage goes to a worker, and the run refuses at its pool start over a project file that hides
    a module its workers import (`json.py`). Each prediction decides the stage `run` and refuses
    alike, before any stage."""
    root = agreement._project(tmp_path, "metric")
    agreement._seed(root)
    with agreement._loaded(root) as pipeline:
        output = helpers.get_output_path("test/value", pipeline=pipeline)
    (root / "copy.json").write_bytes(output.read_bytes())
    helpers.ok(agreement._cli(root, "track", "copy.json"))
    output.unlink()
    (root / "json.py").write_text("")

    ran = {
        args: _error(agreement._cli(_start_copy(root), *args))
        for args in set(_PREDICTED_RUNS.values())
    }

    for args, refused in ran.items():
        assert refused[0] == 1, (args, refused)
        assert "json.py" in refused[1], (args, refused)
    for args, run_args in _PREDICTED_RUNS.items():
        predicted = agreement._cli(_start_copy(root), *args)
        assert _error(predicted) == ran[run_args], (args, predicted.stdout + predicted.stderr)
        assert "test/value" not in predicted.stdout, (args, predicted.stdout)


# Each --tui prediction, beside the --tui run it predicts
_TUI_PREDICTED_RUNS: dict[tuple[str, ...], tuple[str, ...]] = {
    ("repro", "--tui", "--dry-run"): ("repro", "--tui"),
    ("repro", "--tui", "--explain"): ("repro", "--tui"),
    ("run", "test/value", "--tui", "--dry-run"): ("run", "test/value", "--tui"),
    ("run", "test/value", "--tui", "--explain"): ("run", "test/value", "--tui"),
}


@pytest.mark.parametrize(
    "cached",
    [
        pytest.param(True, id="every-stage-cached"),
        pytest.param(False, id="a-stage-to-run"),
    ],
)
def test_each_tui_prediction_refuses_a_hidden_dependency_before_its_start(
    tmp_path: pathlib.Path, cached: bool
) -> None:
    """A `--tui` run checks before its start, whatever its stages' outcomes, that no project file
    hides a module its resource trackers' children import, so with `selectors.py` in the root it
    refuses before any stage even where every stage is cached; each `--tui` prediction refuses
    alike. Each run refuses before its terminal interface starts. Each command starts from a
    copy of its own of the project as set up here (``_start_copy``)."""
    root = agreement._project(tmp_path)
    if cached:
        agreement._seed(root)
    # `multiprocessing` imports `selectors` (through `socket`) in the trackers' children; whether
    # they import `json` depends on what the environment's startup imports
    (root / "selectors.py").write_text("")

    ran = {
        args: _error(agreement._cli(_start_copy(root), *args))
        for args in set(_TUI_PREDICTED_RUNS.values())
    }

    for args, refused in ran.items():
        assert refused[0] == 1, (args, refused)
        assert "selectors.py" in refused[1], (args, refused)
    for args, run_args in _TUI_PREDICTED_RUNS.items():
        predicted = agreement._cli(_start_copy(root), *args)
        assert _error(predicted) == ran[run_args], (args, predicted.stdout + predicted.stderr)
        assert "test/value" not in predicted.stdout, (args, predicted.stdout)
