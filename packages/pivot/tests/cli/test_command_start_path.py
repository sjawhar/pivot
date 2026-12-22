"""Each prediction of `pivot repro` and `pivot run` takes the run's way to its start
(``engine.start.plan``) and refuses where and as the run does: the steps each takes there
(``test_each_prediction_takes_its_runs_steps_to_the_start``), each read fault on that way, the
refusals the start makes in place of the command, and a project file that hides a module the
run's workers or resource trackers import.

The fixed cases (``_fixed``) run in the normal test job: of the step guard, a covering set of the
dimensions of its rows (``_STEP_FIXED``). ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside them, cases
0 to N-1 of the full grid (``_FULL``), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range
that is empty or reaches past the grid fails the run, in its coverage test
(``test_command_start_path_fixed_cases_cover_every_row_dimension_mode_and_prediction``). A step
case of the range traces both predictions beside its run, and each other step case one, each
surface taking each in turn (``_step_predictions``). A read-fault case of the range makes
every fault at every path its commands read and holds both predictions to the run there, and
each other read-fault case a covering set of them (``read_faults._helper_covering``), with one
prediction at each, taken in turn.
"""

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
from conftest import isolated_pivot_dir
from pivot import cli, compose, exceptions, installed_distributions, project, state_dir
from pivot.cli import _run_common, repro, run
from pivot.cli import helpers as cli_helpers
from pivot.engine import agent_rpc, engine, snapshot, start
from pivot.storage import lock, mounts
from tests import buckets, helpers, owner_access
from tests.cli import test_skip_decision_agreement as agreement
from tests.cli import tui_stub_runner
from tests.engine import test_start_writes_agree as read_faults

if TYPE_CHECKING:
    import subprocess

    from _pytest.mark import ParameterSet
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
_SNAPSHOT = snapshot.snapshot_error.__code__
_PARAMS_CHECK = snapshot.params_error.__code__
_SNAPSHOT_CHECKS = (_SNAPSHOT, _PARAMS_CHECK)
# What the run passes that a prediction cannot: its writes, its replay callback and its engine's
# fingerprint lock
_PLAN_IGNORED = frozenset({"writes", "on_inputs_met", "fingerprinting"})


def _helper_as_a_new_process() -> None:
    """Forget what an earlier command of this process found, as a new process starts: its
    project root, or the directory it found none above (`project.forget_root`), and what it read
    of the installed distributions, whose answers outlive a command, so a second command would
    skip the reads the first one made."""
    project.forget_root()
    installed_distributions.reset()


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
# and the run's own output, whose failure is a failed write; and the choice of the view a read
# goes through (`lock.view_of`), which the start's steps call by name but which refuses nothing:
# a module's first classification in this process (`fingerprint.is_user_code`, which each
# discovery asks of every loaded module) reads the disk through it, so whether a command calls it
# before its start depends on what the commands before it in this process imported: each traced
# command forgets the project root and the installed-distribution reads first
# (`_helper_as_a_new_process`), as a new process does, but the modules imported before it stay
# loaded
_EXEMPT = frozenset(
    {
        _run_common.planned_run.__code__,
        _run_common.validate_tui_log.__code__,
        inspect.unwrap(agent_rpc.claim_socket).__code__,
        inspect.unwrap(engine.Engine._fingerprint_watched_stages).__code__,
        _SNAPSHOT,
        cli_helpers.emit_jsonl.__code__,
        lock.view_of.__code__,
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

    _helper_as_a_new_process()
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
    _helper_as_a_new_process()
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
    serve session's snapshot does: a stage's fingerprint (``snapshot.snapshot_error``), by the
    stage's name, or ``params.yaml`` (``snapshot.params_error``)."""
    return str(frame.f_locals["stage_name"]) if code is _SNAPSHOT else "params.yaml"


def _snapshots(runner: CliRunner, argv: list[str]) -> list[str]:
    """Run ``pivot`` with ``argv`` in this process, to its end: each check it made as a watch or
    serve session's snapshot does (``_snapshot_check``), in order."""
    monitoring = sys.monitoring
    checked = list[str]()

    def started(code: types.CodeType, _offset: int) -> object:
        checked.append(_snapshot_check(code, sys._getframe(1)))
        return None

    _helper_as_a_new_process()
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
_MODES: dict[str, tuple[str, ...]] = {"text": (), "json": ("--json",)}
_LEAVE_OUT = ("repro", "--all", "--keep-going")
# Each form a target takes, by the name of the form: a mapped stage, an instance of one, an
# output path (test/upstream's) and a name nothing resolves
_TARGET_FORMS = {
    "mapped": "test/cut",
    "instance": "test/cut@a",
    "path": "data/test/upstream.txt",
    "unknown": "test/nosuch",
}


class _StepRow(NamedTuple):
    """A command whose steps the guard traces: its surface (``repro``, ``run``, ``leave-out``,
    ``watch`` or ``serve``), its arguments, the pipeline and the project's `remote` settings."""

    surface: str
    command: tuple[str, ...]
    pipeline: str
    settings: dict[str, object]


_STEP_ROWS = {
    "repro": _StepRow("repro", ("repro",), _CHAIN_PIPELINE, {}),
    "repro-targets": _StepRow("repro", ("repro", "test/downstream"), _CHAIN_PIPELINE, {}),
    "run-targets": _StepRow("run", ("run", "test/downstream"), _CHAIN_PIPELINE, {}),
    "leave-out": _StepRow("leave-out", _LEAVE_OUT, _CHAIN_PIPELINE, {}),
    "leave-out-targets": _StepRow(
        "leave-out", (*_LEAVE_OUT, "test/downstream"), _CHAIN_PIPELINE, {}
    ),
    "repro-no-stage": _StepRow("repro", ("repro",), _EMPTY_PIPELINE, {}),
    "leave-out-no-stage": _StepRow("leave-out", _LEAVE_OUT, _EMPTY_PIPELINE, {}),
    **{
        f"repro-{form}": _StepRow("repro", ("repro", target), _MAPPED_PIPELINE, {})
        for form, target in _TARGET_FORMS.items()
    },
    **{
        f"leave-out-{form}": _StepRow("leave-out", (*_LEAVE_OUT, target), _MAPPED_PIPELINE, {})
        for form, target in _TARGET_FORMS.items()
    },
    "run-mapped": _StepRow("run", ("run", "test/cut"), _MAPPED_PIPELINE, {}),
    "run-instance": _StepRow("run", ("run", "test/cut@a"), _MAPPED_PIPELINE, {}),
    "repro-remote-run-cache": _StepRow("repro", ("repro",), _CHAIN_PIPELINE, {"run_cache": True}),
    "leave-out-remote-run-cache": _StepRow(
        "leave-out", _LEAVE_OUT, _CHAIN_PIPELINE, {"run_cache": True}
    ),
    "repro-push-on-repro": _StepRow("repro", ("repro",), _CHAIN_PIPELINE, {"push_on_repro": True}),
    "leave-out-push-on-repro": _StepRow(
        "leave-out", _LEAVE_OUT, _CHAIN_PIPELINE, {"push_on_repro": True}
    ),
    "repro-checkout-missing": _StepRow(
        "repro", ("repro", "--checkout-missing"), _CHAIN_PIPELINE, {}
    ),
    "run-checkout-missing": _StepRow(
        "run", ("run", "--checkout-missing", "test/downstream"), _CHAIN_PIPELINE, {}
    ),
    "leave-out-checkout-missing": _StepRow(
        "leave-out", (*_LEAVE_OUT, "--checkout-missing"), _CHAIN_PIPELINE, {}
    ),
    "watch": _StepRow("watch", ("repro", "--watch"), _CHAIN_PIPELINE, {}),
    "serve": _StepRow("serve", ("repro", "--watch", "--serve"), _CHAIN_PIPELINE, {}),
}

# The name of each value of a step row's target and pipeline (``_step_values``)
_TARGET_NAMES = {
    "test/downstream": "stage",
    **{target: form for form, target in _TARGET_FORMS.items()},
}
_PIPELINE_NAMES = {
    _CHAIN_PIPELINE: "chain",
    _MAPPED_PIPELINE: "mapped",
    _EMPTY_PIPELINE: "no stage",
}


def _step_values(step: _StepRow) -> set[str]:
    """Each value ``step`` takes of the step rows' dimensions: its surface, the form of the
    target it names (none where it names none), its pipeline, each `remote` setting it turns on
    (none where it turns none on), and whether it restores missing tracked files first."""
    targets = [_TARGET_NAMES[arg] for arg in step.command if arg in _TARGET_NAMES]
    settings = list(step.settings) or ["none"]
    return {
        f"surface {step.surface}",
        f"target {' '.join(targets) or 'none'}",
        f"pipeline {_PIPELINE_NAMES[step.pipeline]}",
        *(f"setting {name}" for name in settings),
        f"checkout-missing {'--checkout-missing' in step.command}",
    }


# The step cases the normal test job runs, by row and mode: between them each value of each
# dimension of the rows (``_step_values``), and each surface in each mode
_STEP_FIXED = (
    ("repro-unknown", "text"),
    ("repro-path", "json"),
    ("repro-remote-run-cache", "text"),
    ("run-instance", "text"),
    ("run-checkout-missing", "json"),
    ("leave-out-mapped", "json"),
    ("leave-out-no-stage", "text"),
    ("leave-out-push-on-repro", "json"),
    ("watch", "text"),
    ("watch", "json"),
    ("serve", "text"),
    ("serve", "json"),
)

# The commands the read-fault guard runs, by name
_FAULT_COMMANDS = {
    "repro": ("repro",),
    "run-targets": ("run", "test/downstream"),
    "leave-out-targets": (*_LEAVE_OUT, "test/downstream"),
}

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

# Each --tui prediction, beside the --tui run it predicts
_TUI_PREDICTED_RUNS: dict[tuple[str, ...], tuple[str, ...]] = {
    ("repro", "--tui", "--dry-run"): ("repro", "--tui"),
    ("repro", "--tui", "--explain"): ("repro", "--tui"),
    ("run", "test/value", "--tui", "--dry-run"): ("run", "test/value", "--tui"),
    ("run", "test/value", "--tui", "--explain"): ("run", "test/value", "--tui"),
}

# Whether a project file hides a module the workers import, and whether every stage is cached
_WORKER_ROWS = {
    "hiding-file-and-a-stage-to-run": (True, False),
    "hiding-file-and-every-stage-cached": (True, True),
    "no-hiding-file": (False, False),
}

# Whether every stage is cached
_TUI_ROWS = {"every-stage-cached": True, "a-stage-to-run": False}


def _name(argv: tuple[str, ...]) -> str:
    return " ".join(argv)


class _GridCase(NamedTuple):
    """A case of the full grid: the test that runs it (``steps``, ``read-faults``, ``workers``,
    ``metric`` or ``tui``), its row of that test, by name, and what of the row it runs: a mode of
    ``_MODES`` (``steps``), one prediction (``_name`` of its arguments), or the whole row
    (``read-faults``, whose faults the test finds as it runs)."""

    test: str
    row: str
    variant: str = ""

    @override
    def __str__(self) -> str:
        return f"{self.test}:{self.row}:{self.variant}"


_FULL = [
    *(_GridCase("steps", row, mode) for row in _STEP_ROWS for mode in _MODES),
    *(_GridCase("read-faults", row) for row in _FAULT_COMMANDS),
    *(_GridCase("workers", row, _name(p)) for row in _WORKER_ROWS for p in _PREDICTED_RUNS),
    *(_GridCase("metric", "deleted-metric", _name(p)) for p in _PREDICTED_RUNS),
    *(_GridCase("tui", row, _name(p)) for row in _TUI_ROWS for p in _TUI_PREDICTED_RUNS),
]


def _fixed() -> list[_GridCase]:
    """The cases the normal test job runs: the step cases of ``_STEP_FIXED``; each read-fault
    command; the row of a run that starts workers that refuses with each prediction the deleted
    metric does not take, each other row of it with one, and the deleted metric with two; and
    each `--tui` row with the predictions of one command."""
    found = [_GridCase("steps", row, mode) for row, mode in _STEP_FIXED]
    metric = ("repro --dry-run", "repro --all --keep-going --dry-run --json")
    found += [
        *(_GridCase("read-faults", row) for row in _FAULT_COMMANDS),
        *(
            _GridCase("workers", "hiding-file-and-a-stage-to-run", _name(p))
            for p in _PREDICTED_RUNS
            if _name(p) not in metric
        ),
        _GridCase("workers", "hiding-file-and-every-stage-cached", "repro --dry-run --json"),
        _GridCase("workers", "no-hiding-file", "run test/value --explain"),
        *(_GridCase("metric", "deleted-metric", prediction) for prediction in metric),
        _GridCase("tui", "every-stage-cached", "repro --tui --dry-run"),
        _GridCase("tui", "every-stage-cached", "repro --tui --explain"),
        _GridCase("tui", "a-stage-to-run", "run test/value --tui --dry-run"),
        _GridCase("tui", "a-stage-to-run", "run test/value --tui --explain"),
    ]
    return found


_SELECTED = helpers.seeded_cases(_FULL, _fixed())

# The cases of the range alone: a read-fault case of it makes every fault at every path
_SEEDED = helpers.seeded_cases(_FULL, [])


def _selected(test: str) -> list[_GridCase]:
    return [case for case in _SELECTED if case.test == test]


def _step_predictions(cases: list[_GridCase]) -> dict[_GridCase, tuple[str, ...]]:
    """The predictions (of ``_PREDICTIONS``) each step case of ``cases`` traces beside its run:
    both for a case of the range ``PIVOT_DIFFERENTIAL_SEEDS`` names, else one, the one the cases
    before it of its surface took least (the first on a tie)."""
    taken = collections.Counter[tuple[str, str]]()
    found = dict[_GridCase, tuple[str, ...]]()
    for case in cases:
        if case.test != "steps":
            continue
        if case in _SEEDED:
            found[case] = _PREDICTIONS
            continue
        surface = _STEP_ROWS[case.row].surface
        flag = min(_PREDICTIONS, key=lambda flag: taken[surface, flag])
        taken[surface, flag] += 1
        found[case] = (flag,)
    return found


def _step_params() -> list[ParameterSet]:
    """The step guard's cases, as its parameters ``command``, ``pipeline``, ``settings``,
    ``mode`` and ``predictions``."""
    params: list[ParameterSet] = []
    for case, predictions in _step_predictions(_SELECTED).items():
        step = _STEP_ROWS[case.row]
        params.append(
            pytest.param(
                step.command,
                step.pipeline,
                step.settings,
                _MODES[case.variant],
                predictions,
                id=f"{case.row}-{case.variant}",
            )
        )
    return params


def _predictions(test: str) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Each row of ``test`` the cases hold, with the arguments of each prediction they run."""
    found = dict[str, tuple[tuple[str, ...], ...]]()
    for case in _selected(test):
        found[case.row] = (*found.get(case.row, ()), tuple(case.variant.split(" ")))
    return found


def _covered(cases: list[_GridCase]) -> set[str]:
    """What ``cases`` hold between them: each row of each test but the step guard, each value of
    each dimension of the step guard's rows (``_step_values``), each surface of the step guard
    in each mode, and each prediction."""
    steps = [case for case in cases if case.test == "steps"]
    return {
        *(f"{case.test} {case.row}" for case in cases if case.test != "steps"),
        *(value for case in steps for value in _step_values(_STEP_ROWS[case.row])),
        *(f"{_STEP_ROWS[case.row].surface} {case.variant}" for case in steps),
        *(
            f"prediction {case.variant}"
            for case in cases
            if case.test in ("workers", "metric", "tui")
        ),
    }


@pytest.fixture
def remote(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> str:
    """A fresh bucket on the in-process moto server (``buckets.reached_s3_bucket``), as the URL
    of a remote that this process's environment reaches."""
    return buckets.reached_s3_bucket(moto_services["s3"], monkeypatch).remote.url


@pytest.mark.parametrize(("command", "pipeline", "settings", "mode", "predictions"), _step_params())
def test_each_prediction_takes_its_runs_steps_to_the_start(
    runner: CliRunner,
    tmp_path: pathlib.Path,
    remote: str,
    command: tuple[str, ...],
    pipeline: str,
    settings: dict[str, object],
    mode: tuple[str, ...],
    predictions: tuple[str, ...],
) -> None:
    """`pivot repro` and `pivot run`, in text and JSON mode, untargeted and targeted (a stage, a
    mapped stage, an instance of one, an output path, a name nothing resolves), in leave-out
    mode (`--all --keep-going`), with `remote.run_cache` or `remote.push_on_repro` on and the
    project's one remote usable, with `--checkout-missing`, and the first run of a watch
    session (`--watch`) and of a serve session (`--watch --serve`), take each step that can
    refuse, with the arguments it decides by, in the order and with the outcome that each
    prediction of them (`--dry-run`, `--explain`) takes it, up to the run's start
    (`engine.start.plan`); and after the run leaves its prediction's path, it takes no such step
    before that start. The normal test job runs a covering set of the rows (`_STEP_FIXED`): each
    value of each of their dimensions (`_step_values`) and each surface in each mode, each case
    with one of `predictions`, each surface with each in turn (`_step_predictions`); the rest of
    the full grid runs under `PIVOT_DIFFERENTIAL_SEEDS`.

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
    (`engine.Engine._fingerprint_watched_stages`, with `snapshot.snapshot_error`, which it runs
    for each stage in a worker thread, and `snapshot.params_error`), which refuses nothing: an
    error leaves the session logging and waiting for a reload. A prediction takes that snapshot as
    `start.plan`'s first step, and the test checks that it makes each check the session made
    before its start, each stage's fingerprint and params.yaml, in the same order (`_snapshots`),
    so the exemption hides no dropped check. Also exempt are the run's JSONL output
    (`cli_helpers.emit_jsonl`), whose failure is a failed write, and the choice of the view a
    read goes through (`lock.view_of`), which the start's steps call by name but which refuses
    nothing: a module's first classification in this process (`fingerprint.is_user_code`, which
    each discovery asks of every loaded module) reads the disk through it, so whether a command
    calls it before its start depends on what the commands before it in this process imported.
    Each traced command forgets the project root and the installed-distribution reads first
    (`_helper_as_a_new_process`), as a new process does, but the modules imported before it stay
    loaded.
    Usage errors (exit 2) are excluded by their class, `--fail-fast` beside `--keep-going` among
    them: `pivot repro --explain` takes that pair (exit 0), as the way it leaves leave-out mode,
    where the run and `--dry-run` refuse it.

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
        for flag in predictions:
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

    _helper_as_a_new_process()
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
        pytest.param(("status",), {"decision_plan", "plan"}, id="status"),
    ],
)
def test_the_start_and_the_decision_plan_each_take_every_step_of_the_one_tuple(
    mock_discovery: compose.Pipeline, runner: CliRunner, command: tuple[str, ...], plans: set[str]
) -> None:
    """The start that a prediction of `pivot repro` makes (`start.plan`) and the plan that
    `pivot status` decides with (`start.decision_plan`) each take every step of `start.STEPS`,
    once, in its order, on a chain that passes every check: the steps the guard above reads
    from that tuple (`_start_steps`) are the steps of both, so a step added to the tuple is a
    step of each. `pivot status` also asks the run's start, read-only, whether it refuses before
    any stage (`start.plan`, from `cli.status._left_by_the_run`), for its orphan and lock-file
    reports, and that start takes every step too."""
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
    owner_access.restore_owner_access(root)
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
    ("command", "whole"),
    [
        pytest.param(_FAULT_COMMANDS[case.row], case in _SEEDED, id=case.row)
        for case in _selected("read-faults")
    ],
)
def test_each_prediction_ends_as_its_run_under_each_read_fault_on_the_way_to_the_start(
    runner: CliRunner, tmp_path: pathlib.Path, command: tuple[str, ...], whole: bool
) -> None:
    """Under each fault a read shows (`read_faults._FAULTS`, as `test_start_writes_agree` makes
    them at the start's reads), at each path that `pivot repro` or `pivot run`, or a prediction
    of it (`--dry-run`, `--explain`), reads on its thread from its entry to the run's start
    outside the exemptions, and a read-only mount at each directory one reads or writes there
    (`_outcome`, whose `_WayRecorder` records them), each prediction reaches the start where
    the run does, and refuses as the run does where it does not. So a read that refuses with no
    `raise` of its own (an `OSError` of an open or a stat, an error of the state database's
    open), which the trace counts no step for, refuses alike in each. Each command runs in text
    mode on the chain project as it was before the first of them, with the fault made anew.
    Unless the case is ``whole``, one of the range ``PIVOT_DIFFERENTIAL_SEEDS`` names, the
    faults made are a covering set of them (`read_faults._helper_to_make`): each path once, and
    each fault at least once, each held to one prediction, taken in turn."""
    with isolated_pivot_dir(runner, tmp_path) as root:
        _write_project(root, _CHAIN_PIPELINE, {})
        runner.invoke(cli.cli, [*command, "--dry-run"])
        pristine = tmp_path / "pristine"
        shutil.copytree(root, pristine, symlinks=True)
        argvs = [list(command), *([*command, flag] for flag in _PREDICTIONS)]
        cases = read_faults._helper_to_make(
            _fault_cases(
                pristine, [_outcome_under(runner, argv, root, pristine)[1] for argv in argvs]
            ),
            whole=whole,
        )

        departures = list[str]()
        held = set[str]()
        for index, case in enumerate(cases):
            ran = _outcome_under(runner, list(command), root, pristine, case)[0]
            flags = _PREDICTIONS if whole else (_PREDICTIONS[index % len(_PREDICTIONS)],)
            held.update(flags)
            for flag in flags:
                outcome = _outcome_under(runner, [*command, flag], root, pristine, case)[0]
                if outcome != ran:
                    departures.append(
                        f"{case[0]} at {case[1]}: the run ends {ran}, {flag} {outcome}"
                    )

    assert cases, "the commands read nothing on their way to the start"
    assert held == set(_PREDICTIONS), held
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


@pytest.mark.parametrize("mode", [pytest.param(args, id=name) for name, args in _MODES.items()])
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


def _start_copy(root: pathlib.Path) -> pathlib.Path:
    """A copy of the project at ``root`` as it is now, in a directory of its own beside it, for
    one command to start from."""
    copied = pathlib.Path(tempfile.mkdtemp(dir=root.parent)) / root.name
    shutil.copytree(root, copied, symlinks=True)
    return copied


def _unseeded(tmp_path: pathlib.Path) -> None:
    agreement._project(tmp_path)


def _seeded(tmp_path: pathlib.Path) -> None:
    agreement._seed(agreement._project(tmp_path))


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "command-start-path-projects")


def _value_project(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, *, cached: bool
) -> pathlib.Path:
    """``agreement._project``'s value pipeline, run once (``agreement._seed``) where ``cached``,
    built once a session and copied into ``tmp_path``; its root."""
    build = _seeded if cached else _unseeded
    return projects.git_project(build.__name__, build, tmp_path)[0]


@pytest.mark.parametrize(
    ("hiding", "cached", "predictions"),
    [
        pytest.param(*_WORKER_ROWS[row], predictions, id=row)
        for row, predictions in _predictions("workers").items()
    ],
)
def test_each_prediction_refuses_a_hidden_dependency_where_its_run_starts_workers(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    hiding: bool,
    cached: bool,
    predictions: tuple[tuple[str, ...], ...],
) -> None:
    """A project file that would hide a module Pivot's workers import (`json.py`) refuses the
    run once a stage goes to a worker, whose pool checks what its workers would import before it
    starts them; each prediction of that run refuses alike, before any stage. A run whose every
    stage is cached starts no worker, so neither it nor a prediction refuses, and without such a
    file nothing refuses. Each command starts from a copy of its own of the project as set up
    here (``_start_copy``), so each prediction meets the tree its run starts from. The case runs
    ``predictions``, each beside its run (``_PREDICTED_RUNS``)."""
    root = _value_project(projects, tmp_path, cached=cached)
    if hiding:
        (root / "json.py").write_text("")

    ran = {
        args: _error(agreement._cli(_start_copy(root), *args))
        for args in {_PREDICTED_RUNS[prediction] for prediction in predictions}
    }

    refuses = hiding and not cached
    for args, refused in ran.items():
        assert refused[0] == int(refuses), (args, refused)
        assert ("json.py" in refused[1]) == refuses, (args, refused)
    for args in predictions:
        predicted = agreement._cli(_start_copy(root), *args)
        assert _error(predicted) == ran[_PREDICTED_RUNS[args]], (
            args,
            predicted.stdout + predicted.stderr,
        )
        if refuses:
            assert "test/value" not in predicted.stdout, (args, predicted.stdout)


@pytest.mark.parametrize(
    "predictions",
    [pytest.param(predictions, id=row) for row, predictions in _predictions("metric").items()],
)
def test_each_prediction_refuses_a_hidden_dependency_where_a_deleted_metric_goes_to_a_worker(
    tmp_path: pathlib.Path, predictions: tuple[tuple[str, ...], ...]
) -> None:
    """The metric pipeline's one stage, its metric output deleted while the cache holds an object
    at its locked hash (a tracked file of the same bytes): the run never restores a metric, so the
    stage goes to a worker, and the run refuses at its pool start over a project file that hides
    a module its workers import (`json.py`). Each prediction of ``predictions`` decides the stage
    `run` and refuses as its run (``_PREDICTED_RUNS``) does, before any stage."""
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
        for args in {_PREDICTED_RUNS[prediction] for prediction in predictions}
    }

    for args, refused in ran.items():
        assert refused[0] == 1, (args, refused)
        assert "json.py" in refused[1], (args, refused)
    for args in predictions:
        predicted = agreement._cli(_start_copy(root), *args)
        assert _error(predicted) == ran[_PREDICTED_RUNS[args]], (
            args,
            predicted.stdout + predicted.stderr,
        )
        assert "test/value" not in predicted.stdout, (args, predicted.stdout)


@pytest.mark.parametrize(
    ("cached", "predictions"),
    [
        pytest.param(_TUI_ROWS[row], predictions, id=row)
        for row, predictions in _predictions("tui").items()
    ],
)
def test_each_tui_prediction_refuses_a_hidden_dependency_before_its_start(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    cached: bool,
    predictions: tuple[tuple[str, ...], ...],
) -> None:
    """A `--tui` run checks before its start, whatever its stages' outcomes, that no project file
    hides a module its resource trackers' children import, so with `selectors.py` in the root it
    refuses before any stage even where every stage is cached; each `--tui` prediction refuses
    alike. Each run refuses before its terminal interface starts. Each command starts from a
    copy of its own of the project as set up here (``_start_copy``). The case runs
    ``predictions``, each beside its run (``_TUI_PREDICTED_RUNS``)."""
    root = _value_project(projects, tmp_path, cached=cached)
    # `multiprocessing` imports `selectors` (through `socket`) in the trackers' children; whether
    # they import `json` depends on what the environment's startup imports
    (root / "selectors.py").write_text("")

    ran = {
        args: _error(agreement._cli(_start_copy(root), *args))
        for args in {_TUI_PREDICTED_RUNS[prediction] for prediction in predictions}
    }

    for args, refused in ran.items():
        assert refused[0] == 1, (args, refused)
        assert "selectors.py" in refused[1], (args, refused)
    for args in predictions:
        predicted = agreement._cli(_start_copy(root), *args)
        assert _error(predicted) == ran[_TUI_PREDICTED_RUNS[args]], (
            args,
            predicted.stdout + predicted.stderr,
        )
        assert "test/value" not in predicted.stdout, (args, predicted.stdout)


def test_command_start_path_fixed_cases_cover_every_row_dimension_mode_and_prediction() -> None:
    """The fixed cases (``_fixed``) are cases of the full grid and hold between them each row of
    each test but the step guard, each value of each dimension of the step guard's rows, each
    surface of the step guard in each mode, and each prediction of ``_PREDICTED_RUNS`` and
    ``_TUI_PREDICTED_RUNS`` (``_covered``) that the full grid holds, each of
    ``_PREDICTED_RUNS`` on a row whose run refuses; the step cases trace each surface with each
    prediction (``_step_predictions``); the cases this run takes (``_SELECTED``) hold each of
    them; and a set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid, at least one."""
    fixed = _fixed()
    outside = helpers.seeded_range_outside(_FULL)
    refusing = {
        case.variant
        for case in fixed
        if case.test == "metric"
        or (case.test == "workers" and _WORKER_ROWS[case.row] == (True, False))
    }
    traced = {
        (_STEP_ROWS[case.row].surface, flag)
        for case, flags in _step_predictions(fixed).items()
        for flag in flags
    }

    assert [str(case) for case in fixed if case not in _FULL] == []
    assert sorted(_covered(_FULL) - _covered(fixed)) == []
    assert refusing == {_name(prediction) for prediction in _PREDICTED_RUNS}
    assert traced == {(row.surface, flag) for row in _STEP_ROWS.values() for flag in _PREDICTIONS}
    assert [str(case) for case in fixed if case not in _SELECTED] == []
    assert outside is None, outside
