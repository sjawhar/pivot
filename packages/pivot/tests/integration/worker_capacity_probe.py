from __future__ import annotations

import argparse
import dataclasses
import enum
import functools
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

GUARD_S = 120

RESOURCE_PIPELINE = """\
import time

from pivot.compose import Pipeline, stage


@stage
def source() -> str:
    return "source"


@stage(resources={"local_grade": 1})
def grade(value: str) -> str:
    time.sleep(0.5)
    return value


with Pipeline("resources") as pipeline:
    shared = source()
    for index in range(4):
        with pipeline.variant(str(index)):
            grade(shared)
"""

_HELD_RESOURCE_PIPELINE = """\
from pivot import StageParams
from pivot.compose import Pipeline, stage
import capacity_support


class GradeParams(StageParams):
    index: int


@stage
def source() -> str:
    capacity_support.hold_pid("source.entered", "source.release")
    return "source"


@stage(resources={"local_grade": 1})
def grade(value: str, params: GradeParams) -> str:
    capacity_support.hold_pid(f"consumer{params.index}.entered", "consumer.release")
    return value


with Pipeline("resources") as pipeline:
    shared = source()
    for index in range(4):
        with pipeline.variant(str(index)):
            grade(shared, params=GradeParams(index=index))
"""

# Levels {lone, source} and {left, right}: the widest level is 2, but lone, left and right can
# all run at once.
WIDTH_PIPELINE = """\
from pivot.compose import Pipeline, stage


@stage
def lone() -> str:
    return "lone"


@stage
def source() -> str:
    return "source"


@stage
def left(value: str) -> str:
    return value + " left"


@stage
def right(value: str) -> str:
    return value + " right"


with Pipeline("width") as pipeline:
    lone()
    shared = source()
    left(shared)
    right(shared)
"""

# WIDTH_PIPELINE's shape with file barriers: lone, left and right each hold a worker until the
# controller has seen all three alive together, so only real growth past the initial replay
# prediction of two lets the run finish.
GROWTH_PIPELINE = """\
import capacity_support

from pivot.compose import Pipeline, stage


@stage
def lone() -> str:
    capacity_support.hold_pid("lone.entered", "release", guard=150)
    return "lone"


@stage
def source() -> str:
    capacity_support.wait_path(capacity_support.marker("lone.entered"), guard=150)
    return "source"


@stage
def left(value: str) -> str:
    capacity_support.hold_pid("left.entered", "release", guard=150)
    return value + " left"


@stage
def right(value: str) -> str:
    capacity_support.hold_pid("right.entered", "release", guard=150)
    return value + " right"


with Pipeline("width") as pipeline:
    lone()
    shared = source()
    left(shared)
    right(shared)
"""

NESTED_PIPELINE = """\
import os
import pathlib

import loky
from pivot.compose import Pipeline, stage


def nested_value() -> str:
    pid = os.getpid()
    pathlib.Path("nested.pid").write_text(str(pid))
    return f"nested {pid}"


@stage
def outer() -> str:
    with loky.ProcessPoolExecutor(max_workers=1) as pool:
        result = pool.submit(nested_value).result(timeout=120)
    pathlib.Path("outer.pid").write_text(str(os.getpid()))
    return result


with Pipeline("nested") as pipeline:
    outer()
"""


class CapacityMode(enum.Enum):
    """The protocol of one probe run. ``PIVOT_TEST_CAPACITY_MODE`` sends its value to the hook."""

    ORDINARY = "ordinary"
    CAUSE = "cause"
    GROWTH = "growth"


class CapacityCase(TypedDict):
    id: str
    source: str
    pytest_source: str
    pytest_mode: CapacityMode
    config: str
    expected_workers: int
    outputs: dict[str, str]


def _capacity_case(
    name: str,
    source: str,
    config: str,
    workers: int,
    *,
    pytest_source: str | None = None,
    pytest_mode: CapacityMode = CapacityMode.ORDINARY,
) -> CapacityCase:
    return CapacityCase(
        id=name,
        source=source,
        pytest_source=source if pytest_source is None else pytest_source,
        pytest_mode=pytest_mode,
        config=config,
        expected_workers=workers,
        outputs={
            "data/resources/source.txt": "source",
            **{f"data/resources/grade@{i}.txt": "source" for i in range(4)},
        },
    )


CAPACITY_CASES = (
    _capacity_case(
        "two-slots",
        RESOURCE_PIPELINE,
        "core:\n  max_workers: 8\nresources:\n  local_grade: 2\n",
        2,
        pytest_source=_HELD_RESOURCE_PIPELINE,
        pytest_mode=CapacityMode.CAUSE,
    ),
    _capacity_case(
        "one-slot",
        RESOURCE_PIPELINE,
        "core:\n  max_workers: 8\nresources:\n  local_grade: 1\n",
        1,
    ),
    _capacity_case(
        "resource-free",
        RESOURCE_PIPELINE.replace('@stage(resources={"local_grade": 1})', "@stage"),
        "core:\n  max_workers: 8\n",
        4,
    ),
    _capacity_case(
        "one-worker",
        RESOURCE_PIPELINE,
        "core:\n  max_workers: 1\nresources:\n  local_grade: 2\n",
        1,
    ),
    _capacity_case(
        "three-slots",
        RESOURCE_PIPELINE,
        "core:\n  max_workers: 8\nresources:\n  local_grade: 3\n",
        3,
    ),
    _capacity_case("implicit-one-slot", RESOURCE_PIPELINE, "core:\n  max_workers: 8\n", 1),
    _capacity_case(
        "two-workers",
        RESOURCE_PIPELINE,
        "core:\n  max_workers: 2\nresources:\n  local_grade: 2\n",
        2,
    ),
)

GROWTH_OUTPUTS = {
    "data/width/lone.txt": "lone",
    "data/width/source.txt": "source",
    "data/width/left.txt": "source left",
    "data/width/right.txt": "source right",
}

# Imported by every Python process the command starts: each loky worker records when it started.
# With PIVOT_TEST_CHECKS_AFTER_TUI set, the pivot process's engine checks the tracked files only
# once the TUI has mounted, the order a busy machine sometimes gives.
WORKER_LOG_HOOK = """\
import os
import sys
import time
import capacity_support as _capacity


def _log(event):
    with open(os.environ["PIVOT_TEST_WORKER_LOG"], "a") as log:
        log.write(f"{event} {time.time()}\\n")


if _capacity.is_loky_launcher(sys.orig_argv):
    _log("worker")
elif (
    len(sys.orig_argv) > 1
    and os.path.basename(sys.orig_argv[1]) == "pivot"
    and os.environ.get("PIVOT_TEST_CHECKS_AFTER_TUI")
):
    import threading

    import anyio
    import pivot_tui.run
    from pivot.engine import engine

    _mounted = threading.Event()
    _on_mount = pivot_tui.run.PivotApp.on_mount
    _orchestrate_execution = engine.Engine._orchestrate_execution

    async def _marked_on_mount(self):
        _mounted.set()
        await _on_mount(self)

    async def _orchestrate_execution_after_tui(self, *args, **kwargs):
        # The run checks the tracked files first, so it checks them after the TUI started.
        with anyio.fail_after(60):
            while not _mounted.is_set():
                await anyio.sleep(0.01)
        _log("held")
        return await _orchestrate_execution(self, *args, **kwargs)

    pivot_tui.run.PivotApp.on_mount = _marked_on_mount
    engine.Engine._orchestrate_execution = _orchestrate_execution_after_tui
"""

_DETAIL_HOOK = """

_capacity.record_detail("process_start", argv=sys.orig_argv)
if (
    len(sys.orig_argv) > 1
    and os.path.basename(sys.orig_argv[1]) == "pivot"
    and "PIVOT_TEST_CAPACITY_MODE" in os.environ
):
    from pivot.engine import engine as _engine, worker_pool as _worker_pool

    _mode = _capacity.CapacityMode(os.environ["PIVOT_TEST_CAPACITY_MODE"])
    _original_submit = _worker_pool.WorkerPool.submit
    # Ready consumers settle side by side, so either may reach the pool first: the second one
    # submitted waits until the first one runs, so it needs a worker of its own
    _consumers = []

    def _observed_submit(self, fn, /, *args, **kwargs):
        stage = args[0] if args and isinstance(args[0], str) else None
        consumer = (
            _mode is _capacity.CapacityMode.CAUSE
            and stage is not None
            and stage.startswith("resources/grade@")
        )
        if consumer and len(_consumers) == 1:
            first = _consumers[0].rpartition("@")[2]
            _capacity.wait_path(_capacity.marker(f"consumer{first}.entered"))
        result = _original_submit(self, fn, *args, **kwargs)
        spawned = sorted(self._executor._processes)
        _capacity.record_detail("workers_spawned", stage=stage, workers=spawned)
        _capacity.wait_for_worker_starts(
            _capacity.detail_path(), set(spawned), os.getpid()
        )
        if consumer:
            _consumers.append(stage)
            if len(_consumers) == 2:
                _capacity.marker("consumers.submitted").write_text("ready")
        return result

    _worker_pool.WorkerPool.submit = _observed_submit
    _initialize = _engine.Engine._initialize_orchestration

    async def _observed_initialize(self, *args, **kwargs):
        result = await _initialize(self, *args, **kwargs)
        _capacity.record_detail("initial_prediction", workers=self._first_submission_workers)
        return result

    _engine.Engine._initialize_orchestration = _observed_initialize
    if _mode is _capacity.CapacityMode.CAUSE:
        import multiprocessing.managers as _managers

        _original_barrier = _managers.SyncManager.Barrier

        def _held_barrier(self, parties, action=None, timeout=None):
            assert parties == 1, parties
            return _original_barrier(
                self, 1,
                action=_capacity.FileLatch(
                    str(_capacity.marker("ping.entered")),
                    str(_capacity.marker("ping.release")),
                ),
                timeout=timeout,
            )

        _managers.SyncManager.Barrier = _held_barrier
"""


@dataclasses.dataclass(frozen=True)
class FileLatch:
    entered: str
    release: str

    def __call__(self, *_args: object) -> None:
        write_marker(pathlib.Path(self.entered), str(os.getpid()))
        wait_path(self.release)


def marker(name: str) -> pathlib.Path:
    return pathlib.Path(os.environ["PIVOT_TEST_CAPACITY_DIR"]) / name


def write_marker(path: pathlib.Path, value: str) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value)
    temporary.replace(path)


def wait_path(path: str | pathlib.Path, *, guard: float = GUARD_S) -> None:
    target = pathlib.Path(path)
    deadline = time.monotonic() + guard
    while not target.exists():
        assert time.monotonic() < deadline, f"no {target} after {guard:g} seconds"
        time.sleep(0.01)


def hold_pid(entered: str, release: str, *, guard: float = GUARD_S) -> int:
    write_marker(marker(entered), str(os.getpid()))
    wait_path(marker(release), guard=guard)
    return os.getpid()


def detail_path() -> pathlib.Path:
    return pathlib.Path(os.environ["PIVOT_TEST_WORKER_LOG"] + ".trace")


def record_detail(event: str, **values: object) -> None:
    row = dict(event=event, pid=os.getpid(), ppid=os.getppid(), at=time.monotonic(), **values)
    data = (json.dumps(row) + "\n").encode()
    fd = os.open(detail_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        assert os.write(fd, data) == len(data), "short observer write"
    finally:
        os.close(fd)


def logging_vars(tmp_path: pathlib.Path) -> tuple[dict[str, str], pathlib.Path]:
    """Add the shared worker hook, a private cache and a colour terminal to a CLI environment."""
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "capacity_support.py").write_text(pathlib.Path(__file__).read_text())
    (hook / "sitecustomize.py").write_text(WORKER_LOG_HOOK + _DETAIL_HOOK)
    worker_log = tmp_path / "workers.log"
    extra = {
        "PIVOT_CACHE_DIR": str(tmp_path / "cache"),
        "TERM": "xterm-256color",
        "PYTHONPATH": os.pathsep.join(filter(None, [str(hook), os.environ.get("PYTHONPATH")])),
        "PIVOT_TEST_WORKER_LOG": str(worker_log),
        "PIVOT_TEST_CAPACITY_DIR": str(tmp_path),
    }
    return extra, worker_log


def started_workers(worker_log: pathlib.Path) -> int:
    """Read the two-field launch log; missing or malformed logs fail."""
    events = [line.split() for line in worker_log.read_text().splitlines()]
    assert events, f"empty worker log: {worker_log}"
    for event in events:
        assert len(event) == 2, f"malformed launch: {event}"
        assert event[0] in ("worker", "held"), f"unknown raw observer event: {event}"
        assert math.isfinite(float(event[1])), f"invalid launch time: {event}"
    return sum(event == "worker" for event, _at in events)


class ProcessStart(TypedDict):
    event: str
    pid: int
    ppid: int
    argv: list[str]
    at: float


def read_details(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = list[dict[str, Any]]()
    for line in path.read_text().splitlines():
        row: object = json.loads(line)
        assert isinstance(row, dict) and isinstance(row["event"], str), row
        rows.append(cast("dict[str, Any]", row))
    assert rows, f"empty observer log: {path}"
    return rows


def process_starts(path: pathlib.Path) -> list[ProcessStart]:
    starts = list[ProcessStart]()
    for row in read_details(path):
        # Diagnostics do not have argv, and are never launch records.
        if row["event"] != "process_start":
            continue
        pid, ppid, argv, at = row["pid"], row["ppid"], row["argv"], row["at"]
        assert type(pid) is int and pid > 0, row
        assert type(ppid) is int and ppid > 0, row
        assert isinstance(argv, list) and argv, row
        assert all(isinstance(arg, str) for arg in argv), row
        assert type(at) in (int, float) and math.isfinite(at), row
        starts.append(
            ProcessStart(
                event="process_start",
                pid=pid,
                ppid=ppid,
                argv=cast("list[str]", argv),
                at=float(at),
            )
        )
    assert starts, f"no process_start record: {path}"
    pids = [row["pid"] for row in starts]
    assert len(pids) == len(set(pids)), f"duplicate launch identities: {starts}"
    return starts


def is_loky_launcher(argv: Sequence[str]) -> bool:
    return list(argv[1:3]) in (
        ["-m", "loky.backend.popen_loky_posix"],
        ["-m", "joblib.externals.loky.backend.popen_loky_posix"],
    )


def direct_workers(path: pathlib.Path, coordinator_pid: int) -> list[ProcessStart]:
    starts = process_starts(path)
    coordinator = [row for row in starts if row["pid"] == coordinator_pid]
    assert len(coordinator) == 1, f"missing original coordinator {coordinator_pid}: {starts}"
    return [
        row for row in starts if row["ppid"] == coordinator_pid and is_loky_launcher(row["argv"])
    ]


def wait_until(done: Callable[[], bool], what: str, *, guard: float = GUARD_S) -> None:
    deadline = time.monotonic() + guard
    while not done():
        assert time.monotonic() < deadline, f"{what} after {guard:g} seconds"
        time.sleep(0.01)


def _started_pids(path: pathlib.Path, coordinator: int) -> set[int]:
    if not path.exists():
        return set[int]()
    return {row["pid"] for row in direct_workers(path, coordinator)}


def wait_for_worker_starts(path: pathlib.Path, pids: set[int], coordinator: int) -> None:
    wait_until(
        lambda: pids <= _started_pids(path, coordinator),
        f"workers {sorted(pids)} did not reach their startup markers",
    )


def live_identity(pid: int, coordinator: int) -> dict[str, object]:
    stat = pathlib.Path(f"/proc/{pid}/stat").read_bytes()
    fields = stat[stat.rindex(b")") + 2 :].split()
    assert fields[0] != b"Z", f"worker {pid} is a zombie"
    assert int(fields[1]) == coordinator, f"worker {pid} is not a direct child of {coordinator}"
    argv = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    command = [arg.decode() for arg in argv if arg]
    assert is_loky_launcher(command), f"not a loky launcher: {pid}: {command}"
    return {"pid": pid, "ppid": coordinator, "started": fields[19].decode(), "argv": command}


def _running_marker(proc: subprocess.Popen[str], path: pathlib.Path) -> bool:
    assert proc.poll() is None, f"pivot exited {proc.returncode} before {path}"
    return path.exists()


def _control_cause(proc: subprocess.Popen[str], out: pathlib.Path) -> None:
    for name in ("source.entered", "ping.entered"):
        wait_until(functools.partial(_running_marker, proc, out / name), f"no {name}")
    (out / "source.release").write_text("")
    wait_until(
        functools.partial(_running_marker, proc, out / "consumers.submitted"),
        "second consumer was not submitted",
    )
    records = direct_workers(out / "workers.log.trace", proc.pid)
    identities = [live_identity(row["pid"], proc.pid) for row in records]
    (out / "held-workers.json").write_text(json.dumps(identities, indent=2))


def _control_growth(proc: subprocess.Popen[str], out: pathlib.Path) -> None:
    names = ("lone.entered", "left.entered", "right.entered")
    wait_until(
        lambda: all(_running_marker(proc, out / name) for name in names),
        "three-worker barrier was not reached",
    )
    pids = {int((out / name).read_text()) for name in names}
    assert len(pids) == 3, f"three-worker barrier requires distinct workers: {pids}"
    wait_for_worker_starts(out / "workers.log.trace", pids, proc.pid)
    identities = [live_identity(pid, proc.pid) for pid in sorted(pids)]
    (out / "held-workers.json").write_text(json.dumps(identities, indent=2))
    predictions = [
        row["workers"]
        for row in read_details(out / "workers.log.trace")
        if row["event"] == "initial_prediction"
    ]
    assert predictions == [2], f"initial replay prediction must be two: {predictions}"


def prepare_project(out: pathlib.Path, source: str, config: str) -> pathlib.Path:
    root = out / "project"
    root.mkdir()
    (root / ".git").mkdir()
    (root / ".pivot").mkdir()
    (root / "pipeline.py").write_text(source)
    (root / ".pivot" / "config.yaml").write_text(config)
    return root


class ProbeResult(TypedDict):
    kind: Literal["pass", "worker-count-mismatch", "error"]
    observed_workers: int | None
    expected_workers: int
    outputs_ok: bool
    command_returncode: int | None


class CommandObservation(TypedDict):
    project_root: pathlib.Path
    coordinator_pid: int
    direct_launches: list[ProcessStart]
    raw_launch_count: int
    command_returncode: int


class CommandError(Exception):
    """A failed probe of the CLI. ``returncode`` is the exit status the probe observed, or None
    when it observed none."""

    returncode: int | None

    def __init__(self, message: str, returncode: int | None) -> None:
        super().__init__(message)
        self.returncode = returncode


def run_command(
    pivot: pathlib.Path,
    out: pathlib.Path,
    source: str,
    config: str,
    *,
    mode: CapacityMode = CapacityMode.ORDINARY,
    env: Mapping[str, str] | None = None,
) -> CommandObservation:
    """Run a fresh installed CLI and retain its inputs, logs and launch observations."""
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    command_returncode: int | None = None
    try:
        assert pivot.is_absolute() and pivot.is_file(), f"not an installed executable: {pivot}"
        root = prepare_project(out, source, config)
        extra, worker_log = logging_vars(out)
        extra["PIVOT_TEST_CAPACITY_MODE"] = mode.value
        home = out / "home"
        tmp = out / "tmp"
        home.mkdir()
        tmp.mkdir()
        if env is None:
            child_env = {
                "PATH": os.pathsep.join((str(pivot.parent), "/usr/bin", "/bin")),
                "HOME": str(home),
                "TMPDIR": str(tmp),
                "XDG_CACHE_HOME": str(out / "xdg-cache"),
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
            }
            child_env.update(extra)
            child_env["PYTHONPATH"] = str(out / "hook")
        else:
            child_env = dict(env)
            child_env.update(extra)
        argv = [str(pivot), "repro"]
        (out / "argv.json").write_text(json.dumps(argv, indent=2))
        recorded_env = {
            key: value
            for key, value in child_env.items()
            if key in extra or key in ("PATH", "HOME", "TMPDIR", "XDG_CACHE_HOME", "LANG", "LC_ALL")
        }
        (out / "environment.json").write_text(json.dumps(recorded_env, indent=2))
        with (
            (out / "stdout.txt").open("w") as stdout,
            (out / "stderr.txt").open("w") as stderr,
            subprocess.Popen(
                argv,
                cwd=root,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                text=True,
            ) as proc,
        ):
            try:
                (out / "coordinator.pid").write_text(str(proc.pid))
                match mode:
                    case CapacityMode.CAUSE:
                        _control_cause(proc, out)
                    case CapacityMode.GROWTH:
                        _control_growth(proc, out)
                    case CapacityMode.ORDINARY:
                        pass
            finally:
                for name in ("source.release", "ping.release", "consumer.release", "release"):
                    (out / name).touch()
                try:
                    command_returncode = proc.wait(timeout=GUARD_S)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        command_returncode = proc.wait(timeout=GUARD_S)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        command_returncode = proc.wait(timeout=GUARD_S)
                    raise
        output = (out / "stdout.txt").read_text() + (out / "stderr.txt").read_text()
        assert command_returncode == 0, output
        assert "Error in sitecustomize" not in output, output
        records = direct_workers(worker_log.with_suffix(".log.trace"), proc.pid)
        assert records, "no direct stage-worker observations"
        return CommandObservation(
            project_root=root,
            coordinator_pid=proc.pid,
            direct_launches=records,
            raw_launch_count=started_workers(worker_log),
            command_returncode=command_returncode,
        )
    except (AssertionError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        (out / "assertion.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise CommandError(str(error), command_returncode) from error


def run_case(
    pivot: pathlib.Path,
    out: pathlib.Path,
    source: str,
    config: str,
    outputs: Mapping[str, str],
    expected_workers: int,
    *,
    mode: CapacityMode = CapacityMode.ORDINARY,
    env: Mapping[str, str] | None = None,
) -> ProbeResult:
    """Run one fresh installed CLI and retain evidence, including on a failed assertion."""
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result = ProbeResult(
        kind="error",
        observed_workers=None,
        expected_workers=expected_workers,
        outputs_ok=False,
        command_returncode=None,
    )
    try:
        observation = run_command(pivot, out, source, config, mode=mode, env=env)
        root = observation["project_root"]
        records = observation["direct_launches"]
        result["command_returncode"] = observation["command_returncode"]
        result["observed_workers"] = len(records)
        raw_count = observation["raw_launch_count"]
        assert raw_count == len(records), (
            f"raw and direct launches disagree: {raw_count}: {records}"
        )
        observed = dict[str, str]()
        for name in outputs:
            observed[name] = (root / name).read_text()
        (out / "outputs.json").write_text(json.dumps(observed, indent=2))
        assert observed == dict(outputs), f"wrong outputs: {observed}"
        result["outputs_ok"] = True
        result["kind"] = "worker-count-mismatch"
        assert len(records) == expected_workers, (
            f"expected {expected_workers} direct stage workers, observed {len(records)}: {records}"
        )
        result["kind"] = "pass"
        return result
    except CommandError as error:
        result["command_returncode"] = error.returncode
        raise
    except (AssertionError, OSError, ValueError) as error:
        (out / "assertion.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise
    finally:
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("matrix", "cause", "growth"))
    parser.add_argument("--pivot", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--case", choices=[case["id"] for case in CAPACITY_CASES])
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    pivot = cast("pathlib.Path", args.pivot).absolute()
    out = cast("pathlib.Path", args.out).resolve()
    assert args.repeat > 0, "--repeat must be positive"
    failures = list[str]()
    if args.command == "matrix":
        selected = [case for case in CAPACITY_CASES if args.case in (None, case["id"])]
        for case in selected:
            for index in range(args.repeat):
                target = out / case["id"] / str(index + 1)
                try:
                    run_case(
                        pivot,
                        target,
                        case["source"],
                        case["config"],
                        case["outputs"],
                        case["expected_workers"],
                    )
                except (CommandError, AssertionError, OSError, ValueError) as error:
                    failures.append(f"{target}: {error}")
    else:
        baseline = next(case for case in CAPACITY_CASES if case["id"] == "two-slots")
        try:
            if args.command == "cause":
                run_case(
                    pivot,
                    out,
                    baseline["pytest_source"],
                    baseline["config"],
                    baseline["outputs"],
                    baseline["expected_workers"],
                    mode=CapacityMode.CAUSE,
                )
            else:
                run_case(
                    pivot,
                    out,
                    GROWTH_PIPELINE,
                    "core:\n  max_workers: 3\n",
                    GROWTH_OUTPUTS,
                    3,
                    mode=CapacityMode.GROWTH,
                )
        except (CommandError, AssertionError, OSError, ValueError) as error:
            failures.append(f"{out}: {error}")
    for failure in failures:
        print(failure, file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
