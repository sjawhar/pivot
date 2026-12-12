"""End-to-end tests of how stop signals end plain `pivot repro --watch` (no `--serve`, no `--tui`).

A service manager, GNU `timeout`, a container runtime or a test stops a long-running watch with
SIGTERM: once, twice, or to the whole process group. Plain watch stops on SIGTERM as it stops on
Ctrl-C: it exits 0, prints `Watch mode stopped.`, fails nothing during shutdown, and leaves no
process and no multiprocessing directory behind. A stop signal its launcher ignored stays
ignored, SIGTERM before the engine starts keeps its default action, and watch run in-process
changes no signal state of the application that runs it.

Each test starts and signals the real `pivot` process, with its worker pool, so these tests run
in CI, not on a shared development machine.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING

import pytest

from pivot.executor import worker
from tests import helpers
from tests.integration import serve_test_support

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="reads /proc and starts pivot with `env --ignore-signal`",
)

# Runs plain watch in-process through pivot's embedding entry points; its docstring gives the modes.
_INPROC_WATCH = pathlib.Path(__file__).with_name("inproc_watch.py")

# pivot's output, under tmp_path: outside the watched project, so writes to it are no watch events
_STDOUT = "watch.stdout"
_STDERR = "watch.stderr"

# Text on stderr that shows a stop that was not clean
_STDERR_FAILURES = (
    "Traceback",
    "KeyboardInterrupt",
    "Exception in callback",
    "unhandled exception during asyncio.run() shutdown",
    "leaked semlock",
    "leaked semaphore",
)

# One stage, test/copy, whose output is data/test/copy.txt
_PIPELINE = """\
from __future__ import annotations

import pathlib

from pivot.compose import Pipeline, stage


@stage
def copy(input_file: str) -> str:
    return input_file


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    copy(pipeline.input("input.txt"))
"""

# One stage, test/slow, that starts a child process and records its pid, runs ``swallow`` (a line
# that ignores SIGTERM, or nothing), records that it started and sleeps. A KeyboardInterrupt
# there writes the cleaned-up marker before it propagates. Its output would be data/test/slow.txt.
_SLOW_PIPELINE = """\
import pathlib
import signal
import subprocess
import time

from pivot.compose import Pipeline, stage


@stage
def slow() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
{swallow}    try:
        pathlib.Path({started!r}).write_text("started")
        time.sleep(600)
    except KeyboardInterrupt:
        pathlib.Path({cleaned_up!r}).write_text("cleaned up")
        raise
    return "done"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    slow()
"""

# The tester's logging-handler churn loop, with the running-stage row's child and cleanup markers.
_CALLBACK_PIPELINE = """\
import io
import logging
import pathlib
import subprocess
import time

from pivot.compose import Pipeline, stage


@stage
def churn() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    try:
        pathlib.Path({gate!r}, "started").write_text("started")
        while True:
            handler = logging.StreamHandler(io.StringIO())
            del handler
    except KeyboardInterrupt:
        pathlib.Path({gate!r}, "cleanup-started").write_text("cleanup started")
        time.sleep(1)
        pathlib.Path({gate!r}, "cleanup-complete").write_text("cleanup complete")
        raise


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    churn()
"""

# Real finalizers report both unrelated failures before the stop and while cleanup holds the latch.
_REPORTING_PIPELINE = """\
import json
import pathlib
import time

from pivot.compose import Pipeline, stage
from pivot.executor import worker


class _ReportFailure:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __del__(self) -> None:
        raise self.error


def _helper_report_failures(phase: str) -> None:
    for error in (ValueError(phase), worker.WorkerTerminated(phase)):
        with pathlib.Path({gate!r}, "expected.jsonl").open("a") as output:
            output.write(json.dumps(dict(
                exception=id(error),
                type=type(error).__name__,
                message=phase,
                callback="_ReportFailure.__del__",
                traceback=True,
                err_msg=None,
            )) + "\\n")
        subject = _ReportFailure(error)
        del subject


@stage
def report() -> str:
    _helper_report_failures("before-stop")
    try:
        pathlib.Path({gate!r}, "started").write_text("started")
        time.sleep(600)
    except KeyboardInterrupt:
        _helper_report_failures("during-cleanup")
        pathlib.Path({gate!r}, "cleanup-complete").write_text("complete")
        raise
    return "done"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    report()
"""

# This hook precedes the initializer's hook and records the runtime's real report, not an echo.
_UNRAISABLE_REPORT_HOOK = """\
import json
import pathlib
import sys


def _helper_record_unraisable(report) -> None:
    with pathlib.Path({gate!r}, "reports.jsonl").open("a") as output:
        output.write(json.dumps(dict(
            exception=id(report.exc_value),
            type=report.exc_type.__name__,
            message=str(report.exc_value),
            callback=report.object.__qualname__,
            traceback=report.exc_traceback is not None,
            err_msg=report.err_msg,
        )) + "\\n")


if "loky.backend.popen_loky_posix" in sys.orig_argv:
    sys.unraisablehook = _helper_record_unraisable
"""

_SWALLOW_RECOVERED_PIPELINE = """\
import io
import logging
import pathlib
import subprocess
import time

from pivot.compose import Pipeline, stage


@stage
def churn() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    try:
        pathlib.Path({gate!r}, "started").write_text("started")
        while True:
            handler = logging.StreamHandler(io.StringIO())
            del handler
    except KeyboardInterrupt:
        pathlib.Path({gate!r}, "stop-swallowed").write_text("swallowed")
    while True:
        time.sleep(600)


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    churn()
"""

_OBSERVED_CALLBACK_PIPELINE = _CALLBACK_PIPELINE.replace(
    "import subprocess\n", "import subprocess\nimport sys\n"
).replace(
    "        time.sleep(1)\n",
    '        sys.modules["sitecustomize"]._helper_finish_observing()\n        time.sleep(1)\n',
)

# The stage's helper, which handles no exception itself, calls int() on an object whose __del__
# the gate holds. int() fails with TypeError and drops its argument, which runs the finalizer, and
# the helper then unwinds without running another instruction: a stop Python discards in that
# finalizer is recovered only on the helper's unwind. The stage records the sys.monitoring tool
# ids in use before its loop and in its cleanup.
_UNWINDING_CALLBACK_PIPELINE = """\
import json
import pathlib
import subprocess
import sys
import time

from pivot.compose import Pipeline, stage


class _UnwindingFinalizer:
    def __del__(self) -> None:
        sys.modules["sitecustomize"]._helper_hold_unwinding_callback()


def _helper_fail_conversion() -> None:
    int(_UnwindingFinalizer())


def _helper_record_monitoring_tools(name: str) -> None:
    tools = [sys.monitoring.get_tool(tool) for tool in range(6)]
    pathlib.Path({gate!r}, name).write_text(json.dumps(tools))


@stage
def unwind() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    _helper_record_monitoring_tools("tools-before.json")
    try:
        pathlib.Path({gate!r}, "started").write_text("started")
        while True:
            try:
                _helper_fail_conversion()
            except TypeError:
                pass
    except KeyboardInterrupt:
        pathlib.Path({gate!r}, "cleanup-started").write_text("cleanup started")
        _helper_record_monitoring_tools("tools-in-cleanup.json")
        time.sleep(1)
        pathlib.Path({gate!r}, "cleanup-complete").write_text("cleanup complete")
        raise


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    unwind()
"""

# Two independent stages occupy separate workers before fast returns and leaves its worker idle.
_IDLE_WORKER_PIPELINE = """\
import pathlib
import time

from pivot.compose import Pipeline, stage


@stage
def fast() -> str:
    while not pathlib.Path({started!r}).exists():
        time.sleep(0.01)
    return "fast"


@stage
def slow() -> str:
    try:
        pathlib.Path({started!r}).write_text("started")
        time.sleep(600)
    except KeyboardInterrupt:
        pathlib.Path({cleanup_started!r}).write_text("cleanup started")
        time.sleep(1)
        pathlib.Path({cleanup_complete!r}).write_text("cleanup complete")
        raise
    return "slow"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    fast()
    slow()
"""

# Two running stages unwind on interruption; only slow spends time on cleanup.
_QUICK_UNWIND_PIPELINE = """\
import pathlib
import time

from pivot.compose import Pipeline, stage


@stage
def quick() -> str:
    try:
        pathlib.Path({quick_started!r}).write_text("started")
        time.sleep(600)
    except KeyboardInterrupt:
        raise
    return "quick"


@stage
def slow() -> str:
    try:
        pathlib.Path({slow_started!r}).write_text("started")
        time.sleep(600)
    except KeyboardInterrupt:
        pathlib.Path({cleanup_started!r}).write_text("cleanup started")
        time.sleep(1)
        pathlib.Path({cleanup_complete!r}).write_text("cleanup complete")
        raise
    return "slow"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    quick()
    slow()
"""

# Two stages shaped as _IDLE_WORKER_PIPELINE's slow; one runs while the other's worker starts.
_TWO_STAGE_PIPELINE = """\
import pathlib
import time

from pivot.compose import Pipeline, stage


@stage
def first() -> str:
    try:
        pathlib.Path({markers!r}, "first-started").write_text("started")
        time.sleep(600)
    except KeyboardInterrupt:
        pathlib.Path({markers!r}, "first-cleanup-started").write_text("cleanup started")
        time.sleep(1)
        pathlib.Path({markers!r}, "first-cleanup-complete").write_text("cleanup complete")
        raise
    return "first"


@stage
def second() -> str:
    try:
        pathlib.Path({markers!r}, "second-started").write_text("started")
        time.sleep(600)
    except KeyboardInterrupt:
        pathlib.Path({markers!r}, "second-cleanup-started").write_text("cleanup started")
        time.sleep(1)
        pathlib.Path({markers!r}, "second-cleanup-complete").write_text("cleanup complete")
        raise
    return "second"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    first()
    second()
"""

# The stages of _TWO_STAGE_PIPELINE
_TWO_STAGES = ("first", "second")

# A sitecustomize, loaded through PYTHONPATH into pivot and every process it starts, that lets the
# first loky worker start and holds each later one before its interpreter finishes starting (so
# before its initializer installs the worker's signal handlers) until `release` exists in the gate.
_STARTING_WORKER_GATE = """\
import os
import pathlib
import sys
import time

if "loky.backend.popen_loky_posix" in sys.orig_argv:
    gate = pathlib.Path({gate!r})
    try:
        os.close(os.open(gate / "first", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        (gate / ("held-" + str(os.getpid()))).write_text("held")
        while not (gate / "release").exists():
            time.sleep(0.01)
"""

_LARGE_BOOTSTRAP_GATE = """\
import fcntl
import os
import pathlib
import sys
import time

gate = pathlib.Path({gate!r})
if "repro" in sys.orig_argv and "--watch" in sys.orig_argv:
    read_fd, write_fd = os.pipe()
    capacity = fcntl.fcntl(write_fd, fcntl.F_GETPIPE_SZ)
    os.close(read_fd)
    os.close(write_fd)
    paths = gate / "paths"
    paths.mkdir()
    length = len(str(paths / (str(0).zfill(4) + "-" + "x" * 155)))
    for index in range(2 * capacity // length + 1):
        path = paths / (str(index).zfill(4) + "-" + "x" * 155)
        path.mkdir()
        sys.path.append(str(path))
    (gate / "setup").write_text("ready")
elif "loky.backend.popen_loky_posix" in sys.orig_argv:
    (gate / ("held-" + str(os.getpid()))).write_text("held")
    while not (gate / "release").exists():
        time.sleep(0.01)
"""

# A sitecustomize, loaded through PYTHONPATH into pivot and every process it starts, that holds
# pivot's exit where loky's call-queue feeder thread runs the queue's semaphore cleanup. That
# daemon thread's arguments hold the queue (its error hook is a bound method of it), and it ends
# only after the queue is closed: the gate keeps it until loky's manager thread, the queue's other
# holder, has ended, so the feeder drops the queue last. A cleanup on the feeder thread waits 5 s
# between a semaphore's unlink and its write to loky's resource tracker, as a thread the
# scheduler took off its CPU would. Pivot's exit waits, before multiprocessing's exit function
# runs the remaining semaphore cleanups, until such a cleanup starts or no feeder thread is left.
# A marker proves the gate held the feeder while its manager was alive, so changed loky names
# cannot silently turn this into an ungated SIGTERM test.
_SEMAPHORE_CLEANUP_GATE = """\
import sys

if "repro" in sys.orig_argv and "--watch" in sys.orig_argv:
    import atexit
    import pathlib
    import threading
    import time

    import loky.backend.queues
    import loky.backend.synchronize

    feed = loky.backend.queues.Queue._feed
    cleanup = loky.backend.synchronize.SemLock._cleanup
    sem_unlink = loky.backend.synchronize.sem_unlink
    cleanup_started = threading.Event()

    def feed_until_the_manager_thread_ends(*args):
        if threading.current_thread().name == "QueueFeederThread" and any(
            thread.name == "ExecutorManagerThread" and thread.is_alive()
            for thread in threading.enumerate()
        ):
            pathlib.Path({gate!r}, "feeder-held").write_text("held")
        try:
            return feed(*args)
        finally:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and any(
                thread.name == "ExecutorManagerThread" for thread in threading.enumerate()
            ):
                time.sleep(0.01)
            # The ended manager thread's object, which holds the queue too, is freed after it
            # leaves threading.enumerate().
            time.sleep(0.1)

    def cleanup_held_on_the_feeder_thread(name):
        if threading.current_thread().name == "QueueFeederThread":
            cleanup_started.set()
            sem_unlink(name)
            time.sleep(5)
        cleanup(name)

    def exit_once_a_feeder_cleans_up():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not cleanup_started.is_set():
            if not any(thread.name == "QueueFeederThread" for thread in threading.enumerate()):
                return
            time.sleep(0.01)

    loky.backend.queues.Queue._feed = staticmethod(feed_until_the_manager_thread_ends)
    loky.backend.synchronize.SemLock._cleanup = staticmethod(cleanup_held_on_the_feeder_thread)
    # Registered after multiprocessing's exit function (loky imports it), so it runs first.
    atexit.register(exit_once_a_feeder_cleans_up)
"""

# A worker-only sitecustomize gate holds the first callback reached by the running churn stage.
# The temporary signal observers record a real OS-delivered stop and pass it, with its original
# frame, to the installed handlers. They neither manufacture an exception nor retry a stop.
# The gate then finishes, including when a handler raises: a fix can interrupt the stage after
# Python leaves the callback boundary where it would otherwise discard that exception.
_CALLBACK_STOP_GATE = """\
import collections
import logging
import pathlib
import signal
import sys
import threading
import time

gate = pathlib.Path({gate!r})
callback_held = False
stop_delivered = False
stop_handlers = dict()


def _helper_observe_stop(signum: int, frame: object) -> None:
    global stop_delivered
    if not stop_delivered:
        stop_delivered = True
        (gate / "stop-delivered").write_text(signal.Signals(signum).name)
    stop_handlers[signum](signum, frame)


def _helper_hold_callback() -> None:
    global callback_held
    if (
        callback_held
        or not (gate / "started").exists()
        or threading.current_thread() is not threading.main_thread()
    ):
        return
    callback_held = True
    for signum in (signal.SIGTERM, signal.SIGINT):
        handler = signal.getsignal(signum)
        assert callable(handler), "the worker must have installed its stop handlers"
        stop_handlers[signum] = handler
        signal.signal(signum, _helper_observe_stop)
    try:
        (gate / "callback-held").write_text({callback_kind!r})
        while not stop_delivered:
            time.sleep(0.01)
    finally:
        for signum, handler in stop_handlers.items():
            signal.signal(signum, handler)
        (gate / "callback-complete").write_text("complete")


if "loky.backend.popen_loky_posix" in sys.orig_argv:
{callback_hook}
"""

# Keep logging's original list as the UserList's backing list: shutdown's default argument
# still holds it. Holding remove() keeps the real logging._removeHandlerRef on the callback stack.
_WEAKREF_CALLBACK_HOOK = """\
    class _HeldHandlerList(collections.UserList):
        def remove(self, handler_ref: object) -> None:
            super().remove(handler_ref)
            if sys._getframe(1).f_code is logging._removeHandlerRef.__code__:
                _helper_hold_callback()

    handlers = _HeldHandlerList()
    handlers.data = logging._handlerList
    logging._handlerList = handlers
"""

# The loop still constructs and drops a StreamHandler; this variant also closes it in a real
# __del__, whose exception-discarding boundary is distinct from the logging weakref callback.
_FINALIZER_CALLBACK_HOOK = """\
    class _FinalizingStreamHandler(logging.StreamHandler):
        def __del__(self) -> None:
            self.close()
            _helper_hold_callback()

    logging.StreamHandler = _FinalizingStreamHandler
"""

# Nest a weakref callback inside logging's real weakref callback. Observers already own the
# stage's instruction events and opcode trace when the stop arrives, and inspect them in cleanup.
_NESTED_OBSERVED_CALLBACK_HOOK = """\
    import json
    import weakref

    observer_counts = dict(monitor_before=0, monitor_after=0, trace_before=0, trace_after=0)
    observer_frame = None
    observer_tool = None
    observer_tools = None
    previous_trace = None
    previous_frame_trace = None
    previous_frame_opcodes = False

    def _helper_before() -> None:
        return None

    def _helper_after() -> None:
        return None

    def _helper_monitor(code, offset) -> None:
        if code is _helper_before.__code__:
            observer_counts["monitor_before"] += 1
        if code is _helper_after.__code__:
            observer_counts["monitor_after"] += 1

    def _helper_trace(frame, event, arg):
        if event == "line":
            if frame.f_code is _helper_before.__code__:
                observer_counts["trace_before"] += 1
            if frame.f_code is _helper_after.__code__:
                observer_counts["trace_after"] += 1
        return _helper_trace

    def _helper_arm_observers() -> None:
        global observer_frame, observer_tool, observer_tools, previous_trace
        global previous_frame_trace, previous_frame_opcodes
        observer_frame = sys._getframe(1)
        while observer_frame.f_code.co_name != "churn":
            observer_frame = observer_frame.f_back
        observer_tool = next(tool for tool in range(6) if sys.monitoring.get_tool(tool) is None)
        sys.monitoring.use_tool_id(observer_tool, "stage-observer")
        sys.monitoring.register_callback(
            observer_tool, sys.monitoring.events.INSTRUCTION, _helper_monitor
        )
        for code in (observer_frame.f_code, _helper_before.__code__, _helper_after.__code__):
            sys.monitoring.set_local_events(observer_tool, code, sys.monitoring.events.INSTRUCTION)
        observer_tools = [sys.monitoring.get_tool(tool) for tool in range(6)]
        previous_trace = sys.gettrace()
        previous_frame_trace = observer_frame.f_trace
        previous_frame_opcodes = observer_frame.f_trace_opcodes
        sys.settrace(_helper_trace)
        observer_frame.f_trace = _helper_trace
        observer_frame.f_trace_opcodes = True
        _helper_before()

    def _helper_finish_observing() -> None:
        global observer_frame
        _helper_after()
        report = dict(
            observer_counts,
            trace_function_preserved=sys.gettrace() is _helper_trace,
            frame_trace_preserved=observer_frame.f_trace is _helper_trace,
            frame_opcodes_preserved=observer_frame.f_trace_opcodes,
            monitor_name_preserved=sys.monitoring.get_tool(observer_tool) == "stage-observer",
            monitor_events_preserved=sys.monitoring.get_events(observer_tool) == 0,
            monitor_local_events_preserved=(
                sys.monitoring.get_local_events(observer_tool, observer_frame.f_code)
                == sys.monitoring.events.INSTRUCTION
            ),
            monitor_tools_preserved=(
                [sys.monitoring.get_tool(tool) for tool in range(6)] == observer_tools
            ),
        )
        (gate / "observers.json").write_text(json.dumps(report))
        sys.settrace(previous_trace)
        observer_frame.f_trace = previous_frame_trace
        observer_frame.f_trace_opcodes = previous_frame_opcodes
        for code in (observer_frame.f_code, _helper_before.__code__, _helper_after.__code__):
            sys.monitoring.set_local_events(observer_tool, code, 0)
        sys.monitoring.register_callback(observer_tool, sys.monitoring.events.INSTRUCTION, None)
        sys.monitoring.free_tool_id(observer_tool)
        observer_frame = None

    class _CallbackSubject:
        pass

    def _helper_inner_callback(ref: object) -> None:
        _helper_hold_callback()

    class _NestedHandlerList(collections.UserList):
        def remove(self, handler_ref: object) -> None:
            super().remove(handler_ref)
            if (
                callback_held
                or not (gate / "started").exists()
                or threading.current_thread() is not threading.main_thread()
                or sys._getframe(1).f_code is not logging._removeHandlerRef.__code__
            ):
                return
            _helper_arm_observers()
            subject = _CallbackSubject()
            kept = weakref.ref(subject, _helper_inner_callback)
            del subject
            assert kept() is None

    handlers = _NestedHandlerList()
    handlers.data = logging._handlerList
    logging._handlerList = handlers
"""

# The finalizer of _UNWINDING_CALLBACK_PIPELINE reaches the gate through this worker-only name.
_UNWINDING_CALLBACK_HOOK = """\
    _helper_hold_unwinding_callback = _helper_hold_callback
"""


@pytest.fixture
def private_tmp() -> Generator[pathlib.Path]:
    """A short TMPDIR of the test's own: multiprocessing binds its manager's socket under TMPDIR,
    and a socket path holds at most 107 bytes."""
    path = pathlib.Path(tempfile.mkdtemp(prefix="t", dir="/tmp"))
    yield path
    shutil.rmtree(path)


def _helper_create_project(project: pathlib.Path, pipeline: str) -> None:
    """Create a project whose ``pipeline.py`` holds ``pipeline``, with ``data/raw/input.txt``."""
    serve_test_support.create_project(project, pipeline)
    (project / "data" / "raw").mkdir(parents=True)
    (project / "data" / "raw" / "input.txt").write_text("data")


def _helper_blocking_import(importing: pathlib.Path, release: pathlib.Path) -> str:
    """Lines that, appended to a ``pipeline.py``, make its import write ``importing`` and then
    block until something opens the FIFO ``release`` for writing."""
    return (
        f"\npathlib.Path({str(importing)!r}).write_text('importing')\n"
        + f"pathlib.Path({str(release)!r}).read_text()\n"
    )


def _helper_start_watch(
    project: pathlib.Path,
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    *extra_args: str,
    ignored: tuple[str, ...] = (),
    extra_env: Mapping[str, str | None] | None = None,
) -> subprocess.Popen[bytes]:
    """Start the installed `pivot repro --watch` in ``project``, in a session of its own, so its
    pid is its session and process group id. With ``ignored`` (signal names such as ``"TERM"``),
    `env --ignore-signal=<name>` starts it as a launcher that ignores those signals does; `env`
    execs pivot, so the pid stays pivot's. ``extra_env`` goes to ``helpers.cli_env``: a string
    value sets its variable, ``None`` removes it."""
    launcher = ("env", *(f"--ignore-signal={name}" for name in ignored)) if ignored else ()
    env = helpers.cli_env(
        tmp_path / "home",
        TMPDIR=str(private_tmp),
        PIVOT_CACHE_DIR=str(tmp_path / "cache"),
        **(extra_env or {}),
    )
    with (
        (tmp_path / _STDOUT).open("wb") as stdout_file,
        (tmp_path / _STDERR).open("wb") as stderr_file,
    ):
        return subprocess.Popen(
            [*launcher, helpers.PIVOT, "repro", "--watch", *extra_args],
            cwd=project,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
            start_new_session=True,
        )


def _helper_logs(tmp_path: pathlib.Path) -> str:
    """The tails of pivot's stdout and stderr."""
    return (
        f"stdout:\n{(tmp_path / _STDOUT).read_text(errors='replace')[-3000:]}\n"
        + f"stderr:\n{(tmp_path / _STDERR).read_text(errors='replace')[-3000:]}"
    )


def _helper_wait_until(
    proc: subprocess.Popen[bytes], tmp_path: pathlib.Path, what: str, done: Callable[[], bool]
) -> None:
    """Poll ``done`` every 0.1 s for up to 60 s; fail with pivot's logs if pivot exits first or
    the time runs out."""
    deadline = time.monotonic() + 60
    while not done():
        assert proc.poll() is None, (
            f"pivot exited {proc.returncode} before {what}\n{_helper_logs(tmp_path)}"
        )
        assert time.monotonic() < deadline, (
            f"{what} did not happen within 60 s (pivot's exit code: {proc.poll()})\n"
            + _helper_logs(tmp_path)
        )
        time.sleep(0.1)


def _helper_ready(marker: pathlib.Path, private_tmp: pathlib.Path) -> bool:
    """Whether ``marker`` exists and multiprocessing's manager has made its directory."""
    return marker.exists() and any(private_tmp.glob("pymp-*"))


def _helper_wait_until_ready(
    proc: subprocess.Popen[bytes],
    tmp_path: pathlib.Path,
    marker: pathlib.Path,
    private_tmp: pathlib.Path,
) -> None:
    """Wait until ``marker`` exists and the output queue's manager started."""
    _helper_wait_until(
        proc,
        tmp_path,
        f"{marker.name} and a pymp-* directory appeared",
        functools.partial(_helper_ready, marker, private_tmp),
    )


def _helper_runs_beside_a_held_worker(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path, gate: pathlib.Path
) -> bool:
    """Whether a stage of ``_TWO_STAGE_PIPELINE`` started, multiprocessing's manager has made its
    directory, and the startup gate in ``gate`` holds a starting worker."""
    started = any(_helper_ready(tmp_path / f"{name}-started", private_tmp) for name in _TWO_STAGES)
    return started and any(gate.glob("held-*"))


def _helper_holds_bootstrap_worker(gate: pathlib.Path, private_tmp: pathlib.Path) -> bool:
    """Whether the large bootstrap is set up, the manager started and a worker is held."""
    return _helper_ready(gate / "setup", private_tmp) and any(gate.glob("held-*"))


def _helper_send_stops(proc: subprocess.Popen[bytes], stops: list[tuple[bool, int, float]]) -> None:
    """Send each ``(to_group, signum, delay)`` stop after its delay in seconds: to the process, or
    to its whole process group as a service manager does."""
    for to_group, signum, delay in stops:
        time.sleep(delay)
        if to_group:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signum)
        else:
            proc.send_signal(signum)


def _helper_describe(stops: list[tuple[bool, int, float]]) -> str:
    return ", then ".join(
        f"{signal.Signals(signum).name} to the {'process group' if to_group else 'process'}"
        + f" after {delay:g} s"
        for to_group, signum, delay in stops
    )


def _helper_wait_for_exit(
    proc: subprocess.Popen[bytes], timeout: float, stops: str, tmp_path: pathlib.Path
) -> int:
    """Pivot's exit code; fail with its logs if it still runs ``timeout`` seconds from now."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"pivot still ran {timeout:g} s after {stops}\n{_helper_logs(tmp_path)}")


def _helper_stat_fields(stat: str) -> list[str]:
    """The fields of a ``/proc/<pid>/stat`` line after the command name: state, ppid, pgrp,
    session and the rest."""
    return stat[stat.rindex(")") + 1 :].split()


def _helper_live_session_members(session: int) -> dict[int, str]:
    """Each live process whose session id is ``session``, by pid, as ``<command> (<state>)``. A
    zombie is dead."""
    members = dict[int, str]()
    for entry in pathlib.Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(errors="replace")
        except OSError:  # the process ended during the scan
            continue
        fields = _helper_stat_fields(stat)
        if fields[0] != "Z" and int(fields[3]) == session:
            command = stat[stat.index("(") + 1 : stat.rindex(")")]
            members[int(entry.name)] = f"{command} ({fields[0]})"
    return members


def _helper_is_live(pid: int) -> bool:
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text(errors="replace")
    except OSError:
        return False
    return _helper_stat_fields(stat)[0] != "Z"


def _helper_holds(path: pathlib.Path, text: str) -> bool:
    """Whether ``path`` holds ``text``; False while it is missing."""
    try:
        return path.read_text() == text
    except FileNotFoundError:
        return False


def _helper_wait_for_nothing_left(
    session: int, private_tmp: pathlib.Path
) -> tuple[dict[int, str], list[str]]:
    """Wait up to 5 s for the last live process of ``session`` to end and for multiprocessing's
    manager to remove its directory; return the live members and the TMPDIR listing then."""
    deadline = time.monotonic() + 5
    while (
        _helper_live_session_members(session) or any(private_tmp.glob("pymp-*"))
    ) and time.monotonic() < deadline:
        time.sleep(0.1)
    listing = sorted(str(path.relative_to(private_tmp)) for path in private_tmp.rglob("*"))
    return _helper_live_session_members(session), listing


def _helper_kill_session(proc: subprocess.Popen[bytes]) -> None:
    """SIGKILL pivot's process group if pivot still runs, then each live process left in its
    session, so a failing test leaves no process behind."""
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    for pid in _helper_live_session_members(proc.pid):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _helper_is_json_object(line: str) -> bool:
    try:
        return isinstance(json.loads(line), dict)
    except json.JSONDecodeError:
        return False


def _helper_check_human_stdout(stdout: str, context: str) -> None:
    """Assert that human output ends with watch's stop message."""
    assert stdout.rstrip().endswith("Watch mode stopped."), (
        f"stdout should end with `Watch mode stopped.` {context}"
    )


def _helper_check_jsonl_stdout(stdout: str, context: str) -> None:
    """Assert that ``--json`` output is one JSON object per line, with no human stop message."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    not_objects = [line for line in lines if not _helper_is_json_object(line)]
    assert not not_objects, f"stdout lines that are not JSON objects: {not_objects} {context}"
    assert "Watch mode stopped." not in stdout, (
        f"--json stdout should not hold `Watch mode stopped.` {context}"
    )


def _helper_assert_stopped_cleanly(
    session: int,
    exit_code: int,
    stops: str,
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    check_stdout: Callable[[str, str], None],
) -> None:
    """Assert that pivot, ended by ``stops``, stopped as Ctrl-C stops it: exit 0, no failure on
    stderr, the stdout ``check_stdout`` expects, and within 5 s no live process left in its
    session and no multiprocessing directory left in its TMPDIR."""
    logs = _helper_logs(tmp_path)
    assert exit_code == 0, f"pivot exited {exit_code} after {stops}\n{logs}"
    stderr = (tmp_path / _STDERR).read_text(errors="replace")
    failures = [text for text in _STDERR_FAILURES if text in stderr]
    assert not failures, f"stderr shows {failures} after {stops}\n{logs}"
    check_stdout((tmp_path / _STDOUT).read_text(errors="replace"), f"after {stops}\n{logs}")
    members, listing = _helper_wait_for_nothing_left(session, private_tmp)
    managers = [name for name in listing if name.startswith("pymp-")]
    assert not members and not managers, (
        f"5 s after {stops} ended pivot, its session still had live processes {members} and "
        + f"TMPDIR held {listing}\n{logs}"
    )


@pytest.mark.parametrize(
    ("stops", "ignored", "extra_args", "check_stdout"),
    [
        pytest.param(
            [(False, signal.SIGTERM, 0.0)], (), (), _helper_check_human_stdout, id="sigterm"
        ),
        pytest.param(
            [(False, signal.SIGINT, 0.0)], (), (), _helper_check_human_stdout, id="sigint"
        ),
        *(
            pytest.param(
                [(False, signal.SIGTERM, 0.0), (False, signal.SIGTERM, delay)],
                (),
                (),
                _helper_check_human_stdout,
                id=f"sigterm-twice-{int(delay * 1000)}ms-apart",
            )
            for delay in (0.0, 0.01, 0.05, 0.1, 0.2, 0.3)
        ),
        pytest.param(
            [(True, signal.SIGTERM, 0.0)],
            (),
            (),
            _helper_check_human_stdout,
            id="group-sigterm-as-systemctl-stop-does",
        ),
        pytest.param(
            [(False, signal.SIGTERM, 0.0), (True, signal.SIGTERM, 0.1)],
            (),
            (),
            _helper_check_human_stdout,
            id="sigterm-then-group-as-timeout-does",
        ),
        pytest.param(
            [(False, signal.SIGTERM, 0.0), (False, signal.SIGINT, 0.1)],
            (),
            (),
            _helper_check_human_stdout,
            id="sigterm-then-sigint",
        ),
        pytest.param(
            [(False, signal.SIGTERM, 0.0)],
            ("INT",),
            (),
            _helper_check_human_stdout,
            id="sigterm-sigint-ignored",
        ),
        pytest.param(
            [(False, signal.SIGTERM, 0.0)],
            (),
            ("--json",),
            _helper_check_jsonl_stdout,
            id="sigterm-json",
        ),
    ],
)
def test_plain_watch_stopped_by_signals_exits_cleanly_and_leaves_nothing_behind(
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    stops: list[tuple[bool, int, float]],
    ignored: tuple[str, ...],
    extra_args: tuple[str, ...],
    check_stdout: Callable[[str, str], None],
) -> None:
    """A service manager stops a long-running process with SIGTERM, often more than once (GNU
    timeout signals the process and then its group) and often to the whole process group
    (systemd). Plain watch stops as Ctrl-C stops it whatever arrives, also when its launcher
    ignores Ctrl-C: exit 0, `Watch mode stopped.` (or only JSON with `--json`), nothing failing
    during shutdown, and neither a process nor multiprocessing's manager directory left."""
    project = tmp_path / "project"
    _helper_create_project(project, _PIPELINE)
    proc = _helper_start_watch(project, tmp_path, private_tmp, *extra_args, ignored=ignored)
    try:
        _helper_wait_until_ready(
            proc, tmp_path, project / "data" / "test" / "copy.txt", private_tmp
        )
        for name in ignored:
            disposition = serve_test_support.process_signal_disposition(
                proc.pid, signal.Signals[f"SIG{name}"]
            )
            assert disposition == "ignored", (
                f"the launcher ignored SIG{name}, but pivot reports it {disposition}\n"
                + _helper_logs(tmp_path)
            )
        _helper_send_stops(proc, stops)
        described = _helper_describe(stops)
        exit_code = _helper_wait_for_exit(proc, 20, described, tmp_path)
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, described, tmp_path, private_tmp, check_stdout
        )
    finally:
        _helper_kill_session(proc)


@pytest.mark.parametrize(
    ("swallow", "cleans_up"),
    [
        pytest.param("", True, id="stage-cleanup-runs"),
        pytest.param(
            "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n",
            False,
            id="stage-swallows-sigterm",
        ),
    ],
)
def test_plain_watch_sigterm_stops_a_running_stage(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path, swallow: str, cleans_up: bool
) -> None:
    """SIGTERM to plain watch while a stage runs stops the stage and then watch, as Ctrl-C does:
    the stage's own cleanup runs when the stage lets the interrupt reach it, a stage that ignores
    SIGTERM is still ended, the processes it started end with it, nothing it made is committed,
    and watch exits 0 within the workers' grace."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    started = tmp_path / "started"
    cleaned_up = tmp_path / "cleaned-up"
    _helper_create_project(
        project,
        _SLOW_PIPELINE.format(
            child_pid=str(child_pid),
            started=str(started),
            cleaned_up=str(cleaned_up),
            swallow=swallow,
        ),
    )
    stops = "SIGTERM to the process while test/slow ran"
    proc = _helper_start_watch(project, tmp_path, private_tmp)
    try:
        _helper_wait_until_ready(proc, tmp_path, started, private_tmp)
        child = int(child_pid.read_text())
        proc.send_signal(signal.SIGTERM)
        signalled = time.monotonic()
        exit_code = _helper_wait_for_exit(proc, 30, stops, tmp_path)
        took = time.monotonic() - signalled
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert took <= 20, (
            f"pivot took {took:.1f} s to stop after {stops}\n{_helper_logs(tmp_path)}"
        )
        assert cleaned_up.exists() == cleans_up, (
            f"after {stops}, the stage's KeyboardInterrupt cleanup marker exists: "
            + f"{cleaned_up.exists()}, expected {cleans_up}\n{_helper_logs(tmp_path)}"
        )
        assert not _helper_is_live(child), f"the stage's child {child} outlived {stops}"
        assert not (project / "data" / "test" / "slow.txt").exists(), (
            f"the interrupted stage's output was committed after {stops}"
        )
        locks = sorted(str(path) for path in (project / ".pivot").rglob("slow.lock"))
        assert not locks, f"the interrupted stage's lock {locks} was committed after {stops}"
    finally:
        _helper_kill_session(proc)


@pytest.mark.parametrize(
    ("callback_kind", "callback_hook", "stops"),
    [
        pytest.param(
            "logging._removeHandlerRef",
            _WEAKREF_CALLBACK_HOOK,
            [(False, signal.SIGTERM, 0.0)],
            id="weakref-sigterm",
        ),
        pytest.param(
            "logging._removeHandlerRef",
            _WEAKREF_CALLBACK_HOOK,
            [(True, signal.SIGINT, 0.0)],
            id="weakref-group-sigint",
        ),
        pytest.param(
            "__del__",
            _FINALIZER_CALLBACK_HOOK,
            [(False, signal.SIGTERM, 0.0)],
            id="finalizer-sigterm",
        ),
        pytest.param(
            "__del__",
            _FINALIZER_CALLBACK_HOOK,
            [(True, signal.SIGINT, 0.0)],
            id="finalizer-group-sigint",
        ),
    ],
)
def test_plain_watch_stop_during_a_callback_preserves_running_stage_cleanup(
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    callback_kind: str,
    callback_hook: str,
    stops: list[tuple[bool, int, float]],
) -> None:
    """A stop delivered inside a weakref callback or finalizer still reaches the stage's
    KeyboardInterrupt cleanup after the callback ends, commits nothing and stops watch cleanly."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    _helper_create_project(
        project, _CALLBACK_PIPELINE.format(child_pid=str(child_pid), gate=str(gate))
    )
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        _CALLBACK_STOP_GATE.format(
            gate=str(gate), callback_kind=callback_kind, callback_hook=callback_hook
        )
    )
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    described = f"{_helper_describe(stops)} while test/churn ran {callback_kind}"
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    try:
        _helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        assert (gate / "callback-held").read_text() == callback_kind, (
            f"the gate did not hold {callback_kind}; this test proves nothing\n"
            + _helper_logs(tmp_path)
        )
        child = int(child_pid.read_text())
        signalled = time.monotonic()
        _helper_send_stops(proc, stops)
        exit_code = _helper_wait_for_exit(proc, 30, described, tmp_path)
        took = time.monotonic() - signalled
        assert (gate / "stop-delivered").exists(), (
            f"no real stop reached the held {callback_kind}\n{_helper_logs(tmp_path)}"
        )
        assert (gate / "callback-complete").exists(), (
            f"{callback_kind} did not finish after the stop\n{_helper_logs(tmp_path)}"
        )
        assert (gate / "cleanup-started").exists(), (
            f"the stage's KeyboardInterrupt cleanup did not start after {described}\n"
            + _helper_logs(tmp_path)
        )
        assert (gate / "cleanup-complete").exists(), (
            f"the stage's KeyboardInterrupt cleanup did not finish after {described}\n"
            + _helper_logs(tmp_path)
        )
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, described, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert took <= 20, (
            f"pivot took {took:.1f} s to stop after {described}\n{_helper_logs(tmp_path)}"
        )
        assert not _helper_is_live(child), f"the stage's child {child} outlived {described}"
        assert not (project / "data" / "test" / "churn.txt").exists(), (
            f"the interrupted stage's output was committed after {described}"
        )
        locks = sorted(str(path) for path in (project / ".pivot").rglob("churn.lock"))
        assert not locks, f"the interrupted stage's lock {locks} was committed after {described}"
    finally:
        _helper_kill_session(proc)


def test_plain_watch_forwards_unrelated_unraisable_reports_to_the_replaced_hook(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """Real finalizers keep their exception identity and report fields, also during cleanup."""
    project = tmp_path / "project"
    gate = tmp_path / "gate"
    gate.mkdir()
    _helper_create_project(project, _REPORTING_PIPELINE.format(gate=str(gate)))
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_UNRAISABLE_REPORT_HOOK.format(gate=str(gate)))
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    described = "SIGTERM after unrelated finalizer reports"
    try:
        _helper_wait_until_ready(proc, tmp_path, gate / "started", private_tmp)
        proc.send_signal(signal.SIGTERM)
        exit_code = _helper_wait_for_exit(proc, 30, described, tmp_path)
        assert (gate / "cleanup-complete").exists(), _helper_logs(tmp_path)
        expected = [json.loads(line) for line in (gate / "expected.jsonl").read_text().splitlines()]
        reports = [json.loads(line) for line in (gate / "reports.jsonl").read_text().splitlines()]
        assert len(expected) == 4, "both exception types must be raised before and during cleanup"
        assert reports == expected, (
            "the replaced hook did not receive the original finalizer reports\n"
            + _helper_logs(tmp_path)
        )
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, described, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert not (project / "data" / "test" / "report.txt").exists()
        assert not list((project / ".pivot").rglob("report.lock"))
    finally:
        _helper_kill_session(proc)


def test_plain_watch_stage_swallowing_a_recovered_stop_still_ends_at_grace(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A swallowed recovery from a real weakref callback cannot postpone the original grace."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    _helper_create_project(
        project, _SWALLOW_RECOVERED_PIPELINE.format(child_pid=str(child_pid), gate=str(gate))
    )
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        _CALLBACK_STOP_GATE.format(
            gate=str(gate),
            callback_kind="logging._removeHandlerRef",
            callback_hook=_WEAKREF_CALLBACK_HOOK,
        )
    )
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    described = "SIGTERM inside a weakref callback, swallowed by the stage"
    try:
        _helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        child = int(child_pid.read_text())
        signalled = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        exit_code = _helper_wait_for_exit(proc, 30, described, tmp_path)
        took = time.monotonic() - signalled
        assert (gate / "stop-delivered").read_text() == "SIGTERM", _helper_logs(tmp_path)
        assert (gate / "callback-complete").exists(), _helper_logs(tmp_path)
        assert (gate / "stop-swallowed").exists(), (
            f"the stage never received the recovered stop\n{_helper_logs(tmp_path)}"
        )
        assert worker.TERMINATION_GRACE_S - 1 <= took <= 20, (
            f"pivot took {took:.1f} s to stop after {described}\n{_helper_logs(tmp_path)}"
        )
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, described, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert not _helper_is_live(child), f"the stage's child {child} outlived {described}"
        assert not (project / "data" / "test" / "churn.txt").exists()
        assert not list((project / ".pivot").rglob("churn.lock"))
    finally:
        _helper_kill_session(proc)


@pytest.mark.parametrize(
    "stops",
    [
        pytest.param([(False, signal.SIGTERM, 0.0)], id="sigterm"),
        pytest.param([(True, signal.SIGINT, 0.0)], id="group-sigint"),
    ],
)
def test_plain_watch_nested_callback_recovery_preserves_monitoring_and_opcode_trace(
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    stops: list[tuple[bool, int, float]],
) -> None:
    """Recovery crosses both weakref boundaries without changing an active monitor or trace."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    _helper_create_project(
        project, _OBSERVED_CALLBACK_PIPELINE.format(child_pid=str(child_pid), gate=str(gate))
    )
    startup = tmp_path / "startup"
    startup.mkdir()
    callback_kind = "nested weakref inside logging._removeHandlerRef"
    (startup / "sitecustomize.py").write_text(
        _CALLBACK_STOP_GATE.format(
            gate=str(gate),
            callback_kind=callback_kind,
            callback_hook=_NESTED_OBSERVED_CALLBACK_HOOK,
        )
    )
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    described = f"{_helper_describe(stops)} during {callback_kind}"
    try:
        _helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        assert (gate / "callback-held").read_text() == callback_kind, _helper_logs(tmp_path)
        child = int(child_pid.read_text())
        signalled = time.monotonic()
        _helper_send_stops(proc, stops)
        exit_code = _helper_wait_for_exit(proc, 30, described, tmp_path)
        took = time.monotonic() - signalled
        assert (gate / "stop-delivered").exists(), _helper_logs(tmp_path)
        assert (gate / "callback-complete").exists(), _helper_logs(tmp_path)
        assert (gate / "cleanup-started").exists(), _helper_logs(tmp_path)
        assert (gate / "cleanup-complete").exists(), _helper_logs(tmp_path)
        observed = json.loads((gate / "observers.json").read_text())
        for name in ("monitor_before", "monitor_after", "trace_before", "trace_after"):
            assert observed[name] > 0, f"{name} received no events: {observed}"
        for name in (
            "trace_function_preserved",
            "frame_trace_preserved",
            "frame_opcodes_preserved",
            "monitor_name_preserved",
            "monitor_events_preserved",
            "monitor_local_events_preserved",
            "monitor_tools_preserved",
        ):
            assert observed[name], f"{name} changed across recovery: {observed}"
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, described, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert took <= 20, (
            f"pivot took {took:.1f} s to stop after {described}\n{_helper_logs(tmp_path)}"
        )
        assert not _helper_is_live(child), f"the stage's child {child} outlived {described}"
        assert not (project / "data" / "test" / "churn.txt").exists()
        assert not list((project / ".pivot").rglob("churn.lock"))
    finally:
        _helper_kill_session(proc)


@pytest.mark.parametrize(
    "stops",
    [
        pytest.param([(False, signal.SIGTERM, 0.0)], id="sigterm"),
        pytest.param([(True, signal.SIGINT, 0.0)], id="group-sigint"),
    ],
)
def test_plain_watch_stop_during_unwinding_callback_preserves_running_stage_cleanup(
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    stops: list[tuple[bool, int, float]],
) -> None:
    """A stop discarded in a finalizer whose caller then unwinds before running another
    instruction still reaches the stage's KeyboardInterrupt cleanup, leaves no sys.monitoring
    tool id taken, commits nothing and stops watch cleanly."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    _helper_create_project(
        project, _UNWINDING_CALLBACK_PIPELINE.format(child_pid=str(child_pid), gate=str(gate))
    )
    startup = tmp_path / "startup"
    startup.mkdir()
    callback_kind = "_UnwindingFinalizer.__del__"
    (startup / "sitecustomize.py").write_text(
        _CALLBACK_STOP_GATE.format(
            gate=str(gate), callback_kind=callback_kind, callback_hook=_UNWINDING_CALLBACK_HOOK
        )
    )
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    described = f"{_helper_describe(stops)} while test/unwind ran {callback_kind}"
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    try:
        _helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        assert (gate / "callback-held").read_text() == callback_kind, (
            f"the gate did not hold {callback_kind}; this test proves nothing\n"
            + _helper_logs(tmp_path)
        )
        child = int(child_pid.read_text())
        signalled = time.monotonic()
        _helper_send_stops(proc, stops)
        exit_code = _helper_wait_for_exit(proc, 30, described, tmp_path)
        took = time.monotonic() - signalled
        assert (gate / "stop-delivered").exists(), (
            f"no real stop reached the held {callback_kind}\n{_helper_logs(tmp_path)}"
        )
        assert (gate / "callback-complete").exists(), (
            f"{callback_kind} did not finish after the stop\n{_helper_logs(tmp_path)}"
        )
        assert (gate / "cleanup-started").exists(), (
            f"the stage's KeyboardInterrupt cleanup did not start after {described}\n"
            + _helper_logs(tmp_path)
        )
        assert (gate / "cleanup-complete").exists(), (
            f"the stage's KeyboardInterrupt cleanup did not finish after {described}\n"
            + _helper_logs(tmp_path)
        )
        before = json.loads((gate / "tools-before.json").read_text())
        in_cleanup = json.loads((gate / "tools-in-cleanup.json").read_text())
        assert in_cleanup == before, (
            f"recovery left a sys.monitoring tool id taken after {described}: "
            + f"{in_cleanup} in cleanup, {before} before the stop"
        )
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, described, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert took <= 20, (
            f"pivot took {took:.1f} s to stop after {described}\n{_helper_logs(tmp_path)}"
        )
        assert not _helper_is_live(child), f"the stage's child {child} outlived {described}"
        assert not (project / "data" / "test" / "unwind.txt").exists(), (
            f"the interrupted stage's output was committed after {described}"
        )
        locks = sorted(str(path) for path in (project / ".pivot").rglob("unwind.lock"))
        assert not locks, f"the interrupted stage's lock {locks} was committed after {described}"
    finally:
        _helper_kill_session(proc)


def test_plain_watch_group_sigterm_preserves_running_stage_cleanup_with_an_idle_worker(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A group SIGTERM leaves a running stage time to finish its cleanup even when another
    worker is idle. Nothing from the interrupted stage is committed, and watch stops cleanly."""
    project = tmp_path / "project"
    started = tmp_path / "slow-started"
    cleanup_started = tmp_path / "cleanup-started"
    cleanup_complete = tmp_path / "cleanup-complete"
    _helper_create_project(
        project,
        _IDLE_WORKER_PIPELINE.format(
            started=str(started),
            cleanup_started=str(cleanup_started),
            cleanup_complete=str(cleanup_complete),
        ),
    )
    (project / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 2\n")
    stops = "SIGTERM to the process group with test/slow running and test/fast's worker idle"
    proc = _helper_start_watch(project, tmp_path, private_tmp)
    try:
        _helper_wait_until_ready(proc, tmp_path, started, private_tmp)
        _helper_wait_until(
            proc, tmp_path, "test/fast completed", (project / "data" / "test" / "fast.txt").exists
        )
        signalled = time.monotonic()
        os.killpg(proc.pid, signal.SIGTERM)
        exit_code = _helper_wait_for_exit(proc, 30, stops, tmp_path)
        took = time.monotonic() - signalled
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert took < worker.TERMINATION_GRACE_S, (
            "the stop waited for the workers' grace instead of the coordinator's release "
            + f"({took:.1f} s after {stops})\n{_helper_logs(tmp_path)}"
        )
        assert cleanup_started.exists(), (
            f"the running stage did not start its cleanup after {stops}\n{_helper_logs(tmp_path)}"
        )
        assert cleanup_complete.exists(), (
            f"the running stage did not finish its cleanup after {stops}\n{_helper_logs(tmp_path)}"
        )
        assert not (project / "data" / "test" / "slow.txt").exists(), (
            f"the interrupted stage's output was committed after {stops}"
        )
        locks = sorted(str(path) for path in (project / ".pivot").rglob("slow.lock"))
        assert not locks, f"the interrupted stage's lock {locks} was committed after {stops}"
    finally:
        _helper_kill_session(proc)


def test_plain_watch_group_sigterm_preserves_cleanup_beside_a_stage_that_unwinds_at_once(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A group SIGTERM lets a stage finish cleanup beside a stage that unwinds at once.
    Pausing only the coordinator models it waiting for CPU, not different stop semantics.
    Neither interrupted stage commits its output or lock, and watch stops cleanly."""
    project = tmp_path / "project"
    quick_started = tmp_path / "quick-started"
    slow_started = tmp_path / "slow-started"
    cleanup_started = tmp_path / "cleanup-started"
    cleanup_complete = tmp_path / "cleanup-complete"
    _helper_create_project(
        project,
        _QUICK_UNWIND_PIPELINE.format(
            quick_started=str(quick_started),
            slow_started=str(slow_started),
            cleanup_started=str(cleanup_started),
            cleanup_complete=str(cleanup_complete),
        ),
    )
    (project / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 2\n")
    stops = "SIGTERM to the process group with test/quick and test/slow running"
    proc = _helper_start_watch(project, tmp_path, private_tmp)
    try:
        _helper_wait_until_ready(proc, tmp_path, slow_started, private_tmp)
        _helper_wait_until(proc, tmp_path, "test/quick started", quick_started.exists)
        try:
            os.kill(proc.pid, signal.SIGSTOP)
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(0.25)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.kill(proc.pid, signal.SIGCONT)
        exit_code = _helper_wait_for_exit(proc, 30, stops, tmp_path)
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert cleanup_complete.exists(), (
            f"the running stage did not finish its cleanup after {stops}\n{_helper_logs(tmp_path)}"
        )
        for name in ("quick", "slow"):
            assert not (project / "data" / "test" / f"{name}.txt").exists(), (
                f"the interrupted stage test/{name}'s output was committed after {stops}"
            )
            locks = sorted(str(path) for path in (project / ".pivot").rglob(f"{name}.lock"))
            assert not locks, (
                f"the interrupted stage test/{name}'s lock {locks} was committed after {stops}"
            )
    finally:
        _helper_kill_session(proc)


@pytest.mark.parametrize(
    "signum",
    [pytest.param(signal.SIGTERM, id="sigterm"), pytest.param(signal.SIGINT, id="sigint")],
)
def test_plain_watch_group_stop_preserves_cleanup_while_a_worker_starts(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path, signum: signal.Signals
) -> None:
    """A stop signal to the whole process group while one worker runs a stage and a second is
    still starting leaves the running stage's cleanup to finish; nothing is committed and watch
    stops cleanly. The `sitecustomize` gate only holds the starting worker in that window, so the
    test is deterministic."""
    project = tmp_path / "project"
    _helper_create_project(project, _TWO_STAGE_PIPELINE.format(markers=str(tmp_path)))
    (project / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 2\n")
    gate = tmp_path / "gate"
    gate.mkdir()
    release = gate / "release"
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_STARTING_WORKER_GATE.format(gate=str(gate)))
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    try:
        _helper_wait_until(
            proc,
            tmp_path,
            "a stage started, a pymp-* directory appeared and the gate held a starting worker",
            functools.partial(_helper_runs_beside_a_held_worker, tmp_path, private_tmp, gate),
        )
        started = [name for name in _TWO_STAGES if (tmp_path / f"{name}-started").exists()]
        assert len(started) == 1, (
            f"stages {started} started though the gate held every worker but the first\n"
            + _helper_logs(tmp_path)
        )
        (running,) = started
        stops = (
            f"{signum.name} to the process group with test/{running} running and a second "
            + "worker starting"
        )
        os.killpg(proc.pid, signum)
        # The held worker stays mid-start while the running stage takes the stop, then may finish.
        cleanup_started = tmp_path / f"{running}-cleanup-started"
        deadline = time.monotonic() + 5
        while not cleanup_started.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        release.touch()
        exit_code = _helper_wait_for_exit(proc, 30, stops, tmp_path)
        assert (tmp_path / f"{running}-cleanup-complete").exists(), (
            f"the running stage did not finish its cleanup after {stops}\n{_helper_logs(tmp_path)}"
        )
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
        for name in _TWO_STAGES:
            assert not (project / "data" / "test" / f"{name}.txt").exists(), (
                f"the interrupted stage test/{name}'s output was committed after {stops}"
            )
            locks = sorted(str(path) for path in (project / ".pivot").rglob(f"{name}.lock"))
            assert not locks, (
                f"the interrupted stage test/{name}'s lock {locks} was committed after {stops}"
            )
    finally:
        release.touch()
        _helper_kill_session(proc)


def test_plain_watch_group_sigterm_stops_a_worker_with_large_bootstrap(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """Group SIGTERM stops watch while a held worker cannot read its large bootstrap transfer."""
    project = tmp_path / "project"
    _helper_create_project(project, _PIPELINE)
    (project / ".pivot" / "config.yaml").write_text("core:\n  max_workers: 1\n")
    gate = tmp_path / "gate"
    gate.mkdir()
    release = gate / "release"
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_LARGE_BOOTSTRAP_GATE.format(gate=str(gate)))
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    stops = "SIGTERM to the process group while a worker's large bootstrap transfer was blocked"
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    try:
        _helper_wait_until(
            proc,
            tmp_path,
            "bootstrap setup completed, a pymp-* directory appeared and a worker was held",
            functools.partial(_helper_holds_bootstrap_worker, gate, private_tmp),
        )
        os.killpg(proc.pid, signal.SIGTERM)
        exit_code = _helper_wait_for_exit(proc, 30, stops, tmp_path)
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
        assert not (project / "data" / "test" / "copy.txt").exists(), (
            f"the interrupted stage's output was committed after {stops}"
        )
        locks = sorted(str(path) for path in (project / ".pivot").rglob("copy.lock"))
        assert not locks, f"the interrupted stage's lock {locks} was committed after {stops}"
    finally:
        release.touch()
        _helper_kill_session(proc)


def test_plain_watch_sigterm_leaves_no_semaphore_cleanup_to_loky_feeder_thread(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """SIGTERM stops plain watch with each semaphore of the executor's call queue unlinked and
    taken off loky's resource tracker before pivot exits.

    loky feeds the call queue from a daemon thread whose arguments hold the queue. When that
    thread drops the queue last, the queue's semaphores are cleaned up on it, and pivot's exit can
    stop it between a semaphore's unlink and its write to the tracker: the tracker then reports
    the semaphore leaked. The `sitecustomize` gate holds that thread and that cleanup in the
    window, so the test is deterministic."""
    project = tmp_path / "project"
    _helper_create_project(project, _PIPELINE)
    gate = tmp_path / "gate"
    gate.mkdir()
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_SEMAPHORE_CLEANUP_GATE.format(gate=str(gate)))
    search_path = os.pathsep.join(filter(None, [str(startup), os.environ.get("PYTHONPATH")]))
    stops = "SIGTERM to the process while loky's call-queue feeder thread outlived its manager"
    proc = _helper_start_watch(
        project, tmp_path, private_tmp, extra_env={"PYTHONPATH": search_path}
    )
    try:
        _helper_wait_until_ready(
            proc, tmp_path, project / "data" / "test" / "copy.txt", private_tmp
        )
        proc.send_signal(signal.SIGTERM)
        exit_code = _helper_wait_for_exit(proc, 30, stops, tmp_path)
        assert (gate / "feeder-held").exists(), (
            "the gate did not hold loky's call-queue feeder thread; this test proves nothing "
            + "(for example, loky's thread names may have changed)\n"
            + _helper_logs(tmp_path)
        )
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
    finally:
        _helper_kill_session(proc)


def test_plain_watch_sigterm_while_a_reload_import_hangs(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """SIGTERM stops plain watch while an edited pipeline.py's import is still blocked, as Ctrl-C
    does.

    The import blocks on a FIFO that the test opens for writing only after watch exits, so the
    import cannot finish before the exit: watch exits while it is blocked or not at all. The
    30 s limit stops a hang. It is not a speed requirement."""
    project = tmp_path / "project"
    _helper_create_project(project, _PIPELINE)
    # Outside the project, so neither the marker nor the FIFO is a watch event
    importing = tmp_path / "importing"
    release = tmp_path / "release"
    os.mkfifo(release)
    stops = "SIGTERM to the process while a reload's import was blocked"
    proc = _helper_start_watch(project, tmp_path, private_tmp)
    try:
        _helper_wait_until_ready(
            proc, tmp_path, project / "data" / "test" / "copy.txt", private_tmp
        )
        helpers.publish_file(
            project / "pipeline.py",
            _PIPELINE + _helper_blocking_import(importing, release),
            staging=tmp_path,
        )
        _helper_wait_until(proc, tmp_path, "the reload imported the edit", importing.exists)
        proc.send_signal(signal.SIGTERM)
        exit_code = _helper_wait_for_exit(proc, 30, stops, tmp_path)
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
    finally:
        _helper_kill_session(proc)
        # Unblock the import only now: an exit before this point happened while it was blocked.
        helpers.free_fifo(release)
        release.unlink()


def test_plain_watch_keeps_a_launcher_ignored_sigterm(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A launcher can start pivot with SIGTERM ignored (`trap '' TERM`, `env --ignore-signal`).
    That launcher owns SIGTERM, so plain watch leaves it ignored: a SIGTERM changes nothing and
    watch keeps running. Ctrl-C, still at its default, stops watch cleanly."""
    project = tmp_path / "project"
    _helper_create_project(project, _PIPELINE)
    stops = "an ignored SIGTERM, then SIGINT"
    proc = _helper_start_watch(project, tmp_path, private_tmp, ignored=("TERM",))
    try:
        _helper_wait_until_ready(
            proc, tmp_path, project / "data" / "test" / "copy.txt", private_tmp
        )
        watching = serve_test_support.process_signal_disposition(proc.pid, signal.SIGTERM)
        assert watching == "ignored", (
            f"the launcher ignored SIGTERM, but watch reports it {watching}\n"
            + _helper_logs(tmp_path)
        )
        proc.send_signal(signal.SIGTERM)
        time.sleep(2)
        assert proc.poll() is None, (
            f"the launcher ignored SIGTERM, but SIGTERM stopped watch (exit {proc.returncode})\n"
            + _helper_logs(tmp_path)
        )
        after = serve_test_support.process_signal_disposition(proc.pid, signal.SIGTERM)
        assert after == "ignored", (
            f"watch replaced the launcher's ignored SIGTERM after a SIGTERM: it is {after}\n"
            + _helper_logs(tmp_path)
        )
        proc.send_signal(signal.SIGINT)
        exit_code = _helper_wait_for_exit(proc, 20, stops, tmp_path)
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
    finally:
        _helper_kill_session(proc)


def test_plain_watch_with_launcher_ignored_sigterm_keeps_working_after_a_group_sigterm(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A launcher that ignores SIGTERM owns it, so a SIGTERM to the whole process group (systemd,
    GNU `timeout`) leaves plain watch running and working: its workers ignore that SIGTERM too,
    so later runs, also after the workers' stop grace has passed, run and commit their stages.
    Ctrl-C still stops watch cleanly."""
    project = tmp_path / "project"
    _helper_create_project(project, _PIPELINE)
    copied = project / "data" / "test" / "copy.txt"
    stops = "a group SIGTERM that pivot's launcher ignored, then SIGINT"
    proc = _helper_start_watch(project, tmp_path, private_tmp, ignored=("TERM",))
    try:
        _helper_wait_until_ready(proc, tmp_path, copied, private_tmp)
        os.killpg(proc.pid, signal.SIGTERM)
        signalled = time.monotonic()
        time.sleep(2)
        assert proc.poll() is None, (
            "the launcher ignored SIGTERM, but a group SIGTERM stopped watch "
            + f"(exit {proc.returncode})\n{_helper_logs(tmp_path)}"
        )
        after = serve_test_support.process_signal_disposition(proc.pid, signal.SIGTERM)
        assert after == "ignored", (
            f"watch replaced the launcher's ignored SIGTERM after a group SIGTERM: it is {after}\n"
            + _helper_logs(tmp_path)
        )
        raw = project / "data" / "raw" / "input.txt"
        helpers.publish_file(raw, "edited after the group SIGTERM", staging=tmp_path)
        _helper_wait_until(
            proc,
            tmp_path,
            "a run after the group SIGTERM committed test/copy",
            functools.partial(_helper_holds, copied, "edited after the group SIGTERM"),
        )
        # Past the stop grace a worker that took the SIGTERM as a stop would have exited at.
        time.sleep(max(0.0, signalled + worker.TERMINATION_GRACE_S + 1 - time.monotonic()))
        helpers.publish_file(raw, "edited after the workers' grace", staging=tmp_path)
        _helper_wait_until(
            proc,
            tmp_path,
            "a run after the workers' grace committed test/copy",
            functools.partial(_helper_holds, copied, "edited after the workers' grace"),
        )
        locks = sorted((project / ".pivot").rglob("copy.lock"))
        assert locks, f"no lock of test/copy after {stops}\n{_helper_logs(tmp_path)}"
        proc.send_signal(signal.SIGINT)
        exit_code = _helper_wait_for_exit(proc, 20, stops, tmp_path)
        _helper_assert_stopped_cleanly(
            proc.pid, exit_code, stops, tmp_path, private_tmp, _helper_check_human_stdout
        )
    finally:
        _helper_kill_session(proc)


@pytest.mark.parametrize("entry", ["main", "api", "thread"])
def test_plain_watch_in_process_changes_no_signal_state(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path, entry: str
) -> None:
    """Only the `pivot` command owns its process. An application that runs plain watch
    in-process, through `pivot.cli.main()` or `pivot.api.main()` on its main thread or on
    another thread, keeps its own signal state: while watch runs, SIGTERM's handler and what the
    kernel reports for SIGINT and SIGTERM are as before, and after watch, every handler, the
    kernel's state and the wakeup fd are as before."""
    project = tmp_path / "project"
    _helper_create_project(project, _PIPELINE)
    env = helpers.cli_env(
        tmp_path / "home", TMPDIR=str(private_tmp), PIVOT_CACHE_DIR=str(tmp_path / "cache")
    )
    result = subprocess.run(
        [sys.executable, str(_INPROC_WATCH), str(project), entry],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    stderr = result.stderr[-3000:]
    assert result.returncode == 0, f"the probe exited {result.returncode}:\n{stderr}"
    assert result.stdout.strip(), f"the probe printed no report:\n{stderr}"
    report = json.loads(result.stdout.splitlines()[-1])
    before, after = report["before"], report["after"]
    assert before["kernel"]["SIGTERM:SigCgt"] == "no", (
        f"the caller should leave SIGTERM at its default: {report}"
    )
    assert before["wakeup_fd"] != -1, f"the caller should have set a wakeup fd: {report}"
    assert "during" in report, f"watch completed no stage in process: {report}\n{stderr}"
    # While watch runs, asyncio's runner holds SIGINT's Python handler, which the kernel still
    # reports caught; SIGTERM stays the caller's.
    assert report["during"]["kernel"] == before["kernel"], (
        f"watch changed the kernel's signal state: {report}"
    )
    assert report["during"]["handlers"]["SIGTERM"] == before["handlers"]["SIGTERM"], (
        f"watch took SIGTERM: {report}"
    )
    assert after == before, f"watch left the caller's signal state changed: {report}"
    assert report["outcome"] == "raised SystemExit(0)", f"{report}\n{stderr}"
    assert report["sampled_on_loop_thread"] is True, (
        f"the probe sampled off the thread that runs watch's event loop: {report}"
    )


def test_plain_watch_sigterm_before_the_engine_starts(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """While discovery imports pipeline.py, before any worker or manager exists, SIGTERM keeps
    its default action and ends pivot at once: nothing is there yet to shut down."""
    project = tmp_path / "project"
    # Outside the project, so neither the marker nor the FIFO is a watch event
    importing = tmp_path / "importing"
    release = tmp_path / "release"
    os.mkfifo(release)
    _helper_create_project(project, _PIPELINE + _helper_blocking_import(importing, release))
    stops = "SIGTERM to the process during discovery"
    proc = _helper_start_watch(project, tmp_path, private_tmp)
    try:
        _helper_wait_until(proc, tmp_path, "discovery imported pipeline.py", importing.exists)
        proc.send_signal(signal.SIGTERM)
        exit_code = _helper_wait_for_exit(proc, 10, stops, tmp_path)
        assert exit_code == -signal.SIGTERM, (
            f"pivot exited {exit_code} after {stops}, not by SIGTERM's default action\n"
            + _helper_logs(tmp_path)
        )
        members, listing = _helper_wait_for_nothing_left(proc.pid, private_tmp)
        managers = [name for name in listing if name.startswith("pymp-")]
        assert not members and not managers, (
            f"after {stops}, pivot's session still had live processes {members} and TMPDIR "
            + f"held {listing}\n{_helper_logs(tmp_path)}"
        )
    finally:
        _helper_kill_session(proc)
        # Unblock the import only now: an exit before this point happened while it was blocked.
        helpers.free_fifo(release)
        release.unlink()
