"""``worker.terminate`` and ``worker._tgkill``, called directly.

`packages/pivot/tests/cli/test_worker_termination.py` drives the installed `pivot` binary and
shows what these do for a user; these tests call them with no pivot process in the way.
"""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import signal
import subprocess
import sys
import threading

import pytest

from pivot.executor import worker

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="sends Linux thread-directed signals"
)


@pytest.mark.parametrize("path", ["tgkill", "os-kill"])
def test_terminate_sends_sigterm(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """``worker.terminate`` sends SIGTERM through the tgkill system call, or through
    ``os.kill`` where it knows no tgkill number for the ABI."""
    if path == "os-kill":
        monkeypatch.setattr(worker, "_tgkill", lambda: None)
    proc = subprocess.Popen(["sleep", "60"])
    try:
        worker.terminate(proc.pid)
        assert proc.wait(timeout=10) == -signal.SIGTERM
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize("path", ["tgkill", "os-kill"])
def test_terminate_raises_process_lookup_error_for_a_process_that_is_gone(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A worker that has exited and been reaped raises ProcessLookupError, which
    ``WorkerPool._stop_workers`` ignores. The send goes to a pid this process still owns as a
    reaped child, so no signal can reach a process that reused the number."""
    if path == "os-kill":
        monkeypatch.setattr(worker, "_tgkill", lambda: None)
    proc = subprocess.Popen(["true"])
    proc.wait()

    with pytest.raises(ProcessLookupError):
        worker.terminate(proc.pid)


@pytest.mark.parametrize("error", [errno.ENOSYS, errno.EPERM])
def test_terminate_falls_back_to_os_kill_when_tgkill_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: int
) -> None:
    """A tgkill that fails for anything but a process that is gone (a sandbox that refuses the
    system call, ENOSYS; a policy that refuses the signal, EPERM) still stops the worker:
    ``terminate`` sends SIGTERM to the process and warns, naming the worker and the error."""

    def _failing(_tgid: int, _tid: int, _sig: int) -> int:
        ctypes.set_errno(error)
        return -1

    monkeypatch.setattr(worker, "_tgkill", lambda: _failing)
    proc = subprocess.Popen(["sleep", "60"])
    try:
        with caplog.at_level(logging.WARNING, logger=worker.logger.name):
            worker.terminate(proc.pid)
        assert proc.wait(timeout=10) == -signal.SIGTERM
    finally:
        proc.kill()
        proc.wait()

    warnings = [r for r in caplog.records if "tgkill could not send SIGTERM" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    assert warnings[0].levelno == logging.WARNING
    assert str(proc.pid) in warnings[0].getMessage()
    assert os.strerror(error) in warnings[0].getMessage()


@pytest.mark.parametrize("abi", ["darwin", "x86_64-linux-gnux32", "mips64el-linux-gnuabi64", None])
def test_terminate_without_a_tgkill_number_uses_os_kill_and_logs_it_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, abi: str | None
) -> None:
    """An ABI not in ``_TGKILL_SYSCALLS`` (macOS's triplet, an x32 process on an x86-64
    machine, a Linux ABI not in the table, or an interpreter with no triplet) gets no tgkill
    number: ``terminate`` sends SIGTERM with ``os.kill``, and ``_tgkill`` says so once, at debug
    level, naming the triplet."""
    if abi is None:
        monkeypatch.delattr(sys.implementation, "_multiarch", raising=False)
    else:
        monkeypatch.setattr(sys.implementation, "_multiarch", abi, raising=False)
    worker._tgkill.cache_clear()
    try:
        with caplog.at_level(logging.DEBUG, logger=worker.logger.name):
            assert worker._tgkill() is None
            proc = subprocess.Popen(["sleep", "60"])
            try:
                worker.terminate(proc.pid)
                worker.terminate(proc.pid)
                assert proc.wait(timeout=10) == -signal.SIGTERM
            finally:
                proc.kill()
                proc.wait()
        logged = [r for r in caplog.records if "No tgkill system call number" in r.getMessage()]
        assert len(logged) == 1, [r.getMessage() for r in caplog.records]
        assert logged[0].levelno == logging.DEBUG
        assert str(abi) in logged[0].getMessage()
    finally:
        monkeypatch.undo()
        worker._tgkill.cache_clear()


def test_tgkill_system_call_number_fits_this_architecture() -> None:
    """The number ``worker._tgkill`` passes to ``syscall()`` for this process's ABI is tgkill's:
    signal 0 (a check that sends nothing) to this process's own main thread succeeds, and to a
    thread of another process fails with ESRCH. A wrong number runs another system call."""
    tgkill = worker._tgkill()
    abi = getattr(sys.implementation, "_multiarch", None)
    assert tgkill is not None, f"no tgkill system call number for {abi}"
    assert tgkill(os.getpid(), os.getpid(), 0) == 0, os.strerror(ctypes.get_errno())
    other = subprocess.Popen(["sleep", "60"])
    try:
        assert tgkill(os.getpid(), other.pid, 0) == -1
        assert ctypes.get_errno() == errno.ESRCH
    finally:
        other.kill()
        other.wait()


def test_tgkill_takes_the_thread_group_then_the_thread() -> None:
    """``_tgkill`` passes ``tgid`` then ``tid``: signal 0 to a thread of this process other than
    its main thread succeeds only in that order. ``terminate`` passes the process id as both, so
    it cannot tell the order."""
    tgkill = worker._tgkill()
    assert tgkill is not None
    ready, done = threading.Event(), threading.Event()
    native = list[int]()

    def _park() -> None:
        native.append(threading.get_native_id())
        ready.set()
        done.wait()

    thread = threading.Thread(target=_park)
    thread.start()
    try:
        assert ready.wait(10)
        assert tgkill(os.getpid(), native[0], 0) == 0, os.strerror(ctypes.get_errno())
    finally:
        done.set()
        thread.join()


def _run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``script`` with Python's warning about a fork with threads off, as it is by default for a
    fork outside ``__main__``: a stop that comes while Python shows it is discarded."""
    return subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


# The hook that sleeps is registered before the worker's own, so it runs after that one: the stop
# comes while the worker holds the signals back for the fork. The timer's thread does not block
# them, so it takes a stop sent to the whole process, as an OpenBLAS thread would.
_STOPPED_WHILE_FORKING = """\
import os
import signal
import sys
import threading
import time

os.register_at_fork(before=lambda: time.sleep(0.5))

from pivot.executor import worker

signal.signal(signal.SIGTERM, worker._stop_worker)
signal.signal(signal.SIGINT, worker._interrupt_stage)
worker._stop.stage_running = True
send, target = {
    "main thread": (signal.pthread_kill, threading.get_ident()),
    "process": (os.kill, os.getpid()),
}[sys.argv[1]]
threading.Timer(0.2, send, (target, signal.Signals[sys.argv[2]])).start()
try:
    if os.fork() == 0:
        os._exit(0)
    time.sleep(30)
except worker.WorkerTerminated:
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    print("unwound; blocked:", blocked, flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("signum", ["SIGTERM", "SIGINT"])
@pytest.mark.parametrize("target", ["main thread", "process"])
def test_a_stop_that_comes_while_the_stage_forks_still_unwinds_the_stage(
    target: str, signum: str
) -> None:
    """Python discards what a fork hook raises. A stop that comes while the stage forks must still
    raise ``WorkerTerminated`` in it."""
    done = _run_script(_STOPPED_WHILE_FORKING, target, signum)

    assert done.stdout == "unwound; blocked: set()\n", done.stderr


# The stop comes as one of the worker's hooks starts: the hook put right before that one is C code, so
# Python runs the handler only then. Each hook after a fork is registered twice.
_STOPPED_AS_A_HOOK_STARTS = """\
import ctypes
import functools
import os
import signal
import sys
import time

side, name, turn, signum = sys.argv[1], sys.argv[2], int(sys.argv[3]), signal.Signals[sys.argv[4]]
sent = ctypes.c_int(0)  # raise(0) sends nothing
send = functools.partial(ctypes.CDLL(None)["raise"], sent)
register = os.register_at_fork
turns = []


def register_beside_the_signal(**hooks):
    if getattr(hooks.get(side), "__name__", "") == name:
        turns.append(name)
        if side != "before" and len(turns) == turn:
            register(**{side: send})
    register(**hooks)
    if side == "before" and name in turns:  # Python runs these hooks in reverse order.
        register(before=send)


os.register_at_fork = register_beside_the_signal
from pivot.executor import worker

os.register_at_fork = register
signal.signal(signal.SIGTERM, worker._stop_worker)
signal.signal(signal.SIGINT, worker._interrupt_stage)
worker._stop.stage_running = True
sent.value = signum
try:
    pid = os.fork()
    sent.value = 0
    if side == "after_in_child" and pid:
        os.waitpid(pid, 0)
    elif pid or side == "after_in_child":
        time.sleep(30)
        print("went on", flush=True)
except worker.WorkerTerminated:
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    print("unwound; blocked:", blocked, flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("signum", ["SIGTERM", "SIGINT"])
@pytest.mark.parametrize(
    ("side", "hook", "turn"),
    [
        ("before", "_hold_stops_before_fork", 1),
        ("after_in_parent", "_release_stops", 2),
        ("after_in_child", "_release_stops_in_child", 2),
    ],
)
def test_a_stop_that_comes_as_a_fork_hook_of_the_worker_starts_still_unwinds(
    side: str, hook: str, turn: int, signum: str
) -> None:
    """The stop signals are not held back yet, or not any more, as such a hook starts, and Python
    discards what the handler raises there."""
    done = _run_script(_STOPPED_AS_A_HOOK_STARTS, side, hook, str(turn), signum)

    assert done.stdout == "unwound; blocked: set()\n", done.stderr


# The stop comes while the worker holds the signals back for the fork, so it is sent again.
_STOP_SENT_AGAIN = """\
import ctypes
import functools
import os
import signal
import sys
import time

sent = ctypes.c_int(signal.SIGINT)
libc = ctypes.CDLL(None)
os.register_at_fork(before=functools.partial(libc["raise"], sent))

from pivot.executor import worker

signal.signal(signal.SIGINT, worker._interrupt_stage)
worker._begin_stage()
try:
    if os.fork() == 0:
        os._exit(0)
    if sys.argv[1] == "the next stage runs":
        worker._stop.stage_running = False
        worker._begin_stage()
        time.sleep(2)
    else:
        libc.qsort(ctypes.create_string_buffer(3), 3, 1, libc.pause)
    print("went on", flush=True)
except worker.WorkerTerminated:
    print("unwound", flush=True)
os._exit(0)
"""


@pytest.mark.parametrize(
    ("then", "expected"),
    [("the next stage runs", "went on"), ("the stage waits in C", "unwound")],
)
def test_a_stop_that_came_during_a_fork_is_sent_again_until_its_own_stage_has_it(
    then: str, expected: str
) -> None:
    """One more signal is not enough where it comes right before a blocking C call: ``qsort`` calls
    ``pause`` more than once, and Python runs the handler only when ``qsort`` ends. And a Ctrl-C
    that stopped nothing must not reach the stage that runs next in this worker."""
    done = _run_script(_STOP_SENT_AGAIN, then)

    assert done.stdout == f"{expected}\n", done.stderr


# The hook that waits is registered before the worker's own, so it runs before that one: a signal
# sent before it may go on comes while the new process still holds it back.
_FORKED_PROCESS_STOPPED = """\
import os
import signal
import sys
import time

go, let_go = os.pipe()
os.register_at_fork(after_in_child=lambda: os.read(go, 1))

from pivot.executor import worker

when, stage, signum = sys.argv[1], sys.argv[2], signal.Signals[sys.argv[3]]
signal.signal(signal.SIGTERM, worker._stop_worker)
signal.signal(signal.SIGINT, worker._interrupt_stage)
worker._stop.stage_running = True
worker._stop.interrupted = worker._stop.exit_timer_started = stage == "stopped"
ready, tell = os.pipe()
pid = os.fork()
if pid == 0:
    try:
        os.write(tell, b"1")
        time.sleep(3 if stage == "stopped" and signum == signal.SIGINT else 30)
        print("went on", flush=True)
    except worker.WorkerTerminated:
        blocked = signal.pthread_sigmask(signal.SIG_BLOCK, [])
        print("unwound; blocked:", blocked, flush=True)
    os._exit(0)
if when == "at once":
    os.kill(pid, signum)
    os.write(let_go, b"1")
else:
    os.write(let_go, b"1")
    os.read(ready, 1)
    os.kill(pid, signum)
print("ended with", os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), flush=True)
os._exit(0)
"""


@pytest.mark.parametrize(
    ("when", "stage", "signum", "expected"),
    [
        ("at once", "running", "SIGTERM", "ended with -15"),
        ("at once", "stopped", "SIGTERM", "ended with -15"),
        ("at once", "running", "SIGINT", "unwound; blocked: set()\nended with 0"),
        ("at once", "stopped", "SIGINT", "went on\nended with 0"),
        ("later", "running", "SIGTERM", "unwound; blocked: set()\nended with 0"),
        ("later", "stopped", "SIGTERM", "unwound; blocked: set()\nended with 0"),
        ("later", "running", "SIGINT", "unwound; blocked: set()\nended with 0"),
        ("later", "stopped", "SIGINT", "went on\nended with 0"),
    ],
)
def test_a_process_that_the_stage_forked_takes_a_stop(
    when: str, stage: str, signum: str, expected: str
) -> None:
    """A stop unwinds such a process, also where the cleanup of a stopped stage forked it, but
    a second Ctrl-C does not cut that cleanup short. A SIGTERM that comes before Python has set
    itself up there ends it at once: none of the stage's code has run in it."""
    done = _run_script(_FORKED_PROCESS_STOPPED, when, stage, signum)

    assert done.stdout == f"{expected}\n", done.stderr


# `qsort` calls `pause` to compare, more than once, and no Python runs in between. So Python notes
# the first signal and runs its handler only once a later one has let `qsort` end. The cleanup then
# waits in C for three seconds, which a signal with a handler would cut short.
_TOLD_TO_END_WHILE_IN_C = """\
import ctypes
import multiprocessing
import os
import signal
import sys
import threading
import time

from pivot.executor import worker

handler, order = sys.argv[1:]
libc = ctypes.CDLL(None)


def in_c(ready):
    if handler == "its own":
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(7))
    try:
        ready.set()
        libc.qsort(ctypes.create_string_buffer(3), 3, 1, libc.pause)
    finally:
        time.sleep(0.5)
        print("left of the wait in C:", libc.sleep(3), flush=True)


worker.unwind_when_stopped(os.getppid())
worker._begin_stage()
fork = multiprocessing.get_context("fork")
ready = fork.Event()
process = fork.Process(target=in_c, args=(ready,))
process.start()
ready.wait()
time.sleep(0.5)
if order == "join first":
    threading.Timer(0.5, process.terminate).start()
else:
    process.terminate()
while order == "is_alive" and process.is_alive():
    time.sleep(0.01)
process.join()
print("ended with", process.exitcode, flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("order", ["terminate first", "join first", "is_alive"])
@pytest.mark.parametrize(("handler", "code"), [("the worker's", 1), ("its own", 7)])
def test_a_process_that_was_told_to_end_right_before_a_blocking_call_ends(
    handler: str, code: int, order: str
) -> None:
    """A signal that comes right before a blocking C call, such as a pool worker's wait for its next
    task, is noted, and its Python handler does not run until that call returns.
    ``Pool.terminate`` sends one SIGTERM and joins without a timeout."""
    done = _run_script(_TOLD_TO_END_WHILE_IN_C, handler, order)

    assert done.stdout == f"left of the wait in C: 0\nended with {code}\n", done.stderr


# The stop comes after the worker's own fork hooks, so nothing is held back any more: in another
# library's fork hook, or while `multiprocessing` closes what the process inherited. Python discards
# what the handler raises in either.
_TOLD_TO_END_WHILE_IT_IS_SET_UP = """\
import multiprocessing
import multiprocessing.util
import os
import signal
import sys
import time

from pivot.executor import worker


class Inherited:
    def __del__(self):
        signal.raise_signal(signal.SIGTERM)


worker.unwind_when_stopped(os.getppid())
worker._begin_stage()
fork = multiprocessing.get_context("fork")
earlier = fork.Process(target=time.sleep, args=(30,))
earlier.start()
process = fork.Process(target=time.sleep, args=(30,))
if sys.argv[1] == "in a later fork hook":
    os.register_at_fork(after_in_child=lambda: signal.raise_signal(signal.SIGTERM))
else:
    multiprocessing.util.register_after_fork(process, lambda _: Inherited())
begun = time.monotonic()
try:
    process.start()
    process.join()
finally:
    print("cleanup of the stage", flush=True)
print("ended with", process.exitcode, "soon:", time.monotonic() - begun < 5, flush=True)
earlier.kill()
os._exit(0)
"""


@pytest.mark.parametrize("when", ["in a later fork hook", "as it closes what it inherited"])
def test_a_process_that_is_told_to_end_while_it_is_set_up_ends_at_once(when: str) -> None:
    """Until ``multiprocessing`` has set the process up, a stop that raises there is discarded, or
    unwinds the stage's own frames in the wrong process."""
    done = _run_script(_TOLD_TO_END_WHILE_IT_IS_SET_UP, when)

    assert done.stdout == "cleanup of the stage\nended with -15 soon: True\n", done.stderr


# A stage's own handler runs as one of the worker's hooks after the fork starts: the hook put right
# before that one is C code, so Python runs the handler only then.
_OWN_HANDLER_RUNS_WHILE_FORKING = """\
import ctypes
import functools
import os
import signal
import sys
import time

does, side, name = sys.argv[1:]
sent = ctypes.c_int(signal.SIGUSR1)
send = [functools.partial(ctypes.CDLL(None)["raise"], sent)]
register = os.register_at_fork


def register_after_the_signal(**hooks):
    if send and getattr(hooks.get(side), "__name__", "") == name:
        register(**{side: send.pop()})
    register(**hooks)


os.register_at_fork = register_after_the_signal
from pivot.executor import worker


def own_handler(signum, frame):
    sent.value = 0
    ran_in.append(frame.f_code.co_name)
    if does == "raises":
        raise TimeoutError
    if os.fork() == 0:
        os._exit(0)


ran_in = []
sys.unraisablehook = lambda error: None
signal.signal(signal.SIGTERM, worker._stop_worker)
signal.signal(signal.SIGUSR1, own_handler)
worker._stop.stage_running = True
ready, tell = os.pipe()
pid = os.fork()
if ran_in:
    print("ran in", *ran_in, "blocked:", signal.pthread_sigmask(signal.SIG_BLOCK, []), flush=True)
if pid == 0:
    try:
        os.write(tell, b"1")
        time.sleep(10)
    except worker.WorkerTerminated:
        os._exit(7)
    os._exit(0)
os.read(ready, 1)
os.kill(pid, signal.SIGTERM)
print("forked process ended with", os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
try:
    signal.raise_signal(signal.SIGTERM)
except worker.WorkerTerminated:
    print("unwound", flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("handler", ["raises", "forks"])
@pytest.mark.parametrize(
    ("side", "hook"),
    [("after_in_parent", "_release_stops"), ("after_in_child", "_release_stops_in_child")],
)
def test_a_stages_own_handler_that_runs_while_it_forks_leaves_the_stop_working(
    side: str, hook: str, handler: str
) -> None:
    """A signal handler of the stage's own can raise or fork inside the worker's fork hooks. No
    signal may stay blocked then, and the next stop still ends both processes at once."""
    done = _run_script(_OWN_HANDLER_RUNS_WHILE_FORKING, handler, side, hook)

    assert done.stdout == (
        f"ran in {hook} blocked: set()\nforked process ended with 7\nunwound\n"
    ), done.stderr
