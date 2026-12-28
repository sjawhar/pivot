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
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


# Each script leaves after 25 s at the latest, so one that is never stopped fails its test.
_WORKER = """\
import ctypes
import logging
import multiprocessing
import multiprocessing.util
import os
import signal
import sys
import threading
import time

from pivot.executor import worker

libc = ctypes.CDLL(None)


def wait_in_c():
    # `qsort` calls `pause` to compare, more than once, and no Python runs in between: Python notes
    # the first signal, and runs its handler only once later ones have let `qsort` end.
    libc.qsort(ctypes.create_string_buffer(3), 3, 1, libc.pause)


worker.unwind_when_stopped(os.getppid())
worker._begin_stage("train")
main_thread = threading.get_ident()
leave = threading.Timer(25, os._exit, (9,))
leave.daemon = True
leave.start()
"""

_STOPPED_WHILE_FORKING = (
    _WORKER
    + """
os.register_at_fork(before=lambda: time.sleep(1))
for number, signum in enumerate(sys.argv[1:]):
    stop = threading.Timer(0.3 + number, signal.pthread_kill, (main_thread, signal.Signals[signum]))
    stop.start()
try:
    if os.fork() == 0:
        os._exit(0)
    time.sleep(30)
except worker.WorkerTerminated:
    print("unwound", flush=True)
os._exit(0)
"""
)


@pytest.mark.parametrize("signals", [["SIGTERM"], ["SIGINT", "SIGTERM"]])
def test_a_stop_that_comes_while_the_stage_forks_still_unwinds_the_stage(
    signals: list[str],
) -> None:
    """Python discards what a fork hook raises, so the stop has not worked and comes again. After a
    Ctrl-C that was discarded, Pivot's own SIGTERM raises."""
    done = _run_script(_STOPPED_WHILE_FORKING, *signals)

    assert done.stdout == "unwound\n", done.stderr


_STOPPED_RIGHT_BEFORE_A_BLOCKING_CALL = (
    _WORKER
    + """
worker._stop.exit_lock = multiprocessing.Semaphore(0)


def stop_as_pivot_does():
    worker._stop.exit_lock.release()
    worker.terminate(os.getpid())


threading.Timer(0.5, stop_as_pivot_does).start()
try:
    wait_in_c()
    time.sleep(30)
except worker.WorkerTerminated:
    print("unwound", flush=True)
os._exit(0)
"""
)


def test_a_stop_that_comes_right_before_a_blocking_call_still_unwinds_the_stage() -> None:
    """Python notes such a signal and runs its handler only when the call returns."""
    done = _run_script(_STOPPED_RIGHT_BEFORE_A_BLOCKING_CALL)

    assert done.stdout == "unwound\n", done.stderr


# The cleanup takes 3.5 s, and a stop that has not worked comes again after 1 s and 3 s. Its last
# three seconds are a wait in C, which any signal with a handler would cut short.
_STOPPED_STAGE_CLEANS_UP = (
    _WORKER
    + """

def cleanup():
    time.sleep(0.5)
    print("left of the wait in C:", libc.sleep(3), flush=True)


class Closes:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        cleanup()


def in_a_finally():
    try:
        time.sleep(30)
    finally:
        cleanup()


def in_a_context_manager():
    with Closes():
        time.sleep(30)


def after_it_caught_the_stop():
    try:
        time.sleep(30)
    except KeyboardInterrupt:
        pass
    cleanup()


def after_a_function_caught_the_stop():
    def serve():
        try:
            time.sleep(30)
        except KeyboardInterrupt:
            return

    serve()
    cleanup()


threading.Timer(0.3, signal.pthread_kill, (main_thread, signal.SIGTERM)).start()
try:
    globals()[sys.argv[1]]()
except worker.WorkerTerminated:
    print("unwound", flush=True)
print("done", flush=True)
os._exit(0)
"""
)


@pytest.mark.parametrize(
    ("where", "then"),
    [
        ("in_a_finally", "unwound\n"),
        ("in_a_context_manager", "unwound\n"),
        ("after_it_caught_the_stop", ""),
        ("after_a_function_caught_the_stop", ""),
    ],
)
def test_a_stop_that_worked_does_not_cut_the_cleanup_short(where: str, then: str) -> None:
    done = _run_script(_STOPPED_STAGE_CLEANS_UP, where)

    assert done.stdout == f"left of the wait in C: 0\n{then}done\n", done.stderr


# The cleanup of the process takes 3.5 s, the last three in C, and the stop is sent again after 1 s,
# 3 s and 7 s where the process has not taken it.
_FORKED_PROCESS_TOLD_TO_END = (
    _WORKER
    + """

def work(ready):
    try:
        ready.set()
        (wait_in_c if where == "right before a blocking call" else time.sleep)(*seconds)
    finally:
        time.sleep(0.5)
        print("left of the wait in C:", libc.sleep(3), flush=True)


where, order = sys.argv[1:]
seconds = () if where == "right before a blocking call" else (30,)
fork = multiprocessing.get_context("fork")
ready = fork.Event()
process = fork.Process(target=work, args=(ready,))
process.start()
ready.wait()
time.sleep(0.5)
if order == "Ctrl-C first":
    os.kill(process.pid, signal.SIGINT)
    time.sleep(0.2)  # So that it is in its cleanup.
if order == "join first":
    threading.Timer(0.5, process.terminate).start()
else:
    process.terminate()
while order == "is_alive" and process.is_alive():
    process.terminate()
    time.sleep(0.5)
process.join()
print("ended with", process.exitcode, flush=True)
os._exit(0)
"""
)


@pytest.mark.parametrize(
    ("where", "order"),
    [
        ("right before a blocking call", "terminate first"),
        ("right before a blocking call", "join first"),
        ("while it runs Python", "terminate first"),
        ("while it runs Python", "join first"),
        ("while it runs Python", "Ctrl-C first"),
    ],
)
def test_a_forked_process_that_is_told_to_end_ends_after_its_whole_cleanup(
    where: str, order: str
) -> None:
    """``Pool.terminate`` sends one SIGTERM and joins without a timeout. One that comes right before
    a blocking call, such as a pool worker's wait for its next task, is sent again. One that finds
    the process in the cleanup a Ctrl-C began is not."""
    done = _run_script(_FORKED_PROCESS_TOLD_TO_END, where, order)

    assert done.stdout == "left of the wait in C: 0\nended with 1\n", done.stderr


_TOLD_TO_END_WHILE_IT_IS_SET_UP = (
    _WORKER
    + """

class Inherited:
    def __del__(self):
        signal.raise_signal(signal.SIGTERM)


fork = multiprocessing.get_context("fork")
process = fork.Process(target=time.sleep, args=(30,))
if sys.argv[1] == "in a fork hook":
    os.register_at_fork(after_in_child=lambda: signal.raise_signal(signal.SIGTERM))
else:
    multiprocessing.util.register_after_fork(process, lambda _: Inherited())
begun = time.monotonic()
process.start()
process.join()
print("ended with", process.exitcode, "soon:", time.monotonic() - begun < 6, flush=True)
os._exit(0)
"""
)


@pytest.mark.parametrize("when", ["in a fork hook", "as it closes what it inherited"])
def test_a_forked_process_that_is_told_to_end_while_it_is_set_up_ends(when: str) -> None:
    """Python discards what the handler raises there, so the stop comes again."""
    done = _run_script(_TOLD_TO_END_WHILE_IT_IS_SET_UP, when)

    assert done.stdout == "ended with 1 soon: True\n", done.stderr


_STAGE_HAS_ITS_OWN_HANDLER = (
    _WORKER
    + """
worker.TERMINATION_GRACE_S = 2.0


def own_handler(signum, frame):
    print("told", flush=True)
    sys.exit(7)


def work(ready):
    try:
        ready.set()
        time.sleep(30)
    finally:
        time.sleep(3)
        print("cleaned up", flush=True)


signal.signal(signal.SIGTERM, own_handler)
fork = multiprocessing.get_context("fork")
ready = fork.Event()
process = fork.Process(target=work, args=(ready,))
process.start()
ready.wait()
time.sleep(0.5)  # So that it is in `sleep`: Python keeps back a signal that comes just before.
process.terminate()
process.join()
print("ended with", process.exitcode, flush=True)
os._exit(0)
"""
)


def test_a_stages_own_handler_gets_one_stop_and_the_time_it_needs() -> None:
    """Pivot cannot see whether such a handler has run, so it leaves its processes alone."""
    done = _run_script(_STAGE_HAS_ITS_OWN_HANDLER)

    assert done.stdout == "told\ncleaned up\nended with 7\n", done.stderr


_FORKED_PROCESS_HAS_ITS_OWN_HANDLER = (
    _WORKER
    + """
worker.TERMINATION_GRACE_S = 2.0


def save(signum, frame):
    print("told", flush=True)
    time.sleep(3)
    print("saved", flush=True)
    sys.exit(7)


def work(ready):
    signal.signal(signal.SIGTERM, save)
    ready.set()
    time.sleep(30)


fork = multiprocessing.get_context("fork")
ready = fork.Event()
process = fork.Process(target=work, args=(ready,))
process.start()
ready.wait()
process.terminate()
process.join()
print("ended with", process.exitcode, flush=True)
os._exit(0)
"""
)


def test_a_handler_that_a_forked_process_installs_ends_its_work_after_the_grace() -> None:
    """Pivot cannot see that it runs, so it runs again at each of the three repeats, but the process
    is not killed after the 10 s (here 2 s) that a stopped stage has."""
    done = _run_script(_FORKED_PROCESS_HAS_ITS_OWN_HANDLER)

    *told, saved, ended = done.stdout.splitlines()
    assert (saved, ended) == ("saved", "ended with 7"), done.stderr
    assert 1 <= len(told) <= 4 and set(told) == {"told"}, done.stdout


_FORKED_PROCESS_IGNORES_THE_STOP = (
    _WORKER
    + """
import subprocess

worker.TERMINATION_GRACE_S = 2.0
worker.UNSEEN_STOP_S = 4.0
logging.basicConfig()


def work(started):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    started.put(subprocess.Popen(["sleep", "30"]).pid)
    time.sleep(30)


fork = multiprocessing.get_context("fork")
started = fork.SimpleQueue()
process = fork.Process(target=work, args=(started,))
process.start()
command = started.get()
told = time.monotonic()
process.terminate()
process.join()
print("ended with", process.exitcode, "in time:", time.monotonic() - told >= 4, flush=True)
time.sleep(0.5)
with open(f"/proc/{command}/stat") if os.path.exists(f"/proc/{command}/stat") else open(os.devnull) as stat:
    print("its command:", (stat.read().rpartition(")")[2].split() or ["gone"])[0], flush=True)
print(process.pid, flush=True)
os._exit(0)
"""
)


def test_a_forked_process_that_shows_no_stop_is_killed_later_with_its_commands() -> None:
    done = _run_script(_FORKED_PROCESS_IGNORES_THE_STOP)

    *ended, pid = done.stdout.splitlines()
    assert ended[0] == "ended with -9 in time: True", done.stderr
    assert ended[1] in {"its command: gone", "its command: Z"}
    killed = f"Stage 'train': killed process {pid}, alive 4 s after SIGTERM"
    assert done.stderr.count(killed) == 1, done.stderr


_NUMBER_OF_A_PROCESS_THAT_HAS_ENDED_COMES_AGAIN = (
    _WORKER
    + """
worker.TERMINATION_GRACE_S = 2.0
worker.UNSEEN_STOP_S = 2.0
fork = multiprocessing.get_context("fork")
process = fork.Process(target=signal.pause)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
process.start()
signal.signal(signal.SIGTERM, worker._stop_worker)
process.terminate()
process.join()
print("ended with", process.exitcode, flush=True)
os.waitid = lambda *_: None  # As if another child of the stage now had its number, and ran.
os.kill = lambda pid, signum: print("sent", signum, flush=True)
time.sleep(3)
os._exit(0)
"""
)


def test_no_stop_goes_to_a_process_that_got_the_number_of_one_that_has_ended() -> None:
    done = _run_script(_NUMBER_OF_A_PROCESS_THAT_HAS_ENDED_COMES_AGAIN)

    assert done.stdout == "ended with -15\n", done.stderr
