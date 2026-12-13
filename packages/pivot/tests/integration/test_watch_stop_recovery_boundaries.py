from __future__ import annotations

import functools
import json
import os
import pathlib
import shutil
import signal
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any

import pytest

from tests.integration import test_watch_stop_signals as watch_signals

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="reads /proc and signals real worker sessions on Linux",
)


@pytest.fixture
def private_tmp() -> Generator[pathlib.Path]:
    """A short TMPDIR of the test's own: multiprocessing binds its manager's socket under TMPDIR,
    and a socket path holds at most 107 bytes."""
    path = pathlib.Path(tempfile.mkdtemp(prefix="t", dir="/tmp"))
    yield path
    shutil.rmtree(path)


_PRE_3_4_5_SETUP = """\
    for _slot in (3, 4, 5):
        sys.monitoring.use_tool_id(_slot, "startup-observer-" + str(_slot))
"""

_OBSERVER_PRE_AUDIT_SETUP = """\
    def _helper_refuse_pivot_callbacks(event: str, args: tuple[object, ...]) -> None:
        if event != "sys.monitoring.register_callback" or not args:
            return
        if getattr(args[-1], "__module__", None) == "pivot.executor.worker":
            (gate / "startup-audit-fired").write_text("fired")
            raise PermissionError("startup-register-callback-refused")

    sys.addaudithook(_helper_refuse_pivot_callbacks)
"""

_FOUR_ENVIRONMENTS = [
    pytest.param("", False, id="available-monitoring"),
    pytest.param(_PRE_3_4_5_SETUP, False, id="pre-3-4-5"),
    pytest.param(watch_signals._PRE_ALL_6_SETUP, False, id="pre-all-6"),
    pytest.param(watch_signals._PRE_AUDIT_SETUP, True, id="audit-before-startup"),
]

_OBSERVER_ENVIRONMENTS = [
    pytest.param("", False, id="available-monitoring"),
    pytest.param(_PRE_3_4_5_SETUP, False, id="pre-3-4-5"),
    pytest.param(watch_signals._PRE_ALL_6_SETUP, False, id="pre-all-6"),
    pytest.param(_OBSERVER_PRE_AUDIT_SETUP, True, id="audit-before-startup"),
]

_SIMPLE_CALLBACK_HOOK = (
    watch_signals._RECORD_PREVIOUS_HOOK
    + """\
{pre_setup}
"""
)

_PARENT_DEATH_PIPELINE = """\
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

from pivot.compose import Pipeline, stage


class _HeldFinalizer:
    def __del__(self) -> None:
        sys.modules["sitecustomize"]._helper_hold_callback()


@stage
def parent_death() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    gate = pathlib.Path({gate!r})
    (gate / "worker.pid").write_text(str(os.getpid()))
    try:
        (gate / "started").write_text("started")
        subject = _HeldFinalizer()
        del subject
        deadline = time.monotonic() + 5.0
        while (
            any(t.name == "pivot-parent-watch" and t.is_alive() for t in threading.enumerate())
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        (gate / "post-discard.json").write_text(json.dumps(dict(
            watcher_alive=any(
                t.name == "pivot-parent-watch" and t.is_alive() for t in threading.enumerate()
            ),
            tools=[sys.monitoring.get_tool(slot) for slot in range(6)],
        )))
        time.sleep(600)
    except KeyboardInterrupt:
        (gate / "cleanup-complete").write_text("complete")
        raise
    return "done"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    parent_death()
"""

_SHORT_TRY_PIPELINE = """\
import json
import pathlib
import subprocess
import sys
import time

from pivot.compose import Pipeline, stage


class _HeldFinalizer:
    def __init__(self, effects: dict[str, int]) -> None:
        self.effects = effects

    def __del__(self) -> None:
        self.effects["del_calls"] += 1
        pathlib.Path({gate!r}, "effects.json").write_text(json.dumps(self.effects))
        sys.modules["sitecustomize"]._helper_hold_callback()


@stage
def short_try() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    gate = pathlib.Path({gate!r})
    effects = dict(del_calls=0)
    obj = _HeldFinalizer(effects)
    (gate / "started").write_text("started")
    try:
        del obj
        x = 1
        x += 1
    except KeyboardInterrupt:
        (gate / "cleanup-started").write_text("cleanup started")
        (gate / "effects.json").write_text(json.dumps(effects))
        time.sleep(0.2)
        (gate / "cleanup-complete").write_text("cleanup complete")
        raise
    (gate / "left-try-without-stop").write_text(str(x))
    time.sleep(600)
    return "done"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    short_try()
"""

_IMM_RETURN_SAME_LINE_BODY = """\
    try:
        del handler; return "done"
    except KeyboardInterrupt:
        (gate / "cleanup-started").write_text("cleanup started")
        (gate / "effects.json").write_text(json.dumps(effects))
        time.sleep(0.2)
        (gate / "cleanup-complete").write_text("cleanup complete")
        raise
"""

_IMM_RETURN_MULTI_LINE_BODY = """\
    try:
        del handler
        return "done"
    except KeyboardInterrupt:
        (gate / "cleanup-started").write_text("cleanup started")
        (gate / "effects.json").write_text(json.dumps(effects))
        time.sleep(0.2)
        (gate / "cleanup-complete").write_text("cleanup complete")
        raise
"""

_IMM_RETURN_BARE_END_BODY = """\
    try:
        del handler
    except KeyboardInterrupt:
        (gate / "cleanup-started").write_text("cleanup started")
        (gate / "effects.json").write_text(json.dumps(effects))
        time.sleep(0.2)
        (gate / "cleanup-complete").write_text("cleanup complete")
        raise
"""

_IMM_RETURN_PIPELINE = """\
import json
import pathlib
import subprocess
import sys
import time
from typing import Annotated

from pivot import loaders
from pivot.compose import Pipeline, stage


class _HeldFinalizer:
    def __init__(self, effects: dict[str, int]) -> None:
        self.effects = effects

    def __del__(self) -> None:
        self.effects["del_calls"] += 1
        pathlib.Path({gate!r}, "effects.json").write_text(json.dumps(self.effects))
        sys.modules["sitecustomize"]._helper_hold_callback()


@stage
def imm_return() -> Annotated[str | None, loaders.JSON()]:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    gate = pathlib.Path({gate!r})
    effects = dict(del_calls=0)
    handler = _HeldFinalizer(effects)
    (gate / "started").write_text("started")
{try_body}


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    imm_return()
"""

_OBSERVER_IMM_RETURN_PIPELINE = """\
import gc
import json
import pathlib
import subprocess
import sys
import time

from pivot.compose import Pipeline, stage


def _helper_tick(effects: dict[str, int]) -> int:
    effects["tick_calls"] += 1
    observer = sys.modules["sitecustomize"]
    if observer.raised_exception is not None:
        # The original report is recorded before this body resumes. Keeping its exception
        # would pin this frame and prevent the caller's return sentinel from being released.
        observer.raised_exception = None
        gc.collect()
    value = 1
    return value + 1


class _ObserverReturnSamples:
    def __init__(self, gate: pathlib.Path, effects: dict[str, int]) -> None:
        self.gate = gate
        self.effects = effects

    def __del__(self) -> None:
        if (self.gate / "cleanup-started").exists():
            return
        (self.gate / "effects.json").write_text(json.dumps(self.effects))
        observer = sys.modules["sitecustomize"]
        observer._helper_record_observer_snapshot("observer-resumed")
        for _ in range(5):
            _helper_tick(self.effects)
        observer._helper_record_observer_snapshot("observer-after")


@stage
def observer_imm_return() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    gate = pathlib.Path({gate!r})
    effects = dict(try_entries=0, tick_calls=0)
    observer = sys.modules["sitecustomize"]
    observer._helper_install_observer(_helper_tick)
    for _ in range(3):
        _helper_tick(effects)
    effects["tick_calls"] = 0
    _return_samples = _ObserverReturnSamples(gate, effects)
    (gate / "started").write_text("started")
    observer._helper_arm_observer()
    try:
        effects["try_entries"] += 1
        _helper_tick(effects)
        return "done"
    except KeyboardInterrupt:
        (gate / "cleanup-started").write_text("cleanup started")
        (gate / "effects.json").write_text(json.dumps(effects))
        observer._helper_record_observer_snapshot("observer-resumed")
        for _ in range(5):
            _helper_tick(effects)
        observer._helper_record_observer_snapshot("observer-after")
        time.sleep(0.2)
        (gate / "cleanup-complete").write_text("cleanup complete")
        raise


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    observer_imm_return()
"""


def test_plain_watch_parent_death_with_all_monitoring_ids_occupied_forwards_discarded_report(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """When the parent dies with all six monitoring IDs occupied, the parent-death watcher exits
    and the exact discarded WorkerTerminated report reaches the replaced sys.unraisablehook."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    watch_signals._helper_create_project(
        project,
        _PARENT_DEATH_PIPELINE.format(child_pid=str(child_pid), gate=str(gate)),
    )
    callback_kind = "_HeldFinalizer.__del__"
    hook = _SIMPLE_CALLBACK_HOOK.format(pre_setup=watch_signals._PRE_ALL_6_SETUP)
    proc = watch_signals._helper_start_watch_with_sitecustomize(
        project,
        tmp_path,
        private_tmp,
        watch_signals._CALLBACK_STOP_GATE.format(
            gate=str(gate), callback_kind=callback_kind, callback_hook=hook
        ),
    )
    described = "parent SIGKILL while all six monitoring IDs are occupied"
    try:
        watch_signals._helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        worker_pid = int((gate / "worker.pid").read_text())
        child = int(child_pid.read_text())
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
        deadline = time.monotonic() + 30.0
        while watch_signals._helper_is_live(worker_pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not watch_signals._helper_is_live(worker_pid), (
            f"worker {worker_pid} still ran 30 s after {described}\n"
            + watch_signals._helper_logs(tmp_path)
        )
        assert not watch_signals._helper_is_live(child), f"stage child {child} outlived {described}"
        assert (gate / "stop-delivered").read_text() == "SIGTERM", (
            f"parent-death SIGTERM did not reach {callback_kind}\n"
            + watch_signals._helper_logs(tmp_path)
        )
        assert (gate / "callback-complete").exists(), watch_signals._helper_logs(tmp_path)
        post_discard: dict[str, Any] = json.loads((gate / "post-discard.json").read_text())
        assert not post_discard["watcher_alive"], (
            f"parent-death watcher thread was still alive after parent SIGKILL: {post_discard}"
        )
        assert post_discard["tools"] == [f"startup-observer-{slot}" for slot in range(6)], (
            f"monitoring tool ownership changed across parent-death stop: {post_discard}"
        )
        raised_id = int((gate / "raised-id").read_text())
        reports = watch_signals._helper_read_jsonl(gate / "reports.jsonl")
        assert len(reports) == 1, f"expected the exact discarded stop report, got {reports}"
        assert reports[0]["exception"] == raised_id, (
            f"forwarded report exception identity mismatch: {reports[0]} vs {raised_id}"
        )
        assert reports[0]["type"] == "WorkerTerminated", reports
        assert reports[0]["callback"] == "_HeldFinalizer.__del__", reports
        assert reports[0]["traceback"] is True, reports
        assert reports[0]["err_msg"] is None, reports
        watch_signals._helper_assert_original_stop_report(gate, "_HeldFinalizer.__del__")
        # Parent SIGKILL stops the output-queue manager via os._exit(0) in
        # executor.core._exit_when_parent_dies, so only live session processes clear.
        session_deadline = time.monotonic() + 5.0
        while (
            watch_signals._helper_live_session_members(proc.pid)
            and time.monotonic() < session_deadline
        ):
            time.sleep(0.1)
        members = watch_signals._helper_live_session_members(proc.pid)
        assert not members, f"parent-death shutdown left session processes {members}"
        watch_signals._helper_assert_stage_not_committed(project, "parent_death", described)
    finally:
        watch_signals._helper_kill_session(proc)


@pytest.mark.parametrize(("pre_setup", "audit_refuses_callbacks"), _FOUR_ENVIRONMENTS)
def test_plain_watch_short_try_discard_does_not_reenter_ended_handler(
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    pre_setup: str,
    audit_refuses_callbacks: bool,
) -> None:
    """A discarded stop cannot jump back into a protected region that already ended."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    watch_signals._helper_create_project(
        project,
        _SHORT_TRY_PIPELINE.format(child_pid=str(child_pid), gate=str(gate)),
    )
    callback_kind = "_HeldFinalizer.__del__"
    hook = _SIMPLE_CALLBACK_HOOK.format(pre_setup=pre_setup)
    proc = watch_signals._helper_start_watch_with_sitecustomize(
        project,
        tmp_path,
        private_tmp,
        watch_signals._CALLBACK_STOP_GATE.format(
            gate=str(gate), callback_kind=callback_kind, callback_hook=hook
        ),
    )
    described = f"coordinator SIGTERM during short try {callback_kind}"
    try:
        watch_signals._helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        child = int(child_pid.read_text())
        signalled = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        watch_signals._helper_wait_for_worker_exit(
            int((gate / "worker.pid").read_text()), signalled, tmp_path, at_grace=True
        )
        exit_code = watch_signals._helper_wait_for_exit(
            proc, max(0.1, 20 - (time.monotonic() - signalled)), described, tmp_path
        )
        took = time.monotonic() - signalled
        assert (gate / "left-try-without-stop").read_text() == "2", watch_signals._helper_logs(
            tmp_path
        )
        assert not (gate / "cleanup-started").exists(), watch_signals._helper_logs(tmp_path)
        watch_signals._helper_assert_callback_stage_stopped(
            session=proc.pid,
            exit_code=exit_code,
            took=took,
            described=described,
            callback_kind=callback_kind,
            stage_name="short_try",
            gate=gate,
            project=project,
            tmp_path=tmp_path,
            private_tmp=private_tmp,
            child_pid=child,
        )
        effects: dict[str, int] = json.loads((gate / "effects.json").read_text())
        assert effects["del_calls"] == 1, f"finalizer ran more than once: {effects}"
        watch_signals._helper_assert_original_stop_report(gate, "_HeldFinalizer.__del__")
        if audit_refuses_callbacks:
            assert not (gate / "startup-audit-fired").exists(), (
                "cancellation attempted to register a monitoring callback"
            )
    finally:
        watch_signals._helper_kill_session(proc)


@pytest.mark.parametrize(
    "try_body",
    [
        pytest.param(_IMM_RETURN_SAME_LINE_BODY, id="same-line-return"),
        pytest.param(_IMM_RETURN_MULTI_LINE_BODY, id="multi-line-return"),
        pytest.param(_IMM_RETURN_BARE_END_BODY, id="bare-end-of-function"),
    ],
)
@pytest.mark.parametrize(("pre_setup", "audit_refuses_callbacks"), _FOUR_ENVIRONMENTS)
def test_plain_watch_immediate_return_never_commits_after_discard(
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    try_body: str,
    pre_setup: str,
    audit_refuses_callbacks: bool,
) -> None:
    """Final DELETE_FAST and immediate or implicit return cannot commit cancelled output."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    watch_signals._helper_create_project(
        project,
        _IMM_RETURN_PIPELINE.format(child_pid=str(child_pid), gate=str(gate), try_body=try_body),
    )
    callback_kind = "_HeldFinalizer.__del__"
    hook = _SIMPLE_CALLBACK_HOOK.format(pre_setup=pre_setup)
    proc = watch_signals._helper_start_watch_with_sitecustomize(
        project,
        tmp_path,
        private_tmp,
        watch_signals._CALLBACK_STOP_GATE.format(
            gate=str(gate), callback_kind=callback_kind, callback_hook=hook
        ),
    )
    described = f"coordinator SIGTERM during immediate-return {callback_kind}"
    try:
        watch_signals._helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        child = int(child_pid.read_text())
        signalled = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        watch_signals._helper_wait_for_worker_exit(
            int((gate / "worker.pid").read_text()), signalled, tmp_path
        )
        exit_code = watch_signals._helper_wait_for_exit(
            proc, max(0.1, 20 - (time.monotonic() - signalled)), described, tmp_path
        )
        took = time.monotonic() - signalled
        assert not (gate / "cleanup-started").exists(), watch_signals._helper_logs(tmp_path)
        watch_signals._helper_assert_callback_stage_stopped(
            session=proc.pid,
            exit_code=exit_code,
            took=took,
            described=described,
            callback_kind=callback_kind,
            stage_name="imm_return",
            gate=gate,
            project=project,
            tmp_path=tmp_path,
            private_tmp=private_tmp,
            child_pid=child,
        )
        assert not (project / "data" / "test" / "imm_return.json").exists(), (
            f"the interrupted stage's output was committed after {described}"
        )
        effects: dict[str, int] = json.loads((gate / "effects.json").read_text())
        assert effects["del_calls"] == 1, f"del finalizer ran more than once: {effects}"
        watch_signals._helper_assert_original_stop_report(gate, "_HeldFinalizer.__del__")
        if audit_refuses_callbacks:
            assert not (gate / "startup-audit-fired").exists(), (
                "cancellation attempted to register a monitoring callback"
            )
    finally:
        watch_signals._helper_kill_session(proc)


@pytest.mark.parametrize(
    ("observer_kind", "check_observer"),
    [
        pytest.param("monitor", watch_signals._helper_check_monitor_normal, id="monitor"),
        pytest.param("trace", watch_signals._helper_check_trace_normal, id="trace"),
    ],
)
@pytest.mark.parametrize(("pre_setup", "audit_refuses_callbacks"), _OBSERVER_ENVIRONMENTS)
def test_plain_watch_observer_immediate_return_preserves_events_without_reentry(
    tmp_path: pathlib.Path,
    private_tmp: pathlib.Path,
    observer_kind: str,
    check_observer: Callable[[dict[str, Any], dict[str, Any]], None],
    pre_setup: str,
    audit_refuses_callbacks: bool,
) -> None:
    """Normal return after a discarded observer stop preserves events without reentering except."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    watch_signals._helper_create_project(
        project,
        _OBSERVER_IMM_RETURN_PIPELINE.format(child_pid=str(child_pid), gate=str(gate)),
    )
    callback_kind = f"{observer_kind} immediate-return finalizer"
    hook = watch_signals._OBSERVER_CALLBACK_HOOK.format(
        kind=observer_kind, form="normal-return", pre_setup=pre_setup
    )
    proc = watch_signals._helper_start_watch_with_sitecustomize(
        project,
        tmp_path,
        private_tmp,
        watch_signals._CALLBACK_STOP_GATE.format(
            gate=str(gate), callback_kind=callback_kind, callback_hook=hook
        ),
    )
    described = f"coordinator SIGTERM during {callback_kind}"
    try:
        watch_signals._helper_wait_until_ready(proc, tmp_path, gate / "callback-held", private_tmp)
        child = int(child_pid.read_text())
        signalled = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        watch_signals._helper_wait_for_worker_exit(
            int((gate / "worker.pid").read_text()), signalled, tmp_path
        )
        exit_code = watch_signals._helper_wait_for_exit(
            proc, max(0.1, 20 - (time.monotonic() - signalled)), described, tmp_path
        )
        took = time.monotonic() - signalled
        assert not (gate / "cleanup-started").exists(), watch_signals._helper_logs(tmp_path)
        watch_signals._helper_assert_callback_stage_stopped(
            session=proc.pid,
            exit_code=exit_code,
            took=took,
            described=described,
            callback_kind=callback_kind,
            stage_name="observer_imm_return",
            gate=gate,
            project=project,
            tmp_path=tmp_path,
            private_tmp=private_tmp,
            child_pid=child,
        )
        effects: dict[str, int] = json.loads((gate / "effects.json").read_text())
        assert effects["try_entries"] == 1, f"try body ran more than once: {effects}"
        assert effects["tick_calls"] <= 1, f"tick() ran more than once before return: {effects}"
        before = json.loads((gate / "observer-before.json").read_text())
        after = json.loads((gate / "observer-after.json").read_text())
        after["resumed"] = json.loads((gate / "observer-resumed.json").read_text())
        check_observer(before, after)
        watch_signals._helper_assert_original_stop_report(gate, "_HeldFinalizer.__del__")
        if audit_refuses_callbacks:
            assert not (gate / "startup-audit-fired").exists(), (
                "cancellation attempted to replace a stage monitoring callback"
            )
    finally:
        watch_signals._helper_kill_session(proc)


_BLOCKING_C_PIPELINE = """\
import ctypes
import os
import pathlib
import signal
import subprocess

from pivot.compose import Pipeline, stage


@stage
def blocking_c() -> str:
    child = subprocess.Popen(["sleep", "600"])
    pathlib.Path({child_pid!r}).write_text(str(child.pid))
    gate = pathlib.Path({gate!r})
    read_fd, write_fd = os.pipe()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.read.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t)
    libc.read.restype = ctypes.c_ssize_t
    buffer = ctypes.create_string_buffer(1)
    signal.siginterrupt(signal.SIGTERM, False)
    signal.siginterrupt(signal.SIGINT, False)
    (gate / "worker.pid").write_text(str(os.getpid()))
    (gate / "started").write_text("started")
    try:
        libc.read(read_fd, buffer, 1)
        (gate / "c-returned").write_text("returned")
    except KeyboardInterrupt:
        (gate / "cleanup-started").write_text("interrupted")
        raise
    finally:
        os.close(read_fd)
        os.close(write_fd)
    return "done"


with Pipeline("test", root=pathlib.Path(__file__).parent) as pipeline:
    blocking_c()
"""


def _helper_worker_blocks_in_pipe_read(worker_pid: int) -> bool:
    return pathlib.Path(f"/proc/{worker_pid}/wchan").read_text().strip().endswith("pipe_read")


def test_plain_watch_c_call_past_grace_is_killed_without_committing(
    tmp_path: pathlib.Path, private_tmp: pathlib.Path
) -> None:
    """A real restarting libc read defers Python delivery until the supervisor's hard deadline."""
    project = tmp_path / "project"
    child_pid = tmp_path / "child.pid"
    gate = tmp_path / "gate"
    gate.mkdir()
    watch_signals._helper_create_project(
        project, _BLOCKING_C_PIPELINE.format(child_pid=str(child_pid), gate=str(gate))
    )
    proc = watch_signals._helper_start_watch(project, tmp_path, private_tmp)
    described = "coordinator SIGTERM while a real libc read stays blocked"
    try:
        watch_signals._helper_wait_until_ready(proc, tmp_path, gate / "started", private_tmp)
        worker_pid = int((gate / "worker.pid").read_text())
        child = int(child_pid.read_text())
        watch_signals._helper_wait_until(
            proc,
            tmp_path,
            "worker entered the blocking C read",
            functools.partial(_helper_worker_blocks_in_pipe_read, worker_pid),
        )
        signalled = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        watch_signals._helper_wait_for_worker_exit(worker_pid, signalled, tmp_path, at_grace=True)
        exit_code = watch_signals._helper_wait_for_exit(
            proc, max(0.1, 20 - (time.monotonic() - signalled)), described, tmp_path
        )
        watch_signals._helper_assert_stopped_cleanly(
            proc.pid,
            exit_code,
            described,
            tmp_path,
            private_tmp,
            watch_signals._helper_check_human_stdout,
        )
        assert not (gate / "c-returned").exists(), watch_signals._helper_logs(tmp_path)
        assert not (gate / "cleanup-started").exists(), watch_signals._helper_logs(tmp_path)
        assert not watch_signals._helper_is_live(child), f"stage child {child} outlived {described}"
        watch_signals._helper_assert_stage_not_committed(project, "blocking_c", described)
    finally:
        watch_signals._helper_kill_session(proc)
