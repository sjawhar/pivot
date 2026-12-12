from __future__ import annotations

import contextlib
import enum
import functools
import gc
import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, final, override

import pytest

from pivot import gc_guard
from tests import recursion_gc_support as support

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


@pytest.fixture(autouse=True)
def hypothesis_gc_timing() -> None:
    support.initialize_hypothesis_gc_timing()


@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
def test_gc_guard_nested_scopes_restore_state(enabled: bool) -> None:
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    try:
        gc.set_threshold(711, 11, 11)
        support._helper_set_gc_enabled(enabled)
        with gc_guard.pause_gc():
            assert not gc.isenabled(), "The outer pause must disable automatic GC"
            assert gc.get_threshold() == (711, 11, 11), "The outer pause changed thresholds"
            with gc_guard.pause_gc():
                assert not gc.isenabled(), "A nested pause must keep automatic GC disabled"
                assert gc.get_threshold() == (711, 11, 11), "The inner pause changed thresholds"
            assert not gc.isenabled(), "The inner exit must leave the outer pause active"
            assert gc.get_threshold() == (711, 11, 11), "The inner exit changed thresholds"
        assert gc.isenabled() is enabled, "The outer exit must restore the caller's GC state"
        assert gc.get_threshold() == (711, 11, 11), "The outer exit changed thresholds"

        with (
            pytest.raises(RuntimeError, match="nested pause failure"),
            gc_guard.pause_gc(),
        ):
            try:
                with gc_guard.pause_gc():
                    assert not gc.isenabled(), "The raising inner pause must disable GC"
                    assert gc.get_threshold() == (711, 11, 11), (
                        "The raising inner pause changed thresholds"
                    )
                    raise RuntimeError("nested pause failure")
            finally:
                assert not gc.isenabled(), "The raising inner exit ended the outer pause"
                assert gc.get_threshold() == (711, 11, 11), (
                    "The raising inner exit changed thresholds"
                )
        assert gc.isenabled() is enabled, "An exception must still restore the caller's GC state"
        assert gc.get_threshold() == (711, 11, 11), "The raising outer exit changed thresholds"
    finally:
        gc.set_threshold(*before_thresholds)
        support._helper_set_gc_enabled(before_enabled)


class _EntryFault(enum.Enum):
    BEFORE_DISABLE = enum.auto()
    AFTER_DISABLE = enum.auto()
    BEFORE_REGISTER = enum.auto()
    AFTER_REGISTER = enum.auto()


class _EntryInterruption(BaseException):
    pass


@final
class _FailDisableGc:
    def __init__(self, error: BaseException, *, after: bool) -> None:
        self.error = error
        self.after = after
        self.armed = True
        self.disable = gc.disable

    def __call__(self) -> None:
        if not self.armed:
            self.disable()
            return
        self.armed = False
        if self.after:
            self.disable()
        raise self.error


class _FailThreadRegistration(dict[int, int]):
    error: BaseException
    after: bool
    armed: bool

    def __init__(self, depths: dict[int, int], error: BaseException, *, after: bool) -> None:
        super().__init__(depths)
        self.error = error
        self.after = after
        self.armed = True

    @override
    def __setitem__(self, ident: int, depth: int) -> None:
        if not self.armed:
            super().__setitem__(ident, depth)
            return
        self.armed = False
        if self.after:
            super().__setitem__(ident, depth)
        raise self.error


@pytest.fixture
def isolated_gc_guard_entry(monkeypatch: pytest.MonkeyPatch) -> Generator[pytest.MonkeyPatch]:
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    try:
        with monkeypatch.context() as isolated:
            # A red assertion must not leave the old guard's leaked counts in the test process.
            isolated.setattr(gc_guard, "_depth", 0)
            isolated.setattr(gc_guard, "_was_enabled", False)
            isolated.setattr(gc_guard, "_thread_depths", dict[int, int]())
            yield isolated
    finally:
        gc.set_threshold(*before_thresholds)
        support._helper_set_gc_enabled(before_enabled)


def _helper_failed_gc_entry(
    monkeypatch: pytest.MonkeyPatch, fault: _EntryFault, error_type: type[BaseException]
) -> None:
    error = error_type("GC guard entry injection")
    match fault:
        case _EntryFault.BEFORE_DISABLE | _EntryFault.AFTER_DISABLE:
            monkeypatch.setattr(
                gc, "disable", _FailDisableGc(error, after=fault is _EntryFault.AFTER_DISABLE)
            )
        case _EntryFault.BEFORE_REGISTER | _EntryFault.AFTER_REGISTER:
            monkeypatch.setattr(
                gc_guard,
                "_thread_depths",
                _FailThreadRegistration(
                    gc_guard._thread_depths, error, after=fault is _EntryFault.AFTER_REGISTER
                ),
            )
    with pytest.raises(error_type) as caught, gc_guard.pause_gc():
        pytest.fail("The injected entry failure was swallowed")
    assert caught.value is error, "Failed entry must re-raise the original exception object"


def _helper_later_balanced_gc_pause() -> None:
    thresholds = gc.get_threshold()
    # Starting enabled exposes stale counts even when the failed entry started disabled.
    gc.enable()
    with gc_guard.pause_gc():
        assert not gc.isenabled(), "A later balanced pause must disable automatic GC"
        assert gc.get_threshold() == thresholds, "A later pause changed thresholds on entry"
    assert gc.isenabled(), "A later balanced pause must restore enabled automatic GC"
    assert gc.get_threshold() == thresholds, "A later pause changed thresholds on exit"


_ENTRY_ERROR_TYPES = [
    pytest.param(MemoryError, id="memory-error"),
    pytest.param(_EntryInterruption, id="base-exception"),
]
_REGISTRATION_FAULTS = [
    pytest.param(_EntryFault.BEFORE_REGISTER, id="before-registration"),
    pytest.param(_EntryFault.AFTER_REGISTER, id="after-registration"),
]


@pytest.mark.parametrize("error_type", _ENTRY_ERROR_TYPES)
@pytest.mark.parametrize(
    ("enabled", "fault"),
    [
        pytest.param(True, _EntryFault.BEFORE_DISABLE, id="enabled-before-disable"),
        pytest.param(True, _EntryFault.AFTER_DISABLE, id="enabled-after-disable"),
        pytest.param(True, _EntryFault.BEFORE_REGISTER, id="enabled-before-registration"),
        pytest.param(True, _EntryFault.AFTER_REGISTER, id="enabled-after-registration"),
        pytest.param(False, _EntryFault.BEFORE_REGISTER, id="disabled-before-registration"),
        pytest.param(False, _EntryFault.AFTER_REGISTER, id="disabled-after-registration"),
    ],
)
def test_gc_guard_failed_entry_restores_state(
    isolated_gc_guard_entry: pytest.MonkeyPatch,
    enabled: bool,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> None:
    gc.set_threshold(711, 11, 11)
    support._helper_set_gc_enabled(enabled)
    _helper_failed_gc_entry(isolated_gc_guard_entry, fault, error_type)
    assert gc.isenabled() is enabled, "Failed entry must restore the collector's prior state"
    assert gc.get_threshold() == (711, 11, 11), "Failed entry changed thresholds"
    _helper_later_balanced_gc_pause()


@contextlib.contextmanager
def _helper_guard_pauses(count: int) -> Generator[None]:
    with contextlib.ExitStack() as scopes:
        for _ in range(count):
            scopes.enter_context(gc_guard.pause_gc())
        yield


def _helper_guard_thread(
    entered: threading.Event,
    leave: threading.Event,
    errors: list[BaseException],
    pauses: int = 1,
) -> None:
    try:
        with _helper_guard_pauses(pauses):
            entered.set()
            assert leave.wait(timeout=support._HANG_SECONDS), (
                "The controller never released the pause"
            )
    except BaseException as error:
        errors.append(error)
    finally:
        # Wake the controller on failure as well, so it can propagate the worker's exception.
        entered.set()


def _helper_guard_entered(entered: threading.Event, errors: list[BaseException]) -> None:
    assert entered.wait(timeout=support._HANG_SECONDS), "The worker never entered its pause"
    if errors:
        raise BaseExceptionGroup("GC guard worker failed", errors)


@contextlib.contextmanager
def _helper_guard_pauses_elsewhere(count: int) -> Generator[None]:
    if count == 0:
        yield
        return
    entered, leave = threading.Event(), threading.Event()
    errors = list[BaseException]()
    thread = threading.Thread(target=_helper_guard_thread, args=(entered, leave, errors, count))
    started = False
    try:
        thread.start()
        started = True
        _helper_guard_entered(entered, errors)
        yield
    finally:
        leave.set()
        if started:
            thread.join()
    if errors:
        raise BaseExceptionGroup("GC guard worker failed", errors)


@pytest.mark.parametrize("error_type", _ENTRY_ERROR_TYPES)
@pytest.mark.parametrize("fault", _REGISTRATION_FAULTS)
@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
@pytest.mark.parametrize(
    "scope",
    [
        pytest.param(_helper_guard_pauses, id="this-thread"),
        pytest.param(_helper_guard_pauses_elsewhere, id="another-thread"),
    ],
)
@pytest.mark.parametrize(
    "count", [pytest.param(1, id="one-pause"), pytest.param(2, id="two-pauses")]
)
def test_gc_guard_failed_entry_preserves_active_pause(
    isolated_gc_guard_entry: pytest.MonkeyPatch,
    scope: Callable[[int], contextlib.AbstractContextManager[None]],
    count: int,
    enabled: bool,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> None:
    gc.set_threshold(711, 11, 11)
    support._helper_set_gc_enabled(enabled)
    with scope(count):
        assert not gc.isenabled(), "Existing pauses must disable automatic GC"
        assert gc.get_threshold() == (711, 11, 11), "Existing pauses changed thresholds"
        _helper_failed_gc_entry(isolated_gc_guard_entry, fault, error_type)
        assert not gc.isenabled(), "Failed entry must not end existing pauses"
        assert gc.get_threshold() == (711, 11, 11), "Failed entry changed thresholds"
    assert gc.isenabled() is enabled, "The last existing pause must restore the original GC state"
    assert gc.get_threshold() == (711, 11, 11), "The last existing exit changed thresholds"
    _helper_later_balanced_gc_pause()


@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
def test_gc_guard_thread_overlap_keeps_gc_disabled_until_last_thread_exits(enabled: bool) -> None:
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    a_entered, b_entered = threading.Event(), threading.Event()
    a_leave, b_leave = threading.Event(), threading.Event()
    errors = list[BaseException]()
    a = threading.Thread(target=_helper_guard_thread, args=(a_entered, a_leave, errors))
    b = threading.Thread(target=_helper_guard_thread, args=(b_entered, b_leave, errors))
    started = list[threading.Thread]()
    try:
        gc.set_threshold(711, 11, 11)
        support._helper_set_gc_enabled(enabled)
        a.start()
        started.append(a)
        _helper_guard_entered(a_entered, errors)
        assert not gc.isenabled(), "A must disable automatic GC before B enters"
        assert gc.get_threshold() == (711, 11, 11), "A changed thresholds on entry"
        b.start()
        started.append(b)
        _helper_guard_entered(b_entered, errors)
        assert not gc.isenabled(), "Overlapping pauses must keep automatic GC disabled"
        assert gc.get_threshold() == (711, 11, 11), "B changed thresholds on entry"
        a_leave.set()
        a.join()
        if errors:
            raise BaseExceptionGroup("GC guard worker failed", errors)
        assert not gc.isenabled(), "A exiting must not enable GC while B is paused"
        assert gc.get_threshold() == (711, 11, 11), "A changed thresholds on exit"
        b_leave.set()
        b.join()
        if errors:
            raise BaseExceptionGroup("GC guard worker failed", errors)
        assert gc.isenabled() is enabled, "The last thread must restore the original GC state"
        assert gc.get_threshold() == (711, 11, 11), "B changed thresholds on exit"
    finally:
        a_leave.set()
        b_leave.set()
        for thread in started:
            thread.join()
        gc.set_threshold(*before_thresholds)
        support._helper_set_gc_enabled(before_enabled)


def _helper_fork_gc_guard(
    scope: Callable[[], contextlib.AbstractContextManager[None]],
    read_fd: int,
    write_fd: int,
    *,
    enable_fresh_probe: bool = False,
) -> int:
    child: int | None = None
    observations = dict[str, object]()
    try:
        with scope():
            child = os.fork()
            if child == 0:
                os.close(read_fd)
                observations["at_fork"] = gc.isenabled()
                observations["thresholds_at_fork"] = list(gc.get_threshold())
    except BaseException as error:
        if child != 0:
            raise
        observations["error"] = repr(error)
    if child != 0:
        assert child is not None, "The scope did not reach the fork"
        return child

    try:
        observations["after_inherited"] = gc.isenabled()
        observations["thresholds_after_inherited"] = list(gc.get_threshold())
        if enable_fresh_probe:
            gc.enable()
        with gc_guard.pause_gc():
            observations["fresh_inside"] = gc.isenabled()
            observations["thresholds_fresh_inside"] = list(gc.get_threshold())
        observations["fresh_after"] = gc.isenabled()
        observations["thresholds_fresh_after"] = list(gc.get_threshold())
    except BaseException as error:
        observations["error"] = repr(error)
    exit_code = 1
    try:
        with os.fdopen(write_fd, "w") as stream:
            json.dump(observations, stream)
        exit_code = 1 if "error" in observations else 0
    finally:
        # The child must never return to pytest or run its inherited teardown.
        os._exit(exit_code)


def _helper_wait_gc_guard_child(child: int) -> int:
    reaped = False
    try:
        deadline = time.monotonic() + support._HANG_SECONDS
        while time.monotonic() < deadline:
            pid, status = os.waitpid(child, os.WNOHANG)
            if pid == child:
                reaped = True
                return status
            time.sleep(0.01)
        pytest.fail("The forked child did not finish; its GC guard may hold a stuck lock")
    finally:
        if not reaped:
            # Reap this exact child on failure; no process from this test may outlive teardown.
            with contextlib.suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)


@pytest.mark.parametrize(
    ("scope", "enabled", "expected_at_fork"),
    [
        pytest.param(contextlib.nullcontext, True, True, id="outside-pause-enabled-before"),
        pytest.param(contextlib.nullcontext, False, False, id="outside-pause-disabled-before"),
        pytest.param(gc_guard.pause_gc, True, False, id="inside-pause-enabled-before"),
        pytest.param(gc_guard.pause_gc, False, False, id="inside-pause-disabled-before"),
    ],
)
def test_gc_guard_fork_child_restores_state(
    scope: Callable[[], contextlib.AbstractContextManager[None]],
    enabled: bool,
    expected_at_fork: bool,
) -> None:
    # Job/CI only: forking or reaping in the shared issue pod can end other agents' work.
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    entered, leave = threading.Event(), threading.Event()
    errors = list[BaseException]()
    thread = threading.Thread(target=_helper_guard_thread, args=(entered, leave, errors))
    started = False
    try:
        gc.set_threshold(711, 11, 11)
        support._helper_set_gc_enabled(enabled)
        thread.start()
        started = True
        _helper_guard_entered(entered, errors)
        assert not gc.isenabled(), "The other thread must hold the collector paused before fork"
        read_fd, write_fd = os.pipe()
        try:
            try:
                child = _helper_fork_gc_guard(scope, read_fd, write_fd)
            finally:
                os.close(write_fd)
            parent_paused = not gc.isenabled()
            status = _helper_wait_gc_guard_child(child)
            observations = json.loads(os.read(read_fd, 65536))
        finally:
            os.close(read_fd)
        assert os.waitstatus_to_exitcode(status) == 0, f"The child failed: {observations}"
        assert observations == {
            "at_fork": expected_at_fork,
            "thresholds_at_fork": [711, 11, 11],
            "after_inherited": enabled,
            "thresholds_after_inherited": [711, 11, 11],
            "fresh_inside": False,
            "thresholds_fresh_inside": [711, 11, 11],
            "fresh_after": enabled,
            "thresholds_fresh_after": [711, 11, 11],
        }, "The child must discard vanished threads' pauses but keep and balance its own"
        assert parent_paused, "Forking must not end the other thread's pause in the parent"
        assert not gc.isenabled(), "The parent must remain paused until the other thread exits"
        assert gc.get_threshold() == (711, 11, 11), "Forking changed the parent's thresholds"
        leave.set()
        thread.join()
        if errors:
            raise BaseExceptionGroup("GC guard worker failed", errors)
        assert gc.isenabled() is enabled, "The parent must restore GC after its last pause ends"
        assert gc.get_threshold() == (711, 11, 11), "The parent's last exit changed thresholds"
    finally:
        leave.set()
        if started:
            thread.join()
        gc.set_threshold(*before_thresholds)
        support._helper_set_gc_enabled(before_enabled)


@contextlib.contextmanager
def _helper_failed_entry_fork_scope(
    monkeypatch: pytest.MonkeyPatch,
    surviving: int,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> Generator[None]:
    with _helper_guard_pauses(surviving):
        _helper_failed_gc_entry(monkeypatch, fault, error_type)
        yield


@pytest.mark.parametrize("error_type", _ENTRY_ERROR_TYPES)
@pytest.mark.parametrize("fault", _REGISTRATION_FAULTS)
@pytest.mark.parametrize(
    "enabled", [pytest.param(True, id="enabled-before"), pytest.param(False, id="disabled-before")]
)
@pytest.mark.parametrize(
    "surviving",
    [
        pytest.param(0, id="no-surviving-pauses"),
        pytest.param(1, id="one-surviving-pause"),
        pytest.param(2, id="two-surviving-pauses"),
    ],
)
@pytest.mark.parametrize(
    "other_pauses",
    [pytest.param(0, id="no-other-thread"), pytest.param(1, id="other-thread-paused")],
)
def test_gc_guard_failed_entry_fork_keeps_only_surviving_pauses(
    isolated_gc_guard_entry: pytest.MonkeyPatch,
    surviving: int,
    other_pauses: int,
    enabled: bool,
    fault: _EntryFault,
    error_type: type[BaseException],
) -> None:
    # Job/CI only: forking or reaping in the shared issue pod can end other agents' work.
    gc.set_threshold(711, 11, 11)
    support._helper_set_gc_enabled(enabled)
    with _helper_guard_pauses_elsewhere(other_pauses):
        read_fd, write_fd = os.pipe()
        try:
            try:
                child = _helper_fork_gc_guard(
                    functools.partial(
                        _helper_failed_entry_fork_scope,
                        isolated_gc_guard_entry,
                        surviving,
                        fault,
                        error_type,
                    ),
                    read_fd,
                    write_fd,
                    enable_fresh_probe=True,
                )
            finally:
                os.close(write_fd)
            parent_enabled = gc.isenabled()
            status = _helper_wait_gc_guard_child(child)
            observations = json.loads(os.read(read_fd, 65536))
        finally:
            os.close(read_fd)
        assert os.waitstatus_to_exitcode(status) == 0, f"The child failed: {observations}"
        assert observations == {
            "at_fork": enabled and surviving == 0,
            "thresholds_at_fork": [711, 11, 11],
            "after_inherited": enabled,
            "thresholds_after_inherited": [711, 11, 11],
            "fresh_inside": False,
            "thresholds_fresh_inside": [711, 11, 11],
            "fresh_after": True,
            "thresholds_fresh_after": [711, 11, 11],
        }, "Failed entry must leave no phantom surviving pause in the child"
        assert parent_enabled is (enabled and other_pauses == 0), (
            "Forking must preserve only the parent's remaining real pauses"
        )
        assert gc.get_threshold() == (711, 11, 11), "Forking changed the parent's thresholds"
    assert gc.isenabled() is enabled, "The parent's last real pause must restore its original state"
    assert gc.get_threshold() == (711, 11, 11), "The parent's last exit changed thresholds"
    _helper_later_balanced_gc_pause()


def test_gc_guard_fork_callback_registered_first_can_pause() -> None:
    # Job/CI only: this subprocess forks; forking in the shared issue pod can end other agents' work.
    script = """
import functools
import gc
import importlib
import os

def _helper_pause(marker: str) -> None:
    before = gc.isenabled(), gc.get_threshold()
    with importlib.import_module("pivot.gc_guard").pause_gc():
        assert not gc.isenabled(), "The fork callback must pause GC"
    assert (gc.isenabled(), gc.get_threshold()) == before, "The callback changed GC state"
    os.write(1, (marker + "\\n").encode("ascii"))

os.register_at_fork(
    before=functools.partial(_helper_pause, "before"),
    after_in_parent=functools.partial(_helper_pause, "after-in-parent"),
    after_in_child=functools.partial(_helper_pause, "after-in-child"),
)
importlib.import_module("pivot.gc_guard")
before = gc.isenabled(), gc.get_threshold()
child = os.fork()
assert (gc.isenabled(), gc.get_threshold()) == before, "Forking changed GC state"
if child == 0:
    os.write(1, b"child-state-restored\\n")
    os._exit(0)
waited, status = os.waitpid(child, 0)
assert waited == child, "The parent must reap its exact child"
assert os.waitstatus_to_exitcode(status) == 0, "The forked child failed"
print("parent-state-restored", flush=True)
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [sys.executable, "-c", script],
        timeout=support._HANG_SECONDS,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == "", result.stderr
    assert sorted(result.stdout.splitlines()) == sorted(
        [
            "before",
            "after-in-parent",
            "after-in-child",
            "child-state-restored",
            "parent-state-restored",
        ]
    ), result.stdout
