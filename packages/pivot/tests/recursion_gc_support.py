from __future__ import annotations

import contextlib
import gc
import io
import sys
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, TypedDict, final

from hypothesis.internal.conjecture import junkdrawer

from pivot import gc_guard

if TYPE_CHECKING:
    import pathlib
    import types

    from pytest_mock import MockerFixture


# This only bounds a real deadlock, never measures speed. Keep it far above the slowest
# loaded CI machine.
_HANG_SECONDS = 300


type _Call = Callable[[], object]
type _Outcome = tuple[type[BaseException] | None, object, str]
type _ErrorCase = tuple[_Call, Callable[[_Outcome], None]]
type _PrepareError = Callable[[pathlib.Path, MockerFixture], _ErrorCase]


class _Observation(TypedDict):
    outcome: _Outcome
    stderr: str
    records: list[str]
    armed_codes: list[str]
    hook_unchanged: bool
    stderr_unchanged: bool


def _helper_twenty(depth: int) -> None:
    if depth:
        _helper_twenty(depth - 1)


@final
class _Cycle:
    def __init__(self, number: int, records: list[str]) -> None:
        self.me = self
        self.records = records
        self.end = f"END {number}"
        self.fail = f"FAIL {number}"

    def __del__(self) -> None:
        try:
            _helper_twenty(20)
        except BaseException:
            self.records.append(self.fail)
            raise
        else:
            self.records.append(self.end)


@final
class _FailingCycle:
    def __init__(self) -> None:
        self.me = self

    def __del__(self) -> None:
        raise RuntimeError("row 7 finalizer always fails")


@final
class _Arm:
    def __init__(self, gate: types.CodeType | None = None) -> None:
        self.gate = gate
        self.target = sys.getrecursionlimit() - 10
        self.codes = list[str]()
        self.calls = 0
        tool = next((c for c in (2, 3, 4, 0, 5, 1) if sys.monitoring.get_tool(c) is None), None)
        assert tool is not None, "Every sys.monitoring tool id is in use"
        self.tool = tool
        sys.monitoring.use_tool_id(tool, "recursion automatic GC")

    def _helper_on_start(self, code: types.CodeType, _offset: int) -> None:
        # P06b must leave the cycles pending throughout ast.literal_eval, even at its limit.
        if self.gate is not None and code is not self.gate:
            return
        self.calls += 1
        if self.calls & 3:
            return
        try:
            sys._getframe(self.target)
        except ValueError:
            return
        sys.monitoring.set_events(self.tool, 0)
        self.codes.append(code.co_qualname)
        gc.set_threshold(1, 1, 1)

    def start(self) -> None:
        sys.monitoring.register_callback(
            self.tool, sys.monitoring.events.PY_START, self._helper_on_start
        )
        sys.monitoring.set_events(self.tool, sys.monitoring.events.PY_START)

    def close(self) -> None:
        sys.monitoring.set_events(self.tool, 0)
        sys.monitoring.register_callback(self.tool, sys.monitoring.events.PY_START, None)
        sys.monitoring.free_tool_id(self.tool)
        assert sys.monitoring.get_tool(self.tool) is None, "Monitoring tool id leaked"


def initialize_hypothesis_gc_timing() -> None:
    # Earlier @given tests leave this Python callback installed; gc.collect() does not remove it.
    junkdrawer.gc_cumulative_time()


def _helper_outcome(call: _Call) -> _Outcome:
    try:
        value = call()
    except Exception as error:
        # Pydantic renders the deep input again in str(error), outside the call under test.
        # Do not let that reporting walk create a second automatic-GC fault.
        with gc_guard.pause_gc():
            message = str(error)
        return type(error), None, message
    return None, value, ""


def _helper_run(
    call: _Call,
    *,
    armed: bool,
    prearm: bool = False,
    gate: types.CodeType | None = None,
    failing_finalizer: bool = False,
) -> _Observation:
    """Run one walk, collecting only before and after it, and restore all harness state."""
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    records = list[str]()
    arm: _Arm | None = None
    stream = io.StringIO()
    try:
        gc.collect()
        gc.set_threshold(10**9, 10**9, 10**9)
        gc.enable()
        if armed and not prearm:
            arm = _Arm(gate)
        with contextlib.redirect_stderr(stream):
            hook, stderr = sys.unraisablehook, sys.stderr
            if armed:
                if failing_finalizer:
                    _FailingCycle()
                else:
                    for number in range(5):
                        _Cycle(number, records)
                if arm is not None:
                    arm.start()
                if prearm:
                    gc.set_threshold(1, 1, 1)
            outcome = _helper_outcome(call)
            hook_unchanged = sys.unraisablehook is hook
            stderr_unchanged = sys.stderr is stderr
            assert gc.isenabled(), "Walk left automatic GC disabled"
            expected_thresholds = (
                (1, 1, 1) if prearm or (arm is not None and arm.codes) else (10**9,) * 3
            )
            assert gc.get_threshold() == expected_thresholds, "Walk changed automatic GC thresholds"
            if arm is not None:
                arm.close()
            gc.collect()
        return _Observation(
            outcome=outcome,
            stderr=stream.getvalue(),
            records=records,
            armed_codes=[] if arm is None else arm.codes,
            hook_unchanged=hook_unchanged,
            stderr_unchanged=stderr_unchanged,
        )
    finally:
        if arm is not None and sys.monitoring.get_tool(arm.tool) is not None:
            arm.close()
        gc.set_threshold(*before_thresholds)
        if before_enabled:
            gc.enable()
        else:
            gc.disable()
        assert gc.isenabled() is before_enabled, "Harness changed the caller's GC enabled state"
        assert gc.get_threshold() == before_thresholds, "Harness changed the caller's GC thresholds"


def _helper_assert_row2(clean: _Observation, armed: _Observation) -> None:
    ends = sorted(int(record[4:]) for record in armed["records"] if record.startswith("END "))
    fails = sorted(int(record[5:]) for record in armed["records"] if record.startswith("FAIL "))
    evidence = f"records={armed['records']}, armed_codes={armed['armed_codes']}"
    assert armed["outcome"] == clean["outcome"], f"Walk outcome changed; {evidence}"
    assert armed["hook_unchanged"], f"Walk replaced sys.unraisablehook; {evidence}"
    assert armed["stderr_unchanged"], f"Walk replaced sys.stderr; {evidence}"
    assert ends == [0, 1, 2, 3, 4] and fails == [], f"Finalizers did not finish; {evidence}"
    assert armed["stderr"] == clean["stderr"], f"Automatic GC added stderr; {evidence}"


def _helper_stack_depth() -> int:
    depth = 0
    frame = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    return depth


def _helper_run_state(call: _Call, *, enabled: bool) -> _Observation:
    """Check the walk's GC state before collecting or restoring any harness state."""
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    records = list[str]()
    stream = io.StringIO()
    try:
        gc.collect()
        gc.disable()
        gc.set_threshold(711, 11, 11)
        for number in range(5):
            _Cycle(number, records)
        if enabled:
            gc.enable()
        with contextlib.redirect_stderr(stream):
            hook, stderr = sys.unraisablehook, sys.stderr
            outcome = _helper_outcome(call)
            hook_unchanged = sys.unraisablehook is hook
            stderr_unchanged = sys.stderr is stderr
            assert gc.isenabled() is enabled, "Walk changed the caller's GC enabled state"
            assert gc.get_threshold() == (711, 11, 11), "Walk changed the caller's GC thresholds"
            gc.collect()
        return _Observation(
            outcome=outcome,
            stderr=stream.getvalue(),
            records=records,
            armed_codes=[],
            hook_unchanged=hook_unchanged,
            stderr_unchanged=stderr_unchanged,
        )
    finally:
        gc.set_threshold(*before_thresholds)
        if before_enabled:
            gc.enable()
        else:
            gc.disable()


class _ThreadRun(TypedDict):
    call: _Call
    ready: threading.Lock
    start: threading.Lock
    outcomes: list[_Outcome]
    records: list[str]
    codes: list[str]
    errors: list[BaseException]


def _helper_locked() -> threading.Lock:
    lock = threading.Lock()
    lock.acquire()
    return lock


@final
class _OverlapArm:
    def __init__(self, workers: tuple[_ThreadRun, _ThreadRun], gate: types.CodeType | None) -> None:
        self.monitor = _Arm(gate)
        self.workers = workers
        self.indices = dict[int, int]()
        self.fired = [False, False]
        self.finished = [False, False]
        self.calls = [0, 0]
        self.a_deep = _helper_locked()
        self.b_deep = _helper_locked()
        self.a_exited = _helper_locked()

    def _helper_on_start(self, code: types.CodeType, _offset: int) -> None:
        index = self.indices.get(threading.get_ident())
        if index is None or self.fired[index]:
            return
        if self.monitor.gate is not None and code is not self.monitor.gate:
            return
        self.calls[index] += 1
        if self.calls[index] & 3:
            return
        try:
            sys._getframe(self.monitor.target)
        except ValueError:
            return
        self.fired[index] = True
        self.workers[index]["codes"].append(code.co_qualname)
        # Lock methods stay in C: Event.wait/Barrier.wait would exhaust the remaining frames.
        if index == 0:
            self.a_deep.release()
            assert self.b_deep.acquire(timeout=_HANG_SECONDS), "B never reached its deep callback"
        else:
            self.b_deep.release()
            assert self.a_exited.acquire(timeout=_HANG_SECONDS), "A never exited its walk"
            # A may already have collected its own cycles under a broken per-thread guard.
            # B's fresh gen0 cycles distinguish premature enable from a shared active count.
            gc.set_threshold(10**9, 10**9, 10**9)
            for number in range(5):
                _Cycle(number, self.workers[index]["records"])
        gc.set_threshold(1, 1, 1)
        if index == 1:
            # Schedule automatic GC and reach a Python safe point before B's deep callback exits.
            _pending = {None}
            _helper_twenty(0)
        self.finished[index] = True

    def start(self) -> None:
        sys.monitoring.register_callback(
            self.monitor.tool, sys.monitoring.events.PY_START, self._helper_on_start
        )
        sys.monitoring.set_events(self.monitor.tool, sys.monitoring.events.PY_START)

    def close(self) -> None:
        self.monitor.close()


def _helper_thread_walk(index: int, worker: _ThreadRun, overlap: _OverlapArm | None) -> None:
    ready = False
    try:
        if overlap is not None:
            overlap.indices[threading.get_ident()] = index
        # Both calls have exactly the same worker stack, including line-sensitive YAML refusals.
        worker["outcomes"].append(_helper_outcome(worker["call"]))
        worker["ready"].release()
        ready = True
        assert worker["start"].acquire(timeout=_HANG_SECONDS), (
            "The controller never released this worker"
        )
        worker["outcomes"].append(_helper_outcome(worker["call"]))
    except BaseException as error:
        worker["errors"].append(error)
    finally:
        if not ready:
            worker["ready"].release()
        if index == 0 and overlap is not None:
            _helper_release(overlap.a_exited)


def _helper_release(lock: threading.Lock) -> None:
    # After a failure, teardown and a worker can both release the same pre-acquired lock.
    with contextlib.suppress(RuntimeError):
        lock.release()


def _helper_thread_run(call: _Call) -> _ThreadRun:
    return _ThreadRun(
        call=call,
        ready=_helper_locked(),
        start=_helper_locked(),
        outcomes=[],
        records=[],
        codes=[],
        errors=[],
    )


def _helper_run_threads(
    calls: tuple[_Call, _Call], *, prearm: bool, gate: types.CodeType | None
) -> tuple[list[_Observation], list[_Observation]]:
    """Keep thresholds process-wide and join every worker before restoring harness state."""
    before_enabled, before_thresholds = gc.isenabled(), gc.get_threshold()
    workers = (_helper_thread_run(calls[0]), _helper_thread_run(calls[1]))
    overlap: _OverlapArm | None = None
    threads = list[threading.Thread]()
    clean_stream, armed_stream = io.StringIO(), io.StringIO()
    try:
        gc.collect()
        gc.set_threshold(10**9, 10**9, 10**9)
        gc.enable()
        if not prearm:
            overlap = _OverlapArm(workers, gate)
        with contextlib.redirect_stderr(clean_stream):
            hook, stderr = sys.unraisablehook, sys.stderr
            for index, worker in enumerate(workers):
                thread = threading.Thread(
                    target=_helper_thread_walk,
                    args=(index, worker, overlap),
                    name=f"GC-walk-{index}",
                )
                thread.start()
                threads.append(thread)
            for worker in workers:
                assert worker["ready"].acquire(timeout=_HANG_SECONDS), (
                    "Worker never completed row 1"
                )
            errors = [error for worker in workers for error in worker["errors"]]
            if errors:
                raise BaseExceptionGroup("Row-1 worker failed", errors)
            clean_hook_unchanged = sys.unraisablehook is hook
            clean_stderr_unchanged = sys.stderr is stderr
            with contextlib.redirect_stderr(armed_stream):
                stderr = sys.stderr
                for number in range(5):
                    _Cycle(number, workers[0]["records"])
                if overlap is None:
                    for number in range(5):
                        _Cycle(number, workers[1]["records"])
                    # C parsers have no Python pause scope; release both real calls together.
                    gc.set_threshold(1, 1, 1)
                    workers[0]["start"].release()
                    workers[1]["start"].release()
                else:
                    overlap.start()
                    workers[0]["start"].release()
                    assert overlap.a_deep.acquire(timeout=_HANG_SECONDS), (
                        "A never reached its deep callback"
                    )
                    workers[1]["start"].release()
                for thread in threads:
                    thread.join()
                if overlap is not None:
                    assert all(overlap.finished), "A deep monitoring callback failed or never ran"
                    overlap.close()
                    overlap = None
                errors = [error for worker in workers for error in worker["errors"]]
                if errors:
                    raise BaseExceptionGroup("Overlapping worker failed", errors)
                hook_unchanged = sys.unraisablehook is hook
                stderr_unchanged = sys.stderr is stderr
                # Checked after both joins, before any harness restore or explicit collection.
                assert gc.isenabled(), "Overlapping walks left automatic GC disabled"
                assert gc.get_threshold() == (1, 1, 1), "Walks changed the armed GC thresholds"
                gc.collect()
        clean, armed = list[_Observation](), list[_Observation]()
        for worker in workers:
            assert len(worker["outcomes"]) == 2, "Worker did not complete both calls"
            clean.append(
                _Observation(
                    outcome=worker["outcomes"][0],
                    stderr=clean_stream.getvalue(),
                    records=[],
                    armed_codes=[],
                    hook_unchanged=clean_hook_unchanged,
                    stderr_unchanged=clean_stderr_unchanged,
                )
            )
            armed.append(
                _Observation(
                    outcome=worker["outcomes"][1],
                    stderr=armed_stream.getvalue(),
                    records=worker["records"],
                    armed_codes=worker["codes"],
                    hook_unchanged=hook_unchanged,
                    stderr_unchanged=stderr_unchanged,
                )
            )
        return clean, armed
    finally:
        for worker in workers:
            _helper_release(worker["start"])
        if overlap is not None:
            _helper_release(overlap.b_deep)
            _helper_release(overlap.a_exited)
        for thread in threads:
            thread.join()
        if overlap is not None:
            overlap.close()
        gc.set_threshold(*before_thresholds)
        if before_enabled:
            gc.enable()
        else:
            gc.disable()


def _helper_set_gc_enabled(enabled: bool) -> None:
    if enabled:
        gc.enable()
    else:
        gc.disable()
