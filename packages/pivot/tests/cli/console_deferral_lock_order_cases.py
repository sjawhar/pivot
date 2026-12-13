from __future__ import annotations

import contextlib
import functools
import io
import json
import logging
import os
import sys
import threading
import unittest.mock
from typing import TYPE_CHECKING, Protocol, TypedDict, final, override

from pivot import cli
from pivot.cli import _run_common

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Mapping


DEADLINE = 30


class InterruptResult(TypedDict):
    point: int
    interrupted: bool
    stranded: list[str]
    release_returned: bool
    restored: dict[str, bool]


class Verdict(TypedDict):
    case: str
    mode: str
    lock: str
    returned: dict[str, bool]
    trace: list[str]
    errors: list[str]
    writes: dict[str, list[tuple[str, bool | None]]]
    restored: dict[str, bool]
    interrupts: list[InterruptResult]
    points: int


class RecordingStream(io.StringIO):
    writes: list[tuple[str, bool | None]]
    hold: logging.Filter | None

    def __init__(self) -> None:
        super().__init__()
        self.writes = list[tuple[str, bool | None]]()
        self.hold = None

    def watch_deferral(self, handler: logging.Handler, before: list[object]) -> None:
        added = [item for item in handler.filters if item not in before]
        assert len(added) == 1, f"expected one console hold filter, got {added!r}"
        assert isinstance(added[0], logging.Filter), f"not a logging filter: {added[0]!r}"
        self.hold = added[0]

    @override
    def write(self, text: str, /) -> int:
        probe = logging.LogRecord("probe", logging.INFO, __file__, 0, "probe", None, None)
        printing = None if self.hold is None else bool(self.hold.filter(probe))
        self.writes.append((text, printing))
        return len(text)

    @override
    def flush(self) -> None:
        pass

    @override
    def isatty(self) -> bool:
        return False


@final
class _InterruptAtPoint:
    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0
        self.active = False
        self._thread = threading.get_ident()

    def point(self) -> None:
        if not self.active or threading.get_ident() != self._thread:
            return
        self.count += 1
        if self.count == self.target:
            raise KeyboardInterrupt


@final
class _ObservedLock:
    def __init__(
        self,
        lock: threading.Lock | threading.RLock,
        label: str,
        watched: str,
        engaged: threading.Event,
        trace: list[str],
        injector: _InterruptAtPoint | None = None,
    ) -> None:
        self._lock = lock
        self._label = label
        self._watched = watched
        self._engaged = engaged
        self._trace = trace
        self._injector = injector

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._injector is not None:
            self._injector.point()
        if threading.current_thread().name != self._watched:
            return self._lock.acquire(blocking, timeout)
        if self._lock.acquire(blocking=False):
            self._trace.append(f"{self._watched}+{self._label}")
            self._engaged.set()
            return True
        if not blocking:
            self._trace.append(f"{self._watched}?{self._label}(missed)")
            return False
        self._trace.append(f"{self._watched}~{self._label}(blocked)")
        self._engaged.set()
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> _ObservedLock:
        if self._injector is not None:
            self._injector.point()
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        self.release()

    def __getattr__(self, name: str) -> object:
        return getattr(self._lock, name)


class _Lock(Protocol):
    def acquire(self) -> bool: ...

    def release(self) -> None: ...

    def __enter__(self) -> object: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
        /,
    ) -> object: ...


@final
class ContextManagerOnlyLock:
    """A handler lock offering only a with statement and a no-argument acquire and release."""

    def __init__(self, lock: _Lock) -> None:
        self._lock = lock

    def acquire(self) -> bool:
        return self._lock.acquire()

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> ContextManagerOnlyLock:
        self._lock.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        self._lock.__exit__(exc_type, exc_value, traceback)

    def __getattr__(self, name: str) -> object:
        return getattr(self._lock, name)


@final
class _ReentrantHandler(logging.StreamHandler[RecordingStream]):
    def __init__(
        self,
        stream: RecordingStream,
        inside: threading.Event,
        engaged: threading.Event,
        errors: list[str],
    ) -> None:
        super().__init__(stream)
        self._inside = inside
        self._engaged = engaged
        self._errors = errors

    @override
    def emit(self, record: logging.LogRecord) -> None:
        if record.name == "row.outer" and threading.current_thread().name == "logging":
            self._inside.set()
            if not self._engaged.wait(DEADLINE):
                self._errors.append("B.emit saw no competing lock acquisition before its deadline")
                return
            logging.getLogger("row.side").warning("inner")
        super().emit(record)


def _helper_call(
    action: Callable[[], object], name: str, returned: dict[str, bool], errors: list[str]
) -> None:
    try:
        action()
    except BaseException as error:
        errors.append(repr(error))
    else:
        returned[name] = True


def _helper_finish(verdict: Verdict, output_fd: int) -> None:
    # Do not run logging.shutdown: a failed case deliberately leaves handler locks held.
    os.write(output_fd, (json.dumps(verdict) + "\n").encode())
    os._exit(0)


def _helper_observe_handler_locks(
    handlers: Mapping[str, logging.Handler],
    verdict: Verdict,
    watched: str,
    engaged: threading.Event,
    injector: _InterruptAtPoint | None = None,
) -> dict[str, threading.Lock | threading.RLock]:
    # Annotated, not constructed with dict[...](): threading.RLock is a function at run time.
    locks: dict[str, threading.Lock | threading.RLock] = {}
    for label, handler in handlers.items():
        handler.setFormatter(logging.Formatter("%(name)s:%(message)s"))
        handler.addFilter(logging.Filter())
        lock = handler.lock
        assert lock is not None, f"{label} has no handler lock"
        locks[label] = lock
        observed = _ObservedLock(lock, label, watched, engaged, verdict["trace"], injector)
        # Handler.lock's stub does not include lock-compatible proxies.
        handler.lock = (  # pyright: ignore[reportAttributeAccessIssue] - same context-manager API
            ContextManagerOnlyLock(observed) if verdict["lock"] == "cm-only" else observed
        )
    return locks


def _helper_observe_hold_locks(
    streams: Mapping[str, RecordingStream],
    verdict: Verdict,
    watched: str,
    engaged: threading.Event,
    injector: _InterruptAtPoint | None = None,
) -> dict[str, threading.RLock]:
    locks = dict[str, threading.RLock]()
    for label, stream in streams.items():
        hold = stream.hold
        assert isinstance(hold, _run_common._HoldWhileTuiRuns)
        locks[f"{label}.hold"] = hold.filter_lock
        hold._lock = _ObservedLock(  # pyright: ignore[reportAttributeAccessIssue] - same lock API
            hold.filter_lock, f"{label}.hold", watched, engaged, verdict["trace"], injector
        )
    return locks


def _helper_case(verdict: Verdict, output_fd: int) -> None:
    stderr = RecordingStream()
    stdout = RecordingStream()
    sys.stderr = stderr
    sys.stdout = stdout
    inside = threading.Event()
    engaged = threading.Event()
    watched = "second" if verdict["case"] == "row6" else "takeover"
    verdict["returned"] = {"logging": False, watched: False, "release": False}
    verdict["writes"] = {"stderr": stderr.writes, "stdout": stdout.writes}
    handler_a = logging.StreamHandler(stderr)
    handler_b = _ReentrantHandler(stdout, inside, engaged, verdict["errors"])
    handlers = {"A": handler_a, "B": handler_b}
    _helper_observe_handler_locks(handlers, verdict, watched, engaged)
    root = logging.getLogger()
    root.handlers = [handler_b, handler_a] if verdict["case"] == "row2" else [handler_a, handler_b]
    root.setLevel(logging.WARNING)
    outer = logging.getLogger("row.outer")
    outer.handlers = []
    outer.propagate = True
    outer.setLevel(logging.WARNING)
    side = logging.getLogger("row.side")
    side.handlers = [handler_a]
    side.propagate = False
    side.setLevel(logging.WARNING)
    before_handles = {label: handler.handle for label, handler in handlers.items()}
    before_filters = {label: list(handler.filters) for label, handler in handlers.items()}
    manager = _run_common.defer_console_logging(hold_now=False)
    console = manager.__enter__()
    stderr.watch_deferral(handler_a, list(before_filters["A"]))
    stdout.watch_deferral(handler_b, list(before_filters["B"]))
    _helper_observe_hold_locks({"A": stderr, "B": stdout}, verdict, watched, engaged)
    logging_thread = threading.Thread(
        name="logging",
        target=_helper_call,
        args=(
            functools.partial(outer.warning, "outer"),
            "logging",
            verdict["returned"],
            verdict["errors"],
        ),
        daemon=True,
    )
    logging_thread.start()
    if not inside.wait(DEADLINE):
        verdict["errors"].append("logging never entered B.emit before its deadline")
        _helper_finish(verdict, output_fd)
    action = (
        functools.partial(side.warning, "second") if watched == "second" else console.start_holding
    )
    competing_thread = threading.Thread(
        name=watched,
        target=_helper_call,
        args=(action, watched, verdict["returned"], verdict["errors"]),
        daemon=True,
    )
    competing_thread.start()
    logging_thread.join(DEADLINE)
    competing_thread.join(DEADLINE)
    if logging_thread.is_alive() or competing_thread.is_alive():
        _helper_finish(verdict, output_fd)
    release_thread = threading.Thread(
        name="release",
        target=_helper_call,
        args=(
            functools.partial(manager.__exit__, None, None, None),
            "release",
            verdict["returned"],
            verdict["errors"],
        ),
        daemon=True,
    )
    release_thread.start()
    release_thread.join(DEADLINE)
    if release_thread.is_alive():
        _helper_finish(verdict, output_fd)
    verdict["restored"] = {
        label: handler.handle == before_handles[label] and handler.filters == before_filters[label]
        for label, handler in handlers.items()
    }


def _helper_enter_stack(
    injector: _InterruptAtPoint,
    original: Callable[[contextlib.ExitStack], contextlib.ExitStack],
    stack: contextlib.ExitStack,
) -> contextlib.ExitStack:
    injector.point()
    return original(stack)


def _helper_probe_locks(
    locks: dict[str, threading.Lock | threading.RLock], stranded: list[str]
) -> None:
    for label, lock in locks.items():
        if lock.acquire(False):
            lock.release()
        else:
            stranded.append(label)


def _helper_interrupt_case(verdict: Verdict) -> None:
    target = 1
    while True:
        stderr = RecordingStream()
        stdout = RecordingStream()
        sys.stderr = stderr
        sys.stdout = stdout
        handlers = {"A": logging.StreamHandler(stderr), "B": logging.StreamHandler(stdout)}
        injector = _InterruptAtPoint(target)
        watched = threading.current_thread().name
        engaged = threading.Event()
        locks = _helper_observe_handler_locks(handlers, verdict, watched, engaged, injector)
        root = logging.getLogger()
        root.handlers = list(handlers.values())
        root.setLevel(logging.WARNING)
        before_handles = {label: handler.handle for label, handler in handlers.items()}
        before_filters = {label: list(handler.filters) for label, handler in handlers.items()}
        manager = _run_common.defer_console_logging(hold_now=False)
        console = manager.__enter__()
        stderr.watch_deferral(handlers["A"], list(before_filters["A"]))
        stdout.watch_deferral(handlers["B"], list(before_filters["B"]))
        holds = _helper_observe_hold_locks(
            {"A": stderr, "B": stdout}, verdict, watched, engaged, injector
        )
        locks.update(holds)
        result = InterruptResult(
            point=target,
            interrupted=False,
            stranded=[],
            release_returned=False,
            restored={"A": False, "B": False},
        )
        # Interrupt before the underlying acquire: taking a lock and then interrupting before
        # enter_context registers its exit is a window the base implementation shares.
        original_enter = contextlib.ExitStack.__enter__
        with unittest.mock.patch.object(
            contextlib.ExitStack,
            "__enter__",
            autospec=True,
            side_effect=functools.partial(_helper_enter_stack, injector, original_enter),
        ):
            injector.active = True
            try:
                console.start_holding()
            except KeyboardInterrupt:
                result["interrupted"] = True
            finally:
                injector.active = False
        probe = threading.Thread(
            target=_helper_probe_locks, args=(locks, result["stranded"]), daemon=True
        )
        probe.start()
        probe.join(DEADLINE)
        if probe.is_alive():
            verdict["errors"].append(f"row 9 point {target}: lock probe did not return")
        returned = {"release": False}
        release = threading.Thread(
            name=f"release-{target}",
            target=_helper_call,
            args=(
                functools.partial(manager.__exit__, None, None, None),
                "release",
                returned,
                verdict["errors"],
            ),
            daemon=True,
        )
        release.start()
        release.join(DEADLINE)
        result["release_returned"] = returned["release"]
        result["restored"] = {
            label: handler.handle == before_handles[label]
            and handler.filters == before_filters[label]
            for label, handler in handlers.items()
        }
        if injector.count < target:
            verdict["points"] = target - 1
            return
        verdict["interrupts"].append(result)
        target += 1


def _helper_main() -> None:
    output_fd = os.dup(1)
    case, mode, lock = sys.argv[1:]
    verdict = Verdict(
        case=case,
        mode=mode,
        lock=lock,
        returned={},
        trace=[],
        errors=[],
        writes={},
        restored={"A": False, "B": False},
        interrupts=[],
        points=0,
    )
    try:
        assert case in {"row1", "row2", "row6", "row9"}, f"unknown case: {case}"
        assert mode in {"plain", "hooks"}, f"unknown mode: {mode}"
        assert lock in {"rlock", "cm-only"}, f"unknown lock kind: {lock}"
        hooks = cli._plain_logs() if mode == "hooks" else contextlib.nullcontext()
        with hooks:
            if case == "row9":
                _helper_interrupt_case(verdict)
            else:
                _helper_case(verdict, output_fd)
    except BaseException as error:
        verdict["errors"].append(repr(error))
    _helper_finish(verdict, output_fd)


if __name__ == "__main__":
    _helper_main()
