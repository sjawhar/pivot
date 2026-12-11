from __future__ import annotations

import contextlib
import functools
import io
import json
import logging
import os
import sys
import threading
from typing import TYPE_CHECKING, TypedDict, final, override

from pivot import cli
from pivot.cli import _run_common

if TYPE_CHECKING:
    import types
    from collections.abc import Callable


DEADLINE = 30


class Verdict(TypedDict):
    case: str
    mode: str
    returned: dict[str, bool]
    trace: list[str]
    errors: list[str]
    writes: dict[str, list[tuple[str, bool | None]]]
    restored: dict[str, bool]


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
class _ObservedLock:
    def __init__(
        self,
        lock: threading.Lock | threading.RLock,
        label: str,
        watched: str,
        engaged: threading.Event,
        trace: list[str],
    ) -> None:
        self._lock = lock
        self._label = label
        self._watched = watched
        self._engaged = engaged
        self._trace = trace

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if threading.current_thread().name != self._watched:
            return self._lock.acquire(blocking, timeout)
        if self._lock.acquire(blocking=False):
            self._trace.append(f"{self._watched}+{self._label}")
            self._engaged.set()
            return True
        if not blocking:
            return False
        self._trace.append(f"{self._watched}~{self._label}(blocked)")
        self._engaged.set()
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> _ObservedLock:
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


def _helper_exit_deferral(
    manager: contextlib.AbstractContextManager[_run_common._ConsoleDeferral],
) -> None:
    manager.__exit__(None, None, None)


def _helper_finish(verdict: Verdict, output_fd: int) -> None:
    # Do not run logging.shutdown: a failed case deliberately leaves handler locks held.
    os.write(output_fd, (json.dumps(verdict) + "\n").encode())
    os._exit(0)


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
    for label, handler in handlers.items():
        handler.setFormatter(logging.Formatter("%(name)s:%(message)s"))
        handler.addFilter(logging.Filter())
        lock = handler.lock
        assert lock is not None, f"{label} has no handler lock"
        # Handler.lock's stub does not include lock-compatible proxies.
        observed = _ObservedLock(lock, label, watched, engaged, verdict["trace"])
        handler.lock = observed  # pyright: ignore[reportAttributeAccessIssue] - same lock API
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
            functools.partial(_helper_exit_deferral, manager),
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


def _helper_main() -> None:
    output_fd = os.dup(1)
    case, mode = sys.argv[1:]
    verdict = Verdict(
        case=case,
        mode=mode,
        returned={},
        trace=[],
        errors=[],
        writes={},
        restored={"A": False, "B": False},
    )
    try:
        assert case in {"row1", "row2", "row6"}, f"unknown case: {case}"
        assert mode in {"plain", "hooks"}, f"unknown mode: {mode}"
        hooks = cli._plain_logs() if mode == "hooks" else contextlib.nullcontext()
        with hooks:
            _helper_case(verdict, output_fd)
    except BaseException as error:
        verdict["errors"].append(repr(error))
    _helper_finish(verdict, output_fd)


if __name__ == "__main__":
    _helper_main()
