from __future__ import annotations

import argparse
import atexit
import functools
import json
import os
import pathlib
import runpy
import select
import sys
import threading
from typing import TYPE_CHECKING, Literal, Protocol, final
from unittest import mock

import watchfiles.main

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from types import TracebackType

    from watchfiles._rust_notify import RustNotify

    from pivot_tui.run import PivotApp


class _StopEvent(Protocol):
    def is_set(self) -> bool: ...
    def wait(self, timeout: float | None = None) -> bool: ...


@final
class _Probe:
    directory: pathlib.Path
    lock: threading.Lock
    calls: set[int]
    contexts: set[int]
    next_call: int
    next_context: int
    stop_observed: bool
    armed_context: int | None
    native_type: type[RustNotify]

    def __init__(self, directory: pathlib.Path) -> None:
        self.directory = directory
        self.lock = threading.Lock()
        self.calls = set[int]()
        self.contexts = set[int]()
        self.next_call = 0
        self.next_context = 0
        self.stop_observed = False
        self.armed_context = None
        self.native_type = watchfiles.main.RustNotify  # pyright: ignore[reportPrivateImportUsage] - watchfiles.main re-exports RustNotify from _rust_notify

    def record(self, event: str, *, call: int | None = None, context: int | None = None) -> None:
        with self.lock:
            self._record_locked(event, call=call, context=context)

    def _record_locked(
        self, event: str, *, call: int | None = None, context: int | None = None
    ) -> None:
        record = {
            "event": event,
            "call": call,
            "context": context,
            "active_calls": sorted(self.calls),
            "active_contexts": sorted(self.contexts),
        }
        with (self.directory / "native.jsonl").open("a") as output:
            output.write(json.dumps(record) + "\n")

    def wait_for(self, name: str) -> None:
        descriptor = os.open(self.directory / name, os.O_RDONLY | os.O_NONBLOCK)
        try:
            readable, _, _ = select.select([descriptor], [], [], 30)
            if not readable or os.read(descriptor, 1) != b"x":
                raise TimeoutError(f"the native probe's {name} FIFO was not released")
        finally:
            os.close(descriptor)

    def report(self) -> None:
        self.record("final_atexit")


@final
class _NativeStop:
    probe: _Probe
    event: _StopEvent
    call: int
    context: int

    def __init__(self, probe: _Probe, event: _StopEvent, call: int, context: int) -> None:
        self.probe = probe
        self.event = event
        self.call = call
        self.context = context

    def is_set(self) -> bool:
        gated = False
        with self.probe.lock:
            if self.probe.armed_context is None and (self.probe.directory / "arm").exists():
                self.probe.armed_context = self.context
                gated = True
                # This callback is made by RustNotify.watch, not its Python wrapper.
                self.probe._record_locked("native_entry", call=self.call, context=self.context)
        if gated:
            self.probe.wait_for("begin-quit")
            # Keep this native callback active until the real stop request reaches its event.
            if not self.event.wait(timeout=30):
                raise TimeoutError("the native probe's stop event was not set within 30 seconds")
        stopped = self.event.is_set()
        if stopped:
            hold_final = False
            with self.probe.lock:
                if not self.probe.stop_observed and self.probe.armed_context == self.context:
                    self.probe.stop_observed = True
                    hold_final = True
                    self.probe._record_locked("stop_observed", call=self.call, context=self.context)
            if hold_final:
                self.probe.wait_for("final-release")
        return stopped


@final
class _NativeWatch:
    probe: _Probe
    native: RustNotify
    context: int

    def __init__(
        self,
        probe: _Probe,
        watch_paths: list[str],
        debug: bool,
        force_polling: bool,
        poll_delay_ms: int,
        recursive: bool,
        ignore_permission_denied: bool,
    ) -> None:
        self.probe = probe
        self.native = probe.native_type(
            watch_paths, debug, force_polling, poll_delay_ms, recursive, ignore_permission_denied
        )
        with probe.lock:
            probe.next_context += 1
            self.context = probe.next_context

    def __enter__(self) -> _NativeWatch:
        self.native.__enter__()
        with self.probe.lock:
            self.probe.contexts.add(self.context)
            self.probe._record_locked("native_context_entered", context=self.context)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.native.__exit__(exc_type, exc, traceback)
        with self.probe.lock:
            self.probe.contexts.remove(self.context)
            self.probe._record_locked("native_context_closed", context=self.context)

    def watch(
        self,
        debounce_ms: int,
        step_ms: int,
        timeout_ms: int,
        stop_event: _StopEvent,
    ) -> set[tuple[int, str]] | Literal["signal", "stop", "timeout"]:
        with self.probe.lock:
            self.probe.next_call += 1
            call = self.probe.next_call
            self.probe.calls.add(call)
            self.probe._record_locked("native_call", call=call, context=self.context)
        try:
            return self.native.watch(
                debounce_ms,
                step_ms,
                timeout_ms,
                _NativeStop(self.probe, stop_event, call, self.context),
            )
        finally:
            with self.probe.lock:
                self.probe.calls.remove(call)
                self.probe._record_locked("native_return", call=call, context=self.context)


def _helper_record_ui_ready(app: PivotApp, probe: _Probe) -> None:
    app.query_one("Header HeaderTitle")
    probe.record("ui_ready")


async def _helper_on_mount(
    app: PivotApp, probe: _Probe, original: Callable[[PivotApp], Awaitable[None]]
) -> None:
    await original(app)
    app.call_after_refresh(_helper_record_ui_ready, app, probe)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("entrypoint")
    arguments = parser.parse_args()
    probe = _Probe(arguments.directory)
    # Registered before Pivot imports: this report runs after its Click/atexit cleanup.
    atexit.register(probe.report)
    sys.argv = [arguments.entrypoint, "repro", "--watch", "--tui", "--debounce", "50"]
    sys.path[0] = str(pathlib.Path(arguments.entrypoint).parent)
    import pivot_tui.run

    with (
        mock.patch.object(watchfiles.main, "RustNotify", functools.partial(_NativeWatch, probe)),
        mock.patch.object(
            pivot_tui.run.PivotApp,
            "on_mount",
            functools.partialmethod(_helper_on_mount, probe, pivot_tui.run.PivotApp.on_mount),
        ),
    ):
        runpy.run_path(arguments.entrypoint, run_name="__main__")


if __name__ == "__main__":
    _main()
