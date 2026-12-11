"""Run plain watch in-process, as an application that embeds pivot does, and report what the
application sees.

Usage: <venv>/bin/python inproc_watch.py <project> <main|api|thread>

``main`` calls the public ``pivot.cli.main()`` and ``api`` calls ``pivot.api.main()``, each on the
main thread with ``sys.argv`` set to ``pivot repro --watch``. ``thread`` calls
``pivot.cli.main()`` the same way on a worker thread.

The application leaves SIGTERM at its default and sets a signal wakeup fd of its own. It records
its signal state before watch starts and again, on the main thread, after watch ends: each stop
signal's Python handler, whether the kernel reports SIGINT and SIGTERM blocked, ignored and
caught, and the wakeup fd. When watch reports its first completed stage, the probe samples the
handlers and the kernel's state on the thread that runs watch's event loop, then stops watch:
for ``main`` and ``api`` with Ctrl-C sent to itself, as the application's user would press it;
for ``thread``, where Python delivers no signal, by cancelling the engine's run from the main
thread, since nothing but the application can stop watch there.

It prints one JSON object as its last stdout line: ``before``, ``during``,
``sampled_on_loop_thread``, ``outcome`` (how the call into pivot ended) and ``after``. When watch
completes no stage within the probe's limits, it leaves out ``during`` and still exits 0.
"""

from __future__ import annotations

import json
import os
import pathlib
import signal
import socket
import sys
import threading
from typing import TYPE_CHECKING
from unittest import mock

import anyio
import anyio.from_thread
import anyio.lowlevel

from pivot import api, cli
from pivot.engine import engine, sinks

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from pivot.engine.types import OutputEvent

# The longest the probe waits for watch's first completed stage, and then for watch to end, in
# seconds
_LIMIT = 60


def _handler_names() -> dict[str, str]:
    return {
        name: getattr(handler, "__name__", None) or str(handler)
        for name, handler in (
            ("SIGINT", signal.getsignal(signal.SIGINT)),
            ("SIGTERM", signal.getsignal(signal.SIGTERM)),
        )
    }


def _kernel() -> dict[str, str]:
    """Return, for SIGINT and SIGTERM, whether the kernel reports each blocked, ignored and
    caught for this process (SigBlk, SigIgn and SigCgt in /proc/self/status)."""
    masks = {
        key: int(value, 16)
        for key, _, value in (
            line.partition(":")
            for line in pathlib.Path("/proc/self/status").read_text().splitlines()
        )
        if key in ("SigBlk", "SigIgn", "SigCgt")
    }
    return {
        f"{name}:{key}": "yes" if masks[key] & (1 << (signum - 1)) else "no"
        for name, signum in (("SIGINT", signal.SIGINT), ("SIGTERM", signal.SIGTERM))
        for key in ("SigBlk", "SigIgn", "SigCgt")
    }


def _state() -> dict[str, object]:
    """Return the signal state an application owns, read on the main thread."""
    wakeup_fd = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(wakeup_fd)
    return {"handlers": _handler_names(), "kernel": _kernel(), "wakeup_fd": wakeup_fd}


def _record_outcome(entry: str, report: dict[str, object]) -> None:
    """Run plain watch through ``entry`` and record in ``report`` how the call ended."""
    try:
        if entry == "api":
            api.main()
        else:
            cli.main()
    except BaseException as error:  # noqa: BLE001 - report what the embedder observes
        report["outcome"] = f"raised {error!r}"
        return
    report["outcome"] = "returned"


def _sampling_handle(
    report: dict[str, object], sampled: threading.Event, loop_thread: threading.Thread
) -> Callable[[sinks.ResultCollectorSink, OutputEvent], Coroutine[None, None, None]]:
    """Return a ``ResultCollectorSink.handle`` that, on the first completed stage only, samples
    the signal state on the thread it runs on, which runs watch's event loop, and sets
    ``sampled``."""
    handle = sinks.ResultCollectorSink.handle

    async def _handle(sink: sinks.ResultCollectorSink, event: OutputEvent) -> None:
        if event["type"] == "stage_completed" and not sampled.is_set():
            report["during"] = {"handlers": _handler_names(), "kernel": _kernel()}
            report["sampled_on_loop_thread"] = threading.current_thread() is loop_thread
            sampled.set()
        await handle(sink, event)

    return _handle


def _cancellable_run(
    runs: list[tuple[anyio.CancelScope, anyio.lowlevel.EventLoopToken]],
) -> Callable[..., Coroutine[None, None, None]]:
    """Return an ``Engine.run`` that runs the original inside a cancel scope and records that
    scope, with the token of the event loop it runs on, in ``runs``."""
    run = engine.Engine.run

    async def _run(eng: engine.Engine, *, exit_on_completion: bool = True) -> None:
        with anyio.CancelScope() as scope:
            runs.append((scope, anyio.lowlevel.current_token()))
            await run(eng, exit_on_completion=exit_on_completion)

    return _run


def _interrupt_once_sampled(sampled: threading.Event) -> None:
    """Send this process Ctrl-C once watch is sampled, or once the limit passes without it."""
    sampled.wait(_LIMIT)
    os.kill(os.getpid(), signal.SIGINT)


def _watch_on_the_main_thread(entry: str, report: dict[str, object]) -> None:
    """Run plain watch on the main thread and stop it with Ctrl-C once it is sampled."""
    sampled = threading.Event()
    threading.Thread(target=_interrupt_once_sampled, args=(sampled,), daemon=True).start()
    handle = _sampling_handle(report, sampled, threading.main_thread())
    with mock.patch.object(sinks.ResultCollectorSink, "handle", handle):
        _record_outcome(entry, report)


def _watch_on_a_thread(report: dict[str, object]) -> bool:
    """Run plain watch on a worker thread and, once it is sampled, cancel the engine's run from
    the main thread; return whether watch ended within the limit."""
    sampled = threading.Event()
    runs = list[tuple[anyio.CancelScope, anyio.lowlevel.EventLoopToken]]()
    thread = threading.Thread(
        target=_record_outcome, args=("thread", report), daemon=True, name="watch"
    )
    with (
        mock.patch.object(
            sinks.ResultCollectorSink, "handle", _sampling_handle(report, sampled, thread)
        ),
        mock.patch.object(engine.Engine, "run", _cancellable_run(runs)),
    ):
        thread.start()
        sampled.wait(_LIMIT)
        if thread.is_alive():
            for scope, token in runs:
                anyio.from_thread.run_sync(scope.cancel, token=token)
        thread.join(_LIMIT)
    return not thread.is_alive()


def main() -> None:
    project, entry = pathlib.Path(sys.argv[1]), sys.argv[2]
    os.chdir(project)
    wakeup_reader, wakeup_writer = socket.socketpair()
    wakeup_reader.setblocking(False)
    wakeup_writer.setblocking(False)
    signal.set_wakeup_fd(wakeup_writer.fileno())
    report: dict[str, object] = {"before": _state()}
    sys.argv = ["pivot", "repro", "--watch"]
    if entry == "thread":
        ended = _watch_on_a_thread(report)
    else:
        _watch_on_the_main_thread(entry, report)
        ended = True
    report["after"] = _state()
    print(json.dumps(report), flush=True)
    if not ended:
        # Nothing but the process's exit stops watch still running on another thread.
        os._exit(0)


if __name__ == "__main__":
    main()
