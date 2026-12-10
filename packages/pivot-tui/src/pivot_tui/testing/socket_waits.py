from __future__ import annotations

import asyncio
import contextlib
import enum
import functools
import gc
import threading
import time
import unittest.mock
from typing import TYPE_CHECKING, Any, TypedDict

import anyio
import anyio.abc
from anyio._backends import _asyncio as backend

import pivot.unix_socket
import pivot_tui.unix_socket

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator


class Outcome(enum.StrEnum):
    DATA = "data"
    END_OF_STREAM = "EndOfStream"
    BROKEN_RESOURCE = "BrokenResourceError"
    CLOSED_RESOURCE = "ClosedResourceError"
    CANCELLED = "cancelled"
    ERROR = "error"


class Ending(TypedDict):
    stream: anyio.abc.SocketStream
    op: str
    started: float
    ended: float
    outcome: Outcome
    data: bytes | None
    error: BaseException | None
    cause: BaseException | None


class CancelledWait(TypedDict):
    owner: object
    op: str


class SocketWaits:
    """Thread-safe observations of socket waits and loop reports while the recorder is open."""

    _lock: threading.Lock
    _futures: list[tuple[asyncio.Future[Any], object, str]]
    _cancelled: list[CancelledWait]
    _endings: list[Ending]
    _reports: list[dict[str, Any]]

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._futures = list[tuple[asyncio.Future[Any], object, str]]()
        self._cancelled = list[CancelledWait]()
        self._endings = list[Ending]()
        self._reports = list[dict[str, Any]]()

    @property
    def cancelled_waits(self) -> list[CancelledWait]:
        with self._lock:
            return self._cancelled.copy() + [
                CancelledWait(owner=owner, op=op)
                for future, owner, op in self._futures
                if future.cancelled()
            ]

    @property
    def endings(self) -> list[Ending]:
        with self._lock:
            return self._endings.copy()

    @property
    def reports(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._reports.copy()

    def assert_clean(self) -> None:
        """Fail with each cancelled wait, loop report and abnormal stream ending found."""
        cancelled = self.cancelled_waits
        reports = self.reports
        bad = [
            ending
            for ending in self.endings
            if ending["outcome"] in (Outcome.CLOSED_RESOURCE, Outcome.CANCELLED, Outcome.ERROR)
        ]
        assert not (cancelled or reports or bad), (
            f"cancelled socket waits: {cancelled!r}; loop reports: {reports!r}; "
            f"abnormal stream endings: {bad!r}"
        )

    def record_report(self, _loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        with self._lock:
            self._reports.append(context.copy())

    def record_cancel(self, owner: object, op: str) -> None:
        with self._lock:
            self._cancelled.append(CancelledWait(owner=owner, op=op))

    def record_wait(self, future: asyncio.Future[Any], owner: object, op: str) -> None:
        with self._lock:
            self._futures.append((future, owner, op))

    def record_ending(self, ending: Ending) -> None:
        with self._lock:
            self._endings.append(ending)


class _LoopRecording:
    previous_handler: Callable[[asyncio.AbstractEventLoop, dict[str, Any]], object] | None
    recorders: list[SocketWaits]

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.previous_handler = loop.get_exception_handler()
        self.recorders = list[SocketWaits]()


# Only membership and patch installation/removal hold this lock, never a socket operation or GC.
_patch_lock = threading.RLock()
_loops = dict[asyncio.AbstractEventLoop, _LoopRecording]()
_patches: contextlib.ExitStack | None = None


def _active_recorders(loop: asyncio.AbstractEventLoop) -> tuple[SocketWaits, ...]:
    with _patch_lock:
        recording = _loops.get(loop)
        return tuple(recording.recorders) if recording is not None else ()


def _record_report(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    for recorder in _active_recorders(loop):
        recorder.record_report(loop, context)


def _wait(
    owner: object,
    loop: asyncio.AbstractEventLoop,
    *,
    original: Callable[..., asyncio.Future[Any]],
    op: str,
) -> asyncio.Future[Any]:
    future = original(owner, loop)
    for recorder in _active_recorders(loop):
        recorder.record_wait(future, owner, op)
    return future


async def _accept(
    owner: anyio.abc.SocketListener,
    *,
    original: Callable[..., Awaitable[anyio.abc.SocketStream]],
) -> anyio.abc.SocketStream:
    recorders = _active_recorders(asyncio.get_running_loop())
    try:
        return await original(owner)
    except asyncio.CancelledError:
        for recorder in recorders:
            recorder.record_cancel(owner, "accept")
        raise


async def _connection(
    listener: anyio.abc.SocketListener,
    wake: anyio.Event,
    *,
    original: Callable[..., Awaitable[bool]],
) -> bool:
    recorders = _active_recorders(asyncio.get_running_loop())
    try:
        return await original(listener, wake)
    except asyncio.CancelledError:
        for recorder in recorders:
            recorder.record_cancel(listener, "wait_for_connection")
        raise


async def _stream_call(
    stream: anyio.abc.SocketStream,
    *args: object,
    original: Callable[..., Awaitable[Any]],
    op: str,
    **kwargs: object,
) -> Any:
    recorders = _active_recorders(asyncio.get_running_loop())
    if not recorders:
        return await original(stream, *args, **kwargs)
    started = time.monotonic()
    outcome = Outcome.DATA
    data: bytes | None = None
    error: BaseException | None = None
    try:
        result = await original(stream, *args, **kwargs)
        if isinstance(result, bytes):
            data = result
        return result
    except BaseException as exc:
        error = exc
        match exc:
            case asyncio.CancelledError():
                outcome = Outcome.CANCELLED
            case anyio.EndOfStream():
                outcome = Outcome.END_OF_STREAM
            case anyio.BrokenResourceError():
                outcome = Outcome.BROKEN_RESOURCE
            case anyio.ClosedResourceError():
                outcome = Outcome.CLOSED_RESOURCE
            case _:
                outcome = Outcome.ERROR
        raise
    finally:
        ending = Ending(
            stream=stream,
            op=op,
            started=started,
            ended=time.monotonic(),
            outcome=outcome,
            data=data,
            error=error,
            cause=error.__cause__ if error is not None else None,
        )
        for recorder in recorders:
            recorder.record_ending(ending)


async def _readiness_wait(
    stream: anyio.abc.SocketStream,
    *,
    original: Callable[..., Awaitable[None]],
    op: str,
) -> None:
    # unix_socket's readiness waits go through anyio.wait_readable and wait_writable, whose
    # futures _wait does not see, so a cancel in one is recorded here, under the op that anyio's
    # own stream wait records.
    recorders = _active_recorders(asyncio.get_running_loop())
    try:
        await original(stream)
    except asyncio.CancelledError:
        for recorder in recorders:
            recorder.record_cancel(stream, op)
        raise


def _patch_socket_methods() -> contextlib.ExitStack:
    with contextlib.ExitStack() as patches:
        raw_mixin = backend._RawSocketMixin  # pyright: ignore[reportPrivateUsage] - instrument anyio's actual wait futures
        for name in ("_wait_until_readable", "_wait_until_writable"):
            original = getattr(raw_mixin, name)
            patches.enter_context(
                unittest.mock.patch.object(
                    raw_mixin,
                    name,
                    functools.partialmethod(_wait, original=original, op=name),
                )
            )
        patches.enter_context(
            unittest.mock.patch.object(
                backend.UNIXSocketListener,
                "accept",
                functools.partialmethod(_accept, original=backend.UNIXSocketListener.accept),
            )
        )
        for module in (pivot.unix_socket, pivot_tui.unix_socket):
            patches.enter_context(
                unittest.mock.patch.object(
                    module,
                    "wait_for_connection",
                    functools.partial(_connection, original=module.wait_for_connection),
                )
            )
            for name in ("receive", "send"):
                patches.enter_context(
                    unittest.mock.patch.object(
                        module,
                        name,
                        functools.partial(_stream_call, original=getattr(module, name), op=name),
                    )
                )
            for name, op in (
                ("_wait_readable", "_wait_until_readable"),
                ("_wait_writable", "_wait_until_writable"),
            ):
                patches.enter_context(
                    unittest.mock.patch.object(
                        module,
                        name,
                        functools.partial(_readiness_wait, original=getattr(module, name), op=op),
                    )
                )
        for name in ("receive", "send"):
            original = getattr(backend.UNIXSocketStream, name)
            patches.enter_context(
                unittest.mock.patch.object(
                    backend.UNIXSocketStream,
                    name,
                    functools.partialmethod(_stream_call, original=original, op=name),
                )
            )
        return patches.pop_all()


@contextlib.contextmanager
def record_socket_waits() -> Iterator[SocketWaits]:
    """Record this loop's UNIX waits, sharing patches until the last recorder on any loop exits."""
    global _patches
    loop = asyncio.get_running_loop()
    recorder = SocketWaits()
    with _patch_lock:
        if _patches is None:
            _patches = _patch_socket_methods()
        recording = _loops.get(loop)
        if recording is None:
            recording = _LoopRecording(loop)
            _loops[loop] = recording
            loop.set_exception_handler(_record_report)
        recording.recorders.append(recorder)
    try:
        yield recorder
    finally:
        try:
            # Cyclic failed tasks report during GC, so this recorder and handler stay active.
            gc.collect()
        finally:
            with _patch_lock:
                recording.recorders.remove(recorder)
                if not recording.recorders:
                    loop.set_exception_handler(recording.previous_handler)
                    del _loops[loop]
                if not _loops:
                    assert _patches is not None
                    _patches.close()
                    _patches = None
