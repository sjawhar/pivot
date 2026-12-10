from __future__ import annotations

import asyncio
import contextlib
import functools
import socket
import threading
import time
from typing import TYPE_CHECKING, Any, TypedDict

import anyio
import anyio.abc
import anyio.to_thread
import pytest
from anyio._backends import _asyncio as backend

import pivot.unix_socket
from pivot_tui import unix_socket
from pivot_tui.testing import socket_waits

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
    from types import ModuleType


@contextlib.asynccontextmanager
async def _helper_pair(
    path: pathlib.Path,
) -> AsyncIterator[tuple[anyio.abc.SocketStream, anyio.abc.SocketStream]]:
    async with (
        await unix_socket.create_unix_listener(path) as listener,
        await unix_socket.connect_unix(path) as client,
        await listener.accept() as peer,
    ):
        yield client, peer


async def _helper_failed_task() -> None:
    raise RuntimeError("cyclic unretrieved failure")


async def _helper_cyclic_failure() -> dict[str, object]:
    task = asyncio.create_task(_helper_failed_task())
    cycle = dict[str, object](task=task)
    cycle["cycle"] = cycle
    await asyncio.sleep(0)
    assert task.done(), "the cyclic task must fail before the recorder exits"
    return cycle


def _helper_send_then_cancel(peer: anyio.abc.SocketStream, task: asyncio.Task[bytes]) -> None:
    raw = peer.extra(anyio.abc.SocketAttribute.raw_socket)
    assert raw.send(b"x") == 1, "the race must make the socket readable before cancelling"
    asyncio.get_running_loop().call_soon(task.cancel)


def _helper_drain_then_cancel(peer: anyio.abc.SocketStream, task: asyncio.Task[None]) -> None:
    raw = peer.extra(anyio.abc.SocketAttribute.raw_socket)
    drained = 0
    with contextlib.suppress(BlockingIOError):
        while chunk := raw.recv(1 << 20):
            drained += len(chunk)
    assert drained > 0, "the race must make the socket writable before cancelling"
    asyncio.get_running_loop().call_soon(task.cancel)


_COPIES = [
    pytest.param(pivot.unix_socket, id="pivot"),
    pytest.param(unix_socket, id="pivot-tui"),
]


@pytest.mark.anyio
async def test_a_cyclic_unretrieved_failure_is_reported_during_recorder_exit() -> None:
    with anyio.fail_after(10):
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        with socket_waits.record_socket_waits() as waits:
            cycle = await _helper_cyclic_failure()
            assert waits.reports == [], "the cycle must keep the failure alive until exit"
            del cycle
        assert loop.get_exception_handler() is previous, "the previous handler must be restored"
        assert len(waits.reports) == 1, waits.reports
        report = waits.reports[0]
        assert report["message"] == "Task exception was never retrieved", report
        assert str(report["exception"]) == "cyclic unretrieved failure", report
        with pytest.raises(AssertionError, match="cyclic unretrieved failure"):
            waits.assert_clean()


@pytest.mark.anyio
async def test_a_receive_cancelled_when_readable_records_the_anyio_race(
    tmp_path: pathlib.Path,
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with _helper_pair(tmp_path / "race.sock") as (client, peer):
            task = asyncio.create_task(client.receive())
            await anyio.wait_all_tasks_blocked()
            asyncio.get_running_loop().call_soon(_helper_send_then_cancel, peer, task)
            with pytest.raises(asyncio.CancelledError):
                await task
            # Both the done callback and the already-queued reader must run before exit.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        assert any(wait["op"] == "_wait_until_readable" for wait in waits.cancelled_waits), (
            waits.cancelled_waits
        )
        assert len(waits.reports) == 1, waits.reports
        assert isinstance(waits.reports[0]["exception"], asyncio.InvalidStateError), waits.reports
        assert waits.endings[-1]["outcome"] == socket_waits.Outcome.CANCELLED, waits.endings
        with pytest.raises(AssertionError, match="cancelled"):
            waits.assert_clean()


async def _helper_cancel_a_receive_when_readable(
    module: ModuleType, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> asyncio.Task[Any]:
    task = asyncio.create_task(module.receive(client, 65536))
    await anyio.wait_all_tasks_blocked()
    asyncio.get_running_loop().call_soon(_helper_send_then_cancel, peer, task)
    return task


async def _helper_cancel_a_send_when_writable(
    module: ModuleType, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> asyncio.Task[Any]:
    client.extra(anyio.abc.SocketAttribute.raw_socket).setsockopt(
        socket.SOL_SOCKET, socket.SO_SNDBUF, 4096
    )
    task = asyncio.create_task(module.send(client, b"x" * (1024 * 1024)))
    await anyio.wait_all_tasks_blocked()
    assert not task.done(), "the send must wait on the full socket buffer"
    asyncio.get_running_loop().call_soon(_helper_drain_then_cancel, peer, task)
    return task


type _Race = Callable[
    [ModuleType, anyio.abc.SocketStream, anyio.abc.SocketStream], Awaitable[asyncio.Task[Any]]
]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "race",
    [
        pytest.param(_helper_cancel_a_receive_when_readable, id="receive"),
        pytest.param(_helper_cancel_a_send_when_writable, id="send"),
    ],
)
@pytest.mark.parametrize("module", _COPIES)
async def test_a_helper_wait_cancelled_when_ready_reports_nothing(
    tmp_path: pathlib.Path, module: ModuleType, race: _Race
) -> None:
    """The anyio race above, through unix_socket's receive and send: no loop report."""
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with _helper_pair(tmp_path / "ready.sock") as (client, peer):
            task = await race(module, client, peer)
            with pytest.raises(asyncio.CancelledError):
                await task
            # Both the done callback and the already-queued readiness callback must run before exit.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        assert waits.reports == [], waits.reports


class _Calls(TypedDict):
    receive: Callable[[int], Coroutine[Any, Any, bytes]]
    send: Callable[[bytes], Coroutine[Any, Any, None]]
    aclose: Callable[[], Awaitable[None]]


def _helper_stream_calls(stream: anyio.abc.SocketStream) -> _Calls:
    return _Calls(receive=stream.receive, send=stream.send, aclose=stream.aclose)


def _helper_module_calls(module: ModuleType, stream: anyio.abc.SocketStream) -> _Calls:
    """Bind the module's helpers to ``stream``, reading them as they are patched now."""
    return _Calls(
        receive=functools.partial(module.receive, stream),
        send=functools.partial(module.send, stream),
        aclose=functools.partial(module.aclose, stream),
    )


async def _helper_after_a_delivered_cancel(call: Callable[[], Awaitable[object]]) -> object:
    """Make ``call`` in a task whose cancel is already delivered."""
    task = asyncio.current_task()
    assert task is not None, "the call must run in a task"
    task.cancel()
    return await call()


async def _helper_receive_then_send(
    calls: _Calls, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> None:
    reply = asyncio.create_task(calls["receive"](65536))
    await anyio.wait_all_tasks_blocked()
    raw_peer = peer.extra(anyio.abc.SocketAttribute.raw_socket)
    assert raw_peer.send(b"reply") == 5, "queue the whole test reply in this turn"
    assert await reply == b"reply", "the receive must read the peer's reply"
    await calls["send"](b"request")


async def _helper_end_the_stream(
    calls: _Calls, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> None:
    unix_socket.end_waits(client)
    with pytest.raises(anyio.EndOfStream):
        await calls["receive"](65536)
    with pytest.raises(anyio.BrokenResourceError):
        await calls["send"](b"later")
    await calls["aclose"]()
    with pytest.raises(anyio.ClosedResourceError):
        await calls["receive"](65536)


async def _helper_cancel_in_the_waits(
    calls: _Calls, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> None:
    receiving = asyncio.create_task(calls["receive"](65536))
    await anyio.wait_all_tasks_blocked()
    receiving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await receiving
    client.extra(anyio.abc.SocketAttribute.raw_socket).setsockopt(
        socket.SOL_SOCKET, socket.SO_SNDBUF, 4096
    )
    sending = asyncio.create_task(calls["send"](b"x" * (1024 * 1024)))
    await anyio.wait_all_tasks_blocked()
    assert not sending.done(), "the send must wait on the full socket buffer"
    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending


async def _helper_cancel_at_the_checkpoints(
    calls: _Calls, client: anyio.abc.SocketStream, peer: anyio.abc.SocketStream
) -> None:
    for call in (
        functools.partial(calls["receive"], 65536),
        functools.partial(calls["send"], b"unsent"),
    ):
        task = asyncio.create_task(_helper_after_a_delivered_cancel(call))
        await asyncio.wait([task])
        assert task.cancelled(), "the delivered cancel must end the call"


type _Case = Callable[[_Calls, anyio.abc.SocketStream, anyio.abc.SocketStream], Awaitable[None]]
type _EndingShape = tuple[str, socket_waits.Outcome, bytes | None, type[BaseException] | None]


def _helper_ending_shapes(
    waits: socket_waits.SocketWaits, stream: anyio.abc.SocketStream
) -> list[_EndingShape]:
    endings = waits.endings
    assert all(ending["stream"] is stream for ending in endings), endings
    return [
        (
            ending["op"],
            ending["outcome"],
            ending["data"],
            None if ending["cause"] is None else type(ending["cause"]),
        )
        for ending in endings
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("case", "endings", "cancelled_waits"),
    [
        pytest.param(
            _helper_receive_then_send,
            [
                ("receive", socket_waits.Outcome.DATA, b"reply", None),
                ("send", socket_waits.Outcome.DATA, None, None),
            ],
            [],
            id="data",
        ),
        pytest.param(
            _helper_end_the_stream,
            [
                ("receive", socket_waits.Outcome.END_OF_STREAM, None, None),
                ("send", socket_waits.Outcome.BROKEN_RESOURCE, None, BrokenPipeError),
                ("receive", socket_waits.Outcome.CLOSED_RESOURCE, None, None),
            ],
            [],
            id="end-of-stream",
        ),
        pytest.param(
            _helper_cancel_in_the_waits,
            [
                ("receive", socket_waits.Outcome.CANCELLED, None, None),
                ("send", socket_waits.Outcome.CANCELLED, None, None),
            ],
            ["_wait_until_readable", "_wait_until_writable"],
            id="cancelled-in-wait",
        ),
        pytest.param(
            _helper_cancel_at_the_checkpoints,
            [
                ("receive", socket_waits.Outcome.CANCELLED, None, None),
                ("send", socket_waits.Outcome.CANCELLED, None, None),
            ],
            [],
            id="cancelled-at-checkpoint",
        ),
    ],
)
@pytest.mark.parametrize(
    "calls_of",
    [
        pytest.param(_helper_stream_calls, id="anyio-stream"),
        pytest.param(functools.partial(_helper_module_calls, unix_socket), id="helper"),
        pytest.param(functools.partial(_helper_module_calls, pivot.unix_socket), id="helper-pivot"),
    ],
)
async def test_a_helper_wait_is_recorded_like_a_stream_wait(
    tmp_path: pathlib.Path,
    calls_of: Callable[[anyio.abc.SocketStream], _Calls],
    case: _Case,
    endings: list[_EndingShape],
    cancelled_waits: list[str],
) -> None:
    """The helpers' calls record what anyio's stream calls record: the anyio-stream rows are the
    control, run with the stream's own receive and send."""
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with _helper_pair(tmp_path / "recorded.sock") as (client, peer):
            await case(calls_of(client), client, peer)
    assert _helper_ending_shapes(waits, client) == endings, "the endings must read as the stream's"
    assert waits.cancelled_waits == [
        socket_waits.CancelledWait(owner=client, op=op) for op in cancelled_waits
    ], "only a cancel in a readiness wait is a cancelled wait, owned by the stream"


@pytest.mark.anyio
async def test_a_receive_ended_by_end_waits_is_clean(tmp_path: pathlib.Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with _helper_pair(tmp_path / "end.sock") as (client, _peer):
            started = time.monotonic()
            task = asyncio.create_task(client.receive())
            await anyio.wait_all_tasks_blocked()
            unix_socket.end_waits(client)
            with pytest.raises(anyio.EndOfStream):
                await task
        assert len(waits.endings) == 1, waits.endings
        ending = waits.endings[0]
        assert ending["stream"] is client and ending["op"] == "receive", ending
        assert started <= ending["started"] <= ending["ended"] <= time.monotonic(), ending
        assert ending["outcome"] == socket_waits.Outcome.END_OF_STREAM, ending
    waits.assert_clean()


@pytest.mark.anyio
async def test_a_close_under_a_receive_is_not_clean(tmp_path: pathlib.Path) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with _helper_pair(tmp_path / "closed.sock") as (client, _peer):
            task = asyncio.create_task(client.receive())
            await anyio.wait_all_tasks_blocked()
            await client.aclose()
            with pytest.raises(anyio.ClosedResourceError):
                await task
        assert waits.endings[0]["outcome"] == socket_waits.Outcome.CLOSED_RESOURCE, waits.endings
    with pytest.raises(AssertionError, match="ClosedResourceError"):
        waits.assert_clean()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "module",
    [
        pytest.param(pivot.unix_socket, id="pivot"),
        pytest.param(unix_socket, id="pivot-tui"),
    ],
)
async def test_a_cancelled_listener_wait_is_recorded(
    tmp_path: pathlib.Path, module: ModuleType
) -> None:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with await unix_socket.create_unix_listener(tmp_path / "listener.sock") as listener:
            task = asyncio.create_task(module.wait_for_connection(listener, anyio.Event()))
            await anyio.wait_all_tasks_blocked()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert [wait["op"] for wait in waits.cancelled_waits] == ["wait_for_connection"], (
            waits.cancelled_waits
        )
    with pytest.raises(AssertionError, match="wait_for_connection"):
        waits.assert_clean()


async def _helper_record_on_thread(path: pathlib.Path) -> socket_waits.SocketWaits:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        async with _helper_pair(path) as (client, _peer):
            task = asyncio.create_task(client.receive())
            await anyio.wait_all_tasks_blocked()
            unix_socket.end_waits(client)
            with pytest.raises(anyio.EndOfStream):
                await task
    return waits


def _helper_thread_loop(path: pathlib.Path) -> socket_waits.SocketWaits:
    return anyio.run(_helper_record_on_thread, path)


@pytest.mark.anyio
async def test_the_recorder_can_run_on_a_second_threads_loop(tmp_path: pathlib.Path) -> None:
    with anyio.fail_after(10):
        waits = await anyio.to_thread.run_sync(_helper_thread_loop, tmp_path / "thread.sock")
        assert [ending["outcome"] for ending in waits.endings] == [
            socket_waits.Outcome.END_OF_STREAM
        ], waits.endings
        waits.assert_clean()


def _helper_socket_methods() -> tuple[object, ...]:
    raw_mixin = backend._RawSocketMixin
    methods = (
        (raw_mixin, "_wait_until_readable"),
        (raw_mixin, "_wait_until_writable"),
        (backend.UNIXSocketListener, "accept"),
        (backend.UNIXSocketStream, "receive"),
        (backend.UNIXSocketStream, "send"),
        (pivot.unix_socket, "wait_for_connection"),
        (unix_socket, "wait_for_connection"),
        (pivot.unix_socket, "receive"),
        (pivot.unix_socket, "send"),
        (pivot.unix_socket, "_wait_readable"),
        (pivot.unix_socket, "_wait_writable"),
        (unix_socket, "receive"),
        (unix_socket, "send"),
        (unix_socket, "_wait_readable"),
        (unix_socket, "_wait_writable"),
    )
    return tuple(getattr(owner, name) for owner, name in methods)


async def _helper_receive_data(path: pathlib.Path, data: bytes) -> None:
    async with _helper_pair(path) as (client, peer):
        task = asyncio.create_task(client.receive())
        await anyio.wait_all_tasks_blocked()
        await peer.send(data)
        assert await task == data, "the receive must read the other socket's data"


async def _helper_wait_for_thread(event: threading.Event) -> None:
    assert await anyio.to_thread.run_sync(event.wait, 5), "the other loop must reach its barrier"


async def _helper_exit_at_once(*_unused: object) -> None:
    """Leave this loop's recorder first, while the other loop's recorder still records."""


async def _helper_thread_receives_after_the_app_exits(
    path: pathlib.Path, app_exited: threading.Event
) -> None:
    await _helper_wait_for_thread(app_exited)
    await _helper_receive_data(path.with_suffix(".after.sock"), b"thread-after")


async def _helper_app_receives_after_the_thread_exits(
    directory: pathlib.Path, worker: asyncio.Task[socket_waits.SocketWaits]
) -> None:
    await worker
    await _helper_receive_data(directory / "app-after.sock", b"app-after")


async def _helper_overlapping_thread(
    path: pathlib.Path,
    ready: threading.Event,
    observed: threading.Event,
    app_observed: threading.Event,
    app_exited: threading.Event,
    tail: Callable[[pathlib.Path, threading.Event], Awaitable[None]],
) -> socket_waits.SocketWaits:
    with anyio.fail_after(10):
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        with socket_waits.record_socket_waits() as waits:
            ready.set()
            await _helper_receive_data(path, b"thread-overlap")
            observed.set()
            await _helper_wait_for_thread(app_observed)
            await tail(path, app_exited)
            cycle = await _helper_cyclic_failure()
            del cycle
        assert loop.get_exception_handler() is previous, "the thread's handler must be restored"
        return waits


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("app_tail", "thread_tail", "expected_app", "expected_thread"),
    [
        pytest.param(
            _helper_exit_at_once,
            _helper_thread_receives_after_the_app_exits,
            [b"app-before", b"app-overlap"],
            [b"thread-overlap", b"thread-after"],
            id="app-exits-first",
        ),
        pytest.param(
            _helper_app_receives_after_the_thread_exits,
            _helper_exit_at_once,
            [b"app-before", b"app-overlap", b"app-after"],
            [b"thread-overlap"],
            id="thread-exits-first",
        ),
    ],
)
async def test_overlapping_recorders_own_their_loops_and_restore_all_methods(
    tmp_path: pathlib.Path,
    app_tail: Callable[[pathlib.Path, asyncio.Task[socket_waits.SocketWaits]], Awaitable[None]],
    thread_tail: Callable[[pathlib.Path, threading.Event], Awaitable[None]],
    expected_app: list[bytes],
    expected_thread: list[bytes],
) -> None:
    with anyio.fail_after(10):
        originals = _helper_socket_methods()
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        ready = threading.Event()
        observed = threading.Event()
        app_observed = threading.Event()
        app_exited = threading.Event()
        with contextlib.ExitStack() as app:
            app_waits = app.enter_context(socket_waits.record_socket_waits())
            await _helper_receive_data(tmp_path / "app-before.sock", b"app-before")
            worker = asyncio.create_task(
                anyio.to_thread.run_sync(
                    anyio.run,
                    functools.partial(
                        _helper_overlapping_thread,
                        tmp_path / "thread.sock",
                        ready,
                        observed,
                        app_observed,
                        app_exited,
                        thread_tail,
                    ),
                )
            )
            try:
                await _helper_wait_for_thread(ready)
                await _helper_receive_data(tmp_path / "app-overlap.sock", b"app-overlap")
                await _helper_wait_for_thread(observed)
                app_observed.set()
                await app_tail(tmp_path, worker)
                cycle = await _helper_cyclic_failure()
                del cycle
            finally:
                app_observed.set()
                app.close()
                app_exited.set()
                thread_waits = await worker
        assert loop.get_exception_handler() is previous, "the app's handler must be restored"
        assert all(
            current is original
            for current, original in zip(_helper_socket_methods(), originals, strict=True)
        ), "every original socket method and listener helper must be restored"
        for waits, expected in ((app_waits, expected_app), (thread_waits, expected_thread)):
            assert [
                ending["data"] for ending in waits.endings if ending["op"] == "receive"
            ] == expected, (
                "each recorder must observe only its loop, including after the other exits"
            )
            assert all(
                ending["outcome"] == socket_waits.Outcome.DATA for ending in waits.endings
            ), waits.endings
            assert waits.cancelled_waits == [], waits.cancelled_waits
            assert len(waits.reports) == 1, waits.reports
            assert str(waits.reports[0]["exception"]) == "cyclic unretrieved failure", waits.reports


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first_to_exit", "expected"),
    [
        pytest.param(0, ([b"both"], [b"both", b"remaining"]), id="first-exits-first"),
        pytest.param(1, ([b"both", b"remaining"], [b"both"]), id="second-exits-first"),
    ],
)
async def test_recorders_on_one_loop_restore_its_handler_only_after_the_last_exit(
    tmp_path: pathlib.Path, first_to_exit: int, expected: tuple[list[bytes], list[bytes]]
) -> None:
    with anyio.fail_after(10):
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        originals = _helper_socket_methods()
        with contextlib.ExitStack() as first, contextlib.ExitStack() as second:
            recorders = (
                first.enter_context(socket_waits.record_socket_waits()),
                second.enter_context(socket_waits.record_socket_waits()),
            )
            await _helper_receive_data(tmp_path / "both.sock", b"both")
            (first, second)[first_to_exit].close()
            assert loop.get_exception_handler() is not previous, (
                "the remaining recorder must keep its report handler"
            )
            await _helper_receive_data(tmp_path / "remaining.sock", b"remaining")
        assert loop.get_exception_handler() is previous, "the original handler must be restored"
        assert all(
            current is original
            for current, original in zip(_helper_socket_methods(), originals, strict=True)
        ), "the last recorder must restore every original socket method and helper"
        for waits, received in zip(recorders, expected, strict=True):
            assert [
                ending["data"] for ending in waits.endings if ending["op"] == "receive"
            ] == received, "only active recorders must observe each receive"
            waits.assert_clean()
