from __future__ import annotations

import asyncio
import contextlib
import functools
import threading
import time
from typing import TYPE_CHECKING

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
    from collections.abc import AsyncIterator, Awaitable, Callable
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
