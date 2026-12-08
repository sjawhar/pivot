from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import logging
import threading
import time
from typing import TYPE_CHECKING

import anyio
import anyio.to_thread
import pytest

import pivot_tui_rpc_test_helpers as rpc_helpers
from pivot_tui import event_poller, rpc_client_impl
from pivot_tui.testing import fake_server, socket_waits

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncIterator, Awaitable, Callable

    from pivot_tui.types import TuiMessage

_EVENT: dict[str, object] = {
    "type": "log_line",
    "stage": "s",
    "line": "a line",
    "is_stderr": False,
    "timestamp": 1.0,
}


@dataclasses.dataclass
class _Session:
    server: fake_server.FakeRpcServer
    client: rpc_client_impl.RpcPivotClient
    waits: socket_waits.SocketWaits
    posts: list[TuiMessage] = dataclasses.field(default_factory=list)
    ended: float = 0.0
    stopped: float = 0.0
    stop_on_post: bool = False
    poller: event_poller.EventPoller = dataclasses.field(init=False)
    task: asyncio.Task[None] | None = None

    def post(self, message: TuiMessage) -> None:
        self.posts.append(message)
        if self.stop_on_post and len(self.posts) == 1:
            self.stop()

    def stop(self) -> None:
        self.stopped = time.monotonic()
        self.poller.stop()

    async def run(self) -> None:
        try:
            await self.poller.run()
        finally:
            self.ended = time.monotonic()

    def start(self) -> None:
        self.task = asyncio.create_task(self.run())

    async def join(self, bound: float = 2.0) -> None:
        assert self.task is not None
        done, _ = await asyncio.wait({self.task}, timeout=bound + 0.5)
        assert done, f"poller did not return within {bound} s of stop"
        self.task.result()
        assert self.ended - self.stopped < bound, "poller exceeded its stop bound"


@contextlib.asynccontextmanager
async def _helper_session(path: pathlib.Path, *, oneshot: bool = False) -> AsyncIterator[_Session]:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        server = fake_server.FakeRpcServer()
        client = rpc_client_impl.RpcPivotClient()
        with rpc_helpers.socket_watchdog(server, [client]):
            await server.start(path)
            await client.connect(path)
            session = _Session(server, client, waits)
            session.poller = event_poller.EventPoller(client, session.post, oneshot=oneshot)
            try:
                yield session
            finally:
                session.poller.stop()
                server.close_connections()
                if session.task is not None:
                    await session.task
                await client.disconnect()
                await server.stop()
    waits.assert_clean()


def _helper_client_endings(session: _Session) -> list[socket_waits.Ending]:
    return [
        ending
        for ending in session.waits.endings
        if ending["stream"] is session.client._conn and ending["op"] == "receive"
    ]


async def _helper_waiting(session: _Session) -> None:
    await session.server.wait_for_request("events_since")
    await anyio.wait_all_tasks_blocked()


@pytest.mark.anyio
async def test_a_stop_before_run_makes_run_return_with_no_call(tmp_path: pathlib.Path) -> None:
    async with _helper_session(tmp_path / "p1.sock") as s:
        s.stop()
        s.start()
        await anyio.sleep(0.03)
        assert s.task is not None
        returned = s.task.done()
        # A base that clears the first stop is still stopped before teardown.
        s.poller.stop()
        await s.task
        assert s.server.request_times("events_since") == [], "a pre-stopped poller made a call"
        assert returned and s.ended - s.stopped < 0.05, "run ignored the pre-existing stop"


@pytest.mark.anyio
async def test_a_stop_in_the_sleep_between_calls_ends_the_poller_at_once(
    tmp_path: pathlib.Path,
) -> None:
    async with _helper_session(tmp_path / "sleep.sock") as s:
        s.start()
        await s.server.wait_for_request("events_since", 2)
        await anyio.sleep(0.03)
        thread = threading.Thread(target=s.stop)
        thread.start()
        await anyio.to_thread.run_sync(thread.join)
        await s.join(0.05)
        assert all(t <= s.stopped for t in s.server.request_times("events_since")), (
            "a request arrived after stop returned"
        )


async def _helper_back_off_after_a_closed_connection(s: _Session) -> None:
    s.server.hold_reply("events_since")
    s.start()
    await _helper_waiting(s)
    s.server.close_connections()


async def _helper_back_off_after_a_failed_call(s: _Session) -> None:
    s.server.inject_error("events_since", -32000, "temporary failure")
    s.start()
    await _helper_waiting(s)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "back_off",
    [
        pytest.param(_helper_back_off_after_a_closed_connection, id="closed"),
        pytest.param(_helper_back_off_after_a_failed_call, id="failed"),
    ],
)
async def test_a_stop_in_the_retry_back_off_ends_the_poller_at_once(
    tmp_path: pathlib.Path, back_off: Callable[[_Session], Awaitable[None]]
) -> None:
    async with _helper_session(tmp_path / "retry.sock") as s:
        await back_off(s)
        await anyio.sleep(0.1)
        s.stop()
        await s.join(0.05)
        assert len(s.server.request_times("events_since")) == 1, "the back-off retried at stop"


@pytest.mark.anyio
async def test_a_reply_in_the_loop_turn_of_the_stop_is_read_and_not_posted(
    tmp_path: pathlib.Path,
) -> None:
    for _ in range(20):
        async with _helper_session(tmp_path / "reply.sock") as s:
            s.server.hold_reply("events_since")
            s.server.inject_event(_EVENT)
            s.start()
            await _helper_waiting(s)
            assert s.server.release_held() == 1, "the reply must reach the socket in this turn"
            s.stop()
            await s.join()
            assert s.posts == [], "the reply's event was posted after stop returned"
            assert any(e["data"] for e in _helper_client_endings(s)), "the reply was not read"


def _helper_stop_twice(s: _Session) -> None:
    s.stop()
    s.poller.stop()


async def _helper_delayed_stop(
    path: pathlib.Path, delay: float, stop: Callable[[_Session], None]
) -> None:
    async with _helper_session(path) as s:
        s.server.inject_event(_EVENT)
        s.server.delay_reply("events_since", delay)
        s.start()
        await _helper_waiting(s)
        stop(s)
        await s.join()
        endings = _helper_client_endings(s)
        assert [e["outcome"] for e in endings] == [socket_waits.Outcome.END_OF_STREAM], (
            f"stop cancelled or closed under the pending receive: {endings!r}"
        )
        assert s.posts == [], "a stopped poller posted its delayed reply"


@pytest.mark.anyio
async def test_a_stop_while_the_reply_is_delayed_ends_the_call_by_end_of_stream(
    tmp_path: pathlib.Path,
) -> None:
    await _helper_delayed_stop(tmp_path / "delayed.sock", 0.5, _Session.stop)


@pytest.mark.anyio
async def test_a_stop_while_the_engine_is_silent_ends_the_call_within_2_s(
    tmp_path: pathlib.Path,
) -> None:
    await _helper_delayed_stop(tmp_path / "silent.sock", 60, _Session.stop)


def _helper_release_and_end(s: _Session, original: object) -> None:
    assert s.server.release_held() == 1, "only end_calls may release this reply"
    assert callable(original)
    original()


@pytest.mark.anyio
async def test_a_reply_and_the_pollers_own_end_of_stream_in_one_loop_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(20):
        async with _helper_session(tmp_path / "own-end.sock") as s:
            s.server.hold_reply("events_since")
            s.server.inject_event(_EVENT)
            original = s.client.end_calls
            with monkeypatch.context() as patch:
                patch.setattr(
                    s.client, "end_calls", functools.partial(_helper_release_and_end, s, original)
                )
                s.start()
                await _helper_waiting(s)
                s.stop()
                await s.join()
                assert s.posts == [], "the same-turn reply was posted after the stop"


def _helper_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


async def _helper_stop_then_close(s: _Session, caplog: pytest.LogCaptureFixture) -> list[str]:
    """Stop, then close the connection; return the warnings logged before the stop."""
    before_stop = _helper_warnings(caplog)
    s.stop()
    s.server.close_connections()
    return before_stop


async def _helper_close_then_stop(s: _Session, caplog: pytest.LogCaptureFixture) -> list[str]:
    """Close the connection and let the poller read its end, then stop and close again."""
    s.server.close_connections()
    await anyio.sleep(0.05)
    return await _helper_stop_then_close(s, caplog)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("oneshot", "stop_and_close", "warning_count"),
    [
        pytest.param(False, _helper_close_then_stop, 0, id="watch-close-then-stop"),
        pytest.param(False, _helper_stop_then_close, 0, id="watch-stop-then-close"),
        pytest.param(True, _helper_close_then_stop, 1, id="oneshot-close-then-stop"),
        pytest.param(True, _helper_stop_then_close, 0, id="oneshot-stop-then-close"),
    ],
)
async def test_a_stop_and_a_closed_connection_make_no_retry(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    oneshot: bool,
    stop_and_close: Callable[[_Session, pytest.LogCaptureFixture], Awaitable[list[str]]],
    warning_count: int,
) -> None:
    caplog.set_level(logging.WARNING, logger=event_poller.__name__)
    async with _helper_session(tmp_path / "closed.sock", oneshot=oneshot) as s:
        s.server.hold_reply("events_since")
        s.start()
        await _helper_waiting(s)
        before_stop = await stop_and_close(s, caplog)
        await s.join()
        warnings = _helper_warnings(caplog)
        assert warnings == before_stop, "stop itself logged a warning"
        assert len(warnings) == warning_count, warnings
        assert all("Event stream closed in oneshot mode" in w for w in warnings), warnings
        assert len(s.server.request_times("events_since")) == 1, "a stopped connection retried"


@pytest.mark.anyio
async def test_a_stop_from_the_first_post_posts_nothing_more_of_its_batch(
    tmp_path: pathlib.Path,
) -> None:
    async with _helper_session(tmp_path / "batch.sock") as s:
        for _ in range(3):
            s.server.inject_event(_EVENT)
        s.stop_on_post = True
        s.start()
        assert s.task is not None
        await s.task
        assert len(s.posts) == 1, "stop from the first post must drop the rest of the batch"


@pytest.mark.anyio
async def test_a_second_stop_changes_nothing(tmp_path: pathlib.Path) -> None:
    await _helper_delayed_stop(tmp_path / "twice.sock", 60, _helper_stop_twice)


@pytest.mark.anyio
async def test_with_no_stop_the_poller_calls_every_100_ms(tmp_path: pathlib.Path) -> None:
    async with _helper_session(tmp_path / "cadence.sock") as s:
        s.start()
        await anyio.sleep(1)
        s.stop()
        await s.join()
        times = s.server.request_times("events_since")
        assert 5 <= len(times) <= 12, f"one second produced {len(times)} requests"
        assert all(b - a >= 0.1 for a, b in zip(times, times[1:], strict=False)), times
