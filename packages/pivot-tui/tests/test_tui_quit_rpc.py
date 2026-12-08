from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import threading
import time
from typing import TYPE_CHECKING, final, override

import anyio
import anyio.to_thread
import pytest

import pivot_tui_rpc_test_helpers as rpc_helpers
import pivot_tui_test_helpers as helpers
from pivot.types import StageStatus
from pivot_tui import event_poller, rpc_client_impl, unix_socket
from pivot_tui import run as run_tui
from pivot_tui.testing import fake_server, socket_waits

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncIterator, Awaitable, Callable

    from pytest_mock import MockerFixture
    from textual.pilot import Pilot

    from pivot_tui.types import TuiMessage


@final
class _Client(rpc_client_impl.RpcPivotClient):
    def __init__(self) -> None:
        super().__init__()
        self.during_end: Callable[[], object] | None = None
        self.during_disconnect: Callable[[], None] | None = None

    @override
    def end_calls(self) -> None:
        if self.during_end is not None:
            self.during_end()
        super().end_calls()

    @override
    async def disconnect(self) -> None:
        if self.during_disconnect is not None:
            self.during_disconnect()
            await anyio.sleep(0.01)
        await super().disconnect()


@dataclasses.dataclass
class _AppSession:
    server: fake_server.FakeRpcServer
    client: _Client
    app: run_tui.PivotApp
    waits: socket_waits.SocketWaits


@contextlib.asynccontextmanager
async def _helper_app(path: pathlib.Path, *, watch: bool = False) -> AsyncIterator[_AppSession]:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        server = fake_server.FakeRpcServer()
        server.set_stages(["s"])
        client = _Client()
        with rpc_helpers.socket_watchdog(server, [client]):
            await server.start(path)
            await client.connect(path)
            app = run_tui.PivotApp(stage_names=["s"], client=client, watch_mode=watch)
            try:
                yield _AppSession(server, client, app, waits)
            finally:
                server.close_connections()
                await anyio.sleep(0.01)
                await client.disconnect()
                await server.stop()
    waits.assert_clean()


async def _helper_running(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    app.post_message(helpers.status_update("s", StageStatus.IN_PROGRESS))
    await pilot.pause()


async def _helper_prompt(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    await pilot.press("q")
    await helpers.wait_until(pilot, lambda: helpers.prompting(app), "the quit prompt")


async def _helper_exit(app: run_tui.PivotApp, started: float) -> None:
    # This wait cancels no worker or socket wait, including on a failing base.
    while app.is_running and time.monotonic() - started < 2.1:
        await anyio.sleep(0.005)
    assert not app.is_running, "the app still runs more than 2 s after the committed quit"
    assert time.monotonic() - started < 2, "the app exceeded the 2 s quit bound"


async def _helper_press_q(_app: run_tui.PivotApp, pilot: Pilot[None]) -> float:
    started = time.monotonic()
    await pilot.press("q")
    return started


async def _helper_confirm_q(app: run_tui.PivotApp, pilot: Pilot[None]) -> float:
    await _helper_running(app, pilot)
    await _helper_prompt(app, pilot)
    started = time.monotonic()
    await pilot.press("y")
    return started


async def _helper_shut_down(error: str | None, app: run_tui.PivotApp, _pilot: Pilot[None]) -> float:
    started = time.monotonic()
    app.post_message(run_tui.TuiShutdown(error=error))
    return started


def _helper_reply_in_the_turn_of_the_end(s: _AppSession, method: str) -> None:
    s.server.hold_reply(method)
    s.client.during_end = s.server.release_held


def _helper_reply_after_0_5_s(s: _AppSession, method: str) -> None:
    s.server.delay_reply(method, 0.5)


def _helper_never_reply(s: _AppSession, method: str) -> None:
    s.server.hold_reply(method)


async def _helper_call_from_the_mount(s: _AppSession, _pilot: Pilot[None], method: str) -> None:
    await s.server.wait_for_request(method)


async def _helper_call_from_a_key(
    key: str, s: _AppSession, pilot: Pilot[None], method: str
) -> None:
    await s.app.workers.wait_for_complete()
    await pilot.press(key)
    await s.server.wait_for_request(method)


def _helper_records_the_run_quit(app: run_tui.PivotApp) -> None:
    assert app.quit_requested, "a committed run-mode quit must be recorded"


def _helper_reports_the_cancelled_run(message: str, app: run_tui.PivotApp) -> None:
    _helper_records_the_run_quit(app)
    assert app.exit_message == message


def _helper_nothing_more_to_observe(_app: run_tui.PivotApp) -> None:
    """This quit's exit code is its whole observed outcome."""


_CANCELLED = "Run cancelled: 1 running stage(s) stopped."
_NO_CANCEL_REPLY = " The cancel request failed: no reply."
_ENGINE_CRASH = "RuntimeError: engine crashed"
# Each call: its app worker, its RPC method, and how the test starts it.
_MOUNT_CALL = ("_load_templates", "stages", _helper_call_from_the_mount)
_WATCH_CALLS = [
    _MOUNT_CALL,
    ("_send_on_error", "set_on_error", functools.partial(_helper_call_from_a_key, "g")),
    ("_send_commit", "commit", functools.partial(_helper_call_from_a_key, "c")),
    ("_send_run", "run", functools.partial(_helper_call_from_a_key, "R")),
]
# Each reply: how the engine answers the call, its repetitions, and the exit message of a
# confirmed quit, whose cancel waits for the call to release the client's lock.
_REPLIES = [
    ("same-turn", _helper_reply_in_the_turn_of_the_end, 20, _CANCELLED + _NO_CANCEL_REPLY),
    ("delayed", _helper_reply_after_0_5_s, 1, _CANCELLED),
    ("never", _helper_never_reply, 1, _CANCELLED + _NO_CANCEL_REPLY),
]
# Each unprompted quit: how it is committed, watch mode, the exit code, what else it leaves
# observable, and the calls it meets.
_QUITS = [
    ("run-q", _helper_press_q, False, 0, _helper_records_the_run_quit, [_MOUNT_CALL]),
    (
        "shutdown-run",
        functools.partial(_helper_shut_down, None),
        False,
        0,
        _helper_nothing_more_to_observe,
        [_MOUNT_CALL],
    ),
    ("watch-q", _helper_press_q, True, 0, _helper_nothing_more_to_observe, _WATCH_CALLS),
    (
        "shutdown-error-watch",
        functools.partial(_helper_shut_down, _ENGINE_CRASH),
        True,
        1,
        _helper_nothing_more_to_observe,
        _WATCH_CALLS,
    ),
]
_CASES = [
    *(
        pytest.param(
            commit_quit,
            watch,
            method,
            start,
            answer,
            repeats,
            code,
            observe,
            id=f"{path}-{worker}-{reply}",
        )
        for path, commit_quit, watch, code, observe, calls in _QUITS
        for worker, method, start in calls
        for reply, answer, repeats, _confirmed in _REPLIES
    ),
    *(
        pytest.param(
            _helper_confirm_q,
            False,
            method,
            start,
            answer,
            repeats,
            0,
            functools.partial(_helper_reports_the_cancelled_run, confirmed),
            id=f"run-q-confirmed-{worker}-{reply}",
        )
        for worker, method, start in [_MOUNT_CALL]
        for reply, answer, repeats, confirmed in _REPLIES
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("commit_quit", "watch", "method", "start", "answer", "repeats", "code", "observe"),
    _CASES,
)
async def test_a_committed_quit_ends_each_waiting_rpc_call_without_a_cancel(
    tmp_path: pathlib.Path,
    commit_quit: Callable[[run_tui.PivotApp, Pilot[None]], Awaitable[float]],
    watch: bool,
    method: str,
    start: Callable[[_AppSession, Pilot[None], str], Awaitable[None]],
    answer: Callable[[_AppSession, str], None],
    repeats: int,
    code: int,
    observe: Callable[[run_tui.PivotApp], None],
) -> None:
    for _ in range(repeats):
        async with _helper_app(tmp_path / "app.sock", watch=watch) as s:
            answer(s, method)
            conn = s.client._conn
            async with s.app.run_test() as pilot:
                await start(s, pilot, method)
                await anyio.sleep(0.01)
                started = await commit_quit(s.app, pilot)
                await _helper_exit(s.app, started)
                assert s.app.return_code == code, "the quit lost the engine's exit outcome"
                observe(s.app)
            endings = [e for e in s.waits.endings if e["stream"] is conn and e["op"] == "receive"]
            assert endings, "the worker never reached the real socket receive"
            assert all(
                e["outcome"] in (socket_waits.Outcome.DATA, socket_waits.Outcome.END_OF_STREAM)
                for e in endings
            ), f"quit cancelled or closed under the worker's wait: {endings!r}"


@pytest.mark.asyncio
async def test_a_committed_quit_ends_a_call_queued_behind_the_call_lock(
    tmp_path: pathlib.Path,
) -> None:
    async with _helper_app(tmp_path / "queued.sock", watch=True) as s:
        s.server.hold_reply("commit")
        conn = s.client._conn
        async with s.app.run_test() as pilot:
            await s.app.workers.wait_for_complete()
            await pilot.press("c")
            await s.server.wait_for_request("commit")
            await pilot.press("R")
            assert s.server.request_times("run") == [], "the run was not queued behind commit"
            started = await _helper_press_q(s.app, pilot)
            await _helper_exit(s.app, started)
        endings = [e for e in s.waits.endings if e["stream"] is conn]
        assert any(
            e["op"] == "send" and e["outcome"] == socket_waits.Outcome.BROKEN_RESOURCE
            for e in endings
        ), "the queued call must end by a broken pipe, not cancellation"


@dataclasses.dataclass
class _PollThread:
    socket: pathlib.Path
    server: fake_server.FakeRpcServer
    app: run_tui.PivotApp
    release_on_stop: bool = False
    posts: list[tuple[float, TuiMessage]] = dataclasses.field(default_factory=list)
    poller: event_poller.EventPoller | None = None
    stopped: float = 0.0
    ended: float = 0.0
    errors: list[BaseException] = dataclasses.field(default_factory=list)
    waits: socket_waits.SocketWaits | None = None
    loop: asyncio.AbstractEventLoop | None = None
    client: rpc_client_impl.RpcPivotClient | None = None
    thread: threading.Thread = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.thread = threading.Thread(target=self.target)

    def stop(self) -> None:
        if self.release_on_stop:
            self.server.release_held()
        assert self.poller is not None
        event_poller.EventPoller.stop(self.poller)
        self.stopped = self.stopped or time.monotonic()

    def post(self, message: TuiMessage) -> None:
        self.posts.append((time.monotonic(), message))
        self.app.post_message(run_tui.TuiUpdate(message))

    async def main(self) -> None:
        with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
            self.waits = waits
            self.loop = asyncio.get_running_loop()
            client = self.client = rpc_client_impl.RpcPivotClient()
            await client.connect(self.socket)
            poller = self.poller = event_poller.EventPoller(client, self.post)
            with pytest.MonkeyPatch.context() as patcher:
                patcher.setattr(poller, "stop", self.stop)
                self.app.set_event_poller(poller)
                try:
                    await poller.run()
                finally:
                    await client.disconnect()
                    self.ended = time.monotonic()
        waits.assert_clean()

    def target(self) -> None:
        try:
            anyio.run(self.main)
        except BaseException as error:
            self.errors.append(error)

    async def join(self) -> None:
        await anyio.to_thread.run_sync(self.thread.join, 2.5)
        assert not self.thread.is_alive(), "the real poller's thread did not join within 2 s"
        assert self.stopped and time.monotonic() - self.stopped < 2, (
            "poller thread exceeded its bound"
        )
        assert not self.errors, self.errors
        assert self.waits is not None
        self.waits.assert_clean()
        after_stop = [message for started, message in self.posts if started > self.stopped]
        assert after_stop == [], "the poller began posting an event after stop returned"

    async def cleanup(self) -> None:
        if self.poller is not None:
            self.stop()
        if self.loop is not None and self.client is not None:
            # Also rescue a mutant that shields its receive and never calls end_calls.
            conn = self.client._conn
            if conn is not None and self.thread.is_alive():
                self.loop.call_soon_threadsafe(unix_socket.end_waits, conn)
        await anyio.to_thread.run_sync(self.thread.join, 2)
        assert not self.thread.is_alive(), "test teardown left its poller thread alive"


async def _helper_shut_down_then_decline(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    await _helper_running(app, pilot)
    await _helper_prompt(app, pilot)
    app.post_message(run_tui.TuiShutdown())
    await pilot.pause()
    await pilot.press("n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("quit_path", "watch"),
    [
        pytest.param(_helper_press_q, False, id="run-q"),
        pytest.param(_helper_confirm_q, False, id="run-q-confirmed"),
        pytest.param(_helper_press_q, True, id="watch-q"),
        pytest.param(functools.partial(_helper_shut_down, None), False, id="shutdown-run"),
        pytest.param(
            functools.partial(_helper_shut_down, _ENGINE_CRASH), True, id="shutdown-error-watch"
        ),
        pytest.param(_helper_shut_down_then_decline, False, id="shutdown-then-decline"),
    ],
)
async def test_each_quit_path_stops_a_real_poller_without_a_cancel(
    tmp_path: pathlib.Path,
    quit_path: Callable[[run_tui.PivotApp, Pilot[None]], Awaitable[object]],
    watch: bool,
) -> None:
    async with _helper_app(tmp_path / "thread.sock", watch=watch) as s:
        s.server.hold_reply("events_since")
        s.server.inject_event(
            {"type": "log_line", "stage": "s", "line": "held", "is_stderr": False, "timestamp": 1.0}
        )
        thread = _PollThread(tmp_path / "thread.sock", s.server, s.app, release_on_stop=True)
        thread.thread.start()
        try:
            async with s.app.run_test() as pilot:
                await s.server.wait_for_request("events_since")
                await quit_path(s.app, pilot)
                await thread.join()
        finally:
            await thread.cleanup()


@pytest.mark.asyncio
async def test_a_declined_quit_prompt_keeps_the_app_its_poller_and_its_call(
    tmp_path: pathlib.Path,
) -> None:
    async with _helper_app(tmp_path / "decline.sock") as s:
        s.server.hold_reply("stages")
        thread = _PollThread(tmp_path / "decline.sock", s.server, s.app)
        thread.thread.start()
        try:
            async with s.app.run_test() as pilot:
                await s.server.wait_for_request("stages")
                await s.server.wait_for_request("events_since")
                await _helper_running(s.app, pilot)
                await _helper_prompt(s.app, pilot)
                before = len(s.server.request_times("events_since"))
                await pilot.press("n")
                assert s.app.is_running and not s.app.quit_requested, "decline committed a quit"
                await s.server.wait_for_request("events_since", before + 1)
                assert s.server.release_held() == 1, "decline lost the pending stages call"
                await s.app.workers.wait_for_complete()
                assert not s.waits.cancelled_waits, "decline cancelled the pending call"
                await anyio.sleep(0.01)
        finally:
            await thread.cleanup()
        assert not thread.errors, thread.errors


def _helper_answer_at_once(_server: fake_server.FakeRpcServer) -> None:
    """Keep the fake server's default: it answers each call at once."""


async def _helper_after_the_mount_calls(s: _AppSession) -> None:
    await s.app.workers.wait_for_complete()


async def _helper_while_the_stages_call_waits(s: _AppSession) -> None:
    await s.server.wait_for_request("stages")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "ready", "exit_message"),
    [
        pytest.param(
            _helper_answer_at_once, _helper_after_the_mount_calls, _CANCELLED, id="accepted"
        ),
        pytest.param(
            functools.partial(fake_server.FakeRpcServer.delay_reply, method="cancel", seconds=0.5),
            _helper_after_the_mount_calls,
            _CANCELLED,
            id="reply-after-0.5s",
        ),
        pytest.param(
            functools.partial(fake_server.FakeRpcServer.delay_reply, method="cancel", seconds=1.5),
            _helper_after_the_mount_calls,
            _CANCELLED + _NO_CANCEL_REPLY,
            id="reply-after-1.5s",
        ),
        pytest.param(
            functools.partial(fake_server.FakeRpcServer.hold_reply, method="cancel"),
            _helper_after_the_mount_calls,
            _CANCELLED + _NO_CANCEL_REPLY,
            id="no-reply",
        ),
        pytest.param(
            functools.partial(fake_server.FakeRpcServer.hold_reply, method="stages"),
            _helper_while_the_stages_call_waits,
            _CANCELLED + _NO_CANCEL_REPLY,
            id="lock-held",
        ),
    ],
)
async def test_a_confirmed_quit_exits_within_2_s_of_the_confirmation(
    tmp_path: pathlib.Path,
    answer: Callable[[fake_server.FakeRpcServer], None],
    ready: Callable[[_AppSession], Awaitable[None]],
    exit_message: str,
) -> None:
    async with _helper_app(tmp_path / "confirm.sock") as s:
        answer(s.server)
        async with s.app.run_test() as pilot:
            await ready(s)
            started = await _helper_confirm_q(s.app, pilot)
            await _helper_exit(s.app, started)
            assert s.app.exit_message == exit_message


async def _helper_quit_before_the_prompt(app: run_tui.PivotApp, _pilot: Pilot[None]) -> None:
    await app.action_quit()
    assert not helpers.prompting(app), "the shutdown must precede the prompt"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "answer", "begin_quit", "code", "bells"),
    [
        pytest.param(None, "n", _helper_prompt, 0, 1, id="shutdown-then-decline"),
        pytest.param(_ENGINE_CRASH, "n", _helper_prompt, 1, 0, id="error-then-decline"),
        pytest.param(None, "y", _helper_prompt, 0, 0, id="shutdown-then-confirm"),
        pytest.param(
            None,
            "n",
            _helper_quit_before_the_prompt,
            0,
            1,
            id="shutdown-before-the-prompt-then-decline",
        ),
    ],
)
async def test_a_shutdown_during_the_quit_prompt_is_kept(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    error: str | None,
    answer: str,
    begin_quit: Callable[[run_tui.PivotApp, Pilot[None]], Awaitable[None]],
    code: int,
    bells: int,
) -> None:
    async with _helper_app(tmp_path / "kept.sock") as s:
        bell = mocker.patch.object(s.app, "bell", autospec=True)
        async with s.app.run_test() as pilot:
            await s.app.workers.wait_for_complete()
            await _helper_running(s.app, pilot)
            await begin_quit(s.app, pilot)
            s.app.post_message(run_tui.TuiShutdown(error=error))
            await pilot.pause()
            await helpers.wait_until(pilot, lambda: helpers.prompting(s.app), "the quit prompt")
            started = time.monotonic()
            await pilot.press(answer)
            await _helper_exit(s.app, started)
            assert s.app.return_code == code, "a kept shutdown lost its exit outcome"
            assert bell.call_count == bells, "a kept shutdown lost its bell outcome"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action",
    [
        pytest.param(run_tui.PivotApp.action_commit, id="c"),
        pytest.param(run_tui.PivotApp.action_force_rerun_all, id="R"),
        pytest.param(run_tui.PivotApp.action_toggle_keep_going, id="g"),
    ],
)
async def test_a_key_during_the_quit_sends_no_request(
    tmp_path: pathlib.Path, action: Callable[[run_tui.PivotApp], None]
) -> None:
    async with _helper_app(tmp_path / "key.sock", watch=True) as s:
        conn = s.client._conn
        assert conn is not None, "the p2 row must observe the app's real stream"
        async with s.app.run_test() as pilot:
            await s.app.workers.wait_for_complete()
            s.client.during_disconnect = functools.partial(action, s.app)
            started = await _helper_press_q(s.app, pilot)
            await _helper_exit(s.app, started)
            s.client.during_disconnect = None
        late_sends = [
            ending
            for ending in s.waits.endings
            if ending["stream"] is conn and ending["op"] == "send" and ending["started"] >= started
        ]
        assert late_sends == [], f"a key began a send after the committed quit: {late_sends!r}"
        assert all(
            s.server.request_times(method) == [] for method in ("commit", "run", "set_on_error")
        ), "a key sent an RPC request after the quit began"


@pytest.mark.asyncio
async def test_a_key_just_before_the_quit_starts_a_call_that_ends_without_a_cancel(
    tmp_path: pathlib.Path,
) -> None:
    async with _helper_app(tmp_path / "before.sock", watch=True) as s:
        s.server.hold_reply("commit")
        async with s.app.run_test() as _pilot:
            await s.app.workers.wait_for_complete()
            s.app.action_commit()
            started = time.monotonic()
            await s.app.action_quit()
            await _helper_exit(s.app, started)
            assert s.app.return_code == 0, "a pending RPC worker failed after the client closed"


@pytest.mark.asyncio
async def test_a_worker_that_outlives_the_quit_budget_still_lets_the_app_exit_within_2_s() -> None:
    with anyio.fail_after(10):
        client = rpc_helpers.RecordingClient()
        release = anyio.Event()
        client.script(
            "commit", rpc_helpers.Hold(release, rpc_helpers.Reply({"committed": [], "failed": []}))
        )
        app = run_tui.PivotApp(stage_names=["s"], client=client, watch_mode=True)
        try:
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                await pilot.press("c")
                assert any(call.method == "commit" for call in client.calls), (
                    "the event wait never began"
                )
                started = await _helper_press_q(app, pilot)
                await _helper_exit(app, started)
                assert not release.is_set(), (
                    "the held event was released before the budget was tested"
                )
        finally:
            release.set()
