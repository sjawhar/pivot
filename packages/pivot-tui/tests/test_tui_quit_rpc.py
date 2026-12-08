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
    from collections.abc import AsyncIterator, Callable

    from pytest_mock import MockerFixture
    from textual.pilot import Pilot

    from pivot_tui.types import TuiMessage


@final
class _Client(rpc_client_impl.RpcPivotClient):
    def __init__(self, server: fake_server.FakeRpcServer, same_turn: bool) -> None:
        super().__init__()
        self.server = server
        self.same_turn = same_turn
        self.during_disconnect: Callable[[], None] | None = None

    @override
    def end_calls(self) -> None:
        if self.same_turn:
            self.server.release_held()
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
async def _helper_app(
    path: pathlib.Path, *, watch: bool = False, method: str = "", reply: str = "never"
) -> AsyncIterator[_AppSession]:
    with anyio.fail_after(10), socket_waits.record_socket_waits() as waits:
        server = fake_server.FakeRpcServer()
        server.set_stages(["s"])
        if method:
            if reply == "delayed":
                server.delay_reply(method, 0.5)
            else:
                server.hold_reply(method)
        client = _Client(server, reply == "same-turn")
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


async def _helper_quit(path: str, app: run_tui.PivotApp, pilot: Pilot[None]) -> float:
    if path == "run-q-confirmed":
        await _helper_running(app, pilot)
        await _helper_prompt(app, pilot)
        started = time.monotonic()
        await pilot.press("y")
    elif path in ("run-q", "watch-q"):
        started = time.monotonic()
        await pilot.press("q")
    else:
        started = time.monotonic()
        app.post_message(
            run_tui.TuiShutdown(
                error="RuntimeError: engine crashed" if path == "shutdown-error-watch" else None
            )
        )
    return started


_WORKERS = {
    "_load_templates": ("stages", None),
    "_send_on_error": ("set_on_error", "g"),
    "_send_commit": ("commit", "c"),
    "_send_run": ("run", "R"),
}
_PATHS = [
    ("run-q", "_load_templates", False, 0),
    ("run-q-confirmed", "_load_templates", False, 0),
    ("shutdown-run", "_load_templates", False, 0),
    *[
        (path, worker, True, code)
        for path, code in (("watch-q", 0), ("shutdown-error-watch", 1))
        for worker in _WORKERS
    ],
]
_CASES = [
    pytest.param(
        path,
        worker,
        watch,
        code,
        reply,
        20 if reply == "same-turn" else 1,
        id=f"{path}-{worker}-{reply}",
    )
    for path, worker, watch, code in _PATHS
    for reply in ("same-turn", "delayed", "never")
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "worker", "watch", "code", "reply", "repeats"), _CASES)
async def test_a_committed_quit_ends_each_waiting_rpc_call_without_a_cancel(
    tmp_path: pathlib.Path,
    path: str,
    worker: str,
    watch: bool,
    code: int,
    reply: str,
    repeats: int,
) -> None:
    method, key = _WORKERS[worker]
    for _ in range(repeats):
        async with _helper_app(tmp_path / "app.sock", watch=watch, method=method, reply=reply) as s:
            conn = s.client._conn
            async with s.app.run_test() as pilot:
                if key is not None:
                    await s.app.workers.wait_for_complete()
                    await pilot.press(key)
                await s.server.wait_for_request(method)
                await anyio.sleep(0.01)
                started = await _helper_quit(path, s.app, pilot)
                await _helper_exit(s.app, started)
                assert s.app.return_code == code, "the quit lost the engine's exit outcome"
                if path in ("run-q", "run-q-confirmed"):
                    assert s.app.quit_requested, "a committed run-mode quit must be recorded"
                if path == "run-q-confirmed":
                    suffix = "" if reply == "delayed" else " The cancel request failed: no reply."
                    assert (
                        s.app.exit_message == "Run cancelled: 1 running stage(s) stopped." + suffix
                    )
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
    async with _helper_app(tmp_path / "queued.sock", watch=True, method="commit") as s:
        conn = s.client._conn
        async with s.app.run_test() as pilot:
            await s.app.workers.wait_for_complete()
            await pilot.press("c")
            await s.server.wait_for_request("commit")
            await pilot.press("R")
            assert s.server.request_times("run") == [], "the run was not queued behind commit"
            started = await _helper_quit("watch-q", s.app, pilot)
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        pytest.param(p, id=p)
        for p in (
            "run-q",
            "run-q-confirmed",
            "watch-q",
            "shutdown-run",
            "shutdown-error-watch",
            "shutdown-then-decline",
        )
    ],
)
async def test_each_quit_path_stops_a_real_poller_without_a_cancel(
    tmp_path: pathlib.Path,
    path: str,
) -> None:
    async with _helper_app(
        tmp_path / "thread.sock", watch=path in ("watch-q", "shutdown-error-watch")
    ) as s:
        s.server.hold_reply("events_since")
        s.server.inject_event(
            {"type": "log_line", "stage": "s", "line": "held", "is_stderr": False, "timestamp": 1.0}
        )
        thread = _PollThread(tmp_path / "thread.sock", s.server, s.app, release_on_stop=True)
        thread.thread.start()
        try:
            async with s.app.run_test() as pilot:
                await s.server.wait_for_request("events_since")
                if path == "shutdown-then-decline":
                    await _helper_running(s.app, pilot)
                    await _helper_prompt(s.app, pilot)
                    s.app.post_message(run_tui.TuiShutdown())
                    await pilot.pause()
                    await pilot.press("n")
                else:
                    await _helper_quit(path, s.app, pilot)
                await thread.join()
        finally:
            await thread.cleanup()


@pytest.mark.asyncio
async def test_a_declined_quit_prompt_keeps_the_app_its_poller_and_its_call(
    tmp_path: pathlib.Path,
) -> None:
    async with _helper_app(tmp_path / "decline.sock", method="stages") as s:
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "delay", "lock_held", "suffix"),
    [
        pytest.param("accepted", 0.0, False, "", id="accepted"),
        pytest.param("delayed", 0.5, False, "", id="reply-after-0.5s"),
        pytest.param(
            "delayed", 1.5, False, " The cancel request failed: no reply.", id="reply-after-1.5s"
        ),
        pytest.param("never", 0.0, False, " The cancel request failed: no reply.", id="no-reply"),
        pytest.param(
            "accepted", 0.0, True, " The cancel request failed: no reply.", id="lock-held"
        ),
    ],
)
async def test_a_confirmed_quit_exits_within_2_s_of_the_confirmation(
    tmp_path: pathlib.Path,
    reply: str,
    delay: float,
    lock_held: bool,
    suffix: str,
) -> None:
    async with _helper_app(tmp_path / "confirm.sock", method="stages" if lock_held else "") as s:
        if reply == "never":
            s.server.hold_reply("cancel")
        elif delay:
            s.server.delay_reply("cancel", delay)
        async with s.app.run_test() as pilot:
            if lock_held:
                await s.server.wait_for_request("stages")
            else:
                await s.app.workers.wait_for_complete()
            started = await _helper_quit("run-q-confirmed", s.app, pilot)
            await _helper_exit(s.app, started)
            assert s.app.exit_message == "Run cancelled: 1 running stage(s) stopped." + suffix


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "answer", "early", "code", "bells"),
    [
        pytest.param(None, "n", False, 0, 1, id="shutdown-then-decline"),
        pytest.param("RuntimeError: engine crashed", "n", False, 1, 0, id="error-then-decline"),
        pytest.param(None, "y", False, 0, 0, id="shutdown-then-confirm"),
        pytest.param(None, "n", True, 0, 1, id="shutdown-before-the-prompt-then-decline"),
    ],
)
async def test_a_shutdown_during_the_quit_prompt_is_kept(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    error: str | None,
    answer: str,
    early: bool,
    code: int,
    bells: int,
) -> None:
    async with _helper_app(tmp_path / "kept.sock") as s:
        bell = mocker.patch.object(s.app, "bell", autospec=True)
        async with s.app.run_test() as pilot:
            await s.app.workers.wait_for_complete()
            await _helper_running(s.app, pilot)
            if early:
                await s.app.action_quit()
                assert not helpers.prompting(s.app), "the shutdown must precede the prompt"
            else:
                await _helper_prompt(s.app, pilot)
            s.app.post_message(run_tui.TuiShutdown(error=error))
            await pilot.pause()
            await helpers.wait_until(pilot, lambda: helpers.prompting(s.app), "the quit prompt")
            started = time.monotonic()
            await pilot.press(answer)
            await _helper_exit(s.app, started)
            assert s.app.return_code == code, "a kept shutdown lost its exit outcome"
            assert bell.call_count == bells, "a kept shutdown lost its bell outcome"


def _helper_key(app: run_tui.PivotApp, key: str) -> None:
    actions = {
        "c": app.action_commit,
        "R": app.action_force_rerun_all,
        "g": app.action_toggle_keep_going,
    }
    actions[key]()


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [pytest.param(k, id=k) for k in ("c", "R", "g")])
async def test_a_key_during_the_quit_sends_no_request(tmp_path: pathlib.Path, key: str) -> None:
    async with _helper_app(tmp_path / "key.sock", watch=True) as s:
        conn = s.client._conn
        assert conn is not None, "the p2 row must observe the app's real stream"
        async with s.app.run_test() as pilot:
            await s.app.workers.wait_for_complete()
            s.client.during_disconnect = functools.partial(_helper_key, s.app, key)
            started = await _helper_quit("watch-q", s.app, pilot)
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
    async with (
        _helper_app(tmp_path / "before.sock", watch=True, method="commit") as s,
        s.app.run_test() as _pilot,
    ):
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
                started = await _helper_quit("watch-q", app, pilot)
                await _helper_exit(app, started)
                assert not release.is_set(), (
                    "the held event was released before the budget was tested"
                )
        finally:
            release.set()
