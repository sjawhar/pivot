"""The TUI's quit in run mode and its keep-going toggle in watch mode.

Each test drives the real ``PivotApp`` through Textual's pilot. The app talks to a client that
follows the ``PivotClient`` protocol, records every call, and ends each call as the test scripts
it: a reply, an error, or a hold until the test releases the call.
"""

from __future__ import annotations

import collections
import dataclasses
import inspect
import time
from typing import TYPE_CHECKING, Literal, cast, final

import anyio
import pytest

import pivot_tui.client
import pivot_tui.rpc_client_impl
from pivot.types import (
    StageExplanation,
    StageStatus,
    TuiMessageType,
    TuiReloadMessage,
    TuiStatusMessage,
    TuiWatchMessage,
    WatchStatus,
)
from pivot_tui import run as run_tui
from pivot_tui.screens import confirm_dialog

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable

    from pytest_mock import MockerFixture, MockType
    from textual.pilot import Pilot

    from pivot_tui.types import TuiMessage


# =============================================================================
# The recording client
# =============================================================================


@dataclasses.dataclass(frozen=True)
class _Call:
    """One call the app made on its client: the method and its arguments by name."""

    method: str
    params: dict[str, object]


@dataclasses.dataclass(frozen=True)
class _Reply:
    """The call returns ``value``."""

    value: object


@dataclasses.dataclass(frozen=True)
class _Raise:
    """The call raises ``error``."""

    error: Exception


@dataclasses.dataclass(frozen=True)
class _Hold:
    """The call waits until the test sets ``release``, then ends as ``then`` says."""

    release: anyio.Event
    then: _Reply | _Raise


type _Outcome = _Reply | _Raise | _Hold


@final
class _RecordingClient:
    """A client that follows ``PivotClient``.

    Each call is appended to ``calls`` when it starts, then ends with the next outcome that
    ``script`` queued for its method. A call with no outcome queued gets the reply of an engine
    that accepts it and has nothing to report.
    """

    def __init__(self) -> None:
        self.calls = list[_Call]()
        self._outcomes = collections.defaultdict[str, collections.deque[_Outcome]](
            collections.deque
        )

    def script(self, method: str, *outcomes: _Outcome) -> None:
        """Queue the outcomes of the next calls of ``method``, in call order."""
        self._outcomes[method].extend(outcomes)

    async def _answer[T](self, method: str, params: dict[str, object], default: T) -> T:
        self.calls.append(_Call(method, params))
        queued = self._outcomes[method]
        outcome = queued.popleft() if queued else _Reply(default)
        if isinstance(outcome, _Hold):
            await outcome.release.wait()
            outcome = outcome.then
        if isinstance(outcome, _Raise):
            raise outcome.error
        return cast("T", outcome.value)

    async def connect(self, socket_path: pathlib.Path) -> None:
        await self._answer("connect", {"socket_path": socket_path}, None)

    async def disconnect(self) -> None:
        await self._answer("disconnect", {}, None)

    async def run(self, stages: list[str] | None = None, *, force: bool = False) -> bool:
        return await self._answer("run", {"stages": stages, "force": force}, True)

    async def cancel(self) -> bool:
        return await self._answer("cancel", {}, True)

    async def commit(self) -> pivot_tui.client.CommitResult:
        nothing = pivot_tui.client.CommitResult(committed=list[str](), failed=list[str]())
        return await self._answer("commit", {}, nothing)

    async def status(self) -> pivot_tui.client.EngineStatus:
        idle = pivot_tui.client.EngineStatus(state="idle", running=list[str](), pending=list[str]())
        return await self._answer("status", {}, idle)

    async def stages(self) -> pivot_tui.client.StagesResult:
        no_templates = pivot_tui.client.StagesResult(
            stages=list[str](), templates=dict[str, list[str]]()
        )
        return await self._answer("stages", {}, no_templates)

    async def stage_info(self, stage: str) -> pivot_tui.client.StageInfoResult:
        info = pivot_tui.client.StageInfoResult(name=stage, deps=[], outs=[])
        return await self._answer("stage_info", {"stage": stage}, info)

    async def explain(self, stage: str) -> StageExplanation:
        up_to_date = StageExplanation(
            stage_name=stage,
            will_run=False,
            is_forced=False,
            reason="",
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=list[str](),
        )
        return await self._answer("explain", {"stage": stage}, up_to_date)

    async def events_since(self, version: int) -> pivot_tui.client.EventBatch:
        no_events = pivot_tui.client.EventBatch(version=version, events=[])
        return await self._answer("events_since", {"version": version}, no_events)

    async def set_on_error(self, mode: Literal["fail", "keep_going"]) -> bool:
        return await self._answer("set_on_error", {"mode": mode}, True)

    async def diff_output(
        self,
        path: str,
        old_hash: str | None,
        new_hash: str | None,
        *,
        max_rows: int = 50,
    ) -> dict[str, object]:
        params: dict[str, object] = {
            "path": path,
            "old_hash": old_hash,
            "new_hash": new_hash,
            "max_rows": max_rows,
        }
        return await self._answer("diff_output", params, dict[str, object]())


# =============================================================================
# Helpers
# =============================================================================

_STAGES = ["demo/a", "demo/b", "demo/c"]
# How long a test lets the app run before it calls a wait for the app's state a failure
_WAIT_SECONDS = 10.0
_WATCHING = "[●] Watching for changes..."
_KEEP_GOING_PREFIX = "[keep-going] "
_PIPELINE_ERROR = "Stage 'demo/a': captures non-scalar variable 'FACTORS' (type: tuple)."

_CANCEL = _Call("cancel", {})
_DISCONNECT = _Call("disconnect", {})
_ASK_KEEP_GOING = _Call("set_on_error", {"mode": "keep_going"})
_ASK_FAIL = _Call("set_on_error", {"mode": "fail"})


def _helper_status(stage: str, status: StageStatus) -> run_tui.TuiUpdate:
    """A stage's status update, as the event poller hands it to the app."""
    return run_tui.TuiUpdate(
        TuiStatusMessage(
            type=TuiMessageType.STATUS,
            stage=stage,
            index=_STAGES.index(stage) + 1,
            total=len(_STAGES),
            status=status,
            reason="",
            elapsed=None,
            run_id="run-1",
        )
    )


def _helper_watch(status: WatchStatus, message: str) -> TuiWatchMessage:
    return TuiWatchMessage(type=TuiMessageType.WATCH, status=status, message=message)


def _helper_reload(error: str | None) -> TuiReloadMessage:
    return TuiReloadMessage(
        type=TuiMessageType.RELOAD,
        stages=list(_STAGES),
        stages_added=list[str](),
        stages_removed=list[str](),
        stages_modified=list[str](),
        error=error,
    )


def _helper_posting(*messages: TuiMessage) -> Callable[[run_tui.PivotApp], Awaitable[None]]:
    """A title change: post ``messages`` to the app, as the event poller does."""

    async def post(app: run_tui.PivotApp) -> None:
        for message in messages:
            app.post_message(run_tui.TuiUpdate(message))

    return post


async def _helper_mount_again(app: run_tui.PivotApp) -> None:
    """A title change: run the app's mount handler again. The app mounts once, before any
    toggle can be accepted, so this is how a test sees the mount title under keep_going."""
    await app.on_mount()


def _helper_connected(client: _RecordingClient) -> _RecordingClient | None:
    """The app talks to ``client``."""
    return client


def _helper_not_connected(client: _RecordingClient) -> _RecordingClient | None:
    """The app has no client connection, so ``client`` sees no call."""
    return None


async def _helper_wait_until(pilot: Pilot[None], done: Callable[[], bool], what: str) -> None:
    """Let the app run until ``done()`` holds; fail, naming ``what``, if it does not hold
    within ``_WAIT_SECONDS``."""
    deadline = time.monotonic() + _WAIT_SECONDS
    while not done():
        if time.monotonic() > deadline:
            pytest.fail(f"Timed out after {_WAIT_SECONDS} s waiting for {what}")
        await pilot.pause(0.05)


async def _helper_settle(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    """Let the app finish mounting, including the ``stages`` query its mount sends."""
    await pilot.pause()
    await app.workers.wait_for_complete()


async def _helper_start_run(app: run_tui.PivotApp, pilot: Pilot[None], running: list[str]) -> None:
    """Mount, then put each stage of ``running`` in progress, as the engine's events do.

    The pause returns once the app has handled every message posted before it.
    """
    await _helper_settle(app, pilot)
    for stage in running:
        app.post_message(_helper_status(stage, StageStatus.IN_PROGRESS))
    await pilot.pause()


def _helper_prompting(app: run_tui.PivotApp) -> bool:
    """Whether the app shows the prompt to kill the running stages."""
    return isinstance(app.screen, confirm_dialog.ConfirmKillWorkersScreen)


async def _helper_answer_quit_prompt(app: run_tui.PivotApp, pilot: Pilot[None], key: str) -> None:
    """Press ``q``, wait for the prompt, answer it with ``key``, and wait until the app has
    acted on the answer."""
    await pilot.press("q")
    await _helper_wait_until(
        pilot, lambda: _helper_prompting(app), "the prompt to kill the running stages"
    )
    await pilot.press(key)
    await app.workers.wait_for_complete()
    # The answer pops the prompt before the quit worker resumes
    assert not _helper_prompting(app), "the answer closes the prompt"


async def _helper_quit_and_confirm(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    await _helper_answer_quit_prompt(app, pilot, "y")


async def _helper_quit_with_no_stage_running(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    """Press ``q`` and wait until the app exits; fail if it prompts instead."""
    await pilot.press("q")
    await _helper_wait_until(
        pilot,
        lambda: app.return_code is not None or _helper_prompting(app),
        "the TUI to exit",
    )
    assert not _helper_prompting(app), "with no stage running, q asks nothing"
    await app.workers.wait_for_complete()


def _helper_notices(notify: MockType) -> list[tuple[str, str]]:
    """Each notification the app showed, as (message, severity), with Textual's own default
    severity where the call named none."""
    signature = inspect.signature(run_tui.PivotApp.notify)
    notices = list[tuple[str, str]]()
    for call in notify.call_args_list:
        bound = signature.bind(None, *call.args, **call.kwargs)
        bound.apply_defaults()
        notices.append((bound.arguments["message"], bound.arguments["severity"]))
    return notices


# =============================================================================
# Quit in run mode
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running", "exit_message"),
    [
        pytest.param(["demo/a"], "Run cancelled: 1 running stage(s) stopped.", id="one-running"),
        pytest.param(
            ["demo/a", "demo/c"], "Run cancelled: 2 running stage(s) stopped.", id="two-running"
        ),
    ],
)
async def test_confirming_quit_during_a_run_sends_cancel(
    running: list[str], exit_message: str
) -> None:
    """q then y while stages run sends one cancel; the TUI exits with a message that says how
    many running stages the cancel stopped."""
    client = _RecordingClient()
    client.script("cancel", _Reply(True))
    app = run_tui.PivotApp(stage_names=_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, running)
        sent_before = len(client.calls)
        await _helper_answer_quit_prompt(app, pilot, "y")

        assert client.calls[sent_before:] == [_CANCEL, _DISCONNECT], (
            "one cancel request, sent before the TUI closes its connection"
        )
        assert app.return_code == 0, "the TUI exits"
        assert app.exit_message == exit_message, "the message counts the stages that were running"


@pytest.mark.asyncio
async def test_declining_quit_sends_nothing() -> None:
    """q then n while a stage runs sends no request, and the TUI stays open."""
    client = _RecordingClient()
    app = run_tui.PivotApp(stage_names=_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, ["demo/a"])
        sent_before = len(client.calls)
        await _helper_answer_quit_prompt(app, pilot, "n")

        assert client.calls[sent_before:] == [], "declining the prompt sends no request"
        assert app.return_code is None, "the TUI stays open"
        assert app.exit_message is None, "a declined quit leaves no exit message"


@pytest.mark.asyncio
async def test_declined_quit_leaves_quit_requested_false() -> None:
    """After q then n the person has not quit, so the command must not cancel the run on a
    later end of the TUI."""
    client = _RecordingClient()
    app = run_tui.PivotApp(stage_names=_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, ["demo/a"])
        await _helper_answer_quit_prompt(app, pilot, "n")

        assert app.quit_requested is False, "a declined prompt is not a quit"


@pytest.mark.asyncio
async def test_quit_with_no_running_stage_sends_nothing() -> None:
    """q with no stage running exits at once: no prompt and no request."""
    client = _RecordingClient()
    app = run_tui.PivotApp(stage_names=_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, [])
        sent_before = len(client.calls)
        await _helper_quit_with_no_stage_running(app, pilot)

        assert client.calls[sent_before:] == [_DISCONNECT], (
            "no request: the TUI only closes its connection"
        )
        assert app.return_code == 0, "the TUI exits"
        assert app.exit_message is None, "no stage was running, so there is no exit message"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("running", "quit_tui"),
    [
        pytest.param(list[str](), _helper_quit_with_no_stage_running, id="no-stage-running"),
        pytest.param(["demo/a"], _helper_quit_and_confirm, id="confirmed-prompt"),
    ],
)
async def test_quit_in_run_mode_sets_quit_requested(
    running: list[str],
    quit_tui: Callable[[run_tui.PivotApp, Pilot[None]], Awaitable[None]],
) -> None:
    """A quit that exits the TUI in run mode (q with no stage running, or a confirmed prompt)
    sets quit_requested, which is false until then."""
    client = _RecordingClient()
    app = run_tui.PivotApp(stage_names=_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, running)
        assert app.quit_requested is False, "nobody has quit yet"
        await quit_tui(app, pilot)

        assert app.return_code == 0, "the TUI exits"
        assert app.quit_requested is True, "the person quit the TUI"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attach", "outcome", "sent", "exit_message"),
    [
        pytest.param(
            _helper_connected,
            _Raise(pivot_tui.rpc_client_impl.RpcError(-32601, "Method not found")),
            [_CANCEL, _DISCONNECT],
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: Method not found.",
            id="error-reply",
        ),
        pytest.param(
            _helper_connected,
            _Raise(TimeoutError()),
            [_CANCEL, _DISCONNECT],
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: no reply.",
            id="no-reply",
        ),
        pytest.param(
            _helper_connected,
            _Raise(anyio.EndOfStream()),
            [_CANCEL, _DISCONNECT],
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="end-of-stream",
        ),
        pytest.param(
            _helper_connected,
            _Raise(anyio.BrokenResourceError()),
            [_CANCEL, _DISCONNECT],
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="broken-resource",
        ),
        pytest.param(
            _helper_connected,
            _Raise(anyio.ClosedResourceError()),
            [_CANCEL, _DISCONNECT],
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="closed-resource",
        ),
        pytest.param(
            _helper_connected,
            _Reply(False),
            [_CANCEL, _DISCONNECT],
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: the engine did not accept it.",
            id="not-accepted",
        ),
        pytest.param(
            _helper_not_connected,
            _Reply(True),
            list[_Call](),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: no client connection.",
            id="no-client",
        ),
    ],
)
async def test_failed_cancel_still_exits_and_names_the_failure(
    attach: Callable[[_RecordingClient], _RecordingClient | None],
    outcome: _Outcome,
    sent: list[_Call],
    exit_message: str,
) -> None:
    """A confirmed quit whose cancel fails still exits, and the exit message names the failure."""
    client = _RecordingClient()
    client.script("cancel", outcome)
    app = run_tui.PivotApp(stage_names=_STAGES, client=attach(client))

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, ["demo/a"])
        sent_before = len(client.calls)
        await _helper_answer_quit_prompt(app, pilot, "y")

        assert client.calls[sent_before:] == sent, "the TUI tries the cancel once if it can"
        assert app.return_code == 0, "the TUI exits although the cancel failed"
        assert app.exit_message == exit_message, "the exit message names the failure"


# =============================================================================
# Keep-going toggle
# =============================================================================


@pytest.mark.asyncio
async def test_keep_going_toggle_sets_the_engine_mode() -> None:
    """The TUI starts in fail mode; the first g asks the engine for keep_going, and once the
    engine accepts it the title starts with the keep-going prefix."""
    client = _RecordingClient()
    client.script("set_on_error", _Reply(True))
    app = run_tui.PivotApp(stage_names=_STAGES, watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await _helper_settle(app, pilot)
        assert app.title == _WATCHING, "the TUI starts in fail mode, with no prefix"
        sent_before = len(client.calls)
        await pilot.press("g")
        await app.workers.wait_for_complete()

        assert client.calls[sent_before:] == [_ASK_KEEP_GOING], "the first g asks for keep_going"
        assert app.title == _KEEP_GOING_PREFIX + _WATCHING, "the accepted keep_going shows"


@pytest.mark.asyncio
async def test_second_toggle_sends_fail_and_removes_the_prefix() -> None:
    """The second g asks for fail, and once the engine accepts it the prefix goes."""
    client = _RecordingClient()
    client.script("set_on_error", _Reply(True), _Reply(True))
    app = run_tui.PivotApp(stage_names=_STAGES, watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await _helper_settle(app, pilot)
        sent_before = len(client.calls)
        await pilot.press("g")
        await app.workers.wait_for_complete()
        assert app.title == _KEEP_GOING_PREFIX + _WATCHING, "the first g was accepted"
        await pilot.press("g")
        await app.workers.wait_for_complete()

        assert client.calls[sent_before:] == [_ASK_KEEP_GOING, _ASK_FAIL], (
            "the second g asks for fail"
        )
        assert app.title == _WATCHING, "the accepted fail removes the prefix"


@pytest.mark.asyncio
async def test_quick_toggles_send_alternate_modes_in_press_order() -> None:
    """Three presses while the replies wait ask for keep_going, fail, keep_going in press order,
    and each reply in turn sets the mode the title shows."""
    releases = [anyio.Event(), anyio.Event(), anyio.Event()]
    client = _RecordingClient()
    client.script("set_on_error", *(_Hold(release, _Reply(True)) for release in releases))
    app = run_tui.PivotApp(stage_names=_STAGES, watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await _helper_settle(app, pilot)
        sent_before = len(client.calls)
        await pilot.press("g", "g", "g")
        await _helper_wait_until(
            pilot, lambda: len(client.calls) == sent_before + 3, "three set_on_error requests"
        )
        assert client.calls[sent_before:] == [_ASK_KEEP_GOING, _ASK_FAIL, _ASK_KEEP_GOING], (
            "each press asks for the other mode of the request before it, in press order"
        )
        assert app.title == _WATCHING, "no reply yet, so the title keeps the accepted fail"

        releases[0].set()
        await _helper_wait_until(
            pilot,
            lambda: app.title == _KEEP_GOING_PREFIX + _WATCHING,
            "the first reply to set keep_going",
        )
        releases[1].set()
        await _helper_wait_until(
            pilot, lambda: app.title == _WATCHING, "the second reply to set fail"
        )
        releases[2].set()
        await app.workers.wait_for_complete()

        assert app.title == _KEEP_GOING_PREFIX + _WATCHING, "the third reply sets keep_going"
        assert len(client.calls) == sent_before + 3, "the three presses sent three requests"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "shown"),
    [
        pytest.param(
            _Raise(
                pivot_tui.rpc_client_impl.RpcError(
                    -32602, "Invalid params: mode must be one of: fail, keep_going"
                )
            ),
            "Invalid params: mode must be one of: fail, keep_going",
            id="error-reply",
        ),
        pytest.param(_Raise(TimeoutError()), "Engine did not answer in time", id="no-reply"),
        pytest.param(
            _Raise(anyio.EndOfStream()), "Engine closed the connection", id="end-of-stream"
        ),
        pytest.param(
            _Raise(anyio.BrokenResourceError()),
            "Engine closed the connection",
            id="broken-resource",
        ),
        pytest.param(
            _Raise(anyio.ClosedResourceError()),
            "Engine closed the connection",
            id="closed-resource",
        ),
        pytest.param(_Reply(False), "the engine did not accept it", id="not-accepted"),
    ],
)
async def test_failed_toggle_keeps_the_mode_and_shows_the_error(
    mocker: MockerFixture, outcome: _Outcome, shown: str
) -> None:
    """A toggle the engine refuses, does not answer, or loses leaves the mode and the title as
    they were, and a notification shows the error."""
    client = _RecordingClient()
    client.script("set_on_error", outcome)
    app = run_tui.PivotApp(stage_names=_STAGES, watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await _helper_settle(app, pilot)
        sent_before = len(client.calls)
        notify = mocker.spy(app, "notify")
        await pilot.press("g")
        await app.workers.wait_for_complete()

        notices = _helper_notices(notify)
        assert [severity for _, severity in notices] == ["error"], (
            f"one error notification, got {notices}"
        )
        # The plan fixes the error each notification names, not the words around it
        assert shown in notices[0][0], f"the notification names the error, got {notices}"
        assert app.title == _WATCHING, "the title keeps the accepted fail"
        assert client.calls[sent_before:] == [_ASK_KEEP_GOING], "the press asked for keep_going"


@pytest.mark.asyncio
async def test_toggle_after_a_failed_one_starts_from_the_accepted_mode() -> None:
    """After a failed request for keep_going, g asks for keep_going again: the other mode of the
    one the engine accepted, not of the one that failed."""
    client = _RecordingClient()
    client.script("set_on_error", _Raise(TimeoutError()), _Reply(True))
    app = run_tui.PivotApp(stage_names=_STAGES, watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await _helper_settle(app, pilot)
        sent_before = len(client.calls)
        await pilot.press("g")
        await app.workers.wait_for_complete()
        assert app.title == _WATCHING, "the failed request changed nothing"
        await pilot.press("g")
        await app.workers.wait_for_complete()

        assert client.calls[sent_before:] == [_ASK_KEEP_GOING, _ASK_KEEP_GOING], (
            "the press after the failure asks again for keep_going"
        )
        assert app.title == _KEEP_GOING_PREFIX + _WATCHING, "the second request was accepted"


@pytest.mark.asyncio
async def test_toggle_without_a_client_sends_nothing(mocker: MockerFixture) -> None:
    """g in watch mode with no client connection says so and changes nothing."""
    app = run_tui.PivotApp(stage_names=_STAGES, watch_mode=True)

    async with app.run_test() as pilot:
        await _helper_settle(app, pilot)
        notify = mocker.spy(app, "notify")
        await pilot.press("g")
        await app.workers.wait_for_complete()

        assert _helper_notices(notify) == [("No client connection", "warning")], (
            "the press says there is no client connection"
        )
        assert app.title == _WATCHING, "the title keeps the accepted fail"


@pytest.mark.asyncio
async def test_toggle_in_run_mode_does_nothing(mocker: MockerFixture) -> None:
    """g in run mode sends no request, shows nothing and leaves the title alone."""
    client = _RecordingClient()
    app = run_tui.PivotApp(stage_names=_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, ["demo/a"])
        title = app.title
        sent_before = len(client.calls)
        notify = mocker.spy(app, "notify")
        await pilot.press("g")
        await app.workers.wait_for_complete()

        assert client.calls[sent_before:] == [], "no request in run mode"
        assert _helper_notices(notify) == [], "no notification in run mode"
        assert app.title == title, "the title does not change"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change_title", "title"),
    [
        pytest.param(
            _helper_posting(
                _helper_watch(WatchStatus.DETECTING, "demo/a changed"),
                _helper_watch(WatchStatus.WAITING, ""),
            ),
            _WATCHING,
            id="watch-waiting",
        ),
        pytest.param(
            _helper_posting(_helper_watch(WatchStatus.RESTARTING, "")),
            "[↻] Reloading code...",
            id="watch-restarting",
        ),
        pytest.param(
            _helper_posting(_helper_watch(WatchStatus.DETECTING, "demo/a changed")),
            "[▶] demo/a changed",
            id="watch-detecting",
        ),
        pytest.param(
            _helper_posting(_helper_watch(WatchStatus.ERROR, "Watcher stopped: disk full")),
            "[!] Watcher stopped: disk full",
            id="watch-error",
        ),
        pytest.param(
            _helper_posting(_helper_reload(_PIPELINE_ERROR)),
            "[!] Pipeline invalid - waiting for fix",
            id="pipeline-invalid",
        ),
        pytest.param(
            _helper_posting(_helper_reload(_PIPELINE_ERROR), _helper_reload(None)),
            _WATCHING,
            id="pipeline-fixed",
        ),
        pytest.param(_helper_mount_again, _WATCHING, id="mount"),
    ],
)
async def test_keep_going_prefix_stays_on_every_watch_title(
    change_title: Callable[[run_tui.PivotApp], Awaitable[None]], title: str
) -> None:
    """While the accepted mode is keep_going, every watch title keeps the prefix: each kind of
    watch status, the invalid and the fixed pipeline, and the title on mount."""
    client = _RecordingClient()
    client.script("set_on_error", _Reply(True))
    app = run_tui.PivotApp(stage_names=_STAGES, watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await _helper_settle(app, pilot)
        await pilot.press("g")
        await app.workers.wait_for_complete()
        assert app.title == _KEEP_GOING_PREFIX + _WATCHING, "the engine accepted keep_going"
        await change_title(app)
        await pilot.pause()
        await app.workers.wait_for_complete()

        assert app.title == _KEEP_GOING_PREFIX + title, "the new title keeps the prefix"
