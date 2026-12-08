from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import anyio
import pytest

import pivot_tui.rpc_client_impl
from pivot.types import (
    StageStatus,
    TuiMessageType,
    TuiReloadMessage,
    TuiWatchMessage,
    WatchStatus,
)
from pivot_tui import run as run_tui
from pivot_tui_test_helpers import Call as _Call
from pivot_tui_test_helpers import Hold as _Hold
from pivot_tui_test_helpers import Outcome as _Outcome
from pivot_tui_test_helpers import Raise as _Raise
from pivot_tui_test_helpers import RecordingClient as _RecordingClient
from pivot_tui_test_helpers import Reply as _Reply
from pivot_tui_test_helpers import prompting as _helper_prompting
from pivot_tui_test_helpers import status_update
from pivot_tui_test_helpers import wait_until as _helper_wait_until

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pytest_mock import MockerFixture, MockType
    from textual.pilot import Pilot

    from pivot_tui.types import TuiMessage


# =============================================================================
# Helpers
# =============================================================================

_STAGES = ["demo/a", "demo/b", "demo/c"]
_WATCHING = "[●] Watching for changes..."
_KEEP_GOING_PREFIX = "[keep-going] "
_PIPELINE_ERROR = "Stage 'demo/a': captures non-scalar variable 'FACTORS' (type: tuple)."

_CANCEL = _Call("cancel", {})
_END_CALLS = _Call("end_calls", {})
_DISCONNECT = _Call("disconnect", {})
_ASK_KEEP_GOING = _Call("set_on_error", {"mode": "keep_going"})
_ASK_FAIL = _Call("set_on_error", {"mode": "fail"})


def _helper_status(stage: str, status: StageStatus) -> run_tui.TuiUpdate:
    """A stage's status update, as the event poller hands it to the app."""
    return status_update(stage, status, index=_STAGES.index(stage) + 1, total=len(_STAGES))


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

        assert client.calls[sent_before:] == [_CANCEL, _END_CALLS, _DISCONNECT], (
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

        assert client.calls[sent_before:] == [_END_CALLS, _DISCONNECT], (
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
    ("outcome", "exit_message"),
    [
        pytest.param(
            _Raise(pivot_tui.rpc_client_impl.RpcError(-32601, "Method not found")),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: Method not found.",
            id="error-reply",
        ),
        pytest.param(
            _Raise(TimeoutError()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: no reply.",
            id="no-reply",
        ),
        pytest.param(
            _Raise(anyio.EndOfStream()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="end-of-stream",
        ),
        pytest.param(
            _Raise(anyio.BrokenResourceError()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="broken-resource",
        ),
        pytest.param(
            _Raise(anyio.ClosedResourceError()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="closed-resource",
        ),
        pytest.param(
            _Reply(False),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: the engine did not accept it.",
            id="not-accepted",
        ),
    ],
)
async def test_failed_cancel_still_exits_and_names_the_failure(
    outcome: _Outcome, exit_message: str
) -> None:
    """A confirmed quit whose cancel fails still exits, and the exit message names the failure."""
    client = _RecordingClient()
    client.script("cancel", outcome)
    app = run_tui.PivotApp(stage_names=_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, ["demo/a"])
        sent_before = len(client.calls)
        await _helper_answer_quit_prompt(app, pilot, "y")

        assert client.calls[sent_before:] == [_CANCEL, _END_CALLS, _DISCONNECT], (
            "the TUI tries the cancel once"
        )
        assert app.return_code == 0, "the TUI exits although the cancel failed"
        assert app.exit_message == exit_message, "the exit message names the failure"


@pytest.mark.asyncio
async def test_failed_cancel_without_a_client_names_it() -> None:
    """A confirmed quit with no client connection still exits, and the exit message says that
    the cancel request failed for want of a client connection."""
    app = run_tui.PivotApp(stage_names=_STAGES)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, ["demo/a"])
        await _helper_answer_quit_prompt(app, pilot, "y")

        assert app.return_code == 0, "the TUI exits without a client connection"
        assert app.exit_message == (
            "Run cancelled: 1 running stage(s) stopped. "
            "The cancel request failed: no client connection."
        ), "the exit message names the missing client connection"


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
        pytest.param(_Raise(TimeoutError()), "no reply", id="no-reply"),
        pytest.param(_Raise(anyio.EndOfStream()), "connection lost", id="end-of-stream"),
        pytest.param(_Raise(anyio.BrokenResourceError()), "connection lost", id="broken-resource"),
        pytest.param(_Raise(anyio.ClosedResourceError()), "connection lost", id="closed-resource"),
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
        assert notices == [(f"Keep-going toggle failed: {shown}", "error")], (
            f"one error notification, naming the error, got {notices}"
        )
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
