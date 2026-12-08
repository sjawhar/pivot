from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import anyio
import pytest
import textual.style

import markup_rows
import pivot_tui.rpc_client_impl
import pivot_tui_test_helpers
from pivot.types import (
    StageStatus,
    TuiMessageType,
    TuiReloadMessage,
    WatchStatus,
)
from pivot_tui import run as run_tui

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable

    from pytest_mock import MockerFixture, MockType
    from textual.pilot import Pilot


# =============================================================================
# Helpers
# =============================================================================

_WATCHING = "[●] Watching for changes..."
_KEEP_GOING_PREFIX = "[keep-going] "
_PIPELINE_ERROR = "Stage 'demo/a': captures non-scalar variable 'FACTORS' (type: tuple)."

_CANCEL = pivot_tui_test_helpers.Call("cancel", {})
_END_CALLS = pivot_tui_test_helpers.Call("end_calls", {})
_DISCONNECT = pivot_tui_test_helpers.Call("disconnect", {})
_ASK_KEEP_GOING = pivot_tui_test_helpers.Call("set_on_error", {"mode": "keep_going"})
_ASK_FAIL = pivot_tui_test_helpers.Call("set_on_error", {"mode": "fail"})


def _helper_status(stage: str, status: StageStatus) -> run_tui.TuiUpdate:
    """A stage's status update, as the event poller hands it to the app."""
    return pivot_tui_test_helpers.status_update(
        stage,
        status,
        index=pivot_tui_test_helpers.APP_STAGES.index(stage) + 1,
        total=len(pivot_tui_test_helpers.APP_STAGES),
    )


def _helper_reload(error: str | None) -> TuiReloadMessage:
    return TuiReloadMessage(
        type=TuiMessageType.RELOAD,
        stages=list(pivot_tui_test_helpers.APP_STAGES),
        stages_added=list[str](),
        stages_removed=list[str](),
        stages_modified=list[str](),
        error=error,
    )


async def _helper_mount_again(app: run_tui.PivotApp) -> None:
    """A title change: run the app's mount handler again. The app mounts once, before any
    toggle can be accepted, so this is how a test sees the mount title under keep_going."""
    await app.on_mount()


async def _helper_start_run(app: run_tui.PivotApp, pilot: Pilot[None], running: list[str]) -> None:
    """Mount, then put each stage of ``running`` in progress, as the engine's events do.

    The pause returns once the app has handled every message posted before it.
    """
    await pivot_tui_test_helpers.settle(app, pilot)
    for stage in running:
        app.post_message(_helper_status(stage, StageStatus.IN_PROGRESS))
    await pilot.pause()


async def _helper_answer_quit_prompt(app: run_tui.PivotApp, pilot: Pilot[None], key: str) -> None:
    """Press ``q``, wait for the prompt, answer it with ``key``, and wait until the app has
    acted on the answer."""
    await pilot.press("q")
    await pivot_tui_test_helpers.wait_until(
        pilot,
        lambda: pivot_tui_test_helpers.prompting(app),
        "the prompt to kill the running stages",
    )
    await pilot.press(key)
    await app.workers.wait_for_complete()
    # The answer pops the prompt before the quit worker resumes
    assert not pivot_tui_test_helpers.prompting(app), "the answer closes the prompt"


async def _helper_quit_and_confirm(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    await _helper_answer_quit_prompt(app, pilot, "y")


async def _helper_quit_with_no_stage_running(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
    """Press ``q`` and wait until the app exits; fail if it prompts instead."""
    await pilot.press("q")
    await pivot_tui_test_helpers.wait_until(
        pilot,
        lambda: app.return_code is not None or pivot_tui_test_helpers.prompting(app),
        "the TUI to exit",
    )
    assert not pivot_tui_test_helpers.prompting(app), "with no stage running, q asks nothing"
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
    client = pivot_tui_test_helpers.RecordingClient()
    client.script("cancel", pivot_tui_test_helpers.Reply(True))
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, client=client)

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
    client = pivot_tui_test_helpers.RecordingClient()
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, client=client)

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
    client = pivot_tui_test_helpers.RecordingClient()
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, client=client)

    async with app.run_test() as pilot:
        await _helper_start_run(app, pilot, ["demo/a"])
        await _helper_answer_quit_prompt(app, pilot, "n")

        assert app.quit_requested is False, "a declined prompt is not a quit"


@pytest.mark.asyncio
async def test_quit_with_no_running_stage_sends_nothing() -> None:
    """q with no stage running exits at once: no prompt and no request."""
    client = pivot_tui_test_helpers.RecordingClient()
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, client=client)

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
    client = pivot_tui_test_helpers.RecordingClient()
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, client=client)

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
            pivot_tui_test_helpers.Raise(
                pivot_tui.rpc_client_impl.RpcError(-32601, "Method not found")
            ),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: Method not found.",
            id="error-reply",
        ),
        pytest.param(
            pivot_tui_test_helpers.Raise(TimeoutError()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: no reply.",
            id="no-reply",
        ),
        pytest.param(
            pivot_tui_test_helpers.Raise(anyio.EndOfStream()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="end-of-stream",
        ),
        pytest.param(
            pivot_tui_test_helpers.Raise(anyio.BrokenResourceError()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="broken-resource",
        ),
        pytest.param(
            pivot_tui_test_helpers.Raise(anyio.ClosedResourceError()),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: connection lost.",
            id="closed-resource",
        ),
        pytest.param(
            pivot_tui_test_helpers.Reply(False),
            "Run cancelled: 1 running stage(s) stopped. The cancel request failed: the engine did not accept it.",
            id="not-accepted",
        ),
    ],
)
async def test_failed_cancel_still_exits_and_names_the_failure(
    outcome: pivot_tui_test_helpers.Outcome, exit_message: str
) -> None:
    """A confirmed quit whose cancel fails still exits, and the exit message names the failure."""
    client = pivot_tui_test_helpers.RecordingClient()
    client.script("cancel", outcome)
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, client=client)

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
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES)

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
    client = pivot_tui_test_helpers.RecordingClient()
    client.script("set_on_error", pivot_tui_test_helpers.Reply(True))
    app = run_tui.PivotApp(
        stage_names=pivot_tui_test_helpers.APP_STAGES, watch_mode=True, client=client
    )

    async with app.run_test() as pilot:
        await pivot_tui_test_helpers.settle(app, pilot)
        assert app.title == _WATCHING, "the TUI starts in fail mode, with no prefix"
        sent_before = len(client.calls)
        await pilot.press("g")
        await app.workers.wait_for_complete()

        assert client.calls[sent_before:] == [_ASK_KEEP_GOING], "the first g asks for keep_going"
        assert app.title == _KEEP_GOING_PREFIX + _WATCHING, "the accepted keep_going shows"


@pytest.mark.asyncio
async def test_second_toggle_sends_fail_and_removes_the_prefix() -> None:
    """The second g asks for fail, and once the engine accepts it the prefix goes."""
    client = pivot_tui_test_helpers.RecordingClient()
    client.script(
        "set_on_error", pivot_tui_test_helpers.Reply(True), pivot_tui_test_helpers.Reply(True)
    )
    app = run_tui.PivotApp(
        stage_names=pivot_tui_test_helpers.APP_STAGES, watch_mode=True, client=client
    )

    async with app.run_test() as pilot:
        await pivot_tui_test_helpers.settle(app, pilot)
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
    client = pivot_tui_test_helpers.RecordingClient()
    client.script(
        "set_on_error",
        *(
            pivot_tui_test_helpers.Hold(release, pivot_tui_test_helpers.Reply(True))
            for release in releases
        ),
    )
    app = run_tui.PivotApp(
        stage_names=pivot_tui_test_helpers.APP_STAGES, watch_mode=True, client=client
    )

    async with app.run_test() as pilot:
        await pivot_tui_test_helpers.settle(app, pilot)
        sent_before = len(client.calls)
        await pilot.press("g", "g", "g")
        await pivot_tui_test_helpers.wait_until(
            pilot, lambda: len(client.calls) == sent_before + 3, "three set_on_error requests"
        )
        assert client.calls[sent_before:] == [_ASK_KEEP_GOING, _ASK_FAIL, _ASK_KEEP_GOING], (
            "each press asks for the other mode of the request before it, in press order"
        )
        assert app.title == _WATCHING, "no reply yet, so the title keeps the accepted fail"

        releases[0].set()
        await pivot_tui_test_helpers.wait_until(
            pilot,
            lambda: app.title == _KEEP_GOING_PREFIX + _WATCHING,
            "the first reply to set keep_going",
        )
        releases[1].set()
        await pivot_tui_test_helpers.wait_until(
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
            pivot_tui_test_helpers.Raise(
                pivot_tui.rpc_client_impl.RpcError(
                    -32602, "Invalid params: mode must be one of: fail, keep_going"
                )
            ),
            "Invalid params: mode must be one of: fail, keep_going",
            id="error-reply",
        ),
        pytest.param(pivot_tui_test_helpers.Raise(TimeoutError()), "no reply", id="no-reply"),
        pytest.param(
            pivot_tui_test_helpers.Raise(anyio.EndOfStream()), "connection lost", id="end-of-stream"
        ),
        pytest.param(
            pivot_tui_test_helpers.Raise(anyio.BrokenResourceError()),
            "connection lost",
            id="broken-resource",
        ),
        pytest.param(
            pivot_tui_test_helpers.Raise(anyio.ClosedResourceError()),
            "connection lost",
            id="closed-resource",
        ),
        pytest.param(
            pivot_tui_test_helpers.Reply(False), "the engine did not accept it", id="not-accepted"
        ),
    ],
)
async def test_failed_toggle_keeps_the_mode_and_shows_the_error(
    mocker: MockerFixture, outcome: pivot_tui_test_helpers.Outcome, shown: str
) -> None:
    """A toggle the engine refuses, does not answer, or loses leaves the mode and the title as
    they were, and a notification shows the error."""
    client = pivot_tui_test_helpers.RecordingClient()
    client.script("set_on_error", outcome)
    app = run_tui.PivotApp(
        stage_names=pivot_tui_test_helpers.APP_STAGES, watch_mode=True, client=client
    )

    async with app.run_test() as pilot:
        await pivot_tui_test_helpers.settle(app, pilot)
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
    client = pivot_tui_test_helpers.RecordingClient()
    client.script(
        "set_on_error",
        pivot_tui_test_helpers.Raise(TimeoutError()),
        pivot_tui_test_helpers.Reply(True),
    )
    app = run_tui.PivotApp(
        stage_names=pivot_tui_test_helpers.APP_STAGES, watch_mode=True, client=client
    )

    async with app.run_test() as pilot:
        await pivot_tui_test_helpers.settle(app, pilot)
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
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, watch_mode=True)

    async with app.run_test() as pilot:
        await pivot_tui_test_helpers.settle(app, pilot)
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
    client = pivot_tui_test_helpers.RecordingClient()
    app = run_tui.PivotApp(stage_names=pivot_tui_test_helpers.APP_STAGES, client=client)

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
            pivot_tui_test_helpers.posting(
                pivot_tui_test_helpers.watch(WatchStatus.DETECTING, "demo/a changed"),
                pivot_tui_test_helpers.watch(WatchStatus.WAITING, ""),
            ),
            _WATCHING,
            id="watch-waiting",
        ),
        pytest.param(
            pivot_tui_test_helpers.posting(
                pivot_tui_test_helpers.watch(WatchStatus.RESTARTING, "")
            ),
            "[↻] Reloading code...",
            id="watch-restarting",
        ),
        pytest.param(
            pivot_tui_test_helpers.posting(
                pivot_tui_test_helpers.watch(WatchStatus.DETECTING, "demo/a changed")
            ),
            "[▶] demo/a changed",
            id="watch-detecting",
        ),
        pytest.param(
            pivot_tui_test_helpers.posting(
                pivot_tui_test_helpers.watch(WatchStatus.ERROR, "Watcher stopped: disk full")
            ),
            "[!] Watcher stopped: disk full",
            id="watch-error",
        ),
        pytest.param(
            pivot_tui_test_helpers.posting(_helper_reload(_PIPELINE_ERROR)),
            "[!] Pipeline invalid - waiting for fix",
            id="pipeline-invalid",
        ),
        pytest.param(
            pivot_tui_test_helpers.posting(_helper_reload(_PIPELINE_ERROR), _helper_reload(None)),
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
    client = pivot_tui_test_helpers.RecordingClient()
    client.script("set_on_error", pivot_tui_test_helpers.Reply(True))
    app = run_tui.PivotApp(
        stage_names=pivot_tui_test_helpers.APP_STAGES, watch_mode=True, client=client
    )

    async with app.run_test() as pilot:
        await pivot_tui_test_helpers.settle(app, pilot)
        await pilot.press("g")
        await app.workers.wait_for_complete()
        assert app.title == _KEEP_GOING_PREFIX + _WATCHING, "the engine accepted keep_going"
        await change_title(app)
        await pilot.pause()
        await app.workers.wait_for_complete()

        assert app.title == _KEEP_GOING_PREFIX + title, "the new title keeps the prefix"


# =============================================================================
# A watch message in the title and a server's error text in a notification
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("title", "message", "shown"),
    [
        pytest.param(title, row.text, row.shown, id=f"{title_id}-{row.row}")
        for title_id, title in pivot_tui_test_helpers.WATCH_TITLES.items()
        for row in markup_rows.AT_THE_END
    ],
)
async def test_a_watch_message_shows_in_the_title_as_given(
    title: pivot_tui_test_helpers.WatchTitle, message: str, shown: str
) -> None:
    """The window title shows the watch message as given after its mark: the title reads no
    markup, so no character of the message is read as a tag and none is added to it."""
    _, drawn = await pivot_tui_test_helpers.watch_title_shown(title.status, message)

    assert markup_rows.merged(drawn.render(end="")) == [
        (f"{title.mark}{shown}", textual.style.Style.null())
    ], "the title's text and styles, as the header draws them"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "text", "notified"),
    [
        # Row 1's empty text is the same input and the same notification as row 25 below, which
        # runs it for both rows.
        *(
            pytest.param(refusal, row.text, row.notified, id=f"{refusal_id}-{row.row}")
            for refusal_id, refusal in pivot_tui_test_helpers.REFUSALS.items()
            for row in markup_rows.AT_THE_END
            if row.row != "1"
        ),
        *(
            pytest.param(
                refusal,
                markup_rows.EMPTY_SERVER_TEXT.text,
                markup_rows.EMPTY_SERVER_TEXT.shown,
                id=f"{refusal_id}-{markup_rows.EMPTY_SERVER_TEXT.case}",
            )
            for refusal_id, refusal in pivot_tui_test_helpers.REFUSALS.items()
        ),
    ],
)
async def test_a_server_error_shows_in_its_notification_as_given(
    tmp_path: pathlib.Path, refusal: pivot_tui_test_helpers.Refusal, text: str, notified: str
) -> None:
    """The notification of the engine's refusal shows the engine's error text as given after its
    own words, with each line break it holds, and drawing it raises nothing."""
    _, drawn = await pivot_tui_test_helpers.error_notification(
        tmp_path / "pivot.sock", refusal, text
    )

    assert markup_rows.merged(drawn.render(end="")) == markup_rows.merged(
        [(f"{refusal.words}{notified}", textual.style.Style.null())]
    ), "the notification's text and styles, as it draws them"
