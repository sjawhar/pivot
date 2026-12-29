from __future__ import annotations

import collections
import functools
import json
import pathlib
import re
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import anyio
import pytest
import textual.binding
import textual.geometry
import textual.widgets

import pivot_tui.rpc_client_impl
import pivot_tui_rpc_test_helpers as rpc_helpers
import pivot_tui_test_helpers
from pivot.types import (
    ArtifactIdentity,
    StageStatus,
    TuiLogMessage,
    TuiMessageType,
    TuiReloadMessage,
    TuiStatusMessage,
    TuiWatchMessage,
    WatchStatus,
)
from pivot_tui import event_poller
from pivot_tui import run as run_tui
from pivot_tui.client import StagesResult
from pivot_tui.screens import ConfirmCommitScreen
from pivot_tui.testing import FakeRpcServer
from pivot_tui.types import LogEntry, StageInfo, TuiExpandedMessage, TuiMessage
from pivot_tui.widgets import (
    StageListPanel,
    StageLogPanel,
    StageRow,
    TabbedDetailPanel,
)
from pivot_tui.widgets import status as tui_status

if TYPE_CHECKING:
    from pytest_mock import MockerFixture
    from textual.pilot import Pilot

    from pivot.registry import PipelineLike


class _FailingRpcClient:
    async def connect(self, _socket_path: pathlib.Path) -> None:
        raise OSError("connect failed")

    async def disconnect(self) -> None:
        return None

    def end_calls(self) -> None:
        return None


# =============================================================================
# StageInfo Tests
# =============================================================================


def test_stage_info_initialization() -> None:
    """StageInfo initializes with correct defaults."""
    info = StageInfo("test_stage", 1, 5)

    assert info.name == "test_stage"
    assert info.index == 1
    assert info.total == 5
    assert info.status == StageStatus.READY
    assert info.reason == ""
    assert info.elapsed is None
    assert isinstance(info.logs, collections.deque)
    assert len(info.logs) == 0


def test_stage_info_logs_bounded() -> None:
    """StageInfo logs deque has maxlen of 1000."""
    info = StageInfo("test", 1, 1)

    for i in range(1500):
        info.logs.append(LogEntry(f"line {i}", False, 1234567890.0 + i))

    assert len(info.logs) == 1000, "Logs should be bounded to 1000 entries"
    assert info.logs[0] == LogEntry("line 500", False, 1234567890.0 + 500), (
        "Oldest entries should be dropped"
    )


# =============================================================================
# TuiUpdate Message Tests
# =============================================================================


@pytest.mark.parametrize(
    ("msg", "expected_type"),
    [
        pytest.param(
            TuiLogMessage(
                type=TuiMessageType.LOG,
                stage="test",
                line="output",
                is_stderr=False,
                timestamp=1234567890.0,
            ),
            TuiMessageType.LOG,
            id="log_message",
        ),
        pytest.param(
            TuiStatusMessage(
                type=TuiMessageType.STATUS,
                stage="test",
                index=1,
                total=5,
                status=StageStatus.IN_PROGRESS,
                reason="",
                elapsed=None,
                run_id="20240101_120000_abcd1234",
            ),
            TuiMessageType.STATUS,
            id="status_message",
        ),
    ],
)
def test_tui_update_wraps_messages(
    msg: TuiLogMessage | TuiStatusMessage, expected_type: TuiMessageType
) -> None:
    """TuiUpdate correctly wraps different message types."""
    update = run_tui.TuiUpdate(msg)
    assert update.msg == msg
    assert update.msg is not None
    assert update.msg["type"] == expected_type


# =============================================================================
# PivotApp Initialization Tests (Run Mode)
# =============================================================================


def test_run_tui_app_init() -> None:
    """PivotApp initializes with stage names."""
    stage_names = ["stage1", "stage2", "stage3"]

    app = run_tui.PivotApp(stage_names=stage_names)

    assert len(app._stages) == 3
    assert list(app._stage_order) == stage_names
    assert app._selected_idx == 0


def test_run_tui_app_stage_info_indexes() -> None:
    """PivotApp assigns correct 1-based indexes to stages."""
    stage_names = ["first", "second", "third"]

    app = run_tui.PivotApp(stage_names=stage_names)

    assert app._stages["first"].index == 1
    assert app._stages["second"].index == 2
    assert app._stages["third"].index == 3

    for _name, info in app._stages.items():
        assert info.total == 3


# =============================================================================
# STATUS_STYLES Tests
# =============================================================================


def test_status_functions_cover_all_statuses() -> None:
    """get_status_symbol and get_status_label handle all StageStatus values."""
    for status in StageStatus:
        symbol, style = tui_status.get_status_symbol(status)
        assert isinstance(symbol, str), f"Symbol for {status} should be string"
        assert isinstance(style, str), f"Style for {status} should be string"

        label, label_style = tui_status.get_status_label(status)
        assert isinstance(label, str), f"Label for {status} should be string"
        assert isinstance(label_style, str), f"Label style for {status} should be string"


def test_status_functions_return_non_empty() -> None:
    """Status functions return non-empty values."""
    for status in StageStatus:
        symbol, _ = tui_status.get_status_symbol(status)
        assert len(symbol) > 0, f"Symbol for {status} should not be empty"

        label, _ = tui_status.get_status_label(status)
        assert len(label) > 0, f"Label for {status} should not be empty"


# =============================================================================
# PivotApp Tests (Watch Mode)
# =============================================================================


@pytest.mark.parametrize(
    ("no_commit", "expected"),
    [
        (False, False),
        (True, True),
    ],
)
def test_watch_tui_app_init_no_commit(no_commit: bool, expected: bool) -> None:
    """PivotApp (watch mode) initializes no_commit correctly."""
    app = run_tui.PivotApp(
        stage_names=["stage1"],
        watch_mode=True,
        no_commit=no_commit,
    )
    assert app._no_commit is expected


# =============================================================================
# ConfirmCommitScreen Tests
# =============================================================================


def test_confirm_commit_screen_has_bindings() -> None:
    """ConfirmCommitScreen has y, n, and escape bindings."""
    bindings = ConfirmCommitScreen.BINDINGS
    assert len(bindings) == 3
    # Extract keys from Binding objects - bindings are Binding instances
    binding_keys = set[str]()
    for b in bindings:
        if isinstance(b, textual.binding.Binding):
            binding_keys.add(b.key)
        else:
            binding_keys.add(b[0])  # Tuple format: (key, action, description)
    assert "y" in binding_keys
    assert "n" in binding_keys
    assert "escape" in binding_keys


def test_confirm_commit_screen_has_css() -> None:
    """ConfirmCommitScreen has CSS path defined."""
    assert ConfirmCommitScreen.CSS_PATH is not None
    assert "modal.tcss" in ConfirmCommitScreen.CSS_PATH


def test_confirm_commit_screen_instantiation() -> None:
    """ConfirmCommitScreen can be instantiated."""
    screen = ConfirmCommitScreen()
    assert isinstance(screen, ConfirmCommitScreen)


# =============================================================================
# Pilot-Based Interactive Tests
# =============================================================================


@pytest.fixture
def simple_run_app(
    test_pipeline: PipelineLike,
    mock_discovery: PipelineLike,
) -> run_tui.PivotApp:
    """Create a simple PivotApp for testing."""
    return run_tui.PivotApp(
        stage_names=["stage1", "stage2", "stage3"],
    )


@pytest.mark.asyncio
async def test_run_app_mounts_with_correct_structure(
    simple_run_app: run_tui.PivotApp,
) -> None:
    """PivotApp mounts with stage list and detail panels."""
    async with simple_run_app.run_test():
        # Check stage list exists
        stage_list = simple_run_app.query_one("#stage-list", StageListPanel)
        assert stage_list is not None

        # Check detail panel exists
        detail_panel = simple_run_app.query_one("#detail-panel", TabbedDetailPanel)
        assert detail_panel is not None

        # Check tabs exist
        tabbed_content = simple_run_app.query_one("#detail-tabs", textual.widgets.TabbedContent)
        assert tabbed_content is not None


@pytest.mark.asyncio
async def test_run_app_action_nav_down_changes_selection(
    simple_run_app: run_tui.PivotApp,
) -> None:
    """action_nav_down navigates between stages."""
    async with simple_run_app.run_test() as pilot:
        await pilot.pause()

        # Initial selection is first stage
        assert simple_run_app.selected_stage_name == "stage1"

        # Call action directly
        simple_run_app.action_nav_down()
        await pilot.pause()
        assert simple_run_app.selected_stage_name == "stage2"

        # Call again
        simple_run_app.action_nav_down()
        await pilot.pause()
        assert simple_run_app.selected_stage_name == "stage3"


@pytest.mark.asyncio
async def test_run_app_action_nav_up_changes_selection(
    simple_run_app: run_tui.PivotApp,
) -> None:
    """action_nav_up navigates between stages."""
    async with simple_run_app.run_test() as pilot:
        await pilot.pause()

        # Start at last stage
        simple_run_app._select_stage(2)
        simple_run_app._update_detail_panel()

        # Call action directly
        simple_run_app.action_nav_up()
        await pilot.pause()
        assert simple_run_app.selected_stage_name == "stage2"

        # Call again
        simple_run_app.action_nav_up()
        await pilot.pause()
        assert simple_run_app.selected_stage_name == "stage1"


@pytest.mark.asyncio
async def test_run_app_navigation_stays_at_bounds(
    simple_run_app: run_tui.PivotApp,
) -> None:
    """Navigation stays at list bounds (no wrap)."""
    async with simple_run_app.run_test() as pilot:
        await pilot.pause()

        # At first stage, up should stay at first stage
        simple_run_app._select_stage(0)
        simple_run_app._update_detail_panel()
        simple_run_app.action_nav_up()
        await pilot.pause()
        assert simple_run_app.selected_stage_name == "stage1", "Should stay at first stage"

        # At last stage, down should stay at last stage
        simple_run_app._select_stage(2)
        simple_run_app._update_detail_panel()
        simple_run_app.action_nav_down()
        await pilot.pause()
        assert simple_run_app.selected_stage_name == "stage3", "Should stay at last stage"


@pytest.mark.asyncio
async def test_run_app_selecting_stage_with_dep_change_from_wire_shows_input_panel(
    simple_run_app: run_tui.PivotApp,
) -> None:
    """Selecting a stage whose live explanation carries a dependency change renders it.

    The explanation travels the engine's real JSON-RPC encoding and the TUI's event
    conversion, so the identity arrives exactly as `pivot repro --tui --watch` delivers it.
    """
    import json

    from pivot import types
    from pivot.engine import agent_rpc
    from pivot_tui import diff_panels, event_poller

    explanation = types.StageExplanation(
        stage_name="stage2",
        will_run=True,
        is_forced=False,
        reason="Input dependencies changed",
        code_changes=[],
        param_changes=[],
        dep_changes=[
            types.DepChange(
                identity=types.ArtifactIdentity("stage1", "features"),
                old_hash="036db852cd264fe0",
                new_hash="0030de75fd10b9ca",
                change_type=types.ChangeType.MODIFIED,
            )
        ],
        upstream_stale=[],
    )
    event = {
        "type": "stage_started",
        "stage": "stage2",
        "index": 2,
        "total": 3,
        "run_id": "run-dep",
        "explanation": explanation,
    }
    wire = json.loads(agent_rpc._encode_wire(event))
    msg = event_poller._make_started_message(wire)
    assert msg is not None

    async with simple_run_app.run_test() as pilot:
        await pilot.pause()
        simple_run_app.post_message(run_tui.TuiUpdate(msg))
        await pilot.pause()

        simple_run_app.action_nav_down()
        await pilot.pause()

        assert simple_run_app.selected_stage_name == "stage2"
        input_panel = simple_run_app.query_one("#input-panel", diff_panels.InputDiffPanel)
        assert input_panel._dep_by_path.keys() == {"stage1:features"}
        assert simple_run_app.return_code is None, "TUI must not crash on navigation"


@pytest.mark.asyncio
async def test_run_app_quit_action(simple_run_app: run_tui.PivotApp) -> None:
    """action_quit exits the app."""
    async with simple_run_app.run_test() as pilot:
        await pilot.pause()
        # Call quit action - should not raise
        await simple_run_app.action_quit()


@pytest.mark.asyncio
async def test_run_app_stages_shown(
    test_pipeline: PipelineLike,
    mock_discovery: PipelineLike,
) -> None:
    """Stage names appear in the app."""
    stage_names = ["alpha", "beta", "gamma"]

    app = run_tui.PivotApp(stage_names=stage_names)

    async with app.run_test() as pilot:
        await pilot.pause()
        # Verify all stages are in the app's stage dict
        assert "alpha" in app._stages
        assert "beta" in app._stages
        assert "gamma" in app._stages


# =============================================================================
# TabbedDetailPanel Tests
# =============================================================================


def test_tabbed_detail_panel_init() -> None:
    """TabbedDetailPanel initializes with None stage."""
    panel = TabbedDetailPanel(id="test-detail")
    assert panel._stage is None


# =============================================================================
# StageRow Tests
# =============================================================================


def test_stage_row_init() -> None:
    """StageRow initializes with StageInfo."""
    info = StageInfo("test", 1, 3)
    row = StageRow(info)
    assert row._info is info


# =============================================================================
# StageListPanel Tests
# =============================================================================


def test_stage_list_panel_init() -> None:
    """StageListPanel initializes with stages list."""
    stages = [
        StageInfo("s1", 1, 2),
        StageInfo("s2", 2, 2),
    ]
    panel = StageListPanel(stages, id="test-list")
    assert panel._stages == stages
    assert panel._rows == {}  # Empty until mounted


# =============================================================================
# StageLogPanel Tests
# =============================================================================


def test_stage_log_panel_init() -> None:
    """StageLogPanel can be instantiated."""
    panel = StageLogPanel(id="test-logs")
    assert isinstance(panel, StageLogPanel)


# =============================================================================
# TUI Log File Tests
# =============================================================================


@pytest.mark.asyncio
async def test_tui_app_with_tui_log_writes_to_file(
    tmp_path: pathlib.Path,
    test_pipeline: PipelineLike,
    mock_discovery: PipelineLike,
) -> None:
    """PivotApp writes messages to tui_log file when configured."""
    import json

    log_path = tmp_path / "tui.jsonl"

    app = run_tui.PivotApp(
        stage_names=["stage1"],
        tui_log=log_path,
    )

    async with app.run_test() as pilot:
        await pilot.pause()

        # Send a status message via post_message (new direct approach)
        msg = TuiStatusMessage(
            type=TuiMessageType.STATUS,
            stage="stage1",
            index=1,
            total=1,
            status=StageStatus.RAN,
            reason="code changed",
            elapsed=1.5,
            run_id="test123",
        )
        app.post_message(run_tui.TuiUpdate(msg))

        # Give app time to process message
        await pilot.pause()
        await pilot.pause()

    # Close the app to flush log file
    app._close_log_file()

    # Verify log file was written
    assert log_path.exists()
    content = log_path.read_text()

    # Should contain JSON lines
    if content.strip():
        lines = content.strip().split("\n")
        # At least one valid JSON line
        assert len(lines) >= 1
        for line in lines:
            if line.strip():
                data = json.loads(line)
                assert "type" in data


@pytest.mark.asyncio
async def test_tui_app_without_tui_log_no_file_created(
    tmp_path: pathlib.Path,
    test_pipeline: PipelineLike,
    mock_discovery: PipelineLike,
) -> None:
    """PivotApp does not create log file when tui_log is None."""
    log_path = tmp_path / "tui.jsonl"

    app = run_tui.PivotApp(
        stage_names=["stage1"],
        tui_log=None,  # No log file
    )

    async with app.run_test() as pilot:
        await pilot.pause()

    # Log file should not exist
    assert not log_path.exists()


# =============================================================================
# Watch Mode TUI Tests
# =============================================================================


@pytest.mark.asyncio
async def test_watch_tui_app_with_serve_flag(
    test_pipeline: PipelineLike,
    mock_discovery: PipelineLike,
) -> None:
    """PivotApp (watch mode) initializes serve mode correctly."""
    app = run_tui.PivotApp(
        stage_names=["stage1"],
        watch_mode=True,
        serve=True,
    )

    # App should be configured for serve mode
    assert app._serve is True

    async with app.run_test() as pilot:
        await pilot.pause()
        # App should mount and be ready in watch mode
        assert app._watch_mode is True


@pytest.mark.asyncio
async def test_watch_tui_app_with_tui_log(
    tmp_path: pathlib.Path,
    test_pipeline: PipelineLike,
    mock_discovery: PipelineLike,
) -> None:
    """PivotApp (watch mode) writes to tui_log when configured."""
    log_path = tmp_path / "watch_tui.jsonl"

    app = run_tui.PivotApp(
        stage_names=["stage1"],
        watch_mode=True,
        tui_log=log_path,
    )

    async with app.run_test() as pilot:
        await pilot.pause()

    # Close log file
    app._close_log_file()

    # Log file should have been created (even if empty, touch happened in CLI)
    # The app itself creates and opens the file
    assert log_path.exists()


@pytest.mark.asyncio
async def test_watch_tui_title_returns_to_watching_when_engine_goes_idle() -> None:
    """The engine's idle event, as the poller converts it from the wire, resets the title."""
    import json

    from pivot.engine import agent_rpc
    from pivot.engine.types import EngineState, EngineStateChanged
    from pivot_tui import event_poller

    wire = json.loads(
        agent_rpc._encode_wire(
            EngineStateChanged(type="engine_state_changed", state=EngineState.IDLE)
        )
    )
    msg = event_poller._convert_event(wire)
    assert msg is not None, "the idle event must reach the TUI"

    app = run_tui.PivotApp(stage_names=["demo/a"], watch_mode=True)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.title = "[▶] demo/a running"
        app.post_message(run_tui.TuiUpdate(msg))
        await pilot.pause()
        assert app.title.endswith("[●] Watching for changes...")


@pytest.mark.asyncio
async def test_watch_tui_shows_invalid_pipeline_until_next_good_reload() -> None:
    """A reload error stays on screen until a reload loads a good pipeline."""
    import textual.widgets

    app = run_tui.PivotApp(stage_names=["demo/a"], watch_mode=True)
    error = "Stage 'demo/a': captures non-scalar variable 'FACTORS' (type: tuple)."

    async with app.run_test() as pilot:
        await pilot.pause()
        banner = app.query_one("#pipeline-error", textual.widgets.Static)
        assert not banner.display, "no error line while the pipeline is valid"

        app.post_message(
            run_tui.TuiUpdate(
                TuiReloadMessage(
                    type=TuiMessageType.RELOAD,
                    stages=["demo/a"],
                    stages_added=[],
                    stages_removed=[],
                    stages_modified=[],
                    error=error,
                )
            )
        )
        await pilot.pause()
        assert banner.display, "the invalid pipeline's error is shown"
        assert error in str(banner.content)
        assert "Pipeline invalid" in app.title

        app.post_message(
            run_tui.TuiUpdate(
                TuiReloadMessage(
                    type=TuiMessageType.RELOAD,
                    stages=["demo/a"],
                    stages_added=[],
                    stages_removed=[],
                    stages_modified=["demo/a"],
                    error=None,
                )
            )
        )
        await pilot.pause()
        assert not banner.display, "the next good reload clears the error"
        assert "Pipeline invalid" not in app.title


@pytest.mark.asyncio
async def test_watch_tui_shows_a_pipeline_error_with_its_control_characters_as_text() -> None:
    """The invalid pipeline's error line shows each control character of the error as ``\\xNN``
    text and keeps the error's line breaks, as the notification of the same error does, so no
    ESC of a pipeline module's or ``params.yaml``'s text reaches the terminal. A URL's user-info in
    the error shows as ``***``, as the console's log line of the same error shows it."""
    app = run_tui.PivotApp(stage_names=["demo/a"], watch_mode=True)
    secret = "tok"
    error = (
        f"Failed to load pipeline.py: bad \x1b[31mred\nsecond\tline\nsee https://u:{secret}@host/x"
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.post_message(
            run_tui.TuiUpdate(
                TuiReloadMessage(
                    type=TuiMessageType.RELOAD,
                    stages=["demo/a"],
                    stages_added=[],
                    stages_removed=[],
                    stages_modified=[],
                    error=error,
                )
            )
        )
        await pilot.pause()
        banner = app.query_one("#pipeline-error", textual.widgets.Static)
        width, height = banner.size
        drawn = [
            "".join(segment.text for segment in strip).strip()
            for strip in banner.render_lines(textual.geometry.Region(0, 0, width, height))
        ]

    assert not any("\x1b" in line or "\t" in line for line in drawn), drawn
    assert drawn[:4] == [
        "Pipeline invalid - waiting for fix",
        "Failed to load pipeline.py: bad \\x1b[31mred",
        "second\\x09line",
        "see https://***@host/x",
    ], drawn


# =============================================================================
# Reload Summary Message Formatting (Issue #289)
# =============================================================================


@pytest.mark.parametrize(
    ("added", "removed", "modified", "expected"),
    [
        pytest.param(
            ["new"],
            ["old"],
            ["changed"],
            "Reloaded: 1 added, 1 removed, 1 modified",
            id="all_change_types",
        ),
        pytest.param([], [], ["a", "b"], "Reloaded: 2 modified", id="only_modified"),
        pytest.param(["a", "b", "c"], [], [], "Reloaded: 3 added", id="only_added"),
        pytest.param([], ["old_stage"], [], "Reloaded: 1 removed", id="only_removed"),
        pytest.param(
            ["new_a", "new_b"],
            ["old_x"],
            [],
            "Reloaded: 2 added, 1 removed",
            id="added_and_removed",
        ),
        pytest.param([], [], [], None, id="no_changes"),
    ],
)
def test_format_reload_summary(
    added: list[str],
    removed: list[str],
    modified: list[str],
    expected: str | None,
) -> None:
    """format_reload_summary builds summary from non-empty change lists."""
    summary = run_tui.format_reload_summary(
        stages_added=added,
        stages_removed=removed,
        stages_modified=modified,
    )
    assert summary == expected


def test_handle_reload_calls_notify_with_summary(mocker: MockerFixture) -> None:
    """_handle_reload calls notify with formatted summary when stages change."""
    app = run_tui.PivotApp(
        stage_names=["stage_a", "stage_b"],
        watch_mode=True,
    )

    # Mock internal methods that require mounted app
    mocker.patch.object(app, "_recompute_selection_idx")
    mocker.patch.object(app, "_rebuild_stage_list")
    mocker.patch.object(app, "_update_detail_panel")
    mock_notify = mocker.patch.object(app, "notify")
    mocker.patch.object(app, "_show_pipeline_error")

    # Create reload message with changes
    reload_msg = TuiReloadMessage(
        type=TuiMessageType.RELOAD,
        stages=["stage_a", "stage_c"],
        stages_added=["stage_c"],
        stages_removed=["stage_b"],
        stages_modified=["stage_a"],
        error=None,
    )

    # Call _handle_reload directly
    app._handle_reload(reload_msg)

    # Verify notify was called with the expected summary
    mock_notify.assert_called_once_with("Reloaded: 1 added, 1 removed, 1 modified", markup=False)


def test_handle_reload_no_notify_when_no_changes(mocker: MockerFixture) -> None:
    """_handle_reload does not call notify when no stages changed."""
    app = run_tui.PivotApp(
        stage_names=["stage_a"],
        watch_mode=True,
    )

    # Mock internal methods that require mounted app
    mocker.patch.object(app, "_recompute_selection_idx")
    mocker.patch.object(app, "_rebuild_stage_list")
    mocker.patch.object(app, "_update_detail_panel")
    mock_notify = mocker.patch.object(app, "notify")
    mocker.patch.object(app, "_show_pipeline_error")

    # Reload message with no changes
    reload_msg = TuiReloadMessage(
        type=TuiMessageType.RELOAD,
        stages=["stage_a"],
        stages_added=[],
        stages_removed=[],
        stages_modified=[],
        error=None,
    )

    app._handle_reload(reload_msg)

    # notify should not be called when there are no changes
    mock_notify.assert_not_called()


# =============================================================================
# TuiShutdown Bell Notification Tests (Run Mode)
# =============================================================================


@pytest.mark.asyncio
async def test_on_tui_shutdown_calls_bell_in_run_mode(mocker: MockerFixture) -> None:
    """on_tui_shutdown calls bell() in run mode to notify user of completion."""
    app = run_tui.PivotApp(stage_names=["stage1"])

    # Mock methods that require mounted app or have side effects
    mocker.patch.object(app, "_shutdown_event")
    mocker.patch.object(app, "_close_log_file")
    mocker.patch.object(app, "exit")
    mocker.patch.object(app, "_write_to_log")
    mock_bell = mocker.patch.object(app, "bell")

    # Create TuiShutdown event
    event = run_tui.TuiShutdown()

    # Call the handler
    await app.on_tui_shutdown(event)

    # Bell should be called in run mode
    mock_bell.assert_called_once()


@pytest.mark.asyncio
async def test_on_tui_shutdown_no_bell_in_watch_mode(mocker: MockerFixture) -> None:
    """on_tui_shutdown does not call bell() in watch mode."""
    app = run_tui.PivotApp(stage_names=["stage1"], watch_mode=True)

    # Mock methods that require mounted app
    mocker.patch.object(app, "_write_to_log")
    mock_bell = mocker.patch.object(app, "bell")

    # Create TuiShutdown event
    event = run_tui.TuiShutdown()

    # Call the handler
    await app.on_tui_shutdown(event)

    # Bell should NOT be called in watch mode
    mock_bell.assert_not_called()


@pytest.mark.asyncio
async def test_on_tui_shutdown_without_error_keeps_watch_mode_running(
    mocker: MockerFixture,
) -> None:
    """A watch-mode shutdown with no error leaves the TUI up until the user quits."""
    app = run_tui.PivotApp(stage_names=["stage1"], watch_mode=True)
    mocker.patch.object(app, "_write_to_log")
    mock_exit = mocker.patch.object(app, "exit")

    await app.on_tui_shutdown(run_tui.TuiShutdown())

    mock_exit.assert_not_called()


@pytest.mark.asyncio
async def test_on_tui_shutdown_with_engine_error_exits_watch_mode_nonzero(
    mocker: MockerFixture,
) -> None:
    """A crashed watch engine ends the TUI with a non-zero return code."""
    app = run_tui.PivotApp(stage_names=["stage1"], watch_mode=True)
    mock_poller = mocker.MagicMock()
    app.set_event_poller(mock_poller)
    mocker.patch.object(app, "_write_to_log")
    mocker.patch.object(app, "_close_log_file")
    mock_exit = mocker.patch.object(app, "exit")

    await app.on_tui_shutdown(run_tui.TuiShutdown(error="RuntimeError('engine crashed')"))

    mock_exit.assert_called_once_with(return_code=1)
    mock_poller.stop.assert_called_once()


@pytest.mark.asyncio
async def test_on_tui_shutdown_stops_event_poller(mocker: MockerFixture) -> None:
    """on_tui_shutdown calls event_poller.stop() in run mode."""
    app = run_tui.PivotApp(stage_names=["stage1"])

    mock_poller = mocker.MagicMock()
    app.set_event_poller(mock_poller)

    mocker.patch.object(app, "_shutdown_event")
    mocker.patch.object(app, "_close_log_file")
    mocker.patch.object(app, "exit")
    mocker.patch.object(app, "_write_to_log")
    mocker.patch.object(app, "bell")

    await app.on_tui_shutdown(run_tui.TuiShutdown())

    mock_poller.stop.assert_called_once()


@pytest.mark.asyncio
async def test_pivot_app_on_mount_resets_client_on_connect_failure(
    mocker: MockerFixture, tmp_path: pathlib.Path
) -> None:
    """on_mount clears client when RpcPivotClient connection fails."""
    socket_path = tmp_path / "pivot.sock"
    app = run_tui.PivotApp(stage_names=["stage_a"], socket_path=socket_path)

    mocker.patch.object(pivot_tui.rpc_client_impl, "RpcPivotClient", _FailingRpcClient)

    async with app.run_test() as pilot:
        await pilot.pause()

    assert app._client is None


@pytest.mark.asyncio
async def test_on_tui_shutdown_returns_when_already_quitting(mocker: MockerFixture) -> None:
    """on_tui_shutdown exits early when quitting flag is set."""
    app = run_tui.PivotApp(stage_names=["stage1"])
    app._quitting = True
    app._quit_committed = True

    mock_poller = mocker.MagicMock()
    app.set_event_poller(mock_poller)

    mocker.patch.object(app, "_shutdown_event")
    mocker.patch.object(app, "_close_log_file")
    mock_exit = mocker.patch.object(app, "exit")
    mock_bell = mocker.patch.object(app, "bell")
    mock_write = mocker.patch.object(app, "_write_to_log")

    await app.on_tui_shutdown(run_tui.TuiShutdown())

    mock_write.assert_called_once()
    mock_poller.stop.assert_not_called()
    mock_bell.assert_not_called()
    mock_exit.assert_not_called()


# =============================================================================
# format_reload_summary Edge Cases
# =============================================================================


def test_format_reload_summary_with_empty_strings_vs_empty_lists() -> None:
    """format_reload_summary treats empty lists correctly."""
    # Empty lists should return None
    summary = run_tui.format_reload_summary(
        stages_added=[],
        stages_removed=[],
        stages_modified=[],
    )
    assert summary is None


def test_format_reload_summary_single_item_pluralization() -> None:
    """format_reload_summary handles singular vs plural correctly."""
    summary = run_tui.format_reload_summary(
        stages_added=["one"],
        stages_removed=[],
        stages_modified=[],
    )
    assert summary == "Reloaded: 1 added"
    assert "1 added" in summary, "Should use singular '1 added' not '1 addeds'"


def test_format_reload_summary_order_is_consistent() -> None:
    """format_reload_summary always uses added, removed, modified order."""
    summary = run_tui.format_reload_summary(
        stages_added=["a"],
        stages_removed=["b"],
        stages_modified=["c"],
    )
    # Check that order is always: added, removed, modified
    assert summary is not None
    assert summary.index("added") < summary.index("removed")
    assert summary.index("removed") < summary.index("modified")


# =============================================================================
# TuiUpdate Message Tests - Additional Edge Cases
# =============================================================================


def test_tui_update_preserves_message_identity() -> None:
    """TuiUpdate preserves the original message object."""
    msg = TuiStatusMessage(
        type=TuiMessageType.STATUS,
        stage="test",
        index=1,
        total=1,
        status=StageStatus.RAN,
        reason="done",
        elapsed=1.0,
        run_id="test_id",
    )
    update = run_tui.TuiUpdate(msg)
    assert update.msg is msg, "Should preserve original message object"


def test_tui_update_with_reload_message() -> None:
    """TuiUpdate works with TuiReloadMessage."""
    msg = TuiReloadMessage(
        type=TuiMessageType.RELOAD,
        stages=["s1", "s2"],
        stages_added=["s2"],
        stages_removed=[],
        stages_modified=["s1"],
        error=None,
    )
    update = run_tui.TuiUpdate(msg)
    assert update.msg["type"] == "reload"
    assert update.msg["stages"] == ["s1", "s2"]


def test_tui_update_with_watch_message() -> None:
    """TuiUpdate works with TuiWatchMessage."""
    msg = TuiWatchMessage(
        type=TuiMessageType.WATCH,
        status=WatchStatus.WAITING,
        message="Watching",
    )
    update = run_tui.TuiUpdate(msg)
    assert update.msg["type"] == "watch"
    assert update.msg["status"] == WatchStatus.WAITING


# =============================================================================
# StageInfo Edge Cases
# =============================================================================


def test_stage_info_logs_maxlen_is_1000() -> None:
    """StageInfo logs deque maxlen should be exactly 1000."""
    info = StageInfo("test", 1, 1)
    assert info.logs.maxlen == 1000, "Logs maxlen should be 1000 to limit memory"


def test_stage_info_initial_state_is_ready() -> None:
    """StageInfo initializes with READY status."""
    info = StageInfo("test", 1, 1)
    assert info.status == StageStatus.READY


def test_stage_info_index_and_total_are_set() -> None:
    """StageInfo stores index and total for display."""
    info = StageInfo("my_stage", 3, 10)
    assert info.index == 3
    assert info.total == 10
    assert info.name == "my_stage"


# =============================================================================
# PivotApp Initialization Edge Cases
# =============================================================================


def test_run_tui_app_watch_mode() -> None:
    """PivotApp can be created with watch_mode=True."""
    app = run_tui.PivotApp(
        stage_names=["s1"],
        watch_mode=True,
    )
    assert app._watch_mode is True


def test_run_tui_app_with_empty_stage_list() -> None:
    """PivotApp handles empty stage list."""
    app = run_tui.PivotApp(stage_names=[])
    assert len(app._stages) == 0
    assert app._stage_order == []
    assert app.selected_stage_name is None


# =============================================================================
# Status Functions Consistency Tests
# =============================================================================


def test_status_functions_return_tuple_structures() -> None:
    """get_status_symbol and get_status_label return (str, str) tuples."""
    for status in StageStatus:
        symbol_result = tui_status.get_status_symbol(status)
        assert isinstance(symbol_result, tuple)
        assert len(symbol_result) == 2
        assert isinstance(symbol_result[0], str)
        assert isinstance(symbol_result[1], str)

        label_result = tui_status.get_status_label(status)
        assert isinstance(label_result, tuple)
        assert len(label_result) == 2
        assert isinstance(label_result[0], str)
        assert isinstance(label_result[1], str)


# =============================================================================
# PivotApp Property Tests
# =============================================================================


def test_pivot_app_selected_stage_name_when_no_stages() -> None:
    """selected_stage_name returns None when no stages exist."""
    app = run_tui.PivotApp(stage_names=[])
    assert app.selected_stage_name is None


def test_pivot_app_selected_stage_name_with_stages() -> None:
    """selected_stage_name returns first stage initially."""
    app = run_tui.PivotApp(stage_names=["s1", "s2", "s3"])
    assert app.selected_stage_name == "s1"


def test_pivot_app_exit_message_property_initial_state() -> None:
    """exit_message property is None initially."""
    app = run_tui.PivotApp(stage_names=["s1"])
    assert app.exit_message is None


# =============================================================================
# Force Re-Run Action Tests
# =============================================================================


@pytest.mark.anyio
async def test_action_force_rerun_stage_calls_rpc(mocker: MockerFixture) -> None:
    """action_force_rerun_stage should send run command via client for selected stage."""
    mock_client = AsyncMock()
    mock_client.run.return_value = True
    app = run_tui.PivotApp(stage_names=["stage_a", "stage_b"], watch_mode=True, client=mock_client)
    app._selected_stage_name = "stage_a"

    mocker.patch.object(app, "notify")

    app.action_force_rerun_stage()
    await app.workers.wait_for_complete()

    mock_client.run.assert_called_once_with(stages=["stage_a"], force=True)


@pytest.mark.anyio
async def test_action_force_rerun_all_calls_rpc(mocker: MockerFixture) -> None:
    """action_force_rerun_all should send run command via client for all stages."""
    mock_client = AsyncMock()
    mock_client.run.return_value = True
    app = run_tui.PivotApp(stage_names=["stage_a", "stage_b"], watch_mode=True, client=mock_client)

    mocker.patch.object(app, "notify")

    app.action_force_rerun_all()
    await app.workers.wait_for_complete()

    mock_client.run.assert_called_once_with(force=True)


@pytest.mark.anyio
async def test_action_force_rerun_not_in_watch_mode(mocker: MockerFixture) -> None:
    """action_force_rerun should do nothing in run mode."""
    mock_client = AsyncMock()
    # Create run mode app (not watch mode - default)
    app = run_tui.PivotApp(stage_names=["stage_a"], client=mock_client)
    app._selected_stage_name = "stage_a"

    app.action_force_rerun_stage()
    await app.workers.wait_for_complete()

    mock_client.run.assert_not_called()


@pytest.mark.anyio
async def test_action_force_rerun_no_stage_selected(mocker: MockerFixture) -> None:
    """action_force_rerun_stage should notify when no stage selected."""
    mock_client = AsyncMock()
    app = run_tui.PivotApp(stage_names=[], watch_mode=True, client=mock_client)
    app._selected_stage_name = None

    mock_notify = mocker.patch.object(app, "notify")

    app.action_force_rerun_stage()
    await app.workers.wait_for_complete()

    mock_client.run.assert_not_called()
    mock_notify.assert_called_once()
    assert "No stage selected" in str(mock_notify.call_args)


@pytest.mark.anyio
async def test_action_force_rerun_while_running(mocker: MockerFixture) -> None:
    """action_force_rerun should warn when stages are running."""
    mock_client = AsyncMock()
    app = run_tui.PivotApp(stage_names=["stage_a"], watch_mode=True, client=mock_client)
    app._selected_stage_name = "stage_a"
    # Simulate running stage
    app._stages["stage_a"].status = StageStatus.IN_PROGRESS

    mock_notify = mocker.patch.object(app, "notify")

    app.action_force_rerun_stage()
    await app.workers.wait_for_complete()

    mock_client.run.assert_not_called()
    mock_notify.assert_called_once()
    assert "running" in str(mock_notify.call_args).lower()


@pytest.mark.anyio
async def test_action_force_rerun_all_while_running(mocker: MockerFixture) -> None:
    """action_force_rerun_all should warn when stages are running."""
    mock_client = AsyncMock()
    app = run_tui.PivotApp(stage_names=["stage_a", "stage_b"], watch_mode=True, client=mock_client)
    # Simulate running stage
    app._stages["stage_a"].status = StageStatus.IN_PROGRESS

    mock_notify = mocker.patch.object(app, "notify")

    app.action_force_rerun_all()
    await app.workers.wait_for_complete()

    mock_client.run.assert_not_called()
    mock_notify.assert_called_once()
    assert "running" in str(mock_notify.call_args).lower()


@pytest.mark.anyio
async def test_action_force_rerun_stage_failure_notifies(mocker: MockerFixture) -> None:
    """action_force_rerun_stage should notify on RPC failure."""
    mock_client = AsyncMock()
    mock_client.run.return_value = False  # RPC failure
    app = run_tui.PivotApp(stage_names=["stage_a"], watch_mode=True, client=mock_client)
    app._selected_stage_name = "stage_a"

    mock_notify = mocker.patch.object(app, "notify")

    app.action_force_rerun_stage()
    await app.workers.wait_for_complete()

    # Should have been called twice: once for "Forcing re-run...", once for failure
    assert mock_notify.call_count == 2
    # Last call should be the error
    last_call_args = str(mock_notify.call_args_list[-1])
    assert "Failed" in last_call_args or "error" in last_call_args


@pytest.mark.anyio
async def test_action_force_rerun_reports_refused_run(mocker: MockerFixture) -> None:
    """A run the engine refuses (invalid pipeline) is shown to the user, not raised."""
    from pivot_tui.rpc_client_impl import RpcError

    mock_client = AsyncMock()
    mock_client.run.side_effect = RpcError(-32003, "Pipeline invalid - waiting for fix: boom")
    app = run_tui.PivotApp(stage_names=["stage_a"], watch_mode=True, client=mock_client)
    app._selected_stage_name = "stage_a"
    mock_notify = mocker.patch.object(app, "notify")

    app.action_force_rerun_stage()
    app.action_force_rerun_all()
    await app.workers.wait_for_complete()

    errors = [call for call in mock_notify.call_args_list if call.kwargs.get("severity") == "error"]
    assert [call.args[0] for call in errors] == [
        "Pipeline invalid - waiting for fix: boom",
        "Pipeline invalid - waiting for fix: boom",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("key", "method"), [("R", "run"), ("r", "run"), ("c", "commit")])
async def test_slow_rpc_reply_does_not_freeze_the_app(
    tmp_path: pathlib.Path, key: str, method: str
) -> None:
    """While an RPC reply is held (an engine still starting), the app keeps handling keys."""
    import time

    reply_delay = 3.0
    socket_path = tmp_path / "pivot.sock"
    server = FakeRpcServer()
    server.delay_reply(method, reply_delay)
    await server.start(socket_path)
    await rpc_helpers.wait_for_socket(socket_path)
    try:
        app = run_tui.PivotApp(
            stage_names=["demo/a", "demo/b"], watch_mode=True, socket_path=socket_path
        )
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app.selected_stage_name == "demo/a"
            start = time.monotonic()
            await pilot.press(key)
            await pilot.press("j")
            await pilot.pause(0.3)
            assert time.monotonic() - start < reply_delay / 2, (
                "the key handler waited for the RPC reply"
            )
            assert app.selected_stage_name == "demo/b", "keys are handled while the reply is held"
            assert app.is_running, "the app does not exit"
            await app.workers.wait_for_complete()
    finally:
        await server.stop()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(TimeoutError(), "Engine did not answer", id="timeout"),
        pytest.param(anyio.EndOfStream(), "Engine closed the connection", id="connection-lost"),
        pytest.param(
            pivot_tui.rpc_client_impl.RpcError(
                -32003, "Pipeline invalid - waiting for fix: Stage 'demo/a': captures 'X'"
            ),
            "Pipeline invalid - waiting for fix: Stage 'demo/a': captures 'X'",
            id="pipeline-invalid",
        ),
        pytest.param(
            pivot_tui.rpc_client_impl.RpcError(
                -32004, "Engine is starting: fingerprinting stages; try again when it is ready"
            ),
            "Engine is starting: fingerprinting stages; try again when it is ready",
            id="engine-starting",
        ),
    ],
)
async def test_rpc_action_failure_is_a_notification(
    mocker: MockerFixture, error: Exception, expected: str
) -> None:
    """A timed-out or refused RPC reply is shown to the user; it never escapes the action."""
    mock_client = AsyncMock()
    mock_client.run.side_effect = error
    mock_client.commit.side_effect = error
    app = run_tui.PivotApp(stage_names=["stage_a"], watch_mode=True, client=mock_client)
    app._selected_stage_name = "stage_a"
    mock_notify = mocker.patch.object(app, "notify")

    app.action_force_rerun_stage()
    app.action_force_rerun_all()
    app.action_commit()
    await app.workers.wait_for_complete()

    errors = [c.args[0] for c in mock_notify.call_args_list if c.kwargs.get("severity") == "error"]
    assert len(errors) == 3, errors
    assert all(expected in message for message in errors), errors


def test_pivot_app_accepts_client(mocker: MockerFixture) -> None:
    """PivotApp stores client when passed."""
    client = mocker.MagicMock()
    app = run_tui.PivotApp(stage_names=["s1"], client=client)
    assert app._client is client


@pytest.mark.asyncio
async def test_pivot_app_connects_with_socket_path(
    mocker: MockerFixture, tmp_path: pathlib.Path
) -> None:
    """PivotApp connects in on_mount when socket_path provided."""
    socket_path = tmp_path / "pivot.sock"
    server = FakeRpcServer()
    server.set_commit_result(committed=["stage_a"])
    await server.start(socket_path)
    await rpc_helpers.wait_for_socket(socket_path)
    try:
        app = run_tui.PivotApp(
            stage_names=["stage_a"],
            watch_mode=True,
            socket_path=socket_path,
        )
        mock_notify = mocker.patch.object(app, "notify")
        async with app.run_test() as pilot:
            await pilot.pause()
            app.action_commit()
            await app.workers.wait_for_complete()
        assert any("Committed 1" in str(call) for call in mock_notify.call_args_list), (
            "Should notify on successful commit"
        )
    finally:
        await server.stop()


def test_create_history_entry_uses_live_snapshot() -> None:
    """_create_history_entry uses live_input_snapshot from StageInfo."""
    app = run_tui.PivotApp(stage_names=["stage_a"], watch_mode=True)
    # No live snapshot — should get None
    app._create_history_entry("stage_a", "run-1")
    assert "stage_a" in app._pending_history
    assert app._pending_history["stage_a"].input_snapshot is None


def test_handle_status_stores_explanation_on_stage_info() -> None:
    """_handle_status stores explanation from TuiStatusMessage on StageInfo.live_input_snapshot."""
    from unittest.mock import patch

    app = run_tui.PivotApp(stage_names=["train"])
    explanation = {
        "stage_name": "train",
        "will_run": True,
        "is_forced": False,
        "reason": "Code changed",
        "code_changes": [],
        "param_changes": [],
        "dep_changes": [],
        "upstream_stale": [],
    }
    msg = TuiStatusMessage(
        type=TuiMessageType.STATUS,
        stage="train",
        index=0,
        total=1,
        status=StageStatus.IN_PROGRESS,
        reason="",
        elapsed=None,
        run_id="run-1",
        explanation=explanation,  # pyright: ignore[reportArgumentType]
    )
    with (
        patch.object(app, "_try_query_one", return_value=None),
        patch.object(app, "_update_detail_panel"),
    ):
        app._handle_status(msg)
    assert app._stages["train"].live_input_snapshot is not None, "explanation should be stored"
    assert app._stages["train"].live_input_snapshot["stage_name"] == "train"


def test_handle_status_stores_output_summary_on_stage_info() -> None:
    """_handle_status stores the decoded output_summary on StageInfo.live_output_snapshot."""
    from unittest.mock import patch

    from pivot.types import ChangeType, OutputChange

    app = run_tui.PivotApp(stage_names=["train"])
    output_summary = [
        OutputChange(
            identity=ArtifactIdentity("train", None),
            change_type=ChangeType.MODIFIED,
            output_type="out",
            old_hash="aaa",
            new_hash="bbb",
        ),
    ]
    msg = TuiStatusMessage(
        type=TuiMessageType.STATUS,
        stage="train",
        index=0,
        total=1,
        status=StageStatus.RAN,
        reason="",
        elapsed=1.0,
        run_id="run-1",
        output_summary=output_summary,
    )
    with (
        patch.object(app, "_try_query_one", return_value=None),
        patch.object(app, "_update_detail_panel"),
    ):
        app._handle_status(msg)
    snapshot = app._stages["train"].live_output_snapshot
    assert snapshot is not None, "output_summary should be stored"
    assert len(snapshot) == 1
    assert snapshot[0]["identity"] == ArtifactIdentity("train", None)
    assert snapshot[0]["change_type"] == ChangeType.MODIFIED


def test_handle_status_no_snapshot_fields_leaves_none() -> None:
    """_handle_status without explanation/output_summary leaves snapshots as None."""
    from unittest.mock import patch

    app = run_tui.PivotApp(stage_names=["train"])
    msg = TuiStatusMessage(
        type=TuiMessageType.STATUS,
        stage="train",
        index=0,
        total=1,
        status=StageStatus.IN_PROGRESS,
        reason="",
        elapsed=None,
        run_id="run-1",
    )
    with (
        patch.object(app, "_try_query_one", return_value=None),
        patch.object(app, "_update_detail_panel"),
    ):
        app._handle_status(msg)
    assert app._stages["train"].live_input_snapshot is None
    assert app._stages["train"].live_output_snapshot is None


# =============================================================================
# Mapped stages (Pipeline.map): templates and their instances
# =============================================================================

_REFUSAL = "cannot expand over the files of 'demo/plan': file 'a b.yaml' cannot name a stage"


def _expanded(template: str, stages: list[str]) -> run_tui.TuiUpdate:
    return run_tui.TuiUpdate(
        TuiExpandedMessage(type=TuiMessageType.EXPANDED, template=template, stages=stages)
    )


def _status(stage: str, status: StageStatus, reason: str = "") -> run_tui.TuiUpdate:
    return run_tui.TuiUpdate(
        TuiStatusMessage(
            type=TuiMessageType.STATUS,
            stage=stage,
            index=2,
            total=2,
            status=status,
            reason=reason,
            elapsed=0.0,
            run_id="run-1",
        )
    )


def _reload(stages: list[str]) -> run_tui.TuiUpdate:
    return run_tui.TuiUpdate(
        TuiReloadMessage(
            type=TuiMessageType.RELOAD,
            stages=stages,
            stages_added=[],
            stages_removed=[],
            stages_modified=[],
            error=None,
        )
    )


def _templates_client(*answers: dict[str, list[str]]) -> AsyncMock:
    """A client whose successive ``stages`` answers name these templates."""
    client = AsyncMock()
    client.stages.side_effect = [
        StagesResult(stages=list[str](), templates=templates) for templates in answers
    ]
    return client


def _row_text(app: run_tui.PivotApp, stage: str) -> str:
    return str(app.query_one("#stage-list", StageListPanel)._rows[stage].content)


@pytest.mark.asyncio
async def test_expansion_adds_the_instance_rows_under_their_template() -> None:
    """The instances join the list right after their template and group under it."""
    app = run_tui.PivotApp(stage_names=["demo/plan", "demo/cut", "demo/report"])

    async with app.run_test() as pilot:
        await pilot.pause()
        app.post_message(_expanded("demo/cut", ["demo/cut@a", "demo/cut@b"]))
        await pilot.pause()

        order = ["demo/plan", "demo/cut", "demo/cut@a", "demo/cut@b", "demo/report"]
        assert app._stage_order == order
        assert [app._stages[name].index for name in order] == [1, 2, 3, 4, 5]
        assert {app._stages[name].total for name in order} == {5}
        panel = app.query_one("#stage-list", StageListPanel)
        assert list(panel._rows) == order, "every stage has a row, in list order"
        assert "(2)" in str(panel._group_headers["demo/cut"].content), "the group counts instances"
        assert "@a" in _row_text(app, "demo/cut@a")
        assert "expanded (2)" in _row_text(app, "demo/cut")
        assert app._stages["demo/cut"].status == StageStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_new_expansion_replaces_the_template_rows_of_the_last() -> None:
    """A later run's expansion drops the instances it no longer holds and keeps the others."""
    app = run_tui.PivotApp(stage_names=["demo/cut"], watch_mode=True)

    async with app.run_test() as pilot:
        await pilot.pause()
        app.post_message(_expanded("demo/cut", ["demo/cut@a", "demo/cut@b"]))
        await pilot.pause()
        kept = app._stages["demo/cut@b"]
        app.post_message(_expanded("demo/cut", ["demo/cut@b", "demo/cut@c"]))
        await pilot.pause()

        assert app._stage_order == ["demo/cut", "demo/cut@b", "demo/cut@c"]
        assert "demo/cut@a" not in app._stages
        assert app._stages["demo/cut@b"] is kept, "a kept instance keeps its state and history"
        assert "expanded (2)" in _row_text(app, "demo/cut")


@pytest.mark.parametrize(
    ("status", "label"),
    [
        pytest.param(StageStatus.BLOCKED, "not yet expanded", id="producer-failed"),
        pytest.param(StageStatus.FAILED, "expansion failed", id="expansion-refused"),
    ],
)
@pytest.mark.asyncio
async def test_a_template_that_does_not_expand_drops_the_last_runs_instance_rows(
    status: StageStatus, label: str
) -> None:
    """A watch run whose template is blocked (its producer failed) or fails adds no instance,
    so the rows the last run's expansion added go, and the template row says why."""
    app = run_tui.PivotApp(stage_names=["demo/plan", "demo/cut"], watch_mode=True)

    async with app.run_test() as pilot:
        await pilot.pause()
        app.post_message(_expanded("demo/cut", ["demo/cut@a", "demo/cut@b"]))
        await pilot.pause()
        app.post_message(_status("demo/plan", StageStatus.FAILED))
        app.post_message(_status("demo/cut", status, "upstream 'demo/plan' failed"))
        await pilot.pause()

        assert app._stage_order == ["demo/plan", "demo/cut"]
        assert "demo/cut@a" not in app._stages and "demo/cut@b" not in app._stages
        assert list(app.query_one("#stage-list", StageListPanel)._rows) == app._stage_order
        assert label in _row_text(app, "demo/cut")
        assert app._stages["demo/cut"].instances is None


@pytest.mark.asyncio
async def test_template_row_reads_not_yet_expanded_from_the_stages_answer(
    tmp_path: pathlib.Path,
) -> None:
    """The engine's ``stages`` answer marks a template; its row says so until it expands."""
    socket_path = tmp_path / "pivot.sock"
    server = FakeRpcServer()
    server.set_stages(["demo/plan"])
    server.set_templates({"demo/cut": []})
    await server.start(socket_path)
    await rpc_helpers.wait_for_socket(socket_path)
    try:
        app = run_tui.PivotApp(stage_names=["demo/plan", "demo/cut"], socket_path=socket_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert app._stages["demo/cut"].is_template
            assert "not yet expanded" in _row_text(app, "demo/cut")
            assert "expanded" not in _row_text(app, "demo/plan"), "a stage is not a template"

            app.post_message(_expanded("demo/cut", ["demo/cut@a", "demo/cut@b", "demo/cut@c"]))
            await pilot.pause()
            assert "expanded (3)" in _row_text(app, "demo/cut")
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_template_the_answer_shows_expanded_gets_its_instance_rows() -> None:
    """An answer taken after the expansion, before its event arrives, adds the instance rows."""
    client = _templates_client({"demo/cut": ["demo/cut@a"]})
    app = run_tui.PivotApp(stage_names=["demo/plan", "demo/cut"], client=client)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert app._stage_order == ["demo/plan", "demo/cut", "demo/cut@a"]
        assert "expanded (1)" in _row_text(app, "demo/cut")


@pytest.mark.asyncio
async def test_refused_expansion_shows_failed_with_its_reason() -> None:
    """A refused expansion fails the template; the reason is in its log, the row says failed."""
    client = _templates_client({"demo/cut": []})
    app = run_tui.PivotApp(stage_names=["demo/plan", "demo/cut"], client=client)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        app.post_message(_status("demo/cut", StageStatus.FAILED, _REFUSAL))
        await pilot.pause()

        info = app._stages["demo/cut"]
        assert info.status == StageStatus.FAILED
        assert [(entry.line, entry.is_stderr) for entry in info.logs] == [(_REFUSAL, True)]
        row = _row_text(app, "demo/cut")
        assert "expansion failed" in row
        assert tui_status.get_status_symbol(StageStatus.FAILED)[0] in row


@pytest.mark.asyncio
async def test_status_for_a_stage_the_list_lacks_adds_its_row_in_run_mode() -> None:
    """A run-mode status for a stage with no row (an instance whose expansion was missed) adds
    the row."""
    app = run_tui.PivotApp(stage_names=["demo/cut"])

    async with app.run_test() as pilot:
        await pilot.pause()
        app.post_message(_status("demo/cut@a", StageStatus.IN_PROGRESS))
        await pilot.pause()

        assert "demo/cut@a" in app.query_one("#stage-list", StageListPanel)._rows


@pytest.mark.asyncio
async def test_reload_keeps_template_rows_and_asks_for_the_templates_again() -> None:
    """A reload's stage list holds no template; the rows stay, before any instance the list holds,
    and the next ``stages`` answer says how far each is expanded."""
    client = _templates_client({"demo/cut": []}, {"demo/cut": ["demo/cut@a"]})
    app = run_tui.PivotApp(stage_names=["demo/plan", "demo/cut"], watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        app.post_message(_reload(["demo/plan", "demo/cut@a", "demo/report"]))
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert client.stages.await_count == 2, "the reload asks for the templates again"
        assert app._stage_order == ["demo/plan", "demo/cut", "demo/cut@a", "demo/report"]
        assert "expanded (1)" in _row_text(app, "demo/cut")


@pytest.mark.asyncio
async def test_reload_drops_a_removed_template_and_adds_a_new_one() -> None:
    """After a reload, the ``stages`` answer is the pipeline's set of templates."""
    client = _templates_client({"demo/cut": []}, {"demo/build": []})
    app = run_tui.PivotApp(stage_names=["demo/plan", "demo/cut"], watch_mode=True, client=client)

    async with app.run_test() as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        app.post_message(_reload(["demo/plan"]))
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert app._stage_order == ["demo/plan", "demo/build"]
        assert "not yet expanded" in _row_text(app, "demo/build")


def _helper_raw_reason_fixture() -> dict[str, str]:
    path = (
        pathlib.Path(__file__).resolve().parents[2] / "pivot/tests/fixtures/raw_reason_guard.json"
    )
    return json.loads(path.read_text())


def _helper_post_reason_update(
    app: run_tui.PivotApp,
    decoded: list[TuiStatusMessage],
    received: anyio.Event,
    message: TuiMessage,
) -> None:
    if message["type"] == TuiMessageType.STATUS:
        decoded.append(message)
        if message["status"] != StageStatus.IN_PROGRESS:
            received.set()
    app.post_message(run_tui.TuiUpdate(message))


def _helper_inject_reason(server: FakeRpcServer, stage: str, reason: str) -> None:
    server.inject_event(
        {
            "type": "stage_started",
            "stage": stage,
            "index": 1,
            "total": 1,
            "run_id": "raw-reason-guard",
        }
    )
    server.inject_event(
        {
            "type": "stage_completed",
            "stage": stage,
            "index": 1,
            "total": 1,
            "status": "failed",
            "reason": reason,
            "display_reason": reason,
            "duration_ms": 1250,
            "run_id": "raw-reason-guard",
        }
    )


async def _helper_show_raw_reason(
    socket_path: pathlib.Path,
    server: FakeRpcServer,
    stage: str,
    width: int,
    check: Callable[[run_tui.PivotApp, Pilot[None]], Awaitable[None]],
) -> None:
    """Serve ``stage`` failing with the shared raw reason from ``server`` to a watch-mode app
    ``width`` columns wide through the RPC client and the event poller; once the poller decoded
    the raw reason unchanged, run ``check`` on the app, then stop the poller, client and server."""
    reason = _helper_raw_reason_fixture()["raw"]
    await server.start(socket_path)
    client = pivot_tui.rpc_client_impl.RpcPivotClient()
    try:
        await rpc_helpers.wait_for_socket(socket_path)
        await client.connect(socket_path)
        app = run_tui.PivotApp(stage_names=[stage], watch_mode=True, socket_path=socket_path)
        decoded = list[TuiStatusMessage]()
        received = anyio.Event()
        poller = event_poller.EventPoller(
            client,
            functools.partial(_helper_post_reason_update, app, decoded, received),
        )
        app.set_event_poller(poller)
        async with app.run_test(size=(width, 40)) as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()
            _helper_inject_reason(server, stage, reason)
            async with anyio.create_task_group() as group:
                group.start_soon(poller.run)
                try:
                    with anyio.fail_after(10):
                        await received.wait()
                    await pilot.pause()
                    assert [message["reason"] for message in decoded] == ["", reason]
                    await check(app, pilot)
                finally:
                    poller.stop()
    finally:
        await client.disconnect()
        await server.stop()


@pytest.mark.asyncio
async def test_completed_reason_from_rpc_stays_raw_and_keeps_history_rendering(
    tmp_path: pathlib.Path,
) -> None:
    fixture = _helper_raw_reason_fixture()
    server = FakeRpcServer()
    server.set_stages(["demo/fail"])

    async def check(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
        await pilot.press("H")
        await pilot.pause()
        table = app.screen.query_one("#history-table", textual.widgets.Static)
        shown = str(table.render())
        assert shown.split("\n")[-1].split(" │ ")[-1] == fixture["history_reason"]

    await _helper_show_raw_reason(tmp_path / "raw-history.sock", server, "demo/fail", 160, check)


@pytest.mark.asyncio
async def test_failed_template_reason_from_rpc_keeps_full_log_rendering(
    tmp_path: pathlib.Path,
) -> None:
    fixture = _helper_raw_reason_fixture()
    server = FakeRpcServer()
    server.set_stages([])
    server.set_templates({"demo/cut": []})

    async def check(app: run_tui.PivotApp, pilot: Pilot[None]) -> None:
        assert app.selected_stage_name == "demo/cut"
        panel = app.query_one("#stage-logs", StageLogPanel)
        stamp = re.compile(r"^\[\d{2}:\d{2}:\d{2}\] ")
        # The reason first shows below "No logs yet for demo/cut", a line with no time. A refresh
        # later the panel draws the stage's log alone, and pause() does not wait for that.
        await pivot_tui_test_helpers.wait_until(
            pilot,
            lambda: bool(panel.lines) and all(stamp.match(strip.text) for strip in panel.lines),
            "the log to show the stage's lines alone",
        )
        assert [stamp.sub("", strip.text) for strip in panel.lines] == [fixture["tui_logs"]]

    await _helper_show_raw_reason(tmp_path / "raw-template.sock", server, "demo/cut", 600, check)


@pytest.mark.asyncio
async def test_header_preserves_app_and_screen_title_and_subtitle_updates() -> None:
    app = run_tui.PivotApp(stage_names=["stage"], watch_mode=True)
    async with app.run_test() as pilot:
        header = app.query_one(textual.widgets.Header)
        title = header.query_one(textual.widgets.Static)
        app.title = "App title"
        app.sub_title = "App subtitle"
        await pilot.pause()
        assert str(title.content) == "App title — App subtitle"

        app.screen.title = "Screen title"
        app.screen.sub_title = "Screen subtitle"
        await pilot.pause()
        assert str(title.content) == "Screen title — Screen subtitle"

        app.screen.title = None
        app.screen.sub_title = None
        await pilot.pause()
        assert str(title.content) == "App title — App subtitle"


@pytest.mark.asyncio
async def test_header_title_update_queued_before_teardown_does_not_touch_removed_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = run_tui.PivotApp(stage_names=["stage"], watch_mode=True)
    async with app.run_test() as pilot:
        await pilot.pause()
        header = app.query_one(textual.widgets.Header)
        title = header.query_one(textual.widgets.Static)
        previous = str(title.content)
        queued = list[Callable[[], Awaitable[None]]]()
        with monkeypatch.context() as scheduling:
            scheduling.setattr(header, "call_next", queued.append)
            app.title = "Queued before removal"
        assert queued, "The title change did not queue its watcher"

        await header.remove()
        for callback in queued:
            await callback()

        assert not title.is_attached
        assert str(title.content) == previous
        app.title = "Changed after removal"
        await pilot.pause()
