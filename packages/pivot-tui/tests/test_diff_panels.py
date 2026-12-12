"""Tests for TUI diff panels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import textual.app
import textual.content
import textual.widgets

from pivot.types import (
    ArtifactIdentity,
    ChangeType,
    CodeChange,
    DepChange,
    MetricValue,
    OutputChange,
    ParamChange,
    StageExplanation,
    StageStatus,
    identity_key,
)
from pivot_tui import diff_panels, rpc_client_impl

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


# =============================================================================
# _get_indicator Tests
# =============================================================================


def test_get_indicator_modified() -> None:
    """_get_indicator returns yellow indicator for modified."""
    result = diff_panels._get_indicator(ChangeType.MODIFIED)
    assert "[yellow]" in result
    assert "~" in result


def test_get_indicator_added() -> None:
    """_get_indicator returns green indicator for added."""
    result = diff_panels._get_indicator(ChangeType.ADDED)
    assert "[green]" in result
    assert "+" in result


def test_get_indicator_removed() -> None:
    """_get_indicator returns red indicator for removed."""
    result = diff_panels._get_indicator(ChangeType.REMOVED)
    assert "[red]" in result
    assert "-" in result


def test_get_indicator_unchanged() -> None:
    """_get_indicator returns dim indicator for unchanged (None)."""
    result = diff_panels._get_indicator(None)
    assert "[dim]" in result


# =============================================================================
# _truncate_hash Tests
# =============================================================================


def test_truncate_hash_long() -> None:
    """_truncate_hash truncates long hash to 8 chars."""
    result = diff_panels._truncate_hash("a1b2c3d4e5f6g7h8")
    assert result == "a1b2c3d4"


def test_truncate_hash_short() -> None:
    """_truncate_hash preserves short hash."""
    result = diff_panels._truncate_hash("abc")
    assert result == "abc"


def test_truncate_hash_none() -> None:
    """_truncate_hash returns placeholder for None."""
    result = diff_panels._truncate_hash(None)
    assert result == "(none)"


def test_truncate_hash_custom_length() -> None:
    """_truncate_hash respects custom length."""
    result = diff_panels._truncate_hash("a1b2c3d4e5f6g7h8", length=4)
    assert result == "a1b2"


# =============================================================================
# _format_hash_change Tests
# =============================================================================


def test_format_hash_change_unchanged() -> None:
    """_format_hash_change shows unchanged for None change_type."""
    result = diff_panels._format_hash_change("abc123", "abc123", None)
    assert result == "(unchanged)"


def test_format_hash_change_added() -> None:
    """_format_hash_change shows none -> hash for added."""
    result = diff_panels._format_hash_change(None, "abc12345", ChangeType.ADDED)
    assert "(none)" in result
    assert "abc12345" in result
    assert "->" in result


def test_format_hash_change_removed() -> None:
    """_format_hash_change shows hash -> deleted for removed."""
    result = diff_panels._format_hash_change("abc12345", None, ChangeType.REMOVED)
    assert "abc12345" in result
    assert "(deleted)" in result
    assert "->" in result


def test_format_hash_change_modified() -> None:
    """_format_hash_change shows old -> new for modified."""
    result = diff_panels._format_hash_change("oldhashabc", "newhashxyz", ChangeType.MODIFIED)
    assert "oldhasha" in result, "Should truncate to 8 chars"
    assert "newhashx" in result, "Should truncate to 8 chars"
    assert "->" in result


# =============================================================================
# Panel Initialization Tests
# =============================================================================


def test_input_diff_panel_init() -> None:
    """InputDiffPanel initializes with None stage_name."""
    panel = diff_panels.InputDiffPanel(id="test-panel")
    assert panel._stage_name is None


def test_input_diff_panel_set_stage_none() -> None:
    """InputDiffPanel.set_stage(None) sets stage_name to None."""
    panel = diff_panels.InputDiffPanel()
    panel.set_stage(None)
    assert panel._stage_name is None


def test_output_diff_panel_init() -> None:
    """OutputDiffPanel initializes with None stage_name."""
    panel = diff_panels.OutputDiffPanel(id="test-panel")
    assert panel._stage_name is None


def test_output_diff_panel_set_stage_none() -> None:
    """OutputDiffPanel.set_stage(None) sets stage_name to None."""
    panel = diff_panels.OutputDiffPanel()
    panel.set_stage(None)
    assert panel._stage_name is None


# =============================================================================
# OutputChange TypedDict Tests
# =============================================================================


def test_output_change_creation() -> None:
    """OutputChange TypedDict can be created with all fields."""
    identity = ArtifactIdentity("/path/to/file.csv", None)
    change = OutputChange(
        identity=identity,
        old_hash="abc123",
        new_hash="def456",
        change_type=ChangeType.MODIFIED,
        output_type="out",
    )
    assert change["identity"] == identity
    assert change["old_hash"] == "abc123"
    assert change["new_hash"] == "def456"
    assert change["change_type"] == ChangeType.MODIFIED
    assert change["output_type"] == "out"


def test_output_change_with_metric_type() -> None:
    """OutputChange can have metric output_type."""
    identity = ArtifactIdentity("/metrics.json", None)
    change = OutputChange(
        identity=identity,
        old_hash=None,
        new_hash="xyz789",
        change_type=ChangeType.ADDED,
        output_type="metric",
    )
    assert change["output_type"] == "metric"


def test_output_change_with_plot_type() -> None:
    """OutputChange can have plot output_type."""
    identity = ArtifactIdentity("/plot.png", None)
    change = OutputChange(
        identity=identity,
        old_hash="old123",
        new_hash=None,
        change_type=ChangeType.REMOVED,
        output_type="plot",
    )
    assert change["output_type"] == "plot"


# =============================================================================
# _get_type_label Tests
# =============================================================================


@pytest.mark.parametrize(
    ("output_type", "expected"),
    [
        ("out", "Output"),
        ("metric", "Metric"),
        ("plot", "Plot"),
    ],
)
def test_get_type_label(output_type: diff_panels.OutputType, expected: str) -> None:
    """_get_type_label returns correct labels for output types."""
    panel = diff_panels.OutputDiffPanel()
    result = panel._get_type_label(output_type)
    assert result == expected


# =============================================================================
# _format_metric_value Tests
# =============================================================================


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, "(none)", id="none"),
        pytest.param(3.14159265, "3.1416", id="float"),
        pytest.param(42, "42", id="int"),
        pytest.param("text", "text", id="string"),
    ],
)
def test_format_metric_value(value: MetricValue, expected: str) -> None:
    """_format_metric_value formats metric values correctly."""
    panel = diff_panels.OutputDiffPanel()
    result = panel._format_metric_value(value)
    assert result == expected


# =============================================================================
# _format_metric_delta Tests
# =============================================================================


@pytest.mark.parametrize(
    ("old", "new", "expected_pattern"),
    [
        pytest.param(None, 1.0, "", id="none_old"),
        pytest.param(1.0, None, "", id="none_new"),
        pytest.param(1.0, 2.0, "+1.0000", id="float_increase"),
        pytest.param(5.0, 3.0, "-2.0000", id="float_decrease"),
        pytest.param(10, 15, "+5", id="int_increase"),
        pytest.param(20, 10, "-10", id="int_decrease"),
    ],
)
def test_format_metric_delta(old: MetricValue, new: MetricValue, expected_pattern: str) -> None:
    """_format_metric_delta formats deltas correctly."""
    panel = diff_panels.OutputDiffPanel()
    result = panel._format_metric_delta(old, new)
    if expected_pattern:
        assert expected_pattern in result
    else:
        assert result == ""


# =============================================================================
# InputDiffPanel _render_empty_state Tests
# =============================================================================


def test_input_panel_empty_state_no_stage() -> None:
    """InputDiffPanel._render_empty_state shows 'No stage selected' when stage is None."""
    panel = diff_panels.InputDiffPanel()
    panel._stage_name = None
    result = panel._render_empty_state()
    assert "No stage selected" in result


def test_input_panel_empty_state_no_data() -> None:
    """InputDiffPanel._render_empty_state shows 'No data available' when explanation is None."""
    panel = diff_panels.InputDiffPanel()
    panel._stage_name = "some_stage"
    panel._explanation = None
    result = panel._render_empty_state()
    assert "No data available" in result


def test_input_panel_empty_state_no_inputs() -> None:
    """InputDiffPanel._render_empty_state shows 'No inputs' when explanation has no changes."""
    panel = diff_panels.InputDiffPanel()
    panel._stage_name = "some_stage"
    panel._explanation = StageExplanation(
        stage_name="some_stage",
        will_run=False,
        is_forced=False,
        reason="",
        code_changes=[],
        dep_changes=[],
        param_changes=[],
        upstream_stale=[],
    )
    result = panel._render_empty_state()
    assert "No inputs" in result


# =============================================================================
# OutputDiffPanel _render_empty_state Tests
# =============================================================================


def test_output_panel_empty_state_no_stage() -> None:
    """OutputDiffPanel._render_empty_state shows 'No stage selected' when stage is None."""
    panel = diff_panels.OutputDiffPanel()
    panel._stage_name = None
    result = panel._render_empty_state()
    assert "No stage selected" in result


def test_output_panel_empty_state_in_progress() -> None:
    """OutputDiffPanel._render_empty_state shows 'Running' when stage is IN_PROGRESS."""
    panel = diff_panels.OutputDiffPanel()
    panel._stage_name = "some_stage"
    panel._stage_status = StageStatus.IN_PROGRESS
    result = panel._render_empty_state()
    assert "running" in result.lower()


def test_output_panel_empty_state_no_outputs() -> None:
    """OutputDiffPanel._render_empty_state shows 'No outputs' by default."""
    panel = diff_panels.OutputDiffPanel()
    panel._stage_name = "some_stage"
    panel._stage_status = None
    result = panel._render_empty_state()
    assert "No outputs" in result


# =============================================================================
# InputDiffPanel _is_changed Tests
# =============================================================================


def test_input_panel_is_changed_code_key() -> None:
    """InputDiffPanel._is_changed returns True for code key in _code_by_key."""
    panel = diff_panels.InputDiffPanel()
    panel._code_by_key = {
        "func_name": CodeChange(
            key="func_name",
            change_type=ChangeType.MODIFIED,
            old_hash="abc",
            new_hash="def",
        )
    }
    panel._dep_by_path = {}
    panel._param_by_key = {}

    assert panel._is_changed("code:func_name") is True
    assert panel._is_changed("code:unknown") is False


def test_input_panel_is_changed_dep_path() -> None:
    """InputDiffPanel._is_changed returns True for dep path in _dep_by_path."""
    identity = ArtifactIdentity("/path/to/file.csv", None)
    panel = diff_panels.InputDiffPanel()
    panel._code_by_key = {}
    panel._dep_by_path = {
        identity_key(identity): DepChange(
            identity=identity,
            change_type=ChangeType.MODIFIED,
            old_hash="abc",
            new_hash="def",
        )
    }
    panel._param_by_key = {}

    assert panel._is_changed(f"dep:{identity_key(identity)}") is True
    assert panel._is_changed("dep:/other/file.csv") is False


def test_input_panel_is_changed_param_key() -> None:
    """InputDiffPanel._is_changed returns True for param key in _param_by_key."""
    panel = diff_panels.InputDiffPanel()
    panel._code_by_key = {}
    panel._dep_by_path = {}
    panel._param_by_key = {
        "learning_rate": ParamChange(
            key="learning_rate",
            change_type=ChangeType.MODIFIED,
            old_value=0.01,
            new_value=0.001,
        )
    }

    assert panel._is_changed("param:learning_rate") is True
    assert panel._is_changed("param:unknown") is False


def test_input_panel_is_changed_unknown_type() -> None:
    """InputDiffPanel._is_changed returns False for unknown item type."""
    panel = diff_panels.InputDiffPanel()
    panel._code_by_key = {}
    panel._dep_by_path = {}
    panel._param_by_key = {}

    assert panel._is_changed("unknown:something") is False


# =============================================================================
# OutputDiffPanel _is_changed Tests
# =============================================================================


def test_output_panel_is_changed_with_change() -> None:
    """OutputDiffPanel._is_changed returns True for output with change_type."""
    identity = ArtifactIdentity("/path/to/output.csv", None)
    panel = diff_panels.OutputDiffPanel()
    panel._output_by_path = {
        identity_key(identity): OutputChange(
            identity=identity,
            old_hash="abc",
            new_hash="def",
            change_type=ChangeType.MODIFIED,
            output_type="out",
        )
    }

    assert panel._is_changed(f"out:{identity_key(identity)}") is True


def test_output_panel_is_changed_unchanged() -> None:
    """OutputDiffPanel._is_changed returns False for output without change_type."""
    identity = ArtifactIdentity("/path/to/output.csv", None)
    panel = diff_panels.OutputDiffPanel()
    panel._output_by_path = {
        identity_key(identity): OutputChange(
            identity=identity,
            old_hash="abc",
            new_hash="abc",
            change_type=None,  # Unchanged
            output_type="out",
        )
    }

    assert panel._is_changed("out:/path/to/output.csv") is False


def test_output_panel_is_changed_not_found() -> None:
    """OutputDiffPanel._is_changed returns False for unknown path."""
    panel = diff_panels.OutputDiffPanel()
    panel._output_by_path = {}

    assert panel._is_changed("out:/unknown/path.csv") is False


# =============================================================================
# set_from_snapshot Tests
# =============================================================================


def test_input_panel_set_from_snapshot(mocker: MockerFixture) -> None:
    """InputDiffPanel.set_from_snapshot loads snapshot data correctly."""
    panel = diff_panels.InputDiffPanel()

    # Mock _update_display to verify it's called
    mock_update = mocker.patch.object(panel, "_update_display", autospec=True)
    snapshot = StageExplanation(
        stage_name="test_stage",
        will_run=True,
        is_forced=False,
        reason="Code changed",
        code_changes=[
            CodeChange(
                key="func",
                change_type=ChangeType.MODIFIED,
                old_hash="old",
                new_hash="new",
            )
        ],
        dep_changes=[],
        param_changes=[],
        upstream_stale=[],
    )
    panel.set_from_snapshot(snapshot)

    assert panel._stage_name == "test_stage"
    assert panel._explanation == snapshot
    assert "func" in panel._code_by_key
    mock_update.assert_called_once()


def test_output_panel_set_from_snapshot(mocker: MockerFixture) -> None:
    """OutputDiffPanel.set_from_snapshot loads snapshot data correctly."""
    panel = diff_panels.OutputDiffPanel()

    # Mock _update_display to verify it's called
    mock_update = mocker.patch.object(panel, "_update_display", autospec=True)
    identity = ArtifactIdentity("/path/output.csv", None)
    changes = [
        OutputChange(
            identity=identity,
            old_hash="old",
            new_hash="new",
            change_type=ChangeType.MODIFIED,
            output_type="out",
        )
    ]
    panel.set_from_snapshot("test_stage", changes)

    assert panel._stage_name == "test_stage"
    assert identity_key(identity) in panel._output_by_path
    mock_update.assert_called_once()


async def test_input_panel_renders_a_values_key() -> None:
    key = "values:default:pipeline._helper.x"
    snapshot = rpc_client_impl.decode_stage_explanation(
        {
            "stage_name": "probe/result",
            "will_run": True,
            "is_forced": False,
            "reason": "Code changed",
            "code_changes": [
                {
                    "key": key,
                    "change_type": "modified",
                    "old_hash": "1111aaaa",
                    "new_hash": "2222bbbb",
                }
            ],
            "dep_changes": [],
            "param_changes": [],
            "upstream_stale": [],
        }
    )
    app = textual.app.App[None]()
    async with app.run_test(size=(120, 40)) as pilot:
        panel = diff_panels.InputDiffPanel()
        await app.mount(panel)
        await pilot.pause()
        panel.set_from_snapshot(snapshot)
        await pilot.pause()
        visual = panel.query_one("#item-list", textual.widgets.Static).visual
        assert isinstance(visual, textual.content.Content)
        shown = "".join(text for text, _style in visual.render(end=""))
        assert key in shown
        assert "1111aaaa" in shown
        assert "2222bbbb" in shown
