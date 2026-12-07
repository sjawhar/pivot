"""Input and Output diff panels for the TUI.

Displays stage change information in the Input and Output tabs:
- Input tab: code changes, dependency changes, parameter changes
- Output tab: output file changes grouped by type (Out, Metric, Plot)

Both panels use a split-view layout with an item list (left) and details pane (right).
Users can navigate with j/k and expand details to full-width with Enter.
"""

from __future__ import annotations

import logging
from typing import Literal, assert_never, override

import textual.app
import textual.containers
import textual.content
import textual.css.query
import textual.widgets

from pivot import types
from pivot.types import (
    ChangeType,
    CodeChange,
    DepChange,
    MetricValue,
    OutputChange,
    ParamChange,
    StageExplanation,
    StageStatus,
)
from pivot_tui import markup

logger = logging.getLogger(__name__)

# Type alias for output types matching OutputChange["output_type"]
OutputType = Literal["out", "metric", "plot"]

# Change indicators with brackets and colors (per plan spec)
_INDICATOR_MODIFIED = "[yellow]\\[~][/]"
_INDICATOR_ADDED = "[green]\\[+][/]"
_INDICATOR_REMOVED = "[red]\\[-][/]"
_INDICATOR_UNCHANGED = "[dim]\\[ ][/]"


def _get_indicator(change_type: ChangeType | None) -> str:
    """Get the appropriate indicator for a change type."""
    if change_type is None:
        return _INDICATOR_UNCHANGED
    match change_type:
        case ChangeType.MODIFIED:
            return _INDICATOR_MODIFIED
        case ChangeType.ADDED:
            return _INDICATOR_ADDED
        case ChangeType.REMOVED:
            return _INDICATOR_REMOVED
        case _ as unreachable:  # pyright: ignore[reportUnnecessaryComparison]
            assert_never(unreachable)


def _truncate_hash(hash_str: str | None, length: int = 8) -> str:
    """Truncate hash to specified length, or return placeholder."""
    if hash_str is None:
        return "(none)"
    return hash_str[:length]


def _format_hash_change(
    old_hash: str | None,
    new_hash: str | None,
    change_type: ChangeType | None,
) -> str:
    """Format the hash change display."""
    if change_type is None:
        # Unchanged
        return "(unchanged)"
    match change_type:
        case ChangeType.ADDED:
            return f"(none)   -> {_truncate_hash(new_hash)}"
        case ChangeType.REMOVED:
            return f"{_truncate_hash(old_hash)} -> (deleted)"
        case ChangeType.MODIFIED:
            return f"{_truncate_hash(old_hash)} -> {_truncate_hash(new_hash)}"
        case _ as unreachable:  # pyright: ignore[reportUnnecessaryComparison]
            assert_never(unreachable)


class _SelectableExpandablePanel(textual.containers.Horizontal):
    """Base class for panels with keyboard-navigable items and expandable details.

    Provides:
    - Split-view layout (item list left, details right)
    - Selection state with j/k navigation
    - Expansion to full-width with Enter, collapse with Esc
    - State reset when stage changes

    Subclasses must implement:
    - _build_items(): Return list of item IDs in display order
    - _render_item_row(): Render a single item row for the list
    - _render_detail_content(): Render detail content for selected item
    """

    _stage_name: str | None
    _selected_idx: int
    _item_ids: list[str]
    _detail_expanded: bool

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self._stage_name = None
        self._selected_idx = 0
        self._item_ids = list[str]()
        self._detail_expanded = False

    @override
    def compose(self) -> textual.app.ComposeResult:  # pragma: no cover
        yield textual.widgets.Static(id="item-list")
        with textual.containers.VerticalScroll(id="detail-scroll"):
            yield textual.widgets.Static(id="detail-pane")

    @property
    def is_detail_expanded(self) -> bool:
        """Whether the detail pane is in full-width mode."""
        return self._detail_expanded

    def select_next(self) -> None:  # pragma: no cover
        """Move selection to next item."""
        if self._item_ids and self._selected_idx < len(self._item_ids) - 1:
            self._selected_idx += 1
            self._update_display()

    def select_prev(self) -> None:  # pragma: no cover
        """Move selection to previous item."""
        if self._item_ids and self._selected_idx > 0:
            self._selected_idx -= 1
            self._update_display()

    def expand_details(self) -> None:  # pragma: no cover
        """Expand details pane to full width."""
        if self._item_ids:
            self._detail_expanded = True
            self.add_class("expanded")
            self._update_display()

    def collapse_details(self) -> None:  # pragma: no cover
        """Collapse details pane back to split view."""
        self._detail_expanded = False
        self.remove_class("expanded")
        self._update_display()

    def select_next_changed(self) -> None:  # pragma: no cover
        """Move selection to next changed item."""
        if not self._item_ids:
            return
        for i in range(self._selected_idx + 1, len(self._item_ids)):
            if self._is_changed(self._item_ids[i]):
                self._selected_idx = i
                self._update_display()
                return
        for i in range(self._selected_idx):
            if self._is_changed(self._item_ids[i]):
                self._selected_idx = i
                self._update_display()
                return

    def select_prev_changed(self) -> None:  # pragma: no cover
        """Move selection to previous changed item."""
        if not self._item_ids:
            return
        for i in range(self._selected_idx - 1, -1, -1):
            if self._is_changed(self._item_ids[i]):
                self._selected_idx = i
                self._update_display()
                return
        for i in range(len(self._item_ids) - 1, self._selected_idx, -1):
            if self._is_changed(self._item_ids[i]):
                self._selected_idx = i
                self._update_display()
                return

    def _is_changed(self, _item_id: str) -> bool:
        """Check if an item has changes. Subclasses should override."""
        return True

    def _reset_selection_state(self) -> None:
        """Reset selection and expansion state. Called by subclasses in set_stage."""
        self._selected_idx = 0
        self._item_ids.clear()
        self._detail_expanded = False
        self.remove_class("expanded")

    def set_stage(self, stage_name: str | None) -> None:  # pragma: no cover
        """Update the displayed stage."""
        self._reset_selection_state()
        self._stage_name = stage_name
        self._update_display()

    def _update_display(self) -> None:  # pragma: no cover
        """Update both item list and detail pane."""
        # Build items first
        self._item_ids = self._build_items()

        # Clamp selection to valid range
        if self._item_ids:
            self._selected_idx = min(self._selected_idx, len(self._item_ids) - 1)
        else:
            self._selected_idx = 0

        # Skip widget updates if not mounted yet
        try:
            item_list = self.query_one("#item-list", textual.widgets.Static)
            detail_pane = self.query_one("#detail-pane", textual.widgets.Static)
        except textual.css.query.NoMatches:
            return

        # Update item list
        if not self._item_ids:
            item_list.update(self._render_empty_state())
        else:
            lines = list[textual.content.Content]()
            for idx, item_id in enumerate(self._item_ids):
                is_selected = idx == self._selected_idx
                lines.append(self._render_item_row(item_id, is_selected))
            item_list.update(textual.content.Content("\n").join(lines))

        # Update detail pane
        if not self._item_ids:
            detail_pane.update("")
        else:
            selected_item = self._item_ids[self._selected_idx]
            detail_pane.update(self._render_detail_content(selected_item))

    # Abstract methods - subclasses must implement
    def _build_items(self) -> list[str]:
        """Build and return list of item IDs in display order."""
        raise NotImplementedError

    def _render_item_row(self, _item_id: str, _is_selected: bool) -> textual.content.Content:
        """Render a single item row for the list."""
        raise NotImplementedError

    def _render_detail_content(self, _item_id: str) -> textual.content.Content:
        """Render detail content for the selected item."""
        raise NotImplementedError

    def _render_empty_state(self) -> str:
        """Render content when no items are available."""
        return "[dim]No stage selected[/]"

    def _format_status(self, change_type: ChangeType | None) -> str:
        """Format change type as status string."""
        if change_type is None:
            return "[dim]Unchanged[/]"
        match change_type:
            case ChangeType.MODIFIED:
                return "[yellow]Modified[/]"
            case ChangeType.ADDED:
                return "[green]Added[/]"
            case ChangeType.REMOVED:
                return "[red]Removed[/]"
            case _ as unreachable:  # pyright: ignore[reportUnnecessaryComparison]
                assert_never(unreachable)

    def _append_hash_detail(
        self,
        lines: list[textual.content.Content],
        old_hash: str | None,
        new_hash: str | None,
        change_type: ChangeType | None,
    ) -> None:
        """Append hash details and expand hint to lines list."""
        if self._detail_expanded:
            lines.extend(
                [
                    markup.content("Old hash: $old", old=old_hash or "(none)"),
                    markup.content("New hash: $new", new=new_hash or "(none)"),
                ]
            )
        else:
            lines.append(markup.content(_format_hash_change(old_hash, new_hash, change_type)))
            lines.extend([textual.content.Content(), markup.content("[dim]\\[Enter] Expand[/]")])


class InputDiffPanel(_SelectableExpandablePanel):
    """Panel showing input changes for a stage (code, deps, params).

    Pure renderer — receives all data via set_from_snapshot(). Does not
    compute explanations or access pivot internals directly.
    """

    _stage_name: str | None
    _explanation: StageExplanation | None
    # Dict-based storage for O(1) lookup by key/path
    _code_by_key: dict[str, CodeChange]
    _dep_by_path: dict[str, DepChange]
    _param_by_key: dict[str, ParamChange]

    def __init__(
        self,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(
            id=id, classes="diff-panel" if classes is None else f"diff-panel {classes}"
        )
        self._explanation = None
        self._code_by_key = dict[str, CodeChange]()
        self._dep_by_path = dict[str, DepChange]()
        self._param_by_key = dict[str, ParamChange]()

    @override
    def set_stage(self, stage_name: str | None) -> None:  # pragma: no cover
        """Update the displayed stage (resets state, no data loading)."""
        self._reset_selection_state()
        self._explanation = None
        self._code_by_key.clear()
        self._dep_by_path.clear()
        self._param_by_key.clear()
        self._stage_name = stage_name
        self._update_display()

    @override
    def _build_items(self) -> list[str]:  # pragma: no cover
        """Build item IDs from code, deps, and params."""
        items = list[str]()

        # Add code items
        for key in self._code_by_key:
            items.append(f"code:{key}")

        # Add dep items
        for path in self._dep_by_path:
            items.append(f"dep:{path}")

        # Add param items
        for key in self._param_by_key:
            items.append(f"param:{key}")

        return items

    @override
    def _render_item_row(self, item_id: str, is_selected: bool) -> textual.content.Content:
        """Render a single item row."""
        prefix = "[reverse]" if is_selected else ""
        suffix = "[/]" if is_selected else ""

        item_type, item_key = item_id.split(":", 1)

        match item_type:
            case "code":
                change = self._find_code_change(item_key)
                if change:
                    indicator = _get_indicator(change["change_type"])
                    hash_display = _format_hash_change(
                        change["old_hash"],
                        change["new_hash"],
                        change["change_type"],
                    )
                    return markup.content(
                        f"{prefix}{indicator} $key {hash_display}{suffix}",
                        key=str(change["key"]).ljust(25),
                    )
                return markup.content(
                    f"{prefix}{_INDICATOR_UNCHANGED} $key (unknown){suffix}",
                    key=item_key.ljust(25),
                )

            case "dep":
                change = self._find_dep_change(item_key)
                # Paths from RPC events are already relative
                if change:
                    indicator = _get_indicator(change["change_type"])
                    hash_display = _format_hash_change(
                        change["old_hash"],
                        change["new_hash"],
                        change["change_type"],
                    )
                    return markup.content(
                        f"{prefix}{indicator} $key {hash_display}{suffix}",
                        key=item_key.ljust(25),
                    )
                # Unchanged dep
                return markup.content(
                    f"{prefix}{_INDICATOR_UNCHANGED} $key (unchanged){suffix}",
                    key=item_key.ljust(25),
                )

            case "param":
                change = self._find_param_change(item_key)
                if change:
                    indicator = _get_indicator(change["change_type"])
                    old_val = (
                        repr(change["old_value"]) if change["old_value"] is not None else "(none)"
                    )
                    new_val = (
                        repr(change["new_value"]) if change["new_value"] is not None else "(none)"
                    )
                    match change["change_type"]:
                        case ChangeType.ADDED:
                            val_display = "(none) -> $new"
                        case ChangeType.REMOVED:
                            val_display = "$old -> (deleted)"
                        case ChangeType.MODIFIED:
                            val_display = "$old -> $new"
                        case _ as unreachable:  # pyright: ignore[reportUnnecessaryComparison]
                            assert_never(unreachable)
                    return markup.content(
                        f"{prefix}{indicator} $key {val_display}{suffix}",
                        key=str(change["key"]).ljust(25),
                        old=old_val,
                        new=new_val,
                    )
                return markup.content(
                    f"{prefix}{_INDICATOR_UNCHANGED} $key (unknown){suffix}",
                    key=item_key.ljust(25),
                )

            case _:
                return markup.content(f"{prefix}$item{suffix}", item=item_id)

    @override
    def _render_detail_content(self, item_id: str) -> textual.content.Content:
        """Render detail content for the selected item."""
        item_type, item_key = item_id.split(":", 1)

        match item_type:
            case "code":
                return self._render_code_detail(item_key)
            case "dep":
                return self._render_dep_detail(item_key)
            case "param":
                return self._render_param_detail(item_key)
            case _:
                return markup.content("[dim]Unknown item type[/]")

    def _render_code_detail(self, key: str) -> textual.content.Content:
        """Render detail for a code change."""
        change = self._find_code_change(key)
        if not change:
            return markup.content("[dim]No changes[/]")

        lines = [
            markup.content("[bold]$key[/]", key=str(change["key"])),
            textual.content.Content(),
            textual.content.Content("Type: Code fingerprint"),
            markup.content(f"Status: {self._format_status(change['change_type'])}"),
            textual.content.Content(),
        ]
        self._append_hash_detail(
            lines, change["old_hash"], change["new_hash"], change["change_type"]
        )
        return textual.content.Content("\n").join(lines)

    def _render_dep_detail(self, path: str) -> textual.content.Content:
        """Render detail for a dependency change."""
        change = self._find_dep_change(path)

        if not change:
            return markup.content("[bold]$path[/]\n\n[dim]No changes[/]", path=path)

        lines = [
            markup.content("[bold]$path[/]", path=path),
            textual.content.Content(),
            textual.content.Content("Type: Dependency"),
            markup.content(f"Status: {self._format_status(change['change_type'])}"),
            textual.content.Content(),
        ]
        self._append_hash_detail(
            lines, change["old_hash"], change["new_hash"], change["change_type"]
        )
        return textual.content.Content("\n").join(lines)

    def _render_param_detail(self, key: str) -> textual.content.Content:
        """Render detail for a parameter change."""
        change = self._find_param_change(key)

        if not change:
            return markup.content("[bold]$key[/]\n\n[dim]No changes[/]", key=key)

        lines = [
            markup.content("[bold]$key[/]", key=str(change["key"])),
            textual.content.Content(),
            textual.content.Content("Type: Parameter"),
            markup.content(f"Status: {self._format_status(change['change_type'])}"),
            textual.content.Content(),
        ]

        old_val = change["old_value"]
        new_val = change["new_value"]
        old_display = repr(old_val) if old_val is not None else "(none)"
        new_display = repr(new_val) if new_val is not None else "(none)"

        if self._detail_expanded:
            # Show full values in expanded view
            lines.extend(
                [
                    markup.content("Old value: $value", value=old_display),
                    markup.content("New value: $value", value=new_display),
                ]
            )
            # Add delta for numeric values
            if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
                delta = new_val - old_val
                if old_val != 0:
                    pct = delta / old_val * 100
                elif new_val != 0:
                    pct = float("inf")  # Any change from zero is infinite %
                else:
                    pct = 0.0  # 0 -> 0 is no change
                sign = "+" if delta >= 0 else ""
                lines.append(textual.content.Content(f"Delta: {sign}{delta} ({sign}{pct:.1f}%)"))
        else:
            lines.append(markup.content("$old -> $new", old=old_display, new=new_display))

        if not self._detail_expanded:
            lines.extend([textual.content.Content(), markup.content("[dim]\\[Enter] Expand[/]")])

        return textual.content.Content("\n").join(lines)

    @override
    def _is_changed(self, item_id: str) -> bool:
        """Check if an item has changes."""
        item_type, item_key = item_id.split(":", 1)
        match item_type:
            case "code":
                # CodeChange.change_type is always set (not optional)
                return self._find_code_change(item_key) is not None
            case "dep":
                # DepChange only exists for changed deps; unchanged deps have no entry
                return self._find_dep_change(item_key) is not None
            case "param":
                # ParamChange.change_type is always set (not optional)
                return self._find_param_change(item_key) is not None
            case _:
                return False

    def _find_code_change(self, key: str) -> CodeChange | None:
        """Find a code change by key."""
        return self._code_by_key.get(key)

    def _find_dep_change(self, path: str) -> DepChange | None:
        """Find a dependency change by path."""
        return self._dep_by_path.get(path)

    def _find_param_change(self, key: str) -> ParamChange | None:
        """Find a parameter change by key."""
        return self._param_by_key.get(key)

    @override
    def _render_empty_state(self) -> str:
        if self._stage_name is None:
            return "[dim]No stage selected[/]"
        if self._explanation is None:
            return "[dim]No data available[/]"
        return "[dim]No inputs[/]"

    def set_from_snapshot(self, snapshot: StageExplanation) -> None:
        """Display pre-captured snapshot — the ONLY way to populate the panel."""
        self._reset_selection_state()
        self._explanation = snapshot
        self._stage_name = snapshot["stage_name"]
        self._code_by_key = {c["key"]: c for c in snapshot["code_changes"]}
        self._dep_by_path = {types.identity_key(d["identity"]): d for d in snapshot["dep_changes"]}
        self._param_by_key = {p["key"]: p for p in snapshot["param_changes"]}
        self._update_display()


class OutputDiffPanel(_SelectableExpandablePanel):
    """Panel showing output changes for a stage (outs, metrics, plots).

    Pure renderer — receives all data via set_from_snapshot(). Does not
    access lock files, cache, or registry directly.
    """

    _stage_name: str | None
    _stage_status: StageStatus | None
    # Dict-based storage for O(1) lookup by path
    _output_by_path: dict[str, OutputChange]

    def __init__(
        self,
        *,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(
            id=id, classes="diff-panel" if classes is None else f"diff-panel {classes}"
        )
        self._stage_status = None
        self._output_by_path = dict[str, OutputChange]()

    @override
    def set_stage(  # pragma: no cover
        self, stage_name: str | None, *, status: StageStatus | None = None
    ) -> None:
        """Update the displayed stage (resets state, no data loading)."""
        self._reset_selection_state()
        self._stage_status = status
        self._output_by_path.clear()
        self._stage_name = stage_name
        self._update_display()

    @override
    def _build_items(self) -> list[str]:  # pragma: no cover
        """Build item IDs from outputs, metrics, and plots."""
        items = list[str]()

        for path, change in self._output_by_path.items():
            output_type = change["output_type"]
            items.append(f"{output_type}:{path}")

        return items

    @override
    def _render_item_row(self, item_id: str, is_selected: bool) -> textual.content.Content:
        """Render a single item row."""
        prefix = "[reverse]" if is_selected else ""
        suffix = "[/]" if is_selected else ""

        _, item_path = item_id.split(":", 1)
        change = self._find_output_change(item_path)

        if not change:
            # Paths from RPC events are already relative
            return markup.content(
                f"{prefix}{_INDICATOR_UNCHANGED} $key (unknown){suffix}",
                key=item_path.ljust(25),
            )

        indicator = _get_indicator(change["change_type"])
        hash_display = _format_hash_change(
            change["old_hash"], change["new_hash"], change["change_type"]
        )

        key = types.identity_key(change["identity"])
        return markup.content(f"{prefix}{indicator} $key {hash_display}{suffix}", key=key.ljust(25))

    @override
    def _render_detail_content(self, item_id: str) -> textual.content.Content:
        """Render detail content for the selected item."""
        _, item_path = item_id.split(":", 1)
        change = self._find_output_change(item_path)

        if not change:
            return markup.content("[dim]No changes[/]")

        # item_type is always one of OutputType values from _build_items
        item_type: OutputType = change["output_type"]
        type_label = self._get_type_label(item_type)

        lines = [
            markup.content("[bold]$key[/]", key=types.identity_key(change["identity"])),
            textual.content.Content(),
            textual.content.Content(f"Type: {type_label}"),
            markup.content(f"Status: {self._format_status(change['change_type'])}"),
            textual.content.Content(),
        ]

        self._append_hash_detail(
            lines, change["old_hash"], change["new_hash"], change["change_type"]
        )

        # TODO: data-level diff via RPC (PivotClient.diff_output)
        if self._detail_expanded and change["change_type"] is not None:
            lines.append(textual.content.Content())
            lines.append(markup.content("[dim]Data-level diff available via `pivot diff`[/]"))

        return textual.content.Content("\n").join(lines)

    @override
    def _is_changed(self, item_id: str) -> bool:
        """Check if an item has changes."""
        _, item_path = item_id.split(":", 1)
        change = self._find_output_change(item_path)
        return change is not None and change["change_type"] is not None

    def _find_output_change(self, path: str) -> OutputChange | None:
        """Find an output change by path."""
        return self._output_by_path.get(path)

    def _get_type_label(self, item_type: OutputType) -> str:
        """Get human-readable label for output type."""
        match item_type:
            case "out":
                return "Output"
            case "metric":
                return "Metric"
            case "plot":
                return "Plot"
            case _ as unreachable:  # pyright: ignore[reportUnnecessaryComparison]
                assert_never(unreachable)

    def _format_metric_value(self, value: MetricValue) -> str:
        """Format a metric value for display."""
        if value is None:
            return "(none)"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    def _format_metric_delta(self, old: MetricValue, new: MetricValue) -> str:
        """Format the delta between metric values."""
        if old is None or new is None:
            return ""
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            delta = new - old
            sign = "+" if delta >= 0 else ""
            if isinstance(delta, float):
                return f"[dim]({sign}{delta:.4f})[/]"
            return f"[dim]({sign}{delta})[/]"
        return ""

    @override
    def _render_empty_state(self) -> str:
        if self._stage_name is None:
            return "[dim]No stage selected[/]"
        # Show "running" message only if stage is actually in progress
        if self._stage_status == StageStatus.IN_PROGRESS:
            return "[dim]Stage running - output will appear when complete[/]"
        return "[dim]No outputs[/]"

    def set_from_snapshot(
        self, stage_name: str, changes: list[OutputChange], *, status: StageStatus | None = None
    ) -> None:
        """Display pre-captured snapshot — the ONLY way to populate the panel."""
        self._reset_selection_state()
        self._stage_name = stage_name
        self._stage_status = status
        self._output_by_path.clear()
        self._output_by_path.update({types.identity_key(c["identity"]): c for c in changes})
        self._update_display()
