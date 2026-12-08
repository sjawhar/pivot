from __future__ import annotations

import collections
import dataclasses
import functools
import time
from typing import TYPE_CHECKING

import pytest
import textual.app
import textual.containers
import textual.content
import textual.style
import textual.widgets

import markup_rows
import pivot_tui_test_helpers
from pivot.types import (
    ArtifactIdentity,
    ChangeType,
    CodeChange,
    DataDiffResult,
    DepChange,
    OutputChange,
    ParamChange,
    StageExplanation,
    StageStatus,
)
from pivot_tui import diff as data_tui
from pivot_tui import diff_panels
from pivot_tui import run as run_tui
from pivot_tui.screens import history_list
from pivot_tui.types import ExecutionHistoryEntry, StageInfo
from pivot_tui.widgets import panels, stage_list

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Awaitable, Callable

    from textual.pilot import Pilot


type _Runs = list[tuple[str, str]]
type _Show = Callable[[textual.app.App[None], Pilot[None]], Awaitable[textual.widgets.Static]]
type _Expected = Callable[[textual.widgets.Static], _Runs]

_SECONDS = 1.0
_SIZE = (120, 40)
_OLD_HASH = "1111aaaa"
_NEW_HASH = "2222bbbb"
_HASH_CHANGE = "1111aaaa -> 2222bbbb"
_HINT = [("\n\n", ""), ("[Enter] Expand", "dim")]
_TIMESTAMP = 1_700_000_000.0
_STAMP = time.strftime("%H:%M:%S", time.localtime(_TIMESTAMP))
_CLOSE = [row for row in markup_rows.ROWS if "close" in row.places]
_PLAIN = [row for row in markup_rows.ROWS if row.places == markup_rows.EACH]
_VALUES = [row for row in markup_rows.ROWS if "close" in row.places or "end" in row.places]


@dataclasses.dataclass(frozen=True)
class _Case:
    """A mounted widget's feeding call and the runs its visual must draw after that call."""

    show: _Show
    expected: _Expected


@dataclasses.dataclass(frozen=True)
class _Surface:
    build: Callable[[str, str], _Case]
    rows: list[markup_rows.Row]
    whole: bool = True
    limits: tuple[markup_rows.Limit, ...] = ()


def _helper_runs(widget: textual.widgets.Static) -> list[tuple[str, textual.style.Style]]:
    visual = widget.visual
    assert isinstance(visual, textual.content.Content), f"the Static draws {visual!r}"
    return markup_rows.merged(visual.render(end=""))


def _helper_expected(runs: _Runs) -> list[tuple[str, textual.style.Style]]:
    return markup_rows.merged((text, textual.style.Style.parse(style)) for text, style in runs)


def _helper_fixed(runs: _Runs, _widget: textual.widgets.Static) -> _Runs:
    return runs


def _helper_case(show: _Show, runs: _Runs) -> _Case:
    return _Case(show, functools.partial(_helper_fixed, runs))


async def _helper_drawn(
    case: _Case,
) -> tuple[list[tuple[str, textual.style.Style]], list[tuple[str, textual.style.Style]]]:
    """The runs a case's mounted widget draws, and the runs it must draw."""
    app = textual.app.App[None](css_path=run_tui.PivotApp.CSS_PATH)
    async with app.run_test(size=_SIZE) as pilot:
        widget = await case.show(app, pilot)
        await pilot.pause()
        drawn, expected = _helper_runs(widget), _helper_expected(case.expected(widget))
    return drawn, expected


def _helper_snapshot(
    *,
    code: list[CodeChange] | None = None,
    deps: list[DepChange] | None = None,
    params: list[ParamChange] | None = None,
) -> StageExplanation:
    return StageExplanation(
        stage_name="demo/a",
        will_run=True,
        is_forced=False,
        reason="changed",
        code_changes=[] if code is None else code,
        dep_changes=[] if deps is None else deps,
        param_changes=[] if params is None else params,
        upstream_stale=[],
    )


async def _helper_input(
    app: textual.app.App[None],
    pilot: Pilot[None],
    *,
    snapshot: StageExplanation,
    part: str,
    down: int = 0,
    expanded: bool = False,
) -> textual.widgets.Static:
    panel = diff_panels.InputDiffPanel()
    await app.mount(panel)
    await pilot.pause()
    panel.set_from_snapshot(snapshot)
    for _ in range(down):
        panel.select_next()
    if expanded:
        panel.expand_details()
    return panel.query_one(part, textual.widgets.Static)


async def _helper_output(
    app: textual.app.App[None],
    pilot: Pilot[None],
    *,
    text: str,
    part: str,
    old_hash: str = _OLD_HASH,
) -> textual.widgets.Static:
    panel = diff_panels.OutputDiffPanel()
    await app.mount(panel)
    await pilot.pause()
    panel.set_from_snapshot(
        "demo/a",
        [
            OutputChange(
                identity=ArtifactIdentity(text, None),
                old_hash=old_hash,
                new_hash=_NEW_HASH,
                change_type=ChangeType.MODIFIED,
                output_type="out",
            )
        ],
    )
    return panel.query_one(part, textual.widgets.Static)


async def _helper_direct(
    app: textual.app.App[None],
    pilot: Pilot[None],
    *,
    item_id: str,
    selected: bool = True,
    detail: bool = False,
    output: bool = False,
) -> textual.widgets.Static:
    # These fallback branches have no item built by _build_items. Give their result to the same
    # mounted Static that _update_display feeds, rather than asserting a returned markup string.
    panel = diff_panels.OutputDiffPanel() if output else diff_panels.InputDiffPanel()
    await app.mount(panel)
    await pilot.pause()
    if detail:
        widget = panel.query_one("#detail-pane", textual.widgets.Static)
        widget.update(panel._render_detail_content(item_id))
    else:
        widget = panel.query_one("#item-list", textual.widgets.Static)
        widget.update(panel._render_item_row(item_id, selected))
    return widget


async def _helper_summary(
    app: textual.app.App[None], pilot: Pilot[None], *, text: str, reorder: bool
) -> textual.widgets.Static:
    result = DataDiffResult(
        path=text,
        change_type=ChangeType.MODIFIED,
        old_rows=1,
        new_rows=1,
        old_cols=["c"],
        new_cols=["c"],
        schema_changes=[],
        row_changes=[],
        reorder_only=reorder,
        truncated=False,
        summary_only=False,
    )
    panel = data_tui.DiffSummaryPanel(result)
    await app.mount(panel)
    return panel.query_one(textual.widgets.Static)


def _helper_summary_case(text: str, shown: str, *, reorder: bool = False) -> _Case:
    runs = (
        [
            (shown, "bold blue"),
            (" - REORDER ONLY\n", ""),
            ("Same content, different row order", "dim"),
        ]
        if reorder
        else [(shown, "bold")]
    )
    return _helper_case(
        functools.partial(_helper_summary, text=text, reorder=reorder),
        [*runs, ("\nRows: 1 -> 1 (0)\nColumns: 1 -> 1", "")],
    )


def _helper_pad(text: str, shown: str) -> str:
    # Padding precedes escaping controls; the caller pads the key, not its visible escape text.
    return shown + " " * max(0, 25 - len(text))


def _helper_item(
    key: str, value: str, *, mark: str = "~", color: str = "yellow", selected: bool = True
) -> _Runs:
    style = "reverse" if selected else ""
    return [(f"[{mark}]", f"{style} {color}".strip()), (f" {key} {value}", style)]


def _helper_changed_input(text: str, kind: str) -> StageExplanation:
    snapshot = _helper_snapshot()
    if kind == "code":
        snapshot["code_changes"] = [
            CodeChange(
                key=text,
                old_hash=_OLD_HASH,
                new_hash=_NEW_HASH,
                change_type=ChangeType.MODIFIED,
            )
        ]
    elif kind == "dep":
        snapshot["dep_changes"] = [
            DepChange(
                identity=ArtifactIdentity(text, None),
                old_hash=_OLD_HASH,
                new_hash=_NEW_HASH,
                change_type=ChangeType.MODIFIED,
            )
        ]
    else:
        snapshot["param_changes"] = [
            ParamChange(key=text, old_value="o", new_value="n", change_type=ChangeType.MODIFIED)
        ]
    return snapshot


def _helper_key_case(text: str, shown: str, *, kind: str) -> _Case:
    key = _helper_pad(text, shown)
    if kind == "out":
        show = functools.partial(_helper_output, text=text, part="#item-list")
    else:
        show = functools.partial(
            _helper_input, snapshot=_helper_changed_input(text, kind), part="#item-list"
        )
    value = "'o' -> 'n'" if kind == "param" else _HASH_CHANGE
    return _helper_case(show, _helper_item(key, value))


def _helper_fallback_case(text: str, shown: str, *, kind: str) -> _Case:
    return _helper_case(
        functools.partial(_helper_direct, item_id=f"{kind}:{text}", output=kind == "out"),
        _helper_item(
            _helper_pad(text, shown),
            "(unchanged)" if kind == "dep" else "(unknown)",
            mark=" ",
            color="dim",
        ),
    )


def _helper_unknown_case(text: str, shown: str, *, selected: bool) -> _Case:
    return _helper_case(
        functools.partial(_helper_direct, item_id=f"other:{text}", selected=selected),
        [(f"other:{shown}", "reverse" if selected else "")],
    )


def _helper_param_rows(text: str, shown: str) -> _Case:
    # The same value fills the added new value, removed old value, and both modified variables.
    # The selected row closes reverse after it; another row has a newline after it; the last ends.
    params = [
        ParamChange(
            key="selected", old_value=text, new_value=text, change_type=ChangeType.MODIFIED
        ),
        ParamChange(key="added", old_value=None, new_value=text, change_type=ChangeType.ADDED),
        ParamChange(key="removed", old_value=text, new_value=None, change_type=ChangeType.REMOVED),
        ParamChange(key="other", old_value=text, new_value=text, change_type=ChangeType.MODIFIED),
        ParamChange(key="last", old_value=text, new_value=text, change_type=ChangeType.MODIFIED),
    ]
    value = repr(text)
    runs = _helper_item("selected".ljust(25), f"{value} -> {value}")
    for key, val, mark, color in [
        ("added", f"{markup_rows.NONE_SHOWN} -> {value}", "+", "green"),
        ("removed", f"{value} -> {markup_rows.DELETED_SHOWN}", "-", "red"),
        ("other", f"{value} -> {value}", "~", "yellow"),
        ("last", f"{value} -> {value}", "~", "yellow"),
    ]:
        runs.extend(
            [("\n", ""), *_helper_item(key.ljust(25), val, mark=mark, color=color, selected=False)]
        )
    return _helper_case(
        functools.partial(
            _helper_input, snapshot=_helper_snapshot(params=params), part="#item-list"
        ),
        runs,
    )


def _helper_detail(
    key: str,
    kind: str,
    value: str,
    *,
    expanded: bool = False,
    status: str = "Modified",
    color: str = "yellow",
) -> _Runs:
    return [
        (key, "bold"),
        (f"\n\nType: {kind}\nStatus: ", ""),
        (status, color),
        (f"\n\n{value}", ""),
        *([] if expanded else _HINT),
    ]


def _helper_detail_key(text: str, shown: str, *, kind: str) -> _Case:
    if kind == "out":
        show = functools.partial(_helper_output, text=text, part="#detail-pane")
        label, value = "Output", _HASH_CHANGE
    else:
        show = functools.partial(
            _helper_input, snapshot=_helper_changed_input(text, kind), part="#detail-pane"
        )
        label = {"code": "Code fingerprint", "dep": "Dependency", "param": "Parameter"}[kind]
        value = "'o' -> 'n'" if kind == "param" else _HASH_CHANGE
    return _helper_case(show, _helper_detail(shown, label, value))


def _helper_unchanged(text: str, shown: str, *, kind: str) -> _Case:
    return _helper_case(
        functools.partial(_helper_direct, item_id=f"{kind}:{text}", detail=True),
        [(shown, "bold"), ("\n\n", ""), ("No changes", "dim")],
    )


def _helper_param_detail(text: str, shown: str, *, expanded: bool) -> _Case:
    param = ParamChange(key="p", old_value=text, new_value=text, change_type=ChangeType.MODIFIED)
    value = repr(text)
    words = f"Old value: {value}\nNew value: {value}" if expanded else f"{value} -> {value}"
    return _helper_case(
        functools.partial(
            _helper_input,
            snapshot=_helper_snapshot(params=[param]),
            part="#detail-pane",
            expanded=expanded,
        ),
        _helper_detail("p", "Parameter", words, expanded=expanded),
    )


def _helper_hash(text: str | None, shown: str) -> _Case:
    change = CodeChange(key="hash", old_hash=text, new_hash=text, change_type=ChangeType.MODIFIED)
    value = shown or markup_rows.NONE_SHOWN
    return _helper_case(
        functools.partial(
            _helper_input,
            snapshot=_helper_snapshot(code=[change]),
            part="#detail-pane",
            expanded=True,
        ),
        _helper_detail(
            "hash", "Code fingerprint", f"Old hash: {value}\nNew hash: {value}", expanded=True
        ),
    )


def _helper_absent(*, added: bool, expanded: bool) -> _Case:
    old, new = (None, "v") if added else ("v", None)
    change_type = ChangeType.ADDED if added else ChangeType.REMOVED
    param = ParamChange(key="p", old_value=old, new_value=new, change_type=change_type)
    a, b = (markup_rows.NONE_SHOWN, "'v'") if added else ("'v'", markup_rows.NONE_SHOWN)
    value = f"Old value: {a}\nNew value: {b}" if expanded else f"{a} -> {b}"
    return _helper_case(
        functools.partial(
            _helper_input,
            snapshot=_helper_snapshot(params=[param]),
            part="#detail-pane",
            expanded=expanded,
        ),
        _helper_detail(
            "p",
            "Parameter",
            value,
            expanded=expanded,
            status="Added" if added else "Removed",
            color="green" if added else "red",
        ),
    )


def _helper_entry(reason: str) -> ExecutionHistoryEntry:
    return ExecutionHistoryEntry(
        run_id="run-1",
        stage_name="demo/a",
        timestamp=_TIMESTAMP,
        duration=1.0,
        status=StageStatus.RAN,
        reason=reason,
        logs=[],
        input_snapshot=None,
        output_snapshot=None,
    )


async def _helper_history(
    app: textual.app.App[None],
    pilot: Pilot[None],
    *,
    name: str,
    reasons: list[str],
    current: int | None,
    down: int,
    part: str,
) -> textual.widgets.Static:
    screen = history_list.HistoryListScreen(
        name, collections.deque(map(_helper_entry, reasons)), current
    )
    await app.push_screen(screen)
    for _ in range(down):
        screen.action_select_next()
    return screen.query_one(part, textual.widgets.Static)


def _helper_history_line(
    number: int, reason: str, *, selected: bool = False, current: bool = False
) -> _Runs:
    style = "reverse" if selected else ""
    mark = "▸" if selected else " "
    return [
        (f"{mark}{number:3} │ {_STAMP} │    1.0s │ ", style),
        ("✓ ran", f"{style} green".strip()),
        (f"   │ {reason}", style),
        *(([(" ", ""), ("◂", "dim")]) if current and not selected else []),
    ]


def _helper_history_case(text: str, shown: str, *, position: str) -> _Case:
    target, current, down = {
        "selected": (0, 0, 0),
        "current": (0, 0, 1),
        "other": (1, 0, 0),
        "last": (2, 0, 0),
    }[position]
    reasons = ["r", "r", "r"]
    reasons[target] = text
    expected_reasons = ["r", "r", "r"]
    # The long backslash row cuts to 20; the limit rows already hold their cut text.
    expected_reasons[target] = shown[:20]
    runs = [
        ("  #  │ Time     │ Duration │ Status  │ Reason", "dim"),
        ("\n", ""),
        ("─────┼──────────┼──────────┼─────────┼────────────────────", "dim"),
    ]
    for idx, reason in enumerate(expected_reasons):
        runs.extend(
            [
                ("\n", ""),
                *_helper_history_line(
                    idx + 1, reason, selected=idx == current + down, current=idx == current
                ),
            ]
        )
    return _helper_case(
        functools.partial(
            _helper_history,
            name="demo/a",
            reasons=reasons,
            current=current,
            down=down,
            part="#history-table",
        ),
        runs,
    )


def _helper_history_title(text: str, shown: str) -> _Case:
    return _helper_case(
        functools.partial(
            _helper_history, name=text, reasons=[], current=None, down=0, part="#history-title"
        ),
        [(f"History: {shown}", "bold")],
    )


async def _helper_header(
    app: textual.app.App[None], pilot: Pilot[None], *, name: str
) -> textual.widgets.Static:
    panel = panels.TabbedDetailPanel(id="detail-panel")
    await app.mount(panel)
    await pilot.pause()
    panel.set_stage(StageInfo(name, 1, 1))
    return panel.query_one("#detail-header", textual.widgets.Static)


def _helper_header_runs(shown: str, widget: textual.widgets.Static) -> _Runs:
    gap = max(1, widget.size.width - len(shown) - len("  Latest ● LIVE") - len("PENDING") - 1)
    return [
        (shown, "bold"),
        ("  Latest ", ""),
        ("● LIVE", "green"),
        (" " * gap, ""),
        ("PENDING", "dim"),
    ]


def _helper_header_case(text: str, shown: str) -> _Case:
    return _Case(
        functools.partial(_helper_header, name=text), functools.partial(_helper_header_runs, shown)
    )


async def _helper_group(
    app: textual.app.App[None], pilot: Pilot[None], *, name: str
) -> textual.widgets.Static:
    header = stage_list.StageGroupHeader(name, ["demo/a", "demo/b"])
    await app.mount(header)
    await pilot.pause()
    header.update_display(is_selected=True)
    return header


def _helper_group_runs(shown: str, widget: textual.widgets.Static) -> _Runs:
    room = max(1, widget.size.width - len(" → v ") - len(" (2)") - 3)
    cut = shown[: room - 1] + "…" if len(shown) > room else shown
    return [(" → v ", ""), (cut, "bold"), (" (2)", "")]


def _helper_group_case(text: str, shown: str) -> _Case:
    return _Case(
        functools.partial(_helper_group, name=text), functools.partial(_helper_group_runs, shown)
    )


async def _helper_stage(
    app: textual.app.App[None], pilot: Pilot[None], *, name: str
) -> textual.widgets.Static:
    panel = stage_list.StageListPanel([StageInfo(name, 1, 1)], id="stage-list")
    await app.mount(panel)
    await pilot.pause()
    row = panel.query_one(stage_list.StageRow)
    row.update_display(is_selected=True)
    return row


def _helper_stage_runs(shown: str, widget: textual.widgets.Static) -> _Runs:
    room = max(1, widget.size.width - len("   1 ") - len("○ ") - 1)
    cut = shown[: room - 1] + "…" if len(shown) > room else shown
    return [(f"   1 {cut.ljust(room)} ", "bold"), ("○ ", "bold dim")]


def _helper_stage_case(text: str, shown: str) -> _Case:
    return _Case(
        functools.partial(_helper_stage, name=text), functools.partial(_helper_stage_runs, shown)
    )


async def _helper_filter(
    app: textual.app.App[None], pilot: Pilot[None], *, text: str
) -> textual.widgets.Static:
    panel = stage_list.StageListPanel([], id="stage-list")
    await app.mount(panel)
    await pilot.pause()
    field = panel.query_one("#stage-filter", textual.widgets.Input)
    panel.on_input_changed(textual.widgets.Input.Changed(field, text))
    return panel.query_one("#stages-header", textual.widgets.Static)


def _helper_filter_case(text: str, shown: str) -> _Case:
    runs = (
        [("Stages (0/0)", "bold"), (" ", ""), (f"/{shown.lower()}", "dim")]
        if text
        else [("Stages (0)", "bold")]
    )
    return _helper_case(functools.partial(_helper_filter, text=text), runs)


_SURFACES = {
    "diff-summary": _Surface(_helper_summary_case, _CLOSE),
    "diff-summary-reorder": _Surface(functools.partial(_helper_summary_case, reorder=True), _CLOSE),
    **{
        name: _Surface(
            functools.partial(_helper_key_case, kind=kind),
            _PLAIN,
            limits=tuple(markup_rows.INPUT_DIFF_KEYS),
        )
        for name, kind in [
            ("input-code-row", "code"),
            ("input-dep-row", "dep"),
            ("input-param-row-key", "param"),
            ("output-row", "out"),
        ]
    },
    "input-param-row": _Surface(_helper_param_rows, _VALUES),
    **{
        f"{name}-fallback": _Surface(
            functools.partial(_helper_fallback_case, kind=kind),
            _PLAIN,
            limits=tuple(markup_rows.INPUT_DIFF_KEYS),
        )
        for name, kind in [
            ("input-code-row", "code"),
            ("input-dep-row", "dep"),
            ("input-param-row", "param"),
            ("output-row", "out"),
        ]
    },
    "input-unknown-row": _Surface(
        functools.partial(_helper_unknown_case, selected=False), markup_rows.AT_THE_END
    ),
    "input-unknown-row-selected": _Surface(
        functools.partial(_helper_unknown_case, selected=True), _CLOSE
    ),
    **{
        name: _Surface(functools.partial(_helper_detail_key, kind=kind), _CLOSE)
        for name, kind in [
            ("input-code-detail", "code"),
            ("input-dep-detail", "dep"),
            ("input-param-detail", "param"),
            ("output-detail", "out"),
        ]
    },
    **{
        f"input-{kind}-detail-unchanged": _Surface(
            functools.partial(_helper_unchanged, kind=kind), _CLOSE
        )
        for kind in ["dep", "param"]
    },
    "input-param-detail-collapsed": _Surface(
        functools.partial(_helper_param_detail, expanded=False), _VALUES
    ),
    "input-param-detail-expanded": _Surface(
        functools.partial(_helper_param_detail, expanded=True), _VALUES
    ),
    "input-hash-detail": _Surface(_helper_hash, markup_rows.ROWS[:2], whole=False),
    "history-title": _Surface(_helper_history_title, markup_rows.TEXTUAL_NAMES, whole=False),
    **{
        f"history-reason-{position}": _Surface(
            functools.partial(_helper_history_case, position=position),
            rows,
            whole=False,
            limits=tuple(markup_rows.HISTORY_REASONS),
        )
        for position, rows in [
            ("selected", _CLOSE),
            ("current", _PLAIN),
            ("other", _PLAIN),
            ("last", markup_rows.AT_THE_END),
        ]
    },
    "detail-header": _Surface(_helper_header_case, markup_rows.TEXTUAL_NAMES, whole=False),
    "group-header": _Surface(_helper_group_case, markup_rows.TEXTUAL_NAMES, whole=False),
    "stage-row": _Surface(_helper_stage_case, markup_rows.TEXTUAL_NAMES, whole=False),
    "stage-filter": _Surface(_helper_filter_case, _CLOSE),
}
_CASES = [
    *(
        pytest.param(surface.build(row.text, row.shown), id=f"{name}-{row.row}")
        for name, surface in _SURFACES.items()
        for row in surface.rows
    ),
    *(
        pytest.param(surface.build(limit.text, limit.shown), id=f"{name}-{limit.case}")
        for name, surface in _SURFACES.items()
        for limit in surface.limits
    ),
    pytest.param(_helper_hash(None, markup_rows.NONE_SHOWN), id="input-hash-detail-24-none"),
    *(
        pytest.param(
            _helper_absent(added=added, expanded=expanded),
            id=f"input-param-detail-24-{'added' if added else 'deleted'}-{'expanded' if expanded else 'collapsed'}",
        )
        for added in [True, False]
        for expanded in [False, True]
    ),
    *(
        pytest.param(build("a[A]b" + "n" * 300, "a[A]b" + "n" * 300), id=f"{name}-14-cut")
        for name, build in [("group-header", _helper_group_case), ("stage-row", _helper_stage_case)]
    ),
]


@pytest.mark.parametrize("case", _CASES)
async def test_each_widget_shows_a_text_as_given(case: _Case) -> None:
    """Each mounted Static draws the text and every style after it, not its markup source."""
    drawn, expected = await _helper_drawn(case)
    assert drawn == expected, "the widget's exact text and styles, including those after the text"


_LONG_TEXTS = {
    "word": "a" * 200_000,
    "spaces": " " * 199_999 + "x",
    "backslashes": markup_rows.BACKSLASHES,
}


async def _helper_measure_widget(
    text: str, _path: pathlib.Path, *, surface: _Surface
) -> tuple[float, object, object]:
    case = surface.build(text, text)
    app = textual.app.App[None](css_path=run_tui.PivotApp.CSS_PATH)
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        with pivot_tui_test_helpers.collector_paused():
            start = time.perf_counter()
            widget = await case.show(app, pilot)
            drawn = _helper_runs(widget)
            seconds = time.perf_counter() - start
        expected = _helper_expected(case.expected(widget))
    return seconds, drawn, expected


async def _helper_measure_title(
    text: str, _path: pathlib.Path, *, title: pivot_tui_test_helpers.WatchTitle
) -> tuple[float, object, object]:
    seconds, drawn = await pivot_tui_test_helpers.watch_title_shown(title.status, text)
    return (
        seconds,
        markup_rows.merged(drawn.render(end="")),
        _helper_expected([(title.mark + text, "")]),
    )


async def _helper_measure_notice(
    text: str, path: pathlib.Path, *, refusal: pivot_tui_test_helpers.Refusal
) -> tuple[float, object, object]:
    seconds, drawn = await pivot_tui_test_helpers.error_notification(path / "p.sock", refusal, text)
    return (
        seconds,
        markup_rows.merged(drawn.render(end="")),
        _helper_expected([(refusal.words + text, "")]),
    )


async def _helper_measure_cells(
    text: str, _path: pathlib.Path, *, kind: str
) -> tuple[float, object, object]:
    _, build = pivot_tui_test_helpers.TABLE_KINDS[kind]
    result, cells = build(markup_rows.Row("long", text, text, markup_rows.EACH))
    app = data_tui.DataDiffApp([])
    async with app.run_test(size=_SIZE) as pilot:
        await pilot.pause()
        with pivot_tui_test_helpers.collector_paused():
            start = time.perf_counter()
            await app.query_one("#main-content", textual.containers.VerticalScroll).mount(
                data_tui.FileDiffScreen(result)
            )
            await pilot.pause()
            drawn = [pivot_tui_test_helpers.drawn_table_cell(app, cell) for cell in cells]
            seconds = time.perf_counter() - start
    return seconds, [actual for actual, _ in drawn], [expected for _, expected in drawn]


_MEASURES = {
    **{
        name: functools.partial(_helper_measure_widget, surface=surface)
        for name, surface in _SURFACES.items()
        if surface.whole
    },
    **{
        f"title-{name}": functools.partial(_helper_measure_title, title=title)
        for name, title in pivot_tui_test_helpers.WATCH_TITLES.items()
    },
    **{
        f"notification-{name}": functools.partial(_helper_measure_notice, refusal=refusal)
        for name, refusal in pivot_tui_test_helpers.REFUSALS.items()
    },
    **{
        f"data-diff-{kind}": functools.partial(_helper_measure_cells, kind=kind)
        for kind in pivot_tui_test_helpers.TABLE_KINDS
    },
}


@pytest.mark.parametrize(
    ("measure", "text"),
    [
        pytest.param(measure, text, id=f"{surface}-{kind}")
        for surface, measure in _MEASURES.items()
        for kind, text in _LONG_TEXTS.items()
    ],
)
async def test_a_long_text_shows_in_under_a_second(
    tmp_path: pathlib.Path,
    measure: Callable[[str, pathlib.Path], Awaitable[tuple[float, object, object]]],
    text: str,
) -> None:
    """The feeding call and the reader's visual show 200,000 characters whole in under a second.

    Static visuals are read before a screen layout: wrapping a long visual into narrow screen
    lines is Textual's work, not the feeding call. The title, toast and table helpers read their
    own rendered content after the posted message, refusal or mounted table has reached them.
    """
    seconds, drawn, expected = await measure(text, tmp_path)
    assert seconds < _SECONDS, f"the surface took {seconds:.2f} s"
    assert drawn == expected, "the long text shows whole, with its styles and the styles after it"


@dataclasses.dataclass(frozen=True)
class _CodeHashes:
    """A code change's two hashes and the text each view of the change must show for them."""

    old: str | None
    new: str | None
    change_type: ChangeType
    # The text a row and a collapsed detail show for both hashes
    compact: str
    # The text an expanded detail shows for each hash
    old_expanded: str
    new_expanded: str


# Each change type's row mark and color, and its detail status in that color
_CHANGE_LOOKS = {
    ChangeType.MODIFIED: ("~", "yellow", "Modified"),
    ChangeType.ADDED: ("+", "green", "Added"),
    ChangeType.REMOVED: ("-", "red", "Removed"),
}
# Each text a lock's code manifest can hold as a hash, the first 8 characters of it that a row and
# a collapsed detail show, and the whole text an expanded detail shows. The cut comes before each
# control character shows as ``\xNN`` text. An empty hash shows nothing compact and NONE_SHOWN
# expanded. A captured constant's hash is its repr, or the JSON form of a tuple, a frozenset or a
# pattern.
_HASH_TEXTS = {
    "hex": ("0123456789abcdef", "01234567", "0123456789abcdef"),
    "empty": ("", "", markup_rows.NONE_SHOWN),
    "tag": ("[bold]x99", "[bold]x9", "[bold]x99"),
    "tag-repr": ("'[bold]x99'", "'[bold]x", "'[bold]x99'"),
    "upper": ("a[A]b", "a[A]b", "a[A]b"),
    "close": ("a[/]b", "a[/]b", "a[/]b"),
    "close-prefix": ("[/]abcdef", "[/]abcde", "[/]abcdef"),
    "close-repr": ("'[/]'", "'[/]'", "'[/]'"),
    "dollars-key": ("$key $v", "$key $v", "$key $v"),
    "dollars-braced": ("${key}", "${key}", "${key}"),
    "dollars-hashes": ("$hashes", "$hashes", "$hashes"),
    "slash-bracket": ("a\\[b", "a\\[b", "a\\[b"),
    # The cut keeps 1, 2 and 3 backslashes of a longer run
    "slash1": ("abcdefg\\\\\\", "abcdefg\\", "abcdefg\\\\\\"),
    "slash2": ("abcdef\\\\\\\\", "abcdef\\\\", "abcdef\\\\\\\\"),
    "slash3": ("abcde\\\\\\\\\\", "abcde\\\\\\", "abcde\\\\\\\\\\"),
    # 7, 8 and 9 characters with a backslash at the end or at the cut
    "cut7": ("123456\\", "123456\\", "123456\\"),
    "cut8": ("1234567\\", "1234567\\", "1234567\\"),
    "cut9": ("1234567\\9", "1234567\\", "1234567\\9"),
    "tab": ("a\tb", "a\\x09b", "a\\x09b"),
    "esc": ("a\x1b[31mb", "a\\x1b[31mb", "a\\x1b[31mb"),
    "cut-control": ("1234567\tZ", "1234567\\x09", "1234567\\x09Z"),
    "long": (markup_rows.BACKSLASHES, "\\" * 8, markup_rows.BACKSLASHES),
    "manifest-json": ('["re.Pattern", "x", 32]', '["re.Pat', '["re.Pattern", "x", 32]'),
}


def _helper_old_hash(text: str, cut: str, whole: str) -> _CodeHashes:
    return _CodeHashes(
        text, _NEW_HASH, ChangeType.MODIFIED, f"{cut} -> {_NEW_HASH}", whole, _NEW_HASH
    )


def _helper_new_hash(text: str, cut: str, whole: str) -> _CodeHashes:
    return _CodeHashes(
        _OLD_HASH, text, ChangeType.MODIFIED, f"{_OLD_HASH} -> {cut}", _OLD_HASH, whole
    )


_CODE_HASHES = {
    **{f"old-{case}": _helper_old_hash(*texts) for case, texts in _HASH_TEXTS.items()},
    **{f"new-{case}": _helper_new_hash(*texts) for case, texts in _HASH_TEXTS.items()},
    # An added code entry has no old hash, and a removed one no new hash
    "old-none": _CodeHashes(
        old=None,
        new=_NEW_HASH,
        change_type=ChangeType.ADDED,
        compact=f"(none)   -> {_NEW_HASH}",
        old_expanded=markup_rows.NONE_SHOWN,
        new_expanded=_NEW_HASH,
    ),
    "new-none": _CodeHashes(
        old=_OLD_HASH,
        new=None,
        change_type=ChangeType.REMOVED,
        compact=f"{_OLD_HASH} -> (deleted)",
        old_expanded=_OLD_HASH,
        new_expanded=markup_rows.NONE_SHOWN,
    ),
    # A lock's rerun mark is a code entry with an empty hash, which the current code does not hold
    "old-empty-removed": _CodeHashes(
        old="",
        new=None,
        change_type=ChangeType.REMOVED,
        compact=" -> (deleted)",
        old_expanded=markup_rows.NONE_SHOWN,
        new_expanded=markup_rows.NONE_SHOWN,
    ),
}


def _helper_code_snapshot(hashes: _CodeHashes) -> StageExplanation:
    change = CodeChange(
        key="hash", old_hash=hashes.old, new_hash=hashes.new, change_type=hashes.change_type
    )
    other = CodeChange(
        key="other", old_hash=_OLD_HASH, new_hash=_NEW_HASH, change_type=ChangeType.MODIFIED
    )
    return _helper_snapshot(code=[change, other])


def _helper_code_rows(hashes: _CodeHashes, *, selected: bool) -> _Case:
    # The hash's row is the first, so it is selected until one move down selects the other row
    mark, color, _ = _CHANGE_LOOKS[hashes.change_type]
    row = _helper_item("hash".ljust(25), hashes.compact, mark=mark, color=color, selected=selected)
    other = _helper_item("other".ljust(25), _HASH_CHANGE, selected=not selected)
    return _helper_case(
        functools.partial(
            _helper_input,
            snapshot=_helper_code_snapshot(hashes),
            part="#item-list",
            down=0 if selected else 1,
        ),
        [*row, ("\n", ""), *other],
    )


def _helper_code_detail(hashes: _CodeHashes, *, expanded: bool) -> _Case:
    _, color, status = _CHANGE_LOOKS[hashes.change_type]
    value = (
        f"Old hash: {hashes.old_expanded}\nNew hash: {hashes.new_expanded}"
        if expanded
        else hashes.compact
    )
    return _helper_case(
        functools.partial(
            _helper_input,
            snapshot=_helper_code_snapshot(hashes),
            part="#detail-pane",
            expanded=expanded,
        ),
        _helper_detail(
            "hash", "Code fingerprint", value, expanded=expanded, status=status, color=color
        ),
    )


_HASH_VIEWS = {
    "selected": functools.partial(_helper_code_rows, selected=True),
    "unselected": functools.partial(_helper_code_rows, selected=False),
    "collapsed": functools.partial(_helper_code_detail, expanded=False),
    "expanded": functools.partial(_helper_code_detail, expanded=True),
}


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(build(hashes), id=f"{view}-{name}")
        for view, build in _HASH_VIEWS.items()
        for name, hashes in _CODE_HASHES.items()
    ],
)
async def test_code_hash_text_is_literal(case: _Case) -> None:
    """Each view draws a code hash as text, no part of it read as markup or as a variable: a row
    and a collapsed detail draw its first 8 characters, an expanded detail all of them."""
    drawn, expected = await _helper_drawn(case)
    assert drawn == expected, "the view's exact text and styles, including those after the hash"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _helper_case(
                functools.partial(
                    _helper_input,
                    snapshot=_helper_snapshot(
                        deps=[
                            DepChange(
                                identity=ArtifactIdentity("in.csv", None),
                                old_hash="[/]abcdef",
                                new_hash=_NEW_HASH,
                                change_type=ChangeType.MODIFIED,
                            )
                        ]
                    ),
                    part="#item-list",
                ),
                _helper_item("in.csv".ljust(25), "[/]abcde -> 2222bbbb"),
            ),
            id="dep-row",
        ),
        pytest.param(
            _helper_case(
                functools.partial(
                    _helper_output, text="out.csv", part="#item-list", old_hash="[/]abcdef"
                ),
                _helper_item("out.csv".ljust(25), "[/]abcde -> 2222bbbb"),
            ),
            id="output-row",
        ),
    ],
)
async def test_dep_and_output_hash_text_is_literal(case: _Case) -> None:
    """A selected dependency or output row draws an old hash that starts with ``[/]`` as text:
    the tag closes nothing, and the whole row keeps its reverse style."""
    drawn, expected = await _helper_drawn(case)
    assert drawn == expected, "the row's exact text, all of it in the row's reverse style"
