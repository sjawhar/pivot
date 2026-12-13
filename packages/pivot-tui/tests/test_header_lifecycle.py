from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import cast, final, override

import pytest
import textual.app
import textual.content
import textual.css.query
import textual.events
import textual.screen
import textual.style
import textual.widgets

import markup_rows
from pivot_tui import run as run_tui
from pivot_tui.widgets import header as header_widget


class _TitleApp(run_tui.PivotApp):
    initial_screen_title: str | None
    initial_screen_sub_title: str | None

    def __init__(self, screen_title: str | None, screen_sub_title: str | None) -> None:
        super().__init__()
        self.initial_screen_title = screen_title
        self.initial_screen_sub_title = screen_sub_title

    @override
    def get_default_screen(self) -> textual.screen.Screen[None]:
        screen = super().get_default_screen()
        screen.title = self.initial_screen_title
        screen.sub_title = self.initial_screen_sub_title
        return screen


def _helper_drawn_title(app: run_tui.PivotApp) -> list[tuple[str, textual.style.Style]]:
    drawn = app.query_one("HeaderTitle", textual.widgets.Static).visual
    assert isinstance(drawn, textual.content.Content), f"the Header draws {drawn!r}"
    return markup_rows.merged(drawn.render(end=""))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "source",
        "attribute",
        "app_sub_title",
        "screen_title",
        "screen_sub_title",
        "later_values",
        "expected",
    ),
    [
        pytest.param(
            "app",
            "title",
            "",
            None,
            None,
            ("B",),
            (
                [("A", textual.style.Style.null())],
                [("B", textual.style.Style.null())],
            ),
            id="T1",
        ),
        pytest.param(
            "app",
            "sub_title",
            "s1",
            None,
            None,
            ("s2",),
            (
                [
                    ("A", textual.style.Style.null()),
                    (" — s1", textual.style.Style(dim=True)),
                ],
                [
                    ("A", textual.style.Style.null()),
                    (" — s2", textual.style.Style(dim=True)),
                ],
            ),
            id="T2",
        ),
        pytest.param(
            "screen",
            "title",
            "",
            "T1",
            None,
            ("T2", "", None),
            (
                [("T1", textual.style.Style.null())],
                [("T2", textual.style.Style.null())],
                list[tuple[str, textual.style.Style]](),
                [("A", textual.style.Style.null())],
            ),
            id="T3",
        ),
        pytest.param(
            "screen",
            "sub_title",
            "app-sub",
            None,
            "S1",
            ("S2", "", None),
            (
                [
                    ("A", textual.style.Style.null()),
                    (" — S1", textual.style.Style(dim=True)),
                ],
                [
                    ("A", textual.style.Style.null()),
                    (" — S2", textual.style.Style(dim=True)),
                ],
                [("A", textual.style.Style.null())],
                [
                    ("A", textual.style.Style.null()),
                    (" — app-sub", textual.style.Style(dim=True)),
                ],
            ),
            id="T4",
        ),
    ],
)
async def test_header_draws_initial_and_later_titles(
    source: str,
    attribute: str,
    app_sub_title: str,
    screen_title: str | None,
    screen_sub_title: str | None,
    later_values: tuple[str | None, ...],
    expected: tuple[list[tuple[str, textual.style.Style]], ...],
) -> None:
    app = _TitleApp(screen_title, screen_sub_title)
    app.title = "A"
    app.sub_title = app_sub_title
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert _helper_drawn_title(app) == expected[0], "the initial Header rendering"
        for value, wanted in zip(later_values, expected[1:], strict=True):
            setattr(getattr(app, source), attribute, value)
            await pilot.pause()
            assert _helper_drawn_title(app) == wanted, f"{source}.{attribute} became {value!r}"


@final
class _MountHeader(header_widget.PivotHeader):
    mount_transition: tuple[tuple[bool, bool], tuple[bool, bool]] | None = None

    @override
    def _on_mount(self, _: textual.events.Mount) -> None:
        self.styles.overflow_x = "scroll"
        self.styles.overflow_y = "scroll"
        self.show_horizontal_scrollbar = False
        self.show_vertical_scrollbar = False
        before = (self.show_horizontal_scrollbar, self.show_vertical_scrollbar)
        super()._on_mount(_)
        self.mount_transition = (
            before,
            (self.show_horizontal_scrollbar, self.show_vertical_scrollbar),
        )


class _MountApp(textual.app.App[None]):
    header: _MountHeader

    def __init__(self) -> None:
        super().__init__()
        self.header = _MountHeader()

    @override
    def compose(self) -> textual.app.ComposeResult:
        yield self.header


@pytest.mark.asyncio
async def test_header_preserves_widget_mount_initialization() -> None:
    app = _MountApp()
    async with app.run_test(size=(120, 40)):
        assert app.header.mount_transition == ((False, False), (True, True)), (
            "the production Header must perform Widget scrollbar initialization "
            "before its synchronous Mount handler returns"
        )


@pytest.mark.asyncio
async def test_live_header_missing_title_remains_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _TitleApp(None, None)
    async with app.run_test() as pilot:
        await pilot.pause()
        header = app.query_one(textual.widgets.Header)
        title = header.query_one("HeaderTitle", textual.widgets.Static)
        queued = list[Callable[[], Awaitable[None]]]()
        with monkeypatch.context() as scheduling:
            scheduling.setattr(header, "call_next", queued.append)
            app.title = "A live Header must report its missing title"
        assert queued, "The title change did not queue its watcher"
        await title.remove()
        assert app.is_running and header.is_running and header.is_attached

        for callback in queued:
            with pytest.raises(textual.css.query.NoMatches, match="HeaderTitle"):
                await callback()


type _HeaderState = tuple[bool, bool, bool, bool]


@final
class _InitiallyRemovingHeader(header_widget.PivotHeader):
    def __init__(self) -> None:
        super().__init__()
        self.title_child: textual.widgets.Static | None = None
        self.app_task: asyncio.Task[object] | None = None
        self.unmounting = asyncio.Event()
        self.release_unmount = asyncio.Event()
        self.initial_callbacks = list[tuple[bool, _HeaderState]]()

    def state(self) -> _HeaderState:
        assert self.title_child is not None
        app = cast("textual.app.App[object]", self.app)
        return app.is_running, self.is_running, self.is_attached, self.title_child.is_attached

    @override
    async def _update_title(self) -> None:
        if self.unmounting.is_set():
            self.initial_callbacks.append((asyncio.current_task() is self.app_task, self.state()))
        await super()._update_title()

    async def on_unmount(self) -> None:
        self.unmounting.set()
        async with asyncio.timeout(10):
            await self.release_unmount.wait()


@final
class _InitialHeaderRemovalApp(textual.app.App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.header = _InitiallyRemovingHeader()
        self.initial_callbacks_drained = asyncio.Event()
        self.removal_state: _HeaderState | None = None

    @override
    def compose(self) -> textual.app.ComposeResult:
        self.call_next(self._begin_removal)
        yield self.header
        yield textual.widgets.Static("Waiting for initial callbacks", id="status")

    async def _begin_removal(self) -> None:
        self.header.title_child = self.header.query_one("HeaderTitle", textual.widgets.Static)
        self.header.app_task = asyncio.current_task()
        # Release the Unmount barrier before remove() queues its completion wait on this pump.
        self.call_next(self._after_initial_callbacks)
        self.header.remove()
        async with asyncio.timeout(10):
            await self.header.unmounting.wait()
        self.removal_state = self.header.state()
        self.title = "The App title changes while its Header is stopping"

    def _after_initial_callbacks(self) -> None:
        try:
            self.query_one("#status", textual.widgets.Static).update("Initial callbacks completed")
        finally:
            self.header.release_unmount.set()
            self.initial_callbacks_drained.set()


@pytest.mark.asyncio
async def test_initial_title_callbacks_skip_a_stopped_but_attached_header() -> None:
    app = _InitialHeaderRemovalApp()
    app.title = "Initial title"
    try:
        async with app.run_test() as pilot:
            async with asyncio.timeout(10):
                await app.initial_callbacks_drained.wait()
            await pilot.pause()

            stopped_header = (True, False, True, False)
            assert app.removal_state == stopped_header, "The partial-removal window was not reached"
            assert app.header.initial_callbacks == [
                (True, stopped_header),
                (True, stopped_header),
            ], "Both natural initial App-owned title callbacks must run in the witnessed window"
            assert app.header.title_child is not None
            assert str(app.header.title_child.content) == "Initial title"
            assert app.title == "The App title changes while its Header is stopping"
            assert not app.header.is_attached
            assert str(app.query_one("#status", textual.widgets.Static).content) == (
                "Initial callbacks completed"
            )
            assert app.is_running
            app.title = "The App still responds after Header removal"
            await pilot.pause()
            assert app.title == "The App still responds after Header removal"
    finally:
        app.header.release_unmount.set()
