from __future__ import annotations

import contextlib
from typing import cast, override

import textual.app
import textual.dom
import textual.events
import textual.widget
import textual.widgets


class PivotHeader(textual.widgets.Header):
    """Render titles while the App and Header pumps run and the Header is attached."""

    @override
    def _on_mount(self, _: textual.events.Mount) -> None:
        # The inherited handler would register callbacks without the lifecycle guards.
        _.prevent_default()
        app = cast("textual.app.App[object]", self.app)
        self.watch(app, "title", self._update_title)
        self.watch(app, "sub_title", self._update_title)
        self.watch(self.screen, "title", self._update_title)
        self.watch(self.screen, "sub_title", self._update_title)
        textual.widget.Widget._on_mount(self, _)

    async def _update_title(self) -> None:
        app = cast("textual.app.App[object]", self.app)
        if not app.is_running or not self.is_running or not self.is_attached:
            return
        with contextlib.suppress(textual.dom.NoScreen):
            self.query_one("HeaderTitle", textual.widgets.Static).update(self.format_title())
