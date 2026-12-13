from __future__ import annotations

import functools
from typing import TYPE_CHECKING, cast, override

import textual.events
import textual.widget
import textual.widgets

if TYPE_CHECKING:
    from textual.dom import DOMNode


class PivotHeader(textual.widgets.Header):
    """Keep deferred title updates within the title widget's mounted lifetime."""

    @override
    def _on_mount(self, _: textual.events.Mount) -> None:
        # Header's deferred DOM query can run after its title child has been removed.
        _.prevent_default()
        textual.widget.Widget._on_mount(self, _)
        title = self.query_one(textual.widgets.Static)
        update = functools.partial(self._update_title, title)
        for owner in (cast("DOMNode", self.app), self.screen):
            self.watch(owner, "title", update)
            self.watch(owner, "sub_title", update)

    async def _update_title(self, title: textual.widgets.Static) -> None:
        if title.is_attached:
            title.update(self.format_title())
