from __future__ import annotations

import textual.content

from pivot import display


def content(template: str, /, **values: str) -> textual.content.Content:
    r"""Textual ``Content`` of Pivot's own markup, each value shown as plain text.

    ``template`` is only Pivot's own Textual markup. It holds no ``$`` except the ``$name``
    placeholders of ``values``, and writes ``${name}`` where a letter, a digit or ``_`` follows
    the name. Textual puts each value in after it parses the template, so no character of a value
    is read as markup; its control characters show as ``\xNN`` or ``\uNNNN`` text.
    No value is named ``markup``, the first parameter of ``Content.from_markup``.
    """
    return textual.content.Content.from_markup(
        template, **{name: display.escape_control(value) for name, value in values.items()}
    )
