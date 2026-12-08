"""Helpers for literal terminal text, URL redaction, and strict JSON.

A control character is one matched by ``CONTROL_CHARACTER``.
Pass URLs printed in text output through ``redact_url_credentials``, and refused remote URLs
through ``redact_remote_url``. For values read from files (``.pvt``, lock, config or remote
listings), use ``escape_control`` for plain text, ``rich_text`` for styled Rich text, or
``pivot_tui.markup.content`` for Textual templates. Pass whole CLI log lines and error messages
through ``safe_message``. Encode CLI JSON documents, JSONL lines and RPC messages with ``to_json``.
``escape_markup`` keeps its output for older pivot-tui releases.
"""

from __future__ import annotations

import collections.abc
import json
import math
import re
from typing import TYPE_CHECKING, cast

import ruamel.yaml.comments

if TYPE_CHECKING:
    import rich.text

# A scheme and "://", then the authority up to its last "@": the user-info. The authority ends
# at the first "/" or space, so an "@" in a path, or further along a message, is not user-info.
# A "?" or "#" does not end it, as git reads a URL ("@ past the first slash does not count",
# git's transport.c, transport_anonymize_url): a password holding a raw "?" or "#" is hidden
# whole, and an "@" in a query or fragment before any "/" hides the text up to it, more than
# needed but never less. Every other character, a control character included, stays inside the
# authority, so a carriage return in a credential cannot end it early and leave the rest of the
# secret shown. Text without URL user-info comes back unchanged.
#
# A scheme is a letter, then letters, digits, "+", "." and "-": without the lookbehind, a search
# tries a scheme at each letter of a run of those characters, and each try reads to the end of
# the run, so the time grows with the square of the run's length. "://" can stand only at the
# end of a run, so the run's first letter is the only start that can match. The lookbehind
# tries a scheme only where a run starts, and the first group keeps the run's leading digits,
# "+", "." and "-", which cannot start a scheme.
_URL_USER_INFO = re.compile(r"(?<![A-Za-z0-9+.\-])([0-9+.\-]*)([A-Za-z][A-Za-z0-9+.\-]*://)[^/ ]*@")

# The control characters: the C0 controls, DEL and the C1 controls (Unicode category Cc), which
# move the cursor or restyle a terminal, and the 11 characters that reorder or break a line of
# text: the bidirectional embedding, override and isolate controls (U+202A to U+202E, U+2066 to
# U+2069), which reverse or reorder what follows them on the line, and the line and paragraph
# separators (U+2028, U+2029), which some terminals and editors show as a line break. The marks
# U+200E, U+200F and U+061C, the joiner U+200D and the soft hyphen U+00AD are left as written:
# ordinary text uses them (Hebrew and Arabic text, emoji), and an escape would change it.
CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]")

_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*")


def redact_url_credentials(text: str) -> str:
    """Replace the user-info of every URL in ``text`` with ``***``.

    ``https://user:token@host/repo`` becomes ``https://***@host/repo``, and so do the user-only
    and password-only forms. ``text`` may be one URL or a message that holds URLs. An scp-like
    ``git@host:repo`` is not a URL and is left as is: it has no password field, and its user is
    the SSH login, not a secret.
    """
    return _URL_USER_INFO.sub(r"\1\2***@", text)


def redact_remote_url(url: str) -> str:
    """Show a refused remote URL as ``<scheme>://***``: no text after its scheme shows.

    The bucket, the prefix and any user-info can each hold part of a password, so none shows,
    whatever they hold. When the text before the first ``://`` is not a scheme, or there is no
    ``://``, the URL shows as ``***``. This is an output helper for a URL already refused: it
    decides no acceptance.
    """
    head, separator, _ = url.partition("://")
    if separator and _SCHEME.fullmatch(head):
        return f"{head}://***"
    return "***"


def remote_name_placeholder(position: int | None) -> str:
    """The text a hidden remote name shows: ``***``, or ``***:<n>`` with its file position."""
    return "***" if position is None else f"***:{position}"


def redact_remote_name(name: str, *, position: int | None = None) -> str:
    """Hide an unsafe remote name, using its file position only for raw inspection."""
    if "@" in name or ":" in name or "/" in name or CONTROL_CHARACTER.search(name):
        return remote_name_placeholder(position)
    return name


def remote_value_kind(value: object) -> str:
    """Describe a refused remote value without showing or parsing its contents."""
    match value:
        case None:
            return "null"
        case bool():
            return "a boolean"
        case int():
            return "an integer"
        case float():
            return "a float"
        case list():
            return "a list"
        case dict():
            return "a mapping"
        case collections.abc.Set():
            return "a set"
        case ruamel.yaml.comments.TaggedScalar():
            return "a tagged value"
        case _:
            return f"a value of type {type(value).__name__}"


def escape_control(text: str, *, keep_newlines: bool = False) -> str:
    r"""Write each control character in ``text`` as visible text.

    A code point below 0x100 is written ``\xNN`` and any other ``\uNNNN`` (``\u202e``). Covers
    every C0 control (tab and newline included, so one value stays on one line), DEL, every C1
    control and the 11 characters that reorder or break a line (``CONTROL_CHARACTER``), so a
    value read from a file cannot move the cursor, restyle the terminal or rearrange its line.
    ``keep_newlines`` keeps each newline, for a whole message whose own line breaks are its
    layout; every other control character, the line and paragraph separators included, is still
    escaped.
    """
    if keep_newlines:
        return CONTROL_CHARACTER.sub(_escape_but_newline, text)
    return CONTROL_CHARACTER.sub(_escape, text)


def _escape(match: re.Match[str]) -> str:
    code = ord(match.group())
    return f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}"


def _escape_but_newline(match: re.Match[str]) -> str:
    return "\n" if match.group() == "\n" else _escape(match)


def safe_message(text: str) -> str:
    """``text``, a whole log line or error message, made safe to print to a terminal.

    Escapes every control character except the message's newlines, then hides URL credentials.
    """
    return redact_url_credentials(escape_control(text, keep_newlines=True))


def escape_markup(text: str) -> str:
    """Escape controls and Rich markup for older pivot-tui releases.

    For literal styled values, use ``rich_text`` with Rich and ``pivot_tui.markup.content``
    with Textual templates. Use plain text where markup is disabled.
    This escape keeps its output for older pivot-tui releases that still call it.

    Importing ``rich_patterns`` installs its linear patterns in Rich. It stays lazy because
    every worker imports this module without needing Rich.
    """
    from pivot import rich_patterns

    return rich_patterns.escape(escape_control(text))


def rich_text(text: str, style: str = "") -> rich.text.Text:
    """Escape controls and build styled Rich text without parsing markup or emoji codes.

    Rich strips only five C0 codes (BEL, BS, VT, FF, CR) from text, not ESC, DEL, C1 or line-layout
    controls. Escape controls before building the text so those codes cannot reach the terminal.
    """
    from pivot import rich_patterns

    return rich_patterns.literal_text(escape_control(text), style)


def to_json(
    value: object,
    *,
    indent: int | None = None,
    default: collections.abc.Callable[[object], object] | None = None,
    sort_keys: bool = False,
) -> str:
    """Encode ``value`` as one RFC 8259 JSON text.

    A non-finite float is written as the string ``"Infinity"``, ``"-Infinity"`` or ``"NaN"``:
    the names Python's ``json`` writes bare, quoted so that strict parsers (jq, Go,
    ``JSON.parse``) accept the text. ``default`` converts other objects as ``json.dumps`` does,
    and its results get the same treatment. ``sort_keys`` orders each object's keys, for a text
    two equal values must share. ``allow_nan=False`` refuses any non-finite float that gets
    past the conversion.
    """
    finite_default = None if default is None else _finite_default(default)
    return json.dumps(
        _finite(value),
        indent=indent,
        default=finite_default,
        sort_keys=sort_keys,
        allow_nan=False,
    )


def _finite_default(
    default: collections.abc.Callable[[object], object],
) -> collections.abc.Callable[[object], object]:
    return lambda obj: _finite(default(obj))


def _finite(value: object) -> object:
    """``value`` with each non-finite float, as a value or a key, replaced by its name."""
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return {
            (_finite(key) if isinstance(key, float) else key): _finite(item)
            for key, item in mapping.items()
        }
    if isinstance(value, (list, tuple)):
        items = cast("list[object] | tuple[object, ...]", value)
        return [_finite(item) for item in items]
    return value
