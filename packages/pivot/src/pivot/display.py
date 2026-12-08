"""Helpers for literal terminal text, URL redaction, and strict JSON.

A control character is one matched by ``CONTROL_CHARACTER``.
Pass URLs printed in text output through ``redact_url_credentials``, and refused remote URLs
through ``redact_remote_url``. For values read from files (``.pvt``, lock, config or remote
listings), use ``escape_control`` for plain text, ``rich_text`` for styled Rich text, or
``pivot_tui.markup.content`` for Textual templates. Pass whole CLI log lines and error messages
through ``terminal_message``, and a value shown on one line of Pivot's own (a reason, a URL)
through ``safe_line``. Encode CLI JSON documents, JSONL lines and RPC messages with ``to_json``.
``safe_message``, which keeps every newline, and ``escape_markup`` keep their output for
``pivot-tui`` and its older releases.

A message Pivot lays out itself (a list of paths, one per line; a ``Tip:`` line) is built with
``compose`` or ``join``. Its text is the message as before, for every reader: exceptions,
records, JSON, pickles. Beside it, it keeps the text a terminal shows, in which each outside
value has its control characters escaped and Pivot's own line breaks stay; ``terminal_message``
shows that view. Any other message is outside text as a whole: its line breaks are escaped too.
"""

from __future__ import annotations

import collections.abc
import json
import math
import re
import string
from typing import TYPE_CHECKING, LiteralString, Self, cast, override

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
    With ``keep_newlines=True``, line feeds (``\n``) stay as line breaks (used by ``pivot-tui``
    notifications and ``safe_message``); plain-CLI messages whose own line breaks are their
    layout use ``compose`` or ``join`` with ``terminal_message`` instead.
    """
    return CONTROL_CHARACTER.sub(_escape_but_newline if keep_newlines else _escape, text)


def _escape(match: re.Match[str]) -> str:
    code = ord(match.group())
    return f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}"


def _escape_but_newline(match: re.Match[str]) -> str:
    return "\n" if match.group() == "\n" else _escape(match)


class _Message(str):
    """A message Pivot laid out: the string is its text, and ``terminal`` is that text as a
    terminal shows it, each outside value escaped and Pivot's own layout kept.

    Everything but ``terminal_message`` (and ``compose``, ``join`` and ``percent_message``, which
    carry the view along) reads the string itself: equality, hashing, ``str()``, JSON, records
    and exception arguments, so a reader sees the text it saw before. ``str()``, a slice, ``+``,
    ``%`` and an f-string give a plain ``str`` of that text, without the view. A pickle (a
    worker's result) carries both.
    """

    terminal: str

    def __new__(cls, text: str, terminal: str) -> Self:
        message = super().__new__(cls, text)
        message.terminal = terminal
        return message

    @override
    def __reduce__(self) -> tuple[type[_Message], tuple[str, str]]:
        return (_Message, (str(self), self.terminal))


def _terminal(text: str) -> str:
    """``text`` as a terminal shows it: a composed message's view, other text escaped whole."""
    return text.terminal if isinstance(text, _Message) else escape_control(text)


_FIELDS = string.Formatter()


def compose(template: LiteralString, /, **fields: object) -> str:
    """``template.format(**fields)``, keeping the text a terminal shows beside it.

    ``template`` is Pivot's own text, so its line breaks, indents and list markers are the
    message's layout and stay as written in both. In the terminal view each field is converted
    and formatted as ``str.format`` does (``!r``, ``!s``, a width, a precision, a number's
    format), then has its control characters escaped; a field that is itself a composed message,
    with no conversion but ``!s`` and no format, shows its own terminal view. A field is named
    (``{path}``); a template with ``{}`` or ``{0}`` raises as ``str.format`` does with no
    positional argument.
    """
    text = list[str]()
    shown = list[str]()
    for literal, name, spec, conversion in _FIELDS.parse(template):
        text.append(literal)
        shown.append(literal)
        if name is None:
            continue
        assert spec is not None
        value = _FIELDS.get_field(name, (), fields)[0]
        if isinstance(value, _Message) and conversion in (None, "s") and not spec:
            text.append(str(value))
            shown.append(value.terminal)
            continue
        formatted = _FIELDS.format_field(_FIELDS.convert_field(value, conversion), spec)
        text.append(formatted)
        shown.append(escape_control(formatted))
    return _Message("".join(text), "".join(shown))


def join(separator: LiteralString, parts: collections.abc.Iterable[str]) -> str:
    """``separator.join(parts)``, keeping the text a terminal shows beside it: ``separator`` is
    Pivot's own text, a composed part shows its terminal view and any other part is escaped."""
    items = list(parts)
    return _Message(separator.join(items), separator.join(_terminal(item) for item in items))


def rewrite_messages(rewrite: collections.abc.Callable[..., str], *messages: str) -> str:
    """Apply the same layout operation independently to raw and terminal message views."""
    return _Message(rewrite(*messages), rewrite(*(_terminal(item) for item in messages)))


def text_of(value: object) -> str:
    """``str(value)``, keeping a composed message: a plain ``str`` or ``_Message`` is itself,
    and an exception whose text is its one such argument (no ``__str__`` of its own) is that
    argument; any other ``str`` subclass runs its own ``__str__``."""
    if type(value) is str:
        return value
    composed = _composed_text(value)
    return str(value) if composed is None else composed


def _composed_text(value: object) -> _Message | None:
    """The composed message ``text_of(value)`` is, read without running any ``__str__``:
    ``value`` itself, or the one argument of an exception with no ``__str__`` of its own; None
    for any other value."""
    if isinstance(value, _Message):
        return value
    if (
        isinstance(value, BaseException)
        and type(value).__str__ is BaseException.__str__
        and len(value.args) == 1
        and isinstance(value.args[0], _Message)
    ):
        return value.args[0]
    return None


# A printf conversion of ``str % args``: an optional mapping key, the flags, width, precision and
# length modifier, and the conversion type
_PERCENT = re.compile(
    r"%(?:\((?P<key>[^)]*)\))?"
    + r"(?P<spec>[#0\- +]*(?:\*|\d+)?(?:\.(?:\*|\d*))?[hlL]?(?P<kind>[diouxXeEfFgGcrsa%]))"
)


def percent_message(template: str, args: object) -> str:
    """``template % args``, as a log record formats its message, keeping the text a terminal
    shows beside it.

    Each value is converted as ``%`` converts it, so ``%r`` keeps its quoting, ``%.3s`` cuts the
    raw text and a number keeps its format, and then has its control characters escaped; under
    a bare ``%s``, a composed value, or an exception whose text is one (``text_of``), shows its
    own terminal view. The template's own text is Pivot's layout when it is a composed message,
    and outside text, escaped, otherwise. An argument the template does not fit raises as ``%``
    raises.
    """
    text = template % args
    positional = cast("tuple[object, ...]", args) if isinstance(args, tuple) else (args,)
    values_to_check = (
        cast("collections.abc.Mapping[object, object]", args).values()
        if isinstance(args, collections.abc.Mapping)
        else positional
    )
    if not isinstance(template, _Message) and all(
        _composed_text(value) is None for value in values_to_check
    ):
        return _Message(text, escape_control(text))
    composed = isinstance(template, _Message)
    source = template.terminal if isinstance(template, _Message) else template
    index = 0
    shown = list[str]()
    position = 0
    for match in _PERCENT.finditer(source):
        literal = source[position : match.start()]
        shown.append(literal if composed else escape_control(literal))
        position = match.end()
        spec = "%" + match["spec"]
        if match["kind"] == "%":
            shown.append("%")
            continue
        if match["key"] is not None:
            values: tuple[object, ...] = (
                cast("collections.abc.Mapping[str, object]", args)[match["key"]],
            )
        else:
            count = 1 + match["spec"].count("*")
            values = cast("tuple[object, ...]", positional)[index : index + count]
            index += count
        if spec == "%s":
            value = text_of(values[0])
            shown.append(value.terminal if isinstance(value, _Message) else escape_control(value))
        else:
            shown.append(escape_control(spec % values))
    tail = source[position:]
    shown.append(tail if composed else escape_control(tail))
    return _Message(text, "".join(shown))


def terminal_message(text: str) -> str:
    """``text``, a whole log line or error message, made safe to print to a terminal.

    A composed message (``compose``, ``join``) shows its terminal view, with Pivot's own line
    breaks. Any other text is outside text as a whole: every control character in it is
    escaped, its line breaks included. Then URL credentials are hidden. The result is composed
    itself, as the text it shows, so passing it through again changes nothing.
    """
    shown = redact_url_credentials(_terminal(text))
    return _Message(shown, shown)


def safe_line(text: str) -> str:
    """``text``, a value shown on one line of Pivot's own (a reason, a URL, an error), made safe
    to print to a terminal: every control character escaped, line breaks included, even in a
    composed message, then URL credentials hidden."""
    return redact_url_credentials(escape_control(text))


def safe_message(text: str) -> str:
    """``text`` with every control character but its newlines escaped, then URL credentials
    hidden: the escape ``pivot-tui`` and its older releases show a whole message with. The plain
    CLI uses ``terminal_message``, which keeps only a composed message's own line breaks."""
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
