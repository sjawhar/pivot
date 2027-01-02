"""Helpers for literal terminal text, URL redaction, and strict JSON.

A control character is one matched by ``CONTROL_CHARACTER``.
Pass URLs printed in text output through ``redact_url_credentials``, and refused remote URLs
through ``redact_remote_url``. Pass each key of a key path read from a config file, each mapping
key, set member and pair key inside a config value (``config_value_repr``), a config key the
config model refuses as a key (``config_key_repr``), and a dotted key a person typed that Pivot
refuses as unknown through ``redact_config_key``, and a remote name in a key through
``redact_remote_name``. For values read from files (``.pvt``, lock, config or remote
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

import collections
import collections.abc
import contextvars
import enum
import json
import math
import re
import string
from typing import TYPE_CHECKING, LiteralString, Self, cast, override

import ruamel.yaml.comments
import ruamel.yaml.scalarbool

import pivot.exceptions
from pivot import gc_guard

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


def redact_config_key(key: str) -> str:
    """Show a config key that holds ``://`` as its text up to its first ``://``, then ``***``.

    Nothing after the first ``://`` shows, whatever it holds: a URL's user-info can hold a
    password with a space or a ``/``, which no URL grammar can tell from the URL's end, so
    ``redact_url_credentials`` leaves such a password whole. ``foo.s3://u:SEC RET@b/x`` shows as
    ``foo.s3://***``. A key without ``://`` comes back unchanged.
    """
    head, separator, _ = key.partition("://")
    if separator:
        return f"{head}://***"
    return key


def _kept_hash(key: object, compute: collections.abc.Callable[[], int]) -> int:
    """``key``'s hash, kept in its ``__dict__`` under ``_kept_hash``: ``compute()`` at the first
    call, the kept value at each later one."""
    kept: int | None = key.__dict__.get("_kept_hash")
    if kept is None:
        kept = compute()
        key.__dict__["_kept_hash"] = kept
    return kept


# One comparison's memo, shared by key comparisons that dict lookups invoke recursively.
_key_comparisons = contextvars.ContextVar[dict[tuple[int, int], bool] | None](
    "config_key_comparisons", default=None
)


class CommentedKeyMap(ruamel.yaml.comments.CommentedKeyMap):
    """A mapping key of a config file that computes its hash from its items once and keeps it
    (``_kept_hash``). ruamel's own hash is the hash of the tuple of its items, which hashes each
    key it holds again, so a key that holds mapping keys n levels deep computes about 3^n
    hashes. The kept value is ruamel's own hash. Equality keeps ruamel's mapping semantics
    (order-independent, despite its order-dependent hash), memoizing pairs for the duration of
    one comparison. Its name and ``isinstance`` stay ruamel's.

    The kept hash rests on these facts of ruamel.yaml 0.19.1, which
    ``packages/pivot/pyproject.toml`` caps below 0.20. A key never changes: the writers of
    ruamel's ``CommentedKeyMap`` raise and its ``__init__`` refuses a second call, and a
    ``CommentedKeySeq`` is a tuple. ruamel's parse builds either key in
    ``RoundTripConstructor.construct_mapping`` alone, which calls ``check_mapping_key`` before
    anything hashes the key; Pivot's constructor gives the key this class there
    (``config_files._ConfigConstructor.check_mapping_key``), by its ``__class__``, which a
    subclass with no ``__slots__`` allows, as it keeps ruamel's layout. ruamel's writer selects
    these keys with ``isinstance`` (``RoundTripRepresenter.represent_key``), so it writes them
    as ruamel's. ``_key_for_display`` builds its copies of a key as this class too.
    """

    @override
    def __hash__(self) -> int:
        return _kept_hash(self, super().__hash__)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        compared = _key_comparisons.get()
        token = None
        if compared is None:
            compared = dict[tuple[int, int], bool]()
            token = _key_comparisons.set(compared)
        mapping = cast("collections.abc.Mapping[object, object]", other)
        pair = (id(self), id(mapping))
        try:
            if pair not in compared:
                # Mapping.__eq__ compares dicts, not ordered entries. Their key lookups must
                # share this memo too; a fresh memo at each nested __eq__ stays exponential.
                # Both operands keep all their immutable subkeys alive until this call ends.
                compared[pair] = dict(self.items()) == dict(mapping.items())
            return compared[pair]
        finally:
            if token is not None:
                _key_comparisons.reset(token)


class CommentedKeySeq(ruamel.yaml.comments.CommentedKeySeq):
    """A list key of a config file that computes its hash from its items once and keeps it, as
    ``CommentedKeyMap`` does, on the same facts of ruamel.yaml."""

    @override
    def __hash__(self) -> int:
        return _kept_hash(self, super().__hash__)


# Parsed complex keys hold hashable scalars or other immutable keys, not ordinary mutable
# mappings, lists or sets; copying keys must not walk those config value containers. These are
# ruamel's classes, so a key of this module's subclasses of them matches too.
_COMPLEX_KEYS = (ruamel.yaml.comments.CommentedKeySeq, ruamel.yaml.comments.CommentedKeyMap)


def _boolean_for_display(value: object) -> object:
    """An anchored YAML boolean (a ``ScalarBoolean``, which is an int) as a bool; any other value
    as it is."""
    return bool(value) if isinstance(value, ruamel.yaml.scalarbool.ScalarBoolean) else value


def config_scalar_for_display(value: object) -> object:
    """Show an anchored YAML boolean as a bool, and a key written as a sequence or a mapping (a
    ``CommentedKeySeq`` or ``CommentedKeyMap``) as a new key of this module's class of its kind
    whose anchored booleans are bools, in it and in each such key it holds at any depth (a key
    written as a mapping can have such keys), so each shows as the unanchored one does, without
    changing the stored scalars, keys or anchors (``_key_for_display``). Any other value, an
    ordinary mapping, list or set of the config included, comes back as it is, unread."""
    if isinstance(value, _COMPLEX_KEYS):
        return _key_for_display(value, {})
    return _boolean_for_display(value)


def _key_for_display(value: object, shown: dict[int, object]) -> object:
    """``value``, a key written as a sequence or a mapping or an item one holds, as
    ``config_scalar_for_display`` shows it. ``shown`` holds the copy of each such key made so
    far, by the ``id`` of the original, so a key that aliases share in several places is copied
    once."""
    if not isinstance(value, _COMPLEX_KEYS):
        return _boolean_for_display(value)
    copy = shown.get(id(value))
    if copy is not None:
        return copy
    if isinstance(value, ruamel.yaml.comments.CommentedKeySeq):
        copy = CommentedKeySeq([_key_for_display(item, shown) for item in value])
    else:
        copy = CommentedKeyMap(
            [
                (_key_for_display(key, shown), _key_for_display(item, shown))
                for key, item in value.items()
            ]
        )
    shown[id(value)] = copy
    return copy


def config_value_repr(value: object) -> str:
    """A config value's ``repr()`` with each mapping key, set member and pair key, at any depth,
    as ``config_key_repr`` shows it. Anchored booleans show as booleans; every other value inside
    shows as its ``repr()``.

    A set shows as ``{<member>, …}`` in its own order (the file's), an empty set as ``set()``.
    A pair of a ``!!pairs`` value, which ruamel reads as a (key, value) tuple, shows as
    ``(<key>, <value>)``; any other tuple as its items, as a list's, inside ``(…)``. The text is
    written here, not taken from a mapping or set of changed keys, so two keys or members that
    show one text both stay.
    """
    # Each `join` reads a list, not a generator: a generator's frame beside this function's would
    # make two frames for each level of nesting, and lists that aliases nest 600 levels deep
    # would pass Python's recursion limit.
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        entries = ", ".join(
            [f"{config_key_repr(key)}: {config_value_repr(item)}" for key, item in mapping.items()]
        )
        return f"{{{entries}}}"
    if isinstance(value, list):
        items = cast("list[object]", value)
        return f"[{', '.join([config_value_repr(item) for item in items])}]"
    if isinstance(value, tuple):
        members = cast("tuple[object, ...]", value)
        if len(members) == 2:
            key, item = members
            return f"({config_key_repr(key)}, {config_value_repr(item)})"
        shown = [config_value_repr(member) for member in members]
        # A tuple of one item keeps the comma its `repr()` writes
        return f"({shown[0]},)" if len(shown) == 1 else f"({', '.join(shown)})"
    if isinstance(value, collections.abc.Set):
        if not value:
            return "set()"
        return f"{{{', '.join([config_key_repr(member) for member in value])}}}"
    return repr(config_scalar_for_display(value))


def config_key_repr(key: object) -> str:
    """A mapping key or set member as ``config_value_repr`` shows it, through
    ``redact_config_key``: a text key as the ``repr()`` of its shown text, a tagged key (a
    ``TaggedScalar``) as its text first, any other key as the ``repr()`` of its shown form
    (``config_scalar_for_display``: an anchored boolean, alone or in a key written as a sequence
    or a mapping, as the unanchored one) through the rule. A key holding a list or mapping twice
    shows by its kind, unquoted (``config_key_kind``)."""
    if (kind := config_key_kind(key)) is not None:
        return kind
    if isinstance(key, ruamel.yaml.comments.TaggedScalar):
        key = str(key)
    if isinstance(key, str):
        return repr(redact_config_key(key))
    return redact_config_key(repr(config_scalar_for_display(key)))


def config_key_kind(key: object) -> str | None:
    """A key holding a list or mapping twice as ``(a mapping)`` or ``(a list)``, the key form it
    shows in, else None: the key shows in full.

    Pair keys may be mutable mappings or lists, unlike immutable keys of ordinary mappings.
    Check before any str/repr or display copy can expand their aliases.
    """
    if isinstance(key, (collections.abc.Mapping, list, tuple)) and holds_a_container_twice(
        cast("object", key)
    ):
        return "(a mapping)" if isinstance(key, collections.abc.Mapping) else "(a list)"
    return None


def holds_a_container_twice(value: object, *, as_shown: bool = False) -> bool:
    """Whether ``value`` holds one list or mapping more than once, itself included.

    By default follow every mapping key/value, list/tuple item and set member. With
    ``as_shown``, follow what ``config_value_repr`` writes in full: values and items, the value
    slot of a two-item tuple (a ``!!pairs`` pair), and each mapping key, set member and pair key
    that shows in full (``config_key_kind`` is None) with everything it holds. A key in key form
    writes nothing it holds, so nothing in it counts. Repeating a tuple, set or scalar alone
    never counts.

    The walk (``_held_items``) stops at the first repeated list or mapping, so a value whose text
    would write one list 2^40 times answers at once, and a value nested deeper than Python's
    stack cannot overflow it.
    """
    return any(repeated for _, repeated in _held_items(value, as_shown=as_shown))


def holds_a_tagged_value(value: object) -> bool:
    """Whether ``value`` is a tagged scalar (a ``TaggedScalar``, one under an explicit ``!!str``
    included) or holds one at any depth: through every list, tuple (a ``!!pairs`` pair), set,
    and mapping's keys and values.

    The walk (``_held_items``) reads each list, mapping and set once, however many aliases share
    it, so a value whose text would write one list 2^40 times answers in time that grows with the
    file, and a value nested deeper than Python's stack cannot overflow it.
    """
    return any(
        isinstance(item, ruamel.yaml.comments.TaggedScalar) for item, _ in _held_items(value)
    )


class _Edges(enum.Enum):
    ALL = enum.auto()
    SHOWN = enum.auto()
    JUDGE_AS_KEY = enum.auto()


def _held_items(
    value: object, *, as_shown: bool = False
) -> collections.abc.Generator[tuple[object, bool]]:
    """``value`` and each item it holds, through every list, tuple (a ``!!pairs`` pair), set, and
    mapping's keys and values, each with whether it is a list or mapping met before.
    ``as_shown`` selects the edges ``holds_a_container_twice`` describes. Inside a key that shows
    in full the walk follows every edge: the key holds no list or mapping twice, so all it holds
    shows in full, and a two-item key written as a sequence is no pair. One record of the lists
    and mappings met serves the whole walk, so one met through a value and again through such a
    key, or through two such keys, is met before.

    One walk with a stack of its own reads the members of each list, mapping and set once, the
    first time it meets it, and a tuple's each time, so a caller that stops at an item reads no
    further, and a value nested deeper than Python's stack cannot overflow the walk. A key met
    under ``as_shown`` is judged (``config_key_kind``) only when the walk reads it, and the walk
    reads all it holds before the next, so of the keys shown in full that share one list or
    mapping, the second judged meets it again.
    """
    seen = set[int]()
    pending: list[tuple[object, _Edges]] = [(value, _Edges.SHOWN if as_shown else _Edges.ALL)]
    while pending:
        item, edges = pending.pop()
        if edges is _Edges.JUDGE_AS_KEY:
            if config_key_kind(item) is not None:
                continue
            edges = _Edges.ALL
        if isinstance(item, (collections.abc.Mapping, list, collections.abc.Set)):
            identity = id(cast("object", item))
            if identity in seen:
                yield item, isinstance(item, (collections.abc.Mapping, list))
                continue
            seen.add(identity)
        yield item, False
        key_edges = _Edges.ALL if edges is _Edges.ALL else _Edges.JUDGE_AS_KEY
        if isinstance(item, collections.abc.Mapping):
            mapping = cast("collections.abc.Mapping[object, object]", item)
            pending += ((key, key_edges) for key in mapping)
            pending += ((held, edges) for held in mapping.values())
        elif (
            edges is _Edges.SHOWN
            and isinstance(item, tuple)
            and len(cast("tuple[object, ...]", item)) == 2
        ):
            key, held = cast("tuple[object, object]", item)
            pending += ((key, _Edges.JUDGE_AS_KEY), (held, _Edges.SHOWN))
        elif isinstance(item, (list, tuple)):
            pending += ((held, edges) for held in cast("collections.abc.Iterable[object]", item))
        elif isinstance(item, collections.abc.Set):
            members = cast("collections.abc.Set[object]", item)
            pending += ((member, key_edges) for member in members)


def remote_name_placeholder(position: int | None) -> str:
    """The text a hidden remote name shows: ``***``, or ``***:<n>`` with its file position."""
    return "***" if position is None else f"***:{position}"


def redact_remote_name(name: object, *, position: int | None = None) -> str:
    """Hide an unsafe remote name, using its file position only for raw inspection. A name YAML
    read as something other than text is shown as its text through
    ``config_scalar_for_display``, so an anchored boolean in it shows as the unanchored one.
    A doubled container key stays masked without forming its text."""
    if config_key_kind(name) is not None:
        return remote_name_placeholder(position)
    text = str(config_scalar_for_display(name))
    if "@" in text or ":" in text or "/" in text or CONTROL_CHARACTER.search(text):
        return remote_name_placeholder(position)
    return text


def remote_value_kind(value: object) -> str:
    """Describe a refused remote value without showing or parsing its contents: an anchored
    boolean by its meaning (``_boolean_for_display``), any other value by its own class."""
    match _boolean_for_display(value):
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
    composed = composed_text(value)
    return str(value) if composed is None else composed


def composed_text(value: object) -> _Message | None:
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
PERCENT_CONVERSION = re.compile(
    r"%(?:\((?P<key>[^)]*)\))?"
    + r"(?P<spec>(?P<flags>[#0\- +]*)(?P<width>\*|\d*)"
    + r"(?P<precision>\.(?:\*|\d*))?[hlL]?(?P<kind>[diouxXeEfFgGcrsa%]))"
)


def percent_message(template: str, args: object) -> str:
    """``template % args``, as a log record formats its message, keeping the text a terminal
    shows beside it.

    Each value is converted once, as ``%`` converts it, so ``%r`` keeps its quoting, ``%.3s``
    cuts the raw text and a number keeps its format; the text and the terminal view are built
    from that one conversion, which has its control characters escaped in the view. Under a bare
    ``%s``, a composed value, or an exception whose text is one (``text_of``), shows its own
    terminal view. The template's own text is Pivot's layout when it is a composed message, and
    outside text, escaped, otherwise. An argument the template does not fit raises as ``%``
    raises.
    """
    composed = isinstance(template, _Message)
    positional = cast("tuple[object, ...]", args) if isinstance(args, tuple) else (args,)
    values_to_check = (
        cast("collections.abc.Mapping[object, object]", args).values()
        if isinstance(args, collections.abc.Mapping)
        else positional
    )
    if (not composed and all(composed_text(value) is None for value in values_to_check)) or (
        "%" in PERCENT_CONVERSION.sub("", template)
    ):
        # Nothing composed to keep, or syntax this parser does not read: let Python format it,
        # converting each value once.
        text = template % args
        return _Message(text, escape_control(text))
    source = template.terminal if composed else template
    index = 0
    text_parts = list[str]()
    shown = list[str]()
    position = 0
    shown_position = 0
    for match, shown_match in zip(
        PERCENT_CONVERSION.finditer(template), PERCENT_CONVERSION.finditer(source), strict=True
    ):
        literal = template[position : match.start()]
        shown_literal = source[shown_position : shown_match.start()]
        text_parts.append(literal)
        shown.append(shown_literal if composed else escape_control(literal))
        position = match.end()
        shown_position = shown_match.end()
        spec = "%" + match["spec"]
        if match.group() == "%%":
            text_parts.append("%")
            shown.append("%")
            continue
        if match["key"] is not None:
            values: tuple[object, ...] = (
                cast("collections.abc.Mapping[str, object]", args)[match["key"]],
            )
            index = len(positional)
        else:
            count = 1 + match["spec"].count("*")
            values = positional[index : index + count]
            index += count
        if spec == "%s" and len(values) == 1:
            value = text_of(values[0])
            text_parts.append(str(value))
            shown.append(_terminal(value))
        else:
            converted = spec % values
            text_parts.append(converted)
            shown.append(escape_control(converted))
    if index < len(positional) and not (
        not isinstance(args, (tuple, str)) and hasattr(type(cast("object", args)), "__getitem__")
    ):
        raise TypeError("not all arguments converted during string formatting")
    tail = template[position:]
    text_parts.append(tail)
    shown.append(source[shown_position:] if composed else escape_control(tail))
    return _Message("".join(text_parts), "".join(shown))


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


def noted_lines(
    stages: collections.abc.Iterable[collections.abc.Iterable[str]], *, heading: str = ""
) -> list[str]:
    """What a listing prints of the notes on its stages' decisions, each stage's given as its own
    lines (``StageExplanation``'s ``excused`` or ``uncounted``): each line once, with the number of
    its stages where that is more than one, below ``heading`` where the lines do not say themselves
    what they are. A reason decides; a note only says what was left out of it."""
    counts = collections.Counter(line for lines in stages for line in dict.fromkeys(lines))
    indent = "    " if heading else "  "
    lines = [
        f"{indent}{safe_line(line)}" + (f" ({count} stages)" if count > 1 else "")
        for line, count in counts.items()
    ]
    return [f"  {heading}", *lines] if heading and lines else lines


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
    source: str | None = None,
) -> str:
    """Encode ``value`` as one RFC 8259 JSON text.

    A non-finite float is written as the string ``"Infinity"``, ``"-Infinity"`` or ``"NaN"``:
    the names Python's ``json`` writes bare, quoted so that strict parsers (jq, Go,
    ``JSON.parse``) accept the text. ``default`` converts other objects as ``json.dumps`` does,
    and its results get the same treatment. ``sort_keys`` orders each object's keys, for a text
    two equal values must share. ``allow_nan=False`` refuses any non-finite float that gets
    past the conversion. When ``source`` is given, a ``RecursionError`` becomes a ``PivotError``
    naming ``source``; without ``source``, ``RecursionError`` propagates for callers that own
    their own refusal.
    """
    finite_default = None if default is None else _finite_default(default)
    try:
        with gc_guard.pause_gc():
            return json.dumps(
                _finite(value),
                indent=indent,
                default=finite_default,
                sort_keys=sort_keys,
                allow_nan=False,
            )
    except RecursionError:
        if source is None:
            raise
        raise pivot.exceptions.PivotError(
            f"{source} is nested too deep to encode as JSON"
        ) from None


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
