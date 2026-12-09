from __future__ import annotations

import collections
import collections.abc
import copy
import logging
import re
import string
import sys
import traceback
from typing import TYPE_CHECKING, Self, cast, override

from pivot import display

if TYPE_CHECKING:
    from types import TracebackType


# The ``__qualname__`` that Python 3.13's ``logging/__init__.py`` gives each method spec Decision 6
# names, as each class gives it: an inherited method keeps the defining class's name.
_FORMATTER_METHODS = {
    "format": "Formatter.format",
    "formatMessage": "Formatter.formatMessage",
    "formatTime": "Formatter.formatTime",
    "formatException": "Formatter.formatException",
    "formatStack": "Formatter.formatStack",
    "usesTime": "Formatter.usesTime",
}
_STYLE_METHODS: dict[type[object], dict[str, str]] = {
    logging.PercentStyle: {
        "format": "PercentStyle.format",
        "_format": "PercentStyle._format",
        "usesTime": "PercentStyle.usesTime",
    },
    logging.StrFormatStyle: {
        "format": "PercentStyle.format",
        "_format": "StrFormatStyle._format",
        "usesTime": "PercentStyle.usesTime",
    },
    logging.StringTemplateStyle: {
        "format": "PercentStyle.format",
        "_format": "StringTemplateStyle._format",
        "usesTime": "StringTemplateStyle.usesTime",
    },
}
# Pivot's _SafeFormatter defines these two itself and inherits the rest from logging.
_SAFE_METHODS = ("format", "formatException")
# A printf conversion of a record format: an optional field name, the flags, width, precision
# and length modifier, and the conversion type; or ``%%``.
_PERCENT = re.compile(
    r"%(?:\((?P<key>[^)]*)\))?"
    + r"(?P<spec>(?P<flags>[#0\- +]*)(?P<width>\*|\d*)"
    + r"(?P<precision>\.(?:\*|\d*))?[hlL]?(?P<kind>[diouxXeEfFgGcrsa%]))"
)
# A standard format spec for a text, split at its precision: the fill, alignment, sign and
# width that pad the escaped text, the precision that cuts the raw text, and the type.
_TEXT_SPEC = re.compile(
    r"(?P<before>(?:.[<>=^]|[<>=^])?[+ -]?[z]?[#]?0?\d*[,_]?)"
    + r"(?:\.(?P<precision>\d+))?(?P<kind>[a-zA-Z%]?)\Z"
)
_FIELDS = string.Formatter()


def is_native_formatter(
    formatter: logging.Formatter, safe_formatter: type[logging.Formatter]
) -> bool:
    """Whether the native path builds ``formatter``'s line (spec Decision 6, "The formatter"):
    its class is ``logging.Formatter`` or ``safe_formatter``, its style's class is one of
    logging's three, no instance attribute replaces a method, and each method is logging's own
    by its globals and its qualname (``safe_formatter``'s ``format`` and ``formatException``
    are its own, in its own module)."""
    kind = type(formatter)
    if kind is not logging.Formatter and kind is not safe_formatter:
        return False
    style: object = vars(formatter).get("_style")
    style_methods = _STYLE_METHODS.get(type(style))
    if style_methods is None:
        return False
    for instance, methods in ((formatter, _FORMATTER_METHODS), (style, style_methods)):
        for name, qualname in methods.items():
            if name in vars(instance):
                return False
            method: object = getattr(type(instance), name)
            if kind is safe_formatter and instance is formatter and name in _SAFE_METHODS:
                if getattr(method, "__globals__", None) is not vars(
                    sys.modules[safe_formatter.__module__]
                ) or getattr(method, "__qualname__", None) != (
                    f"{safe_formatter.__qualname__}.{name}"
                ):
                    return False
            elif not _is_logging_function(method, qualname):
                return False
    return True


def is_terminal(stream: object) -> bool:
    """Whether ``stream`` is a terminal (spec Decision 6, "The terminal"): its ``isatty()`` is
    true. A Rich ``FileProxy``, whose own answer is always false, is asked through the file it
    wraps, and so on through nested proxies; Rich is read from ``sys.modules``, never imported.
    A stream with no ``isatty``, or whose ``isatty`` raises, is not a terminal; its file
    descriptor is never asked instead."""
    module = sys.modules.get("rich.file_proxy")
    proxy = None if module is None else getattr(module, "FileProxy", None)
    try:
        seen = set[int]()
        while proxy is not None and isinstance(stream, proxy):
            if id(stream) in seen:
                return False
            seen.add(id(stream))
            stream = getattr(stream, "rich_proxied_file")  # noqa: B009 - Rich is deliberately not imported for this runtime check
        return bool(getattr(stream, "isatty")())  # noqa: B009 - a stream need not expose this interface
    except Exception:  # A foreign stream's missing or failing terminal probe means no terminal.
        return False


def native_line(formatter: logging.Formatter, record: logging.LogRecord) -> str:
    """``formatter``'s line for ``record`` in ``logging.Formatter.format``'s order, with each
    outside text escaped where it enters the line (spec Decision 6, "A native formatter", steps
    1 to 6). It writes no attribute of the record, and reads only the fields the format places.
    """
    # Step 1, once per call. logging's own getMessage is ``str(msg) % args``, which
    # percent_message computes with each argument converted once, keeping a composed template's
    # or argument's terminal view.
    if "getMessage" not in vars(record) and _is_logging_function(
        type(record).getMessage, "LogRecord.getMessage"
    ):
        text = display.text_of(record.msg)
        message = display.percent_message(text, record.args) if record.args else text
    else:
        message = record.getMessage()
    shown_message = display.terminal_message(message)
    made: dict[str, object] = {"message": message}
    if formatter.usesTime():
        made["asctime"] = formatter.formatTime(record, formatter.datefmt)
    style = cast("logging.PercentStyle", vars(formatter)["_style"])
    defaults = cast("collections.abc.Mapping[str, object] | None", vars(style)["_defaults"])
    # The style's own lookup order: the made fields, the record's own, then the defaults. Only
    # the last layer comes from outside this call; ChainMap's stubs ask for mutable layers.
    values = collections.ChainMap(
        made, record.__dict__, cast("collections.abc.MutableMapping[str, object]", defaults or {})
    )
    try:
        if isinstance(style, logging.StringTemplateStyle):
            line = _template_line(style, values, shown_message)
        elif isinstance(style, logging.StrFormatStyle):
            line = _brace_line(vars(style)["_fmt"], values, shown_message)
        else:
            line = _percent_line(vars(style)["_fmt"], values, shown_message)
    except KeyError as error:
        # PercentStyle.format's own words, raised as it raises them
        raise ValueError(f"Formatting field not found in record: {error}")  # noqa: B904 - logging keeps the KeyError as its context, not its cause
    # Step 4: the live exception, not a cached exc_text that holds another formatter's text
    if record.exc_info:
        exception = shown_traceback(record.exc_info[1], record.exc_info[2])
    else:
        exception = display.safe_line(record.exc_text) if record.exc_text else ""
    # Step 6 before each: Formatter.format's line feed, unless the text ends with one
    if exception:
        if not line.endswith("\n"):
            line += "\n"
        line += exception
    # Step 5: the caller hook's stack keeps Python's layout; any other is outside text
    stack = record.stack_info
    if stack:
        if not line.endswith("\n"):
            line += "\n"
        line += (
            display.terminal_message(stack.composed)
            if isinstance(stack, NativeStack)
            else display.safe_line(stack)
        )
    return line


def _is_logging_function(method: object, qualname: str) -> bool:
    """Whether ``method`` is the function ``logging/__init__.py`` defines under ``qualname``."""
    return (
        getattr(method, "__globals__", None) is vars(logging)
        and getattr(method, "__qualname__", None) == qualname
    )


def _percent_line(
    template: str, values: collections.ChainMap[str, object], shown_message: str
) -> str:
    """``template % values`` as ``PercentStyle`` formats it, with step 3's rules for each field."""
    pieces = list[str]()
    position = 0
    # Python's % gives a conversion with no field name the whole mapping, and only when no
    # conversion came before it.
    consumed = False
    for match in _PERCENT.finditer(template):
        literal = template[position : match.start()]
        # Python reads the text between conversions: unchanged without a "%", and an error for
        # a conversion this pattern does not read, as natively.
        pieces.append(literal % {})
        position = match.end()
        if match.group() == "%%":
            pieces.append("%")
            continue
        name = match["key"]
        if name is None:
            if consumed:
                raise TypeError("not enough arguments for format string")
            value = dict(values)
        else:
            value = values[name]
        consumed = True
        spec = match["spec"]
        operand = {"v": value}
        if name == "message" and spec == "s":
            rendered = shown_message
        elif name == "asctime" and "asctime" in values.maps[0]:
            rendered = ("%(v)" + spec) % operand
        elif name == "message" or match["kind"] not in "sra" or "*" in spec:
            rendered = display.safe_line(("%(v)" + spec) % operand)
        else:
            precision = match["precision"] or ""
            raw = ("%(v)" + precision + match["kind"]) % operand
            padding = "%" + match["flags"] + match["width"] + "s"
            rendered = padding % display.safe_line(raw)
        pieces.append(rendered)
    pieces.append(template[position:] % {})
    return "".join(pieces)


def _brace_line(
    template: str, values: collections.ChainMap[str, object], shown_message: str
) -> str:
    """``template.format(**values)`` as ``StrFormatStyle`` formats it, with step 3's rules for
    each field. An attribute or an index of a field gives the value the rules apply to."""
    pieces = list[str]()
    for literal, name, spec, conversion in _FIELDS.parse(template):
        pieces.append(literal)
        if name is None:
            continue
        assert spec is not None
        value = _FIELDS.get_field(name, (), values)[0]
        converted = _FIELDS.convert_field(value, conversion)
        if name == "message" and conversion in (None, "s") and not spec:
            rendered = shown_message
        elif "{" in spec or "}" in spec:
            # str.format's own nesting limit: a spec's fields hold no further nested field
            expanded = _FIELDS._vformat(spec, (), values, set(), 1)[0]
            rendered = display.safe_line(format(converted, expanded))
        elif name == "asctime" and "asctime" in values.maps[0]:
            rendered = format(converted, spec)
        elif name == "message":
            rendered = display.safe_line(format(converted, spec))
        elif conversion in ("s", "r", "a") or (
            isinstance(value, str) and type(value).__format__ is str.__format__
        ):
            rendered = _pad_text(cast("str", converted), spec)
        else:
            rendered = display.safe_line(format(converted, spec))
        pieces.append(rendered)
    return "".join(pieces)


def _pad_text(text: str, spec: str) -> str:
    """``format(text, spec)`` with the precision cutting the raw text before the escape, and the
    width, fill and alignment padding the escaped text. A spec this pattern does not read is
    applied whole, as natively, and its result escaped."""
    parsed = _TEXT_SPEC.fullmatch(spec)
    if parsed is None:
        return display.safe_line(format(text, spec))
    precision = parsed["precision"]
    if precision is not None:
        text = text[: int(precision)]
    return format(display.safe_line(text), parsed["before"] + parsed["kind"])


def _template_line(
    style: logging.StringTemplateStyle,
    values: collections.ChainMap[str, object],
    shown_message: str,
) -> str:
    """``Template.substitute`` as ``StringTemplateStyle`` formats it: each field's text is its
    ``str()``, escaped, but for the message's view and the formatted time."""
    template = cast("string.Template", vars(style)["_tpl"])
    pieces = list[str]()
    position = 0
    for match in template.pattern.finditer(template.template):
        pieces.append(template.template[position : match.start()])
        position = match.end()
        name = match["named"] or match["braced"]
        if name is not None:
            value = values[name]
            pieces.append(
                shown_message
                if name == "message"
                else str(value)
                if name == "asctime" and "asctime" in values.maps[0]
                else display.safe_line(str(value))
            )
        elif match["escaped"] is not None:
            pieces.append(template.delimiter)
        else:
            getattr(template, "_invalid")(match)  # noqa: B009 - typeshed omits Template's error reporter
    pieces.append(template.template[position:])
    return "".join(pieces)


class NativeStack(str):
    """The ``stack_info`` text Pivot's caller hook captures: the string is Python's own text,
    which every raw reader sees, and ``composed`` holds its terminal view for ``native_line``.
    A pickle (``SocketHandler``'s wire record) holds a plain ``str``, so a receiver reads it
    without Pivot; a deep copy of a record keeps the view."""

    composed: str

    def __new__(cls, composed: str) -> Self:
        stack = super().__new__(cls, composed)
        stack.composed = composed
        return stack

    @override
    def __reduce__(self) -> tuple[type[str], tuple[str]]:
        return (str, (str(self),))

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        return self


def shown_traceback(error: BaseException | None, trace: TracebackType | None) -> str:
    """The traceback ``logging.Formatter.formatException`` prints for ``error``, with each outside
    text escaped before Python lays it out: each exception's message and notes, its type's name,
    each frame's file name, function name and source lines, and a SyntaxError's file, text and
    message, through the causes, contexts and groups. A composed message keeps its own line
    breaks. Text with no control character prints as Python prints it.

    It escapes a snapshot (``traceback.TracebackException``), never the exception. The fields it
    replaces are Python 3.13's: ``_str`` holds the message ``format`` prints, and a frame's
    source lines are read (``_original_lines``) by the raw file name before the frame is rebuilt
    with the escaped name and the escaped lines.
    """
    if error is None:
        return "NoneType: None"
    snapshot = traceback.TracebackException(type(error), error, trace, compact=True)
    escape_traceback(snapshot, error)
    text = "".join(snapshot.format())
    # Outside fields were escaped before Python supplied these layout separators.
    return display.join("\n", text.removesuffix("\n").split("\n"))


def escape_traceback(snapshot: traceback.TracebackException, error: BaseException | None) -> None:
    """Rewrite the completed tree once, including children captured by a host initializer."""
    pending: list[tuple[traceback.TracebackException, BaseException | None]] = [(snapshot, error)]
    while pending:
        node, exc = pending.pop()
        _escape_snapshot(node, exc)
        if node.__cause__ is not None and exc is not None:
            pending.append((node.__cause__, exc.__cause__))
        if node.__context__ is not None and exc is not None:
            pending.append((node.__context__, exc.__context__))
        if node.exceptions and isinstance(exc, BaseExceptionGroup):
            pending.extend(zip(node.exceptions, exc.exceptions, strict=False))


def _escape_snapshot(node: traceback.TracebackException, error: BaseException | None) -> None:
    """Escape one native snapshot, never converting its source exception a second time."""
    fields = vars(node)
    printed = cast("str", fields["_str"])
    message = display._composed_text(error)  # pyright: ignore[reportPrivateUsage] - shared non-converting provenance inspection
    if message is not None and printed.startswith(message):
        # The message, and any suggestion Python added after it ("Did you mean ...")
        printed = display.terminal_message(message) + display.safe_line(printed[len(message) :])
    else:
        printed = display.safe_line(printed)
    fields["_str"] = printed
    fields["__notes__"] = _shown_notes(fields["__notes__"])
    for name in ("exc_type_qualname", "exc_type_module"):
        value: object = fields[name]
        if isinstance(value, str):
            fields[name] = display.safe_line(value)
    if isinstance(error, SyntaxError):
        for name in ("filename", "msg"):
            value = fields[name]
            if isinstance(value, str):
                fields[name] = display.safe_line(value)
        source_text: object = fields["text"]
        if isinstance(source_text, str):
            source = source_text.rstrip("\n")
            fields["text"] = display.safe_line(source) + source_text[len(source) :]
    node.stack = traceback.StackSummary.from_list([shown_frame(frame) for frame in node.stack])


def _shown_notes(notes: object) -> object:
    """Escape notes separately, keeping composed layout and Python's non-sequence repr rule."""
    if notes is None:
        return None
    if isinstance(notes, collections.abc.Sequence) and not isinstance(notes, (str, bytes)):
        items = list[object](notes)
    else:
        items = [_repr_or_self(notes)]
    return [_shown_note(note) for note in items]


def _repr_or_self(value: object) -> object:
    try:
        return repr(value)
    except Exception:  # Python prints its own placeholder for a repr that raises
        return value


def _shown_note(note: object) -> object:
    if isinstance(note, str):
        return display.terminal_message(note)
    try:
        return display.safe_line(str(note))
    except Exception:  # Python prints its own placeholder for a note whose str() raises
        return note


def shown_frame(
    frame: traceback.FrameSummary,
    *,
    rewrite: collections.abc.Callable[[str], str] = display.safe_line,
) -> traceback.FrameSummary:
    """Copy a frame's fields, keeping captured locals and positions without re-running repr."""
    lines = cast("str | None", getattr(frame, "_original_lines"))  # noqa: B009 - Python 3.13's property is absent from typeshed
    shown_lines = None if lines is None else "\n".join(map(rewrite, lines.split("\n")))
    shown = copy.copy(frame)
    shown.filename = rewrite(frame.filename)
    shown.name = rewrite(frame.name)
    # FrameSummary's constructor would repr the already captured locals a second time.
    shown.locals = (
        None
        if frame.locals is None
        else {rewrite(name): rewrite(value) for name, value in frame.locals.items()}
    )
    setattr(shown, "_lines", shown_lines)  # noqa: B010 - private native snapshot cache
    setattr(shown, "_lines_dedented", None)  # noqa: B010 - invalidate only the copied cache
    return shown
