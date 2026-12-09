from __future__ import annotations

import collections.abc
import copy
import functools
import traceback
import types
from typing import TYPE_CHECKING, Self, cast, override

from pivot import display

if TYPE_CHECKING:
    from typing import SupportsFloat, SupportsIndex, SupportsInt


class _TerminalKey(str):
    """Store escaped text for serializers, but retain the original key's lookup identity."""

    _raw: str

    def __new__(cls, raw: str, shown: str) -> Self:
        key = super().__new__(cls, shown)
        key._raw = raw
        return key

    @override
    def __hash__(self) -> int:
        return hash(self._raw)

    @override
    def __eq__(self, other: object) -> bool:
        return self._raw == (other._raw if isinstance(other, _TerminalKey) else other)

    @override
    def __ne__(self, other: object) -> bool:
        # str's inherited __ne__ compares its escaped storage instead of calling __eq__.
        return not self == other

    @classmethod
    def raw_char(cls, value: object) -> str | None:
        return value._raw if isinstance(value, cls) and len(value._raw) == 1 else None


class _TerminalValue:
    """Escape conversions lazily, retaining the operations formatter metadata consumes."""

    _value: object

    def __init__(self, value: object) -> None:
        self._value = value

    @override
    def __str__(self) -> str:
        return display.safe_line(str(self._value))

    @override
    def __repr__(self) -> str:
        return display.safe_line(repr(self._value))

    @override
    def __format__(self, spec: str) -> str:
        return display.safe_line(format(self._value, spec))

    def __getattr__(self, name: str) -> object:
        # Serializers must use the escaped display methods, not an object's raw hooks.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = getattr(self._value, name)
        # Processors call metadata methods such as getEffectiveLevel and isEnabledFor.
        return value if callable(value) else prepare_value(value, set())

    @override
    def __hash__(self) -> int:
        return hash(self._value)

    @override
    def __eq__(self, other: object) -> bool:
        return self._value == (other._value if isinstance(other, _TerminalValue) else other)

    def _index(self) -> int:
        return cast("SupportsIndex", self._value).__index__()

    def _int(self) -> int:
        return cast("SupportsInt", self._value).__int__()

    def _float(self) -> float:
        return cast("SupportsFloat", self._value).__float__()

    @classmethod
    @functools.cache
    def for_protocols(cls, index: bool, integer: bool, floating: bool) -> type[_TerminalValue]:
        """Expose only native numeric protocols, including Python's __index__ fallbacks."""
        if not (index or integer or floating):
            return cls
        methods: dict[str, object] = {"__slots__": ()}
        if index:
            methods["__index__"] = cls._index
        if integer:
            methods["__int__"] = cls._int
        if floating:
            methods["__float__"] = cls._float
        return type("_NumericTerminalValue", (cls,), methods)


class _TerminalInt(_TerminalValue, int):
    def __new__(cls, value: object) -> Self:
        # JSON reads the builtin payload, not arbitrary __int__ overrides.
        return int.__new__(cls, int.__int__(cast("int", value)))


class _TerminalFloat(_TerminalValue, float):
    def __new__(cls, value: object) -> Self:
        return float.__new__(cls, float.__float__(cast("float", value)))


def _is_exception_metadata(value: object) -> bool:
    if isinstance(value, BaseException):
        return True
    if not isinstance(value, tuple):
        return False
    items = cast("tuple[object, ...]", value)
    if len(items) != 3:
        return False
    kind, error, trace = items
    return (
        isinstance(kind, type)
        and issubclass(kind, BaseException)
        and isinstance(error, BaseException)
        and (trace is None or isinstance(trace, types.TracebackType))
    )


def prepare_value(
    value: object,
    active: set[int],
    *,
    key: bool = False,
    exception_metadata: bool = False,
    char_arg: bool = False,
) -> object:
    """Copy containers without inspecting unused objects or invoking repr on cycles."""
    if exception_metadata and _is_exception_metadata(value):
        return value
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, (_TerminalKey, _TerminalValue)):
        return value
    if isinstance(value, str):
        shown = display.safe_line(value)
        return (
            _TerminalKey(value, shown)
            if (key or (char_arg and len(value) == 1)) and shown != value
            else shown
        )
    if not isinstance(value, (dict, list, tuple, set, frozenset)):
        native = type(value)
        view = (
            _TerminalInt
            if isinstance(value, int)
            else _TerminalFloat
            if isinstance(value, float)
            else _TerminalValue
        )
        proxy = view.for_protocols(
            hasattr(native, "__index__"), hasattr(native, "__int__"), hasattr(native, "__float__")
        )
        return proxy(value)
    container = cast(
        "dict[object, object] | list[object] | tuple[object, ...] | set[object] | frozenset[object]",
        value,
    )
    identity = id(container)
    if identity in active:
        return "..."
    active.add(identity)
    try:
        if isinstance(container, dict):
            return {
                prepare_value(name, active, key=True): prepare_value(
                    item, active, exception_metadata=name == "exc_info", char_arg=char_arg
                )
                for name, item in container.items()
            }
        if isinstance(container, list):
            return [prepare_value(item, active) for item in container]
        if isinstance(container, tuple):
            return tuple(
                prepare_value(item, active, key=key, char_arg=char_arg) for item in container
            )
        members = (prepare_value(item, active, key=True) for item in container)
        return set(members) if isinstance(container, set) else frozenset(members)
    finally:
        active.remove(identity)


def unwrap_char_args(
    args: object,
) -> tuple[object, ...] | collections.abc.Mapping[str, object] | None:
    """Restore raw 1-character control strings so ``%c`` formatting succeeds before output escaping."""
    if isinstance(args, tuple):
        items = cast("tuple[object, ...]", args)
        if not any(_TerminalKey.raw_char(item) is not None for item in items):
            return None
        return tuple(
            raw if (raw := _TerminalKey.raw_char(item)) is not None else item for item in items
        )
    if isinstance(args, dict):
        mapping = cast("dict[str, object]", args)
        if not any(_TerminalKey.raw_char(item) is not None for item in mapping.values()):
            return None
        return {
            name: (raw if (raw := _TerminalKey.raw_char(item)) is not None else item)
            for name, item in mapping.items()
        }
    return None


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
    """An exception's ``__notes__``, each note escaped as outside text (a composed note keeps its
    line breaks). Python prints a ``__notes__`` that is not a sequence by its repr, as one note."""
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
