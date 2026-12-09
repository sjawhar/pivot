from __future__ import annotations

import collections.abc
import contextvars
import copy
import functools
import importlib.abc
import importlib.machinery
import itertools
import sys
import threading
import traceback
import types
import weakref
from typing import TYPE_CHECKING, Any, NamedTuple, Self, cast, override

from pivot import display

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from contextlib import AbstractContextManager
    from types import ModuleType, TracebackType
    from typing import SupportsFloat, SupportsIndex, SupportsInt

    from rich.console import Group, RenderableType
    from rich.pretty import Node
    from rich.syntax import Syntax
    from rich.traceback import (
        Stack,
        Trace,
        Traceback,
        _SyntaxError,  # pyright: ignore[reportPrivateUsage] - Rich's renderer input
    )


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


_RICH_TRACEBACK_METHODS = ("extract", "__init__", "_render_stack", "_render_syntax_error")
# Lock order: Python's import lock for rich.traceback (_rich_module_lock), then this lock. The
# import system already holds the former when it calls _RichTracebackLoader.exec_module.
_rich_traceback_lock = threading.RLock()
_rich_traceback_originals = dict[type[object], tuple[dict[str, object], dict[str, object]]]()
_terminal_rich_tracebacks: weakref.WeakSet[object] = weakref.WeakSet()


class _RichTracebackState(NamedTuple):
    hooked: bool
    methods: tuple[type[Traceback], dict[str, object]] | None


class _RichTracebackLoader(importlib.abc.Loader):
    previous: importlib.abc.Loader
    hook: _RichTracebackImportHook

    def __init__(self, previous: importlib.abc.Loader, hook: _RichTracebackImportHook) -> None:
        self.previous = previous
        self.hook = hook

    @override
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        return self.previous.create_module(spec)

    @override
    def exec_module(self, module: ModuleType) -> None:
        self.previous.exec_module(module)
        with _rich_traceback_lock:
            if self.hook in sys.meta_path:
                _hook_rich_traceback_module(module, self.hook.terminal_snapshot)


class _RichTracebackImportHook(importlib.abc.MetaPathFinder):
    terminal_snapshot: contextvars.ContextVar[bool]
    finding: contextvars.ContextVar[bool]

    def __init__(self, terminal_snapshot: contextvars.ContextVar[bool]) -> None:
        self.terminal_snapshot = terminal_snapshot
        self.finding = contextvars.ContextVar("rich_traceback_import", default=False)

    @override
    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != "rich.traceback":
            return None
        if self.finding.get():
            return None
        token = self.finding.set(True)
        try:
            for finder in sys.meta_path.copy():
                if finder is self:
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    if spec.loader is not None:
                        spec.loader = _RichTracebackLoader(spec.loader, self)
                    return spec
            return None
        finally:
            self.finding.reset(token)


def _rich_module_lock() -> AbstractContextManager[object]:
    # Verified on Python 3.13.5 and 3.13.18 not to import rich.traceback while serializing against
    # Python's _find_and_load("rich.traceback"), which holds it from finder selection to publishing.
    return vars(importlib)["_bootstrap"]._ModuleLockManager("rich.traceback")


def snapshot_rich_traceback_state() -> _RichTracebackState:
    """Capture installed hooks without importing Rich's expensive traceback renderer."""
    with _rich_module_lock(), _rich_traceback_lock:
        hooked = any(isinstance(finder, _RichTracebackImportHook) for finder in sys.meta_path)
        module = sys.modules.get("rich.traceback")
        if module is None:
            return _RichTracebackState(hooked, None)
        tb_cls = cast("type[Traceback]", vars(module)["Traceback"])
        return _RichTracebackState(
            hooked, (tb_cls, {name: vars(tb_cls)[name] for name in _RICH_TRACEBACK_METHODS})
        )


def install_rich_traceback_hooks(terminal_snapshot: contextvars.ContextVar[bool]) -> None:
    """Protect an existing renderer or intercept its first import, never loading it eagerly."""
    # The import lock lets an import that already chose Rich's own loader publish its module
    # first, and makes every later import consult the finder.
    with _rich_module_lock(), _rich_traceback_lock:
        if (module := sys.modules.get("rich.traceback")) is not None:
            _hook_rich_traceback_module(module, terminal_snapshot)
        elif not any(isinstance(finder, _RichTracebackImportHook) for finder in sys.meta_path):
            sys.meta_path.insert(0, _RichTracebackImportHook(terminal_snapshot))


def restore_rich_traceback_state(saved: _RichTracebackState) -> None:
    """Restore only our descriptors, including a renderer first imported during this call."""
    with _rich_module_lock(), _rich_traceback_lock:
        if not saved.hooked:
            sys.meta_path[:] = [
                finder
                for finder in sys.meta_path
                if not isinstance(finder, _RichTracebackImportHook)
            ]
        module = sys.modules.get("rich.traceback")
        methods = saved.methods
        if methods is None:
            if saved.hooked:
                # The outer invocation's lazy hook also owns imports made by a nested call.
                return
            if module is None:
                return
            tb_cls = cast("type[Traceback]", vars(module)["Traceback"])
            if tb_cls not in _rich_traceback_originals:
                return
            methods = (tb_cls, _rich_traceback_originals[tb_cls][0])
        tb_cls, previous = methods
        if tb_cls not in _rich_traceback_originals:
            return
        _originals, installed = _rich_traceback_originals[tb_cls]
        for name, wrapper in installed.items():
            if vars(tb_cls)[name] is wrapper:
                setattr(tb_cls, name, previous[name])
        # Nested invocations restore the outer wrappers; only their owner drops the originals.
        if not any(vars(tb_cls)[name] is wrapper for name, wrapper in installed.items()):
            del _rich_traceback_originals[tb_cls]


def _hook_rich_traceback_module(
    module: ModuleType, terminal_snapshot: contextvars.ContextVar[bool]
) -> None:
    with _rich_traceback_lock:
        tb_cls = cast("type[Traceback]", vars(module)["Traceback"])
        if tb_cls in _rich_traceback_originals:
            return
        originals = {name: vars(tb_cls)[name] for name in _RICH_TRACEBACK_METHODS}
        installed = {
            "extract": _wrap_rich_extract(
                cast("classmethod[Any, ..., Trace]", originals["extract"]).__func__,
                terminal_snapshot,
            ),
            "__init__": _wrap_rich_init(
                cast("Callable[..., None]", originals["__init__"]), terminal_snapshot
            ),
            "_render_stack": _wrap_rich_render(
                cast("Callable[[Traceback, Stack], Group]", originals["_render_stack"]),
                terminal_snapshot,
                _escape_rich_stack_renderables,
            ),
            "_render_syntax_error": _wrap_rich_render(
                cast(
                    "Callable[[Traceback, _SyntaxError], Group]", originals["_render_syntax_error"]
                ),
                terminal_snapshot,
                _escape_rich_syntax_renderables,
            ),
        }
        _rich_traceback_originals[tb_cls] = (originals, installed)
        for name, wrapper in installed.items():
            setattr(tb_cls, name, wrapper)


def _wrap_rich_extract(
    previous: Callable[..., Trace], terminal_snapshot: contextvars.ContextVar[bool]
) -> object:
    @functools.wraps(previous)
    def extract(
        cls: type[Traceback],
        exc_type: type[BaseException],
        exc_value: BaseException,
        traceback: TracebackType | None,
        *args: Any,
        **kwargs: Any,
    ) -> Trace:
        enabled = terminal_snapshot.get()
        token = terminal_snapshot.set(False)
        try:
            trace = previous(cls, exc_type, exc_value, traceback, *args, **kwargs)
        finally:
            terminal_snapshot.reset(token)
        if enabled:
            _escape_rich_trace(trace, exc_value)
        return trace

    return classmethod(extract)


def _wrap_rich_init(
    previous: Callable[..., None], terminal_snapshot: contextvars.ContextVar[bool]
) -> Callable[..., None]:
    @functools.wraps(previous)
    def initialize(self: Traceback, *args: Any, **kwargs: Any) -> None:
        if terminal_snapshot.get():
            with _rich_traceback_lock:
                _terminal_rich_tracebacks.add(self)
        previous(self, *args, **kwargs)

    return initialize


def _escape_rich_trace(
    trace: Trace, exc_value: BaseException | None, visited: set[BaseException] | None = None
) -> None:
    """Escape captured fields once, retaining raw filenames until Rich reads their source."""
    if visited is None:
        visited = set[BaseException]()
    error = exc_value
    for stack in trace.stacks:
        stack.exc_type = display.safe_line(stack.exc_type)
        composed = display._composed_text(error)  # pyright: ignore[reportPrivateUsage] - shared non-converting provenance inspection
        if stack.exc_value:
            stack.exc_value = (
                display.terminal_message(composed)
                if composed is not None
                else display.safe_line(stack.exc_value)
            )
        # Rich may retain the original exception's notes list.
        if hasattr(stack, "notes"):
            stack.notes = [_shown_rich_note(note) for note in stack.notes]
        if stack.syntax_error is not None:
            syntax = stack.syntax_error
            syntax.msg = display.safe_line(syntax.msg)
            syntax.line = display.safe_line(syntax.line.removesuffix("\n"))
            if hasattr(syntax, "notes"):
                syntax.notes = [_shown_rich_note(note) for note in syntax.notes]
        for frame in stack.frames:
            frame.name = display.safe_line(frame.name)
            if frame.locals:
                frame.locals = {
                    display.safe_line(key): _escape_pretty_node(value)
                    for key, value in frame.locals.items()
                }
        children = (
            _unique_rich_children(error.exceptions, visited)
            if isinstance(error, BaseExceptionGroup)
            else itertools.repeat(None)
        )
        exceptions = cast("Sequence[Trace]", getattr(stack, "exceptions", ()))
        for child, exception in zip(exceptions, children, strict=False):
            _escape_rich_trace(child, exception, visited)
        if error is not None:
            cause = error.__cause__
            if cause is not None and cause is not error:
                error = cause
            elif error.__suppress_context__:
                error = None
            else:
                error = error.__context__


def _unique_rich_children(
    children: Sequence[BaseException], visited: set[BaseException]
) -> Iterator[BaseException]:
    # Rich's shared set also skips a child equal to one already seen. Yield lazily: Rich visits a
    # child's descendants before checking its next sibling.
    for child in children:
        if child not in visited:
            visited.add(child)
            yield child


def _shown_rich_note(note: str) -> str:
    return cast("str", _shown_note(note))


def _escape_pretty_node(node: Node) -> Node:
    shown = copy.copy(node)
    for name in ("key_repr", "value_repr", "open_brace", "close_brace", "empty"):
        setattr(shown, name, display.safe_line(cast("str", getattr(node, name))))
    if node.children is not None:
        shown.children = [_escape_pretty_node(child) for child in node.children]
    return shown


def _wrap_rich_render[T](
    previous: Callable[[Traceback, T], Group],
    terminal_snapshot: contextvars.ContextVar[bool],
    escape: Callable[[list[RenderableType], T, Traceback], None],
) -> Callable[[Traceback, T], Group]:
    @functools.wraps(previous)
    def render(self: Traceback, value: T) -> Group:
        # Existence, suppression, source lookup and lexer selection all need raw filenames.
        rendered = previous(self, value)
        with _rich_traceback_lock:
            enabled = terminal_snapshot.get() or self in _terminal_rich_tracebacks
        if enabled:
            escape(rendered.renderables, value, self)
        return rendered

    return render


def _escape_rich_stack_renderables(
    renderables: list[RenderableType], stack: Stack, tb: Traceback
) -> None:
    import rich.columns
    import rich.syntax
    import rich.text
    import rich.traceback

    path_highlighter = rich.traceback.PathHighlighter()
    excluded = (
        range(tb.max_frames // 2, len(stack.frames) - tb.max_frames // 2)
        if tb.max_frames != 0
        else None
    )
    frames = (
        frame
        for index, frame in enumerate(stack.frames)
        if excluded is None or index not in excluded
    )
    for index, renderable in enumerate(renderables):
        if isinstance(renderable, rich.columns.Columns):
            for item in renderable.renderables:
                if isinstance(item, rich.syntax.Syntax):
                    _escape_rich_syntax_code(item)
        elif isinstance(renderable, rich.syntax.Syntax):
            _escape_rich_syntax_code(renderable)
        elif isinstance(renderable, rich.text.Text):
            plain = renderable.plain
            style = renderable.style
            # Rich styles a source error by span and its hidden-frame count whole; neither is a
            # frame header.
            if style == "traceback.error" or any(
                span.style == "traceback.error" for span in renderable.spans
            ):
                style = "traceback.error"
                shown = (
                    "\n" + display.safe_line(plain[1:])
                    if plain.startswith("\n")
                    else display.safe_line(plain)
                )
            else:
                frame = next(frames, None)
                if frame is not None:
                    filename = display.safe_line(frame.filename)
                    if (
                        filename != frame.filename
                        and frame.filename
                        and plain != f"in {frame.name}:{frame.lineno}"
                    ):
                        # Text.__init__ already stripped some C0 controls from the original name.
                        renderables[index] = rich.text.Text.assemble(
                            path_highlighter(rich.text.Text(filename, style="pygments.string")),
                            (":", "pygments.text"),
                            (str(frame.lineno), "pygments.number"),
                            " in ",
                            (frame.name, "pygments.function"),
                            style="pygments.text",
                        )
                        continue
                shown = display.safe_line(plain)
            # Keep ASCII text, including its original spans and highlights, byte-for-byte.
            if shown != plain:
                renderables[index] = rich.text.Text(shown, style=style)


def _escape_rich_syntax_renderables(
    renderables: list[RenderableType], syntax: _SyntaxError, _tb: Traceback
) -> None:
    import rich.text
    import rich.traceback

    filename = display.safe_line(syntax.filename)
    if len(renderables) > 1 and filename != syntax.filename:
        # Text.__init__ already stripped some C0 controls from the original filename.
        renderables[0] = rich.traceback.PathHighlighter()(
            rich.text.Text.assemble(
                (f" {filename}", "pygments.string"),
                (":", "pygments.text"),
                (str(syntax.lineno), "pygments.number"),
                style="pygments.text",
            )
        )
    line = renderables[-1]
    if isinstance(line, rich.text.Text):
        plain = line.plain
        shown = "\n".join(display.safe_line(part) for part in plain.split("\n"))
        if shown != plain:
            renderables[-1] = rich.text.Text(shown, style=line.style)


def _escape_rich_syntax_code(renderable: Syntax) -> None:
    lines = renderable.code.split("\n")
    if any(display.safe_line(line) != line for line in lines):
        renderable.code = "\n".join(display.safe_line(line) for line in lines)
