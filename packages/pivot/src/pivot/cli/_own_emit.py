from __future__ import annotations

import contextlib
import contextvars
import inspect
import logging
import logging.handlers
import sys
import threading
import types
from typing import TYPE_CHECKING, Any, TextIO, cast

from pivot import display
from pivot.cli import _terminal_values

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable


# The collectors of the collecting calls that run in this context, outermost first: one handler's
# call can log to another handler whose call logs back to the first.
_active_collectors: contextvars.ContextVar[tuple[_StreamCollector, ...]] = contextvars.ContextVar(
    "active_collectors", default=()
)
_descriptor_lock = threading.RLock()
_IMMUTABLE_TYPE = 1 << 8  # Py_TPFLAGS_IMMUTABLETYPE


def collection_for(handler: object) -> _StreamCollector | None:
    """The collector of this handler's collecting call in the current context, while it runs."""
    for collector in _active_collectors.get():
        # A context copied during a call still holds its collector after the call has ended.
        if collector.bound_handler is handler and collector.in_call:
            return collector
    return None


def process_stream(handler: logging.Handler) -> TextIO | None:
    """The handler's process stream, using the original stream during a collecting call."""
    if not isinstance(handler, logging.StreamHandler):
        return None
    stream_handler = cast("logging.StreamHandler[TextIO]", handler)
    active = collection_for(stream_handler)
    stream = active.bound_stream if active is not None else stream_handler.stream
    return (
        stream
        if stream is sys.stderr
        or stream is sys.stdout
        or stream is sys.__stderr__
        or stream is sys.__stdout__
        else None
    )


class _StreamCollector:
    """Collect into a call of this handler on this stream, otherwise write to the bound stream.

    A collector saved by an emit remains usable after that call. Every other attribute, including
    flush, belongs to the real stream. Only finish writes and flushes the completed collection.
    """

    in_call: bool  # Whether the call this collector was made for still runs.
    _handler: logging.Handler
    _stream: TextIO
    _parts: list[str]

    def __init__(self, handler: logging.Handler, stream: TextIO) -> None:
        self.in_call = True
        self._handler = handler
        self._stream = stream
        self._parts = list[str]()

    @property
    def bound_handler(self) -> logging.Handler:
        """The handler whose collecting calls this collector writes into."""
        return self._handler

    @property
    def bound_stream(self) -> TextIO:
        """The stream read at the start of the call, which this collector stands for."""
        return self._stream

    def write(self, text: object) -> int:
        active = collection_for(self._handler)
        if active is None or active.bound_stream is not self._stream:
            return self._stream.write(cast("str", text))
        # Match a text stream's refusal inside emit, where the subclass can see it.
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        active._parts.append(text)
        return len(text)

    def writelines(self, lines: Iterable[object]) -> None:
        for text in lines:
            self.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def finish(self) -> None:
        """Escape the whole call once, keep one final LF raw, and flush; do nothing if empty."""
        if not self._parts:
            return
        text = "".join(self._parts)
        # A collector that the handler keeps holds none of the text of its finished call.
        self._parts.clear()
        body = text.removesuffix("\n")
        self._stream.write(display.escape_control(body) + text[len(body) :])
        self._stream.flush()


class _StreamDescriptor:
    """A counted, call-scoped wrapper of the class's original stream data descriptor."""

    original: Any  # Descriptors can define arbitrary get, set and delete implementations.
    had_stream: bool
    calls: int

    def __init__(self, original: Any, had_stream: bool) -> None:
        self.original = original
        self.had_stream = had_stream
        self.calls = 0

    def __get__(self, instance: object, owner: type[object] | None = None) -> Any:
        active = collection_for(instance)
        if active is not None:
            return active
        return self.original.__get__(instance, owner)

    def __set__(self, instance: object, value: object) -> None:
        if isinstance(value, _StreamCollector):
            value = value.bound_stream
        self.original.__set__(instance, value)

    def __delete__(self, instance: object) -> None:
        self.original.__delete__(instance)


@contextlib.contextmanager
def _swap_stream_attribute(
    handler: logging.StreamHandler[TextIO], collector: _StreamCollector
) -> Generator[None]:
    """Restore Pivot's stream attribute unless the subclass replaced it with its own stream."""
    fields = vars(handler)
    had_stream = "stream" in fields
    previous_stream = fields.get("stream")
    fields["stream"] = collector
    try:
        yield
    finally:
        if isinstance(fields.get("stream"), _StreamCollector):
            if had_stream:
                fields["stream"] = previous_stream
            else:
                del fields["stream"]


@contextlib.contextmanager
def _use_stream_wrapper(holder: type[object], original: Any) -> Generator[None]:
    """Count one call's use of the holder's wrapper; the first use installs it, the last restores.

    The holder's entry is read again under the lock, since an overlapping call may have installed
    or removed the wrapper after this call was prepared.
    """
    with _descriptor_lock:
        wrapper = vars(holder).get("stream")
        if not isinstance(wrapper, _StreamDescriptor):
            wrapper = _StreamDescriptor(original, "stream" in vars(holder))
            type.__setattr__(holder, "stream", wrapper)
        wrapper.calls += 1
    try:
        yield
    finally:
        with _descriptor_lock:
            wrapper.calls -= 1
            if wrapper.calls == 0:
                if wrapper.had_stream:
                    type.__setattr__(holder, "stream", wrapper.original)
                else:
                    type.__delattr__(holder, "stream")


def _stream_swap(
    handler: logging.StreamHandler[TextIO], collector: _StreamCollector
) -> contextlib.AbstractContextManager[None] | None:
    """How a call puts the collector in place of the handler's stream, or None to decline it.

    Only a stream data descriptor whose defining class and handler class are both immutable
    declines. Nothing changes before the call enters the returned manager, which undoes its
    temporary changes.
    """
    cls = type(handler)
    with _descriptor_lock:
        defining = next((base for base in cls.__mro__ if "stream" in vars(base)), cls)
        descriptor: Any = vars(defining).get("stream")
        if not inspect.isdatadescriptor(descriptor):
            return _swap_stream_attribute(handler, collector)
        # Read both flags before installing anything; an install error is not a flag test.
        defining_immutable = bool(type.__getattribute__(defining, "__flags__") & _IMMUTABLE_TYPE)
        handler_immutable = bool(type.__getattribute__(cls, "__flags__") & _IMMUTABLE_TYPE)
        if defining_immutable and handler_immutable:
            return None
        holder = cls if defining_immutable else defining
        if isinstance(descriptor, _StreamDescriptor):
            descriptor = descriptor.original
        return _use_stream_wrapper(holder, descriptor)


def _runs_own_emit(handler: logging.Handler) -> bool:
    """Whether the handler runs an emit other than StreamHandler.emit (or Pivot's emit hook)."""
    return "emit" in vars(handler) or type(handler).emit is not vars(logging.StreamHandler)["emit"]


def _runs_own_handle(handler: logging.Handler) -> bool:
    """Whether a route's call of the handler's handle runs a handle of its own.

    Handler.handle as logging defines it, and Pivot's hook, installed or not, are not its own.
    An instance handle that is a method bound to the handler counts as that method's function,
    as when the TUI's console deferral saves the handle and puts it back; any other instance
    handle, an unrelated partial included, is its own. Only that deferral's wrapper is read
    through, to the handle that it saved, so the wrapper alone is not an own handle.
    """
    function: object = type(handler).handle
    fields = vars(handler)
    if "handle" in fields:
        # Only _run_common makes the wrapper. Importing it here would make an import cycle and
        # load the engine at startup, so it is read from sys.modules.
        beneath: Callable[[logging.Handler, object], object] | None = getattr(
            sys.modules.get("pivot.cli._run_common"), "beneath_deferral", None
        )
        handle: object = fields["handle"] if beneath is None else beneath(handler, fields["handle"])
        # Exact types, here and below: isinstance, inspect.ismethod and inspect.isfunction follow
        # a forwarded __class__, and neither type can be subclassed, so the check reads no user
        # attribute (uv run pytest packages/pivot/tests/cli/test_cli_log_handles.py -k proxy).
        if not (type(handle) is types.MethodType and handle.__self__ is handler):
            return True
        function = handle.__func__
    if function is handle_record:
        return False
    return not (
        type(function) is types.FunctionType
        and _terminal_values.is_logging_function(function, "Handler.handle")
    )


def _emit_collected(
    handler: logging.StreamHandler[TextIO],
    record: logging.LogRecord,
    collector: _StreamCollector,
    swap: contextlib.AbstractContextManager[None],
    call: Callable[[logging.LogRecord], object],
) -> None:
    """Run emit or an own handle with collection, then apply the deferred-sink error rules.

    The swap restores the stream and descriptor before finishing, including on a failed call.
    A failed final write or flush goes to handleError; RecursionError propagates. When the call
    already raised, preserve that error and suppress any Exception from handleError instead.
    """
    call_failed = False
    try:
        with swap:
            token = _active_collectors.set((*_active_collectors.get(), collector))
            try:
                call(record)
            except BaseException:
                call_failed = True
                raise
            finally:
                _active_collectors.reset(token)
    finally:
        # From now on, a write from a context copied during the call goes on to the stream.
        collector.in_call = False
        try:
            collector.finish()
        except RecursionError:
            raise
        except Exception:
            if call_failed:
                with contextlib.suppress(Exception):
                    handler.handleError(record)
            else:
                handler.handleError(record)


def _collect_call(
    handler: logging.Handler,
    record: logging.LogRecord,
    call: Callable[[logging.LogRecord], object],
    *,
    whole_handle: bool,
) -> None:
    """Set up collection once across routes; ordinary handlers and nonterminals run unchanged.

    A route's call of the whole handle collects for an own handle or an own emit. The base
    handle hook's accepted emit collects for an own emit only, so the emit inside an own handle
    that other code calls directly keeps its native line. Only a handler whose own type is a
    StreamHandler is read further. A collecting handler's stream is read under the handler's
    lock, which another thread's collecting call holds while its collector stands in for the
    stream, so this call never takes that collector for a nonprocess stream. A handler that
    collects nothing takes no extra lock. A call that two immutable classes decline runs
    unchanged, under that lock.
    """
    if (
        not issubclass(type(handler), logging.StreamHandler)
        or collection_for(handler) is not None
        or not (_runs_own_emit(handler) or (whole_handle and _runs_own_handle(handler)))
    ):
        call(record)
        return
    stream_handler = cast("logging.StreamHandler[TextIO]", handler)
    stream_handler.acquire()
    try:
        stream = process_stream(stream_handler)
        if stream is not None and _terminal_values.is_terminal(stream):
            collector = _StreamCollector(stream_handler, stream)
            swap = _stream_swap(stream_handler, collector)
            if swap is None:
                call(record)
            else:
                _emit_collected(stream_handler, record, collector, swap, call)
            return
    finally:
        stream_handler.release()
    call(record)


def _dispatch_handle(handler: logging.Handler, record: logging.LogRecord) -> None:
    """Collect the entire own handle; the base handle hook collects just its accepted emit.

    Logging takes any object with level and handle, one with slots or a Mock included, and a Mock
    with a StreamHandler spec passes isinstance; only a handler whose own type is a StreamHandler
    has its handle read, and every other one is just given its record.
    """
    if issubclass(type(handler), logging.StreamHandler) and (
        "handle" in vars(handler) or type(handler).handle is not vars(logging.Handler)["handle"]
    ):
        _collect_call(handler, record, handler.handle, whole_handle=True)
    else:
        handler.handle(record)


def handle_record(self: logging.Handler, record: logging.LogRecord) -> bool | logging.LogRecord:
    """Handler.handle: filter and emit under its lock, collecting an own emit on a terminal."""
    accepted = self.filter(record)
    if isinstance(accepted, logging.LogRecord):
        record = accepted
    if accepted:
        self.acquire()
        try:
            _collect_call(self, record, self.emit, whole_handle=False)
        finally:
            self.release()
    return accepted


def call_handlers(self: logging.Logger, record: logging.LogRecord) -> None:
    """Python 3.13 Logger.callHandlers, changing only dispatch to each handler's handle."""
    current: logging.Logger | None = self
    found = 0
    while current:
        for handler in current.handlers:
            found = found + 1
            if record.levelno >= handler.level:
                _dispatch_handle(handler, record)
        if not current.propagate:  # noqa: SIM108 - Keep Python 3.13's dispatch body.
            current = None
        else:
            current = current.parent
    if found == 0:
        if logging.lastResort:
            if record.levelno >= logging.lastResort.level:
                _dispatch_handle(logging.lastResort, record)
        elif logging.raiseExceptions and not self.manager.emittedNoHandlerWarning:
            sys.stderr.write(
                'No handlers could be found for logger "%s"\n' % self.name  # noqa: UP031
            )
            self.manager.emittedNoHandlerWarning = True


def queue_listener_handle(self: logging.handlers.QueueListener, record: logging.LogRecord) -> None:
    """Python 3.13 QueueListener.handle with call-scoped dispatch."""
    record = self.prepare(record)
    for handler in self.handlers:
        if not self.respect_handler_level:  # noqa: SIM108 - Keep Python 3.13's dispatch body.
            process = True
        else:
            process = record.levelno >= handler.level
        if process:
            _dispatch_handle(handler, record)


def memory_handler_flush(self: logging.handlers.MemoryHandler) -> None:
    """Python 3.13 MemoryHandler.flush with call-scoped dispatch."""
    with self.lock:  # pyright: ignore[reportOptionalContextManager] - Python 3.13's body.
        if self.target:
            for record in self.buffer:
                _dispatch_handle(self.target, record)
            self.buffer.clear()
