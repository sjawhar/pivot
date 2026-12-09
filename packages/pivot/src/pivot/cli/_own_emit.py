from __future__ import annotations

import contextlib
import contextvars
import inspect
import logging
import logging.handlers
import sys
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, TextIO, cast

from pivot import display
from pivot.cli import _terminal_values

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable


class _CollectedEmission(NamedTuple):
    handler: logging.Handler
    stream: TextIO  # The stream read at the start of the call, before the collector replaces it.
    collector: _StreamCollector


_collected_emission: contextvars.ContextVar[_CollectedEmission | None] = contextvars.ContextVar(
    "collected_emission", default=None
)
_descriptor_lock = threading.RLock()
_IMMUTABLE_TYPE = 1 << 8  # Py_TPFLAGS_IMMUTABLETYPE


def collection_for(handler: object) -> _CollectedEmission | None:
    """The active collection for this handler in the current context, if any."""
    active = _collected_emission.get()
    return active if active is not None and active.handler is handler else None


def process_stream(handler: logging.Handler) -> TextIO | None:
    """The handler's process stream, using the original stream during a collecting call."""
    if not isinstance(handler, logging.StreamHandler):
        return None
    stream_handler = cast("logging.StreamHandler[TextIO]", handler)
    active = collection_for(stream_handler)
    stream = active.stream if active is not None else stream_handler.stream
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

    _handler: logging.Handler
    _stream: TextIO
    _parts: list[str]

    def __init__(self, handler: logging.Handler, stream: TextIO) -> None:
        self._handler = handler
        self._stream = stream
        self._parts = list[str]()

    def write(self, text: object) -> int:
        active = collection_for(self._handler)
        if active is None or active.stream is not self._stream:
            return self._stream.write(cast("str", text))
        # Match a text stream's refusal inside emit, where the subclass can see it.
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        active.collector._parts.append(text)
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
            return active.collector
        return self.original.__get__(instance, owner)

    def __set__(self, instance: object, value: object) -> None:
        if isinstance(value, _StreamCollector):
            value = value._stream  # pyright: ignore[reportPrivateUsage] - Internal collector binding.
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
def _swap_stream(
    handler: logging.StreamHandler[TextIO], collector: _StreamCollector
) -> Generator[bool]:
    """Swap an attribute or count a descriptor wrapper; decline only two immutable classes."""
    cls = type(handler)
    holder = cls
    defining = cls
    wrapper: _StreamDescriptor | None = None
    with _descriptor_lock:
        descriptor: Any = None
        for defining in cls.__mro__:
            if "stream" in vars(defining):
                descriptor = vars(defining)["stream"]
                break
        if inspect.isdatadescriptor(descriptor):
            # Read both flags before installing anything; an install error is not a flag test.
            defining_immutable = bool(
                type.__getattribute__(defining, "__flags__") & _IMMUTABLE_TYPE
            )
            handler_immutable = bool(type.__getattribute__(cls, "__flags__") & _IMMUTABLE_TYPE)
            if not defining_immutable or not handler_immutable:
                holder = cls if defining_immutable else defining
                if isinstance(descriptor, _StreamDescriptor):
                    wrapper = descriptor
                else:
                    wrapper = _StreamDescriptor(descriptor, "stream" in vars(holder))
                    type.__setattr__(holder, "stream", wrapper)
                wrapper.calls += 1
    if not inspect.isdatadescriptor(descriptor):
        with _swap_stream_attribute(handler, collector):
            yield True
    elif wrapper is None:
        yield False
    else:
        try:
            yield True
        finally:
            with _descriptor_lock:
                wrapper.calls -= 1
                if wrapper.calls == 0:
                    if wrapper.had_stream:
                        type.__setattr__(holder, "stream", wrapper.original)
                    else:
                        type.__delattr__(holder, "stream")


def _runs_own_emit(handler: logging.Handler) -> bool:
    """Whether the handler runs an emit other than StreamHandler.emit (or Pivot's emit hook)."""
    return "emit" in vars(handler) or type(handler).emit is not vars(logging.StreamHandler)["emit"]


def _emit_collected[T](
    handler: logging.StreamHandler[TextIO],
    record: logging.LogRecord,
    stream: TextIO,
    call: Callable[[logging.LogRecord], T],
) -> T:
    """Run emit or an own handle with collection, then apply the deferred-sink error rules.

    A failed final write or flush goes to handleError; RecursionError propagates. When the call
    already raised, preserve that error and suppress any Exception from handleError instead.
    Restore the stream and descriptor before finishing, including on a failed call.
    """
    collector = _StreamCollector(handler, stream)
    collecting = False
    call_failed = False
    try:
        with _swap_stream(handler, collector) as swapped:
            if not swapped:
                return call(record)
            collecting = True
            token = _collected_emission.set(_CollectedEmission(handler, stream, collector))
            try:
                try:
                    return call(record)
                except BaseException:
                    call_failed = True
                    raise
            finally:
                _collected_emission.reset(token)
    finally:
        if collecting:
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


def _collect_call[T](
    handler: logging.Handler, record: logging.LogRecord, call: Callable[[logging.LogRecord], T]
) -> T:
    """Set up collection once across routes; ordinary emits and nonterminals run unchanged.

    An own emit's stream is read under the handler's lock, which another thread's collecting call
    holds while its collector stands in for the stream, so this call never takes that collector
    for a nonprocess stream. A handler that runs StreamHandler.emit takes no extra lock.
    """
    if (
        collection_for(handler) is not None
        or not _runs_own_emit(handler)
        or not isinstance(handler, logging.StreamHandler)
    ):
        return call(record)
    stream_handler = cast("logging.StreamHandler[TextIO]", handler)
    stream_handler.acquire()
    try:
        stream = process_stream(stream_handler)
        if stream is not None and _terminal_values.is_terminal(stream):
            return _emit_collected(stream_handler, record, stream, call)
    finally:
        stream_handler.release()
    return call(record)


def _dispatch_handle(handler: logging.Handler, record: logging.LogRecord) -> object:
    """Collect the entire own handle; the base handle hook collects just its accepted emit."""
    if "handle" in vars(handler) or type(handler).handle is not vars(logging.Handler)["handle"]:
        return _collect_call(handler, record, handler.handle)
    return handler.handle(record)


def handle_record(self: logging.Handler, record: logging.LogRecord) -> bool | logging.LogRecord:
    """Handler.handle: filter and emit under its lock, collecting an own emit on a terminal."""
    accepted = self.filter(record)
    if isinstance(accepted, logging.LogRecord):
        record = accepted
    if accepted:
        self.acquire()
        try:
            _collect_call(self, record, self.emit)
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
